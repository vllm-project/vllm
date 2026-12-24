// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod types;

use std::sync::Arc;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use futures::future;
use tracing::{Instrument as _, info};
use vllm_text::{EmbeddingParams, PromptTruncation, TruncationSide};

use self::types::{
    EmbeddingData, EmbeddingRequest, EmbeddingResponse, EmbeddingResponseData, EncodingFormat,
    Endianness, Padding,
};
use super::completions::validate_prompt_count;
use super::utils::types::Usage;
use crate::error::{ApiError, bail_invalid_request, engine_error, text_request_error};
use crate::state::AppState;
use crate::utils::{Json, resolve_request_context, unix_timestamp};

/// Serve one OpenAI-compatible embeddings request through the shared text
/// facade.
pub async fn embeddings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(request): Json<EmbeddingRequest>,
) -> Result<Response, ApiError> {
    let ctx = resolve_request_context(&headers, "embd-", request.request_id.as_deref())?;
    let lora_resolution = state.resolve_model_with_loras(request.model.as_deref()).await;
    lora_resolution.model_names.check(request.model.as_deref())?;
    validate_prompt_count(
        "input",
        Some(&request.input),
        state.api_server_options.max_completion_prompts,
    )?;
    reject_unsupported_fields(&request)?;

    let prompt_truncation = (request.truncate_prompt_tokens)
        .map(|limit| {
            // Unlike generation, Python loads pooling tokenizers with
            // `truncation_side="right"`.
            PromptTruncation::from_wire(
                limit,
                request.truncation_side.unwrap_or(TruncationSide::Right),
            )
        })
        .transpose()
        .map_err(|error| text_request_error("invalid prompt truncation", error))?;

    let response_id = ctx.request_id.clone();
    let request_span = tracing::info_span!("embeddings", request_id = %response_id);
    let params = EmbeddingParams {
        dimensions: request.dimensions,
        use_activation: request.use_activation,
    };
    let priority = ctx.priority.or(request.priority).unwrap_or(0);
    let text = state.chat.text();

    // Prepare every input before submitting any, so a request that fails
    // validation leaves nothing in flight.
    let prepared = (request.input.into_prompts())
        .into_iter()
        .enumerate()
        .map(|(index, prompt)| {
            let request = vllm_text::EmbeddingRequest {
                request_id: format!("{response_id}-{index}"),
                prompt,
                params: params.clone(),
                prompt_truncation,
                add_special_tokens: request.add_special_tokens.unwrap_or(true),
                priority,
                cache_salt: request.cache_salt.clone(),
                trace_headers: None,
                data_parallel_rank: ctx.data_parallel_rank,
                session_id: ctx.session_id.clone(),
                lora_request: lora_resolution.lora_request.clone(),
                arrival_time: None,
            };
            text.request_processor()
                .prepare_embedding(request)
                .map_err(|error| text_request_error("failed to prepare embedding request", error))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let created = unix_timestamp();
    let outputs =
        future::try_join_all((prepared.into_iter()).map(|prepared| text.embed_prepared(prepared)))
            .instrument(request_span.clone())
            .await
            .map_err(|error| match error {
                // Like Python, the engine's message without the request context that
                // the shared error report adds.
                vllm_text::Error::Llm(vllm_llm::Error::EngineRequestFailed { error, .. }) => {
                    engine_error(error.as_deref())
                }
                error => text_request_error("failed to submit embedding request", error),
            })?;

    let model = lora_resolution.response_model();
    let prompt_tokens = outputs.iter().map(|output| output.prompt_token_ids.len()).sum();
    if state.api_server_options.enable_log_requests {
        info!(
            parent: &request_span,
            %model,
            inputs = outputs.len(),
            prompt_tokens,
            "embeddings finished"
        );
    }
    let data = outputs
        .into_iter()
        .enumerate()
        .map(|(index, output)| EmbeddingResponseData {
            object: "embedding",
            index,
            embedding: encode_embedding(
                output.embedding,
                request.encoding_format,
                request.endianness,
            ),
        })
        .collect();

    Ok(Json(EmbeddingResponse {
        id: response_id,
        object: "list",
        created,
        model,
        data,
        // Like Python, without prompt-token details.
        usage: Usage {
            prompt_tokens,
            total_tokens: prompt_tokens,
            completion_tokens: Some(0),
            prompt_tokens_details: None,
            completion_tokens_details: None,
        },
    })
    .into_response())
}

/// Reject request fields that are accepted for deserialization but not
/// implemented in the Rust frontend.
fn reject_unsupported_fields(request: &EmbeddingRequest) -> Result<(), ApiError> {
    if request.normalize.is_some() {
        bail_invalid_request!(
            param = "normalize",
            "Parameter `normalize` was removed; use `use_activation` instead."
        );
    }
    if request.padding == Some(Padding::MaxLength) {
        bail_invalid_request!(
            param = "padding",
            "The Rust frontend currently supports only padding=\"do_not_pad\"."
        );
    }
    if request.embed_dtype.as_deref().is_some_and(|value| value != "float32") {
        bail_invalid_request!(
            param = "embed_dtype",
            "The Rust frontend currently supports only embed_dtype=\"float32\"."
        );
    }
    Ok(())
}

fn encode_embedding(
    embedding: Vec<f32>,
    format: EncodingFormat,
    endianness: Endianness,
) -> EmbeddingData {
    match format {
        EncodingFormat::Float => EmbeddingData::Float(embedding),
        EncodingFormat::Base64 => {
            let native_bytes = || bytemuck::cast_slice::<f32, u8>(&embedding);
            let bytes: &[u8] = match endianness {
                Endianness::Native => native_bytes(),
                Endianness::Little if cfg!(target_endian = "little") => native_bytes(),
                Endianness::Big if cfg!(target_endian = "big") => native_bytes(),
                Endianness::Little => {
                    &embedding.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>()
                }
                Endianness::Big => {
                    &embedding.iter().flat_map(|value| value.to_be_bytes()).collect::<Vec<_>>()
                }
            };
            EmbeddingData::Base64(base64::engine::general_purpose::STANDARD.encode(bytes))
        }
    }
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;

    use super::*;

    #[test]
    fn base64_embedding_respects_endianness() {
        let values = [1.0_f32, -2.5];
        let cases = [
            (
                Endianness::Native,
                values.into_iter().flat_map(f32::to_ne_bytes).collect::<Vec<_>>(),
            ),
            (
                Endianness::Little,
                values.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>(),
            ),
            (
                Endianness::Big,
                values.into_iter().flat_map(f32::to_be_bytes).collect::<Vec<_>>(),
            ),
        ];

        for (endianness, expected) in cases {
            let EmbeddingData::Base64(encoded) =
                encode_embedding(values.to_vec(), EncodingFormat::Base64, endianness)
            else {
                panic!("expected base64 embedding")
            };
            let decoded = base64::engine::general_purpose::STANDARD.decode(encoded).unwrap();
            assert_eq!(decoded, expected);
        }
    }
}
