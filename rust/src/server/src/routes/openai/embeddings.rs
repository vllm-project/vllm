// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod types;

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use futures::future;
use vllm_text::{EmbeddingParams, PromptTruncation, TruncationSide};

use self::types::{
    EmbedDtype, EmbeddingData, EmbeddingRequest, EmbeddingResponse, EmbeddingResponseData,
    EncodingFormat, Endianness,
};
use super::utils::types::Usage;
use crate::error::{ApiError, bail_invalid_request, engine_error, text_request_error};
use crate::state::AppState;
use crate::utils::{resolve_request_context, unix_timestamp};

/// Serve one OpenAI-compatible embeddings request through the shared text
/// facade.
pub async fn embeddings(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    request: Result<Json<EmbeddingRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = request?;
    let ctx = resolve_request_context(&headers, "embd-", request.request_id.as_deref())?;
    let lora_resolution = state.resolve_model_with_loras(request.model.as_deref()).await;
    lora_resolution.model_names.check(request.model.as_deref())?;

    let prompt_truncation = (request.truncate_prompt_tokens)
        .map(|limit| {
            PromptTruncation::from_wire(
                limit,
                request.truncation_side.unwrap_or(TruncationSide::Right),
            )
        })
        .transpose()
        .map_err(|error| text_request_error("invalid prompt truncation", error))?;
    let prompts = request.input.into_prompts();
    if prompts.is_empty() {
        bail_invalid_request!(param = "input", "input must not be empty.");
    }

    let response_id = ctx.request_id.clone();
    let params = EmbeddingParams {
        dimensions: request.dimensions,
        use_activation: request.use_activation,
    };
    let priority = ctx.priority.or(request.priority).unwrap_or(0);
    let text = state.chat.text();

    // Prepare every input before submitting any, so a request that fails
    // validation leaves nothing in flight.
    let prepared = prompts
        .into_iter()
        .enumerate()
        .map(|(index, prompt)| {
            let request = vllm_text::EmbeddingRequest {
                request_id: format!("{response_id}-{index}"),
                prompt,
                params: params.clone(),
                prompt_truncation,
                add_special_tokens: request.add_special_tokens,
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
    let outputs = future::try_join_all(
        prepared
            .into_iter()
            .map(|prepared| async { text.embed_prepared(prepared).await }),
    )
    .await
    .map_err(|error| match error {
        vllm_text::Error::Llm(vllm_llm::Error::EngineRequestFailed { error, .. }) => {
            engine_error(error.as_deref())
        }
        error => text_request_error("failed to submit embedding request", error),
    })?;

    let prompt_tokens = outputs.iter().map(|output| output.prompt_token_ids.len()).sum();
    let data = outputs
        .into_iter()
        .enumerate()
        .map(|(index, output)| EmbeddingResponseData {
            object: "embedding",
            index,
            embedding: encode_embedding(
                output.embedding,
                request.encoding_format,
                request.embed_dtype,
                request.endianness,
            ),
        })
        .collect();

    Ok(Json(EmbeddingResponse {
        id: response_id,
        object: "list",
        created,
        model: lora_resolution.response_model(),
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

fn encode_embedding(
    mut embedding: Vec<f32>,
    format: EncodingFormat,
    dtype: EmbedDtype,
    endianness: Endianness,
) -> EmbeddingData {
    if format == EncodingFormat::Float {
        return EmbeddingData::Float(embedding);
    }
    let encoded = match dtype {
        EmbedDtype::Float32 => encode_base64(&mut embedding, endianness),
        EmbedDtype::Float16 => {
            let mut values: Vec<_> = embedding.into_iter().map(half::f16::from_f32).collect();
            encode_base64(&mut values, endianness)
        }
        EmbedDtype::Bfloat16 => {
            let mut values: Vec<_> = embedding.into_iter().map(half::bf16::from_f32).collect();
            encode_base64(&mut values, endianness)
        }
    };
    EmbeddingData::Base64(encoded)
}

fn encode_base64<T: bytemuck::Pod>(values: &mut [T], endianness: Endianness) -> String {
    let bytes = bytemuck::cast_slice_mut(values);
    let swap = match endianness {
        Endianness::Native => false,
        Endianness::Little => cfg!(target_endian = "big"),
        Endianness::Big => cfg!(target_endian = "little"),
    };
    if swap {
        for value in bytes.chunks_exact_mut(size_of::<T>()) {
            value.reverse();
        }
    }
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;

    use super::*;

    #[test]
    fn base64_embedding_respects_endianness() {
        let values = [1.0_f32, -2.5];
        for (dtype, little_endian, width) in [
            (
                EmbedDtype::Float32,
                &[0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x20, 0xc0][..],
                4,
            ),
            (EmbedDtype::Float16, &[0x00, 0x3c, 0x00, 0xc1], 2),
            (EmbedDtype::Bfloat16, &[0x80, 0x3f, 0x20, 0xc0], 2),
        ] {
            for order in [Endianness::Little, Endianness::Big, Endianness::Native] {
                let EmbeddingData::Base64(encoded) =
                    encode_embedding(values.to_vec(), EncodingFormat::Base64, dtype, order)
                else {
                    panic!("expected base64 embedding")
                };
                let expected = if order == Endianness::Big
                    || (order == Endianness::Native && cfg!(target_endian = "big"))
                {
                    little_endian
                        .chunks_exact(width)
                        .flat_map(|v| v.iter().rev().copied())
                        .collect()
                } else {
                    little_endian.to_vec()
                };
                let decoded = base64::engine::general_purpose::STANDARD.decode(encoded).unwrap();
                assert_eq!(decoded, expected);
            }
        }
    }
}
