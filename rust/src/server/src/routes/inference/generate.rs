// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod convert;
mod features;
mod logprobs_arrays;
mod types;
mod validate;

use std::collections::HashMap;
use std::result::Result;
use std::sync::Arc;

use asynk_strim_attr::{TryYielder, try_stream};
use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use futures::{StreamExt as _, TryStreamExt as _, future, pin_mut};
use thiserror_ext::AsReport as _;
use tracing::{error, info};
use tracing_futures::Instrument as _;
use vllm_chat::multimodal::MultimodalInput;
use vllm_engine_core_client::protocol::multimodal::MmFeatureSpec;
use vllm_llm::FinishReason;
use vllm_text::{
    CollectedTextOutput, DecodedLogprobs, DecodedPositionLogprobs, DecodedTextEvent, Finished,
    SampledDelta, TextOutputStream, TextOutputStreamExt as _,
};

use self::convert::{ResponseOptions, prepare_generate_request};
pub(crate) use self::features::{MmPayload, MultiModalFeatures};
use self::logprobs_arrays::{
    LogprobsArraysAccumulator, chunk_logprobs_arrays, logprobs_arrays_response,
};
use self::types::{
    GenerateChoiceLogProbs, GenerateLogProb, GenerateLogProbs, GenerateLogProbsContent,
    GenerateLogprob, GenerateOutputMode, GenerateResponse, GenerateResponseChoice,
    GenerateResponseStreamChoice, GenerateStreamResponse, MmResponseInfo, PerRequestMetrics,
    PlaceholderRangeInfo,
};
pub(crate) use self::types::{GenerateRequest, GenerateSamplingParams};
pub(crate) use self::validate::validate_request;
use crate::config::ApiServerOptions;
use crate::error::{ApiError, engine_error, server_error, text_request_error};
use crate::routes::openai::utils::choices::{
    ChoiceChunk, ChoiceResponse, merge_choice_chunk_streams, merge_choice_responses,
};
use crate::routes::openai::utils::logprobs::{clamp_logprob, decoded_logprobs_to_openai_chat};
use crate::routes::openai::utils::metrics::{
    SpeculativeDecodingMetrics, StreamingSpeculativeDecodingMetrics,
};
use crate::routes::openai::utils::types::{ChatLogProbs, Usage};
use crate::routes::openai::utils::usage::ContinuousUsage;
use crate::routes::openai::utils::validate_n_limit;
use crate::routes::output_log::LoggedOutput;
use crate::state::AppState;
use crate::utils::npy_base64;
use crate::utils::{openai_sse_stream, resolve_request_context, sse_response, unix_timestamp};

/// Validate one token-in/token-out request and proxy it into the shared
/// `vllm-text` stack.
pub async fn generate(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<GenerateRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(mut body) = body?;
    let request_context =
        resolve_request_context(&headers, "generate-tokens-", body.request_id.as_deref())?;
    let lora_resolution = state.resolve_model_with_loras(body.model.as_deref()).await;

    let mut media = MultimodalInput::default();
    if let Some(features) = body.features.take() {
        let features = features.into_prepared()?;
        if features.iter().any(|feature| feature.is_metadata_only) {
            validate::require_transfer_for_metadata_only(&body, state.llm().info())?;
        }
        media.preprocessed = features;
    }
    media.raw = body.content_parts.take().unwrap_or_default();
    let has_content_parts = !media.raw.is_empty();
    let mm_features = state
        .chat
        .prepare_media(media, &mut body.token_ids)
        .instrument(vllm_chat::mm_request_span(&request_context.request_id))
        .await
        .map_err(|e| {
            let (context, param) = if has_content_parts {
                ("failed to resolve content_parts", "content_parts")
            } else {
                ("invalid features", "features")
            };
            ApiError::invalid_request(format!("{context}: {}", e.as_report()), Some(param))
        })?;
    let mm_info = body
        .return_token_ids
        .unwrap_or(false)
        .then(|| extract_mm_response_info(mm_features.as_deref()))
        .flatten();

    let prepared = prepare_generate_request(
        body,
        &lora_resolution,
        request_context,
        mm_features,
        state.chat.text().model_vocab_size(),
    )?;
    let request_span = tracing::info_span!(
        "generate",
        request_id = %prepared.request_id,
        engine_request_id = tracing::field::Empty,
    );

    if prepared.options.output_mode == GenerateOutputMode::Text
        && !state.chat.text().has_tokenizer()
    {
        return Err(ApiError::invalid_request(
            "output_mode='text' requires a tokenizer, but this server does not load one \
             (--skip-tokenizer-init). Send the request to a server that loads a tokenizer, \
             or use output_mode='tokens'.",
            Some("output_mode"),
        ));
    }

    let api_server_options = state.api_server_options;
    validate_n_limit(prepared.n.get(), api_server_options.max_n_sequences)?;

    let stream = prepared.stream;
    let created = unix_timestamp();
    // Like Python's token-in-token-out route, record no render duration: lower
    // and submit directly rather than through `TextLlm::generate`.
    let text = state.chat.text();
    let text_streams = async {
        let text_request = text.request_processor().prepare(prepared.text_request)?;
        text.generate_prepared_n(text_request, prepared.n).await
    }
    .instrument(request_span.clone())
    .await
    .map_err(|error| text_request_error("failed to submit raw generate request", error))?;

    if stream {
        let chunk_streams = text_streams
            .into_iter()
            .map(|text_stream| {
                generate_chunk_stream(
                    text_stream,
                    prepared.request_id.clone(),
                    api_server_options,
                    prepared.options,
                    mm_info.clone(),
                )
            })
            .collect();
        // Like Python, the prompt metadata goes out once, on the first chunk.
        let mut prompt_sent = false;
        let chunk_stream = merge_choice_chunk_streams(chunk_streams).map_ok(move |mut chunk| {
            if prompt_sent {
                chunk.prompt_token_ids = None;
                chunk.mm_placeholders = None;
                chunk.mm_hashes = None;
            }
            prompt_sent |= chunk.prompt_token_ids.is_some();
            chunk
        });
        let sse_stream = openai_sse_stream(chunk_stream).instrument(request_span);

        return Ok(sse_response(
            sse_stream,
            api_server_options.sse_keep_alive_interval,
        ));
    }

    collect_response(
        text_streams,
        prepared.request_id,
        prepared.response_model,
        created,
        api_server_options,
        prepared.options,
        mm_info,
    )
    .instrument(request_span)
    .await
}

/// Collect the choices of a non-streaming raw generate request into its HTTP
/// response.
async fn collect_response(
    text_streams: Vec<impl TextOutputStream>,
    request_id: String,
    response_model: String,
    created: u64,
    api_server_options: ApiServerOptions,
    options: ResponseOptions,
    mm_info: Option<MmResponseInfo>,
) -> Result<Response, ApiError> {
    let collected = future::try_join_all(
        text_streams.into_iter().map(|text_stream| collect_choice(text_stream, options)),
    )
    .await
    .map_err(|error| text_request_error("failed to collect raw generate response", error))?;
    let (collected, arrays): (Vec<_>, Vec<_>) = collected.into_iter().unzip();
    let arrays = arrays
        .into_iter()
        .flatten()
        .map(LogprobsArraysAccumulator::finish)
        .collect::<Result<Vec<_>, _>>()
        .map_err(ApiError::server_error)?;

    // The `arrays` block replaces the rendered `content`.
    let render_options = ResponseOptions {
        include_logprobs: options.include_logprobs && options.arrays_logprobs.is_none(),
        ..options
    };
    let responses = collected
        .into_iter()
        .map(|collected| {
            collect_generate(
                collected,
                request_id.clone(),
                response_model.clone(),
                created,
                api_server_options,
                render_options,
                mm_info.clone(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let response = merge_choice_responses(responses);
    Ok(match options.arrays_logprobs {
        None => Json(response).into_response(),
        Some(_) => logprobs_arrays_response(response, arrays),
    })
}

/// Collect one choice, encoding its `arrays` logprobs as they arrive when
/// requested.
async fn collect_choice(
    text_stream: impl TextOutputStream,
    options: ResponseOptions,
) -> vllm_text::Result<(CollectedTextOutput, Option<LogprobsArraysAccumulator>)> {
    // Shared because `collect_output` takes a `'static` stream.
    let arrays = (options.arrays_logprobs)
        .map(|k| Arc::new(std::sync::Mutex::new(LogprobsArraysAccumulator::new(k))));
    let sink = arrays.clone();
    let collected = text_stream
        .map_ok(move |mut event| {
            if let (Some(sink), DecodedTextEvent::TextDelta { sampled, .. }) = (&sink, &mut event) {
                (sink.lock().expect("arrays accumulator lock"))
                    .push(sampled.token_ids.len(), sampled.logprobs.take());
            }
            event
        })
        .collect_output()
        .await?;
    let arrays = arrays.map(|arrays| {
        (Arc::into_inner(arrays).expect("the collected stream is dropped"))
            .into_inner()
            .expect("arrays accumulator lock")
    });
    Ok((collected, arrays))
}

impl ChoiceResponse for GenerateResponse {
    fn set_choice_index(&mut self, index: u32) {
        for choice in &mut self.choices {
            choice.index = index;
        }
    }

    fn usage_mut(&mut self) -> Option<&mut Usage> {
        Some(&mut self.usage)
    }

    fn clear_metrics(&mut self) {
        self.metrics = None;
    }

    fn append_choices(&mut self, other: Self) {
        self.choices.extend(other.choices);
    }
}

impl ChoiceChunk for GenerateStreamResponse {
    fn set_choice_index(&mut self, index: u32) {
        for choice in &mut self.choices {
            choice.index = index;
        }
    }

    fn final_usage_mut(&mut self) -> Option<&mut Usage> {
        self.choices.is_empty().then_some(self.usage.as_mut()).flatten()
    }

    fn clear_metrics(&mut self) {
        self.metrics = None;
    }
}

#[try_stream]
async fn generate_chunk_stream(
    stream: impl TextOutputStream,
    request_id: String,
    ApiServerOptions {
        enable_log_requests,
        enable_prompt_tokens_details,
        default_return_tokens_as_token_ids,
        force_include_usage,
        ..
    }: ApiServerOptions,
    ResponseOptions {
        include_usage,
        include_continuous_usage,
        include_logprobs,
        // Ignored: raw generate streaming has no prompt-logprobs wire shape.
        include_prompt_logprobs: _,
        prompt_logprob_start: _,
        return_token_ids,
        output_mode,
        arrays_logprobs,
    }: ResponseOptions,
    mut mm_info: Option<MmResponseInfo>,
    mut y: TryYielder<GenerateStreamResponse, ApiError>,
) -> Result<(), ApiError> {
    let include_usage = include_usage || force_include_usage;
    let include_continuous_usage = include_continuous_usage || force_include_usage;
    pin_mut!(stream);
    let mut prompt_token_ids = None;
    // Like Python, continuous usage counts tokens only; the final usage chunk
    // reports the terminal usage, cached prompt tokens included.
    let mut continuous_usage = ContinuousUsage::default();
    let mut usage = None;
    let mut spec_decode_metrics = None;

    while let Some(next) = stream.next().await {
        let (text, sampled, finished) = match next {
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: start_prompt_token_ids,
                ..
            }) => {
                continuous_usage.set_prompt_tokens(start_prompt_token_ids.len());
                if return_token_ids {
                    prompt_token_ids = Some(start_prompt_token_ids.to_vec());
                }
                continue;
            }
            Ok(DecodedTextEvent::TextDelta {
                decoded,
                sampled,
                finished,
            }) => {
                // At the `tokens` level, the decoded text is only matched
                // against stop strings.
                let text = (output_mode == GenerateOutputMode::Text).then_some(decoded.text);
                (text, sampled, finished)
            }
            Err(error) => {
                error!(
                    error = %error.as_report(),
                    "raw generate stream failed"
                );
                return Err(text_request_error("raw generate stream failed", error));
            }
        };
        let SampledDelta {
            token_ids,
            logprobs,
            sampling_mask,
            ..
        } = sampled;
        continuous_usage.add_output_tokens(token_ids.len());

        if let Some(finished) = finished.as_deref() {
            if let FinishReason::Error(error) = &finished.finish_reason {
                return Err(engine_error(error.as_deref()));
            }
            if enable_log_requests {
                info!(
                    stream = true,
                    prompt_tokens = finished.usage.prompt_token_count,
                    output_tokens = finished.usage.output_token_count,
                    finish_reason = finished.finish_reason.as_str(),
                    "generate finished"
                );
            }
        }

        // Text held back for stop-string matching can arrive without token
        // IDs.
        if token_ids.is_empty() && finished.is_none() && text.as_ref().is_none_or(String::is_empty)
        {
            continue;
        }

        let logprobs = match arrays_logprobs {
            // Every chunk carries arrays, empty ones included.
            Some(k) => Some(
                chunk_logprobs_arrays(k, token_ids.len(), logprobs)
                    .map_err(ApiError::server_error)?,
            ),
            None if include_logprobs && !token_ids.is_empty() => Some(choice_logprobs(
                logprobs.as_ref(),
                output_mode,
                default_return_tokens_as_token_ids,
            )?),
            None => None,
        };

        // Like Python, the spans and the routed-expert rows cover the whole
        // request on the final chunk only.
        let (finish_reason, weight_versions, routed_experts) = match finished {
            Some(finished) => {
                let Finished {
                    usage: final_usage,
                    finish_reason,
                    spec_decode_metrics: metrics,
                    weight_versions,
                    routed_experts,
                    ..
                } = *finished;
                usage = Some(final_usage);
                spec_decode_metrics = metrics.map(SpeculativeDecodingMetrics::from);
                (Some(finish_reason), weight_versions, routed_experts)
            }
            None => (None, None, None),
        };
        let stop_reason =
            finish_reason.as_ref().and_then(|reason| reason.as_stop_reason().cloned());
        let prompt_token_ids = prompt_token_ids.take();
        let mm_info = prompt_token_ids.as_ref().and_then(|_| mm_info.take());
        let (mm_placeholders, mm_hashes) =
            mm_info.map(|info| (info.mm_placeholders, info.mm_hashes)).unzip();
        y.yield_ok(GenerateStreamResponse {
            request_id: request_id.clone(),
            output_mode,
            choices: vec![GenerateResponseStreamChoice {
                index: 0,
                text,
                logprobs,
                finish_reason: finish_reason.map(|reason| reason.as_str().to_string()),
                stop_reason,
                token_ids,
                routed_experts: routed_experts.as_deref().map(npy_base64).transpose()?,
                sampling_mask: sampling_mask.map(|mask| mask.rows),
                weight_versions,
            }],
            usage: include_continuous_usage.then(|| continuous_usage.to_usage()),
            mm_placeholders,
            mm_hashes,
            prompt_token_ids,
            metrics: None,
        })
        .await;
    }

    if include_usage && let Some(usage) = usage {
        y.yield_ok(GenerateStreamResponse {
            request_id,
            output_mode,
            choices: Vec::new(),
            usage: Some(Usage::from_token_usage(
                usage,
                enable_prompt_tokens_details,
                None,
            )),
            prompt_token_ids: None,
            mm_placeholders: None,
            mm_hashes: None,
            metrics: spec_decode_metrics.map(|speculative_decoding| PerRequestMetrics {
                speculative_decoding: StreamingSpeculativeDecodingMetrics::from(
                    speculative_decoding,
                ),
            }),
        })
        .await;
    }

    Ok(())
}

fn collect_generate(
    collected: CollectedTextOutput,
    request_id: String,
    response_model: String,
    created: u64,
    ApiServerOptions {
        enable_log_requests,
        enable_prompt_tokens_details,
        log_outputs,
        default_return_tokens_as_token_ids,
        ..
    }: ApiServerOptions,
    ResponseOptions {
        // Ignored: like Python, non-streaming responses always include usage.
        include_usage: _,
        // Ignored: continuous usage is a streaming-only option.
        include_continuous_usage: _,
        include_logprobs,
        include_prompt_logprobs,
        prompt_logprob_start,
        return_token_ids,
        output_mode,
        // The caller renders output logprobs as the `arrays` block instead.
        arrays_logprobs: _,
    }: ResponseOptions,
    mm_info: Option<MmResponseInfo>,
) -> Result<GenerateResponse, ApiError> {
    let (mm_placeholders, mm_hashes) = return_token_ids
        .then_some(mm_info)
        .flatten()
        .map(|info| (info.mm_placeholders, info.mm_hashes))
        .unzip();
    // Like Python, an engine error fails the request instead of returning a
    // choice with finish reason `error`; an untyped one is a 500.
    if let FinishReason::Error(error) = &collected.finish_reason {
        return Err(engine_error(error.as_deref()));
    }
    let logprobs = if include_logprobs {
        // A request that generated nothing, such as one aborted during
        // prefill, has no positions to report.
        let no_positions = DecodedLogprobs {
            positions: Vec::new(),
        };
        Some(choice_logprobs(
            collected
                .logprobs
                .as_ref()
                .or(collected.token_ids.is_empty().then_some(&no_positions)),
            output_mode,
            default_return_tokens_as_token_ids,
        )?)
    } else {
        None
    };
    let prompt_logprobs = include_prompt_logprobs.then(|| {
        raw_prompt_logprobs_to_maps(
            collected
                .prompt_logprobs
                .as_ref()
                .map_or(&[][..], |prompt_logprobs| &prompt_logprobs.scored_positions),
            prompt_logprob_start,
        )
    });
    let finish_reason = collected.finish_reason.as_str().to_string();
    let stop_reason = collected.finish_reason.as_stop_reason().cloned();

    if enable_log_requests {
        info!(
            prompt_tokens = collected.prompt_token_ids.len(),
            output_tokens = collected.token_ids.len(),
            %finish_reason,
            "generate finished"
        );
    }
    // Like Python, raw generate logs only the output token IDs.
    if log_outputs.logs_complete() && !collected.token_ids.is_empty() {
        log_outputs.log(
            LoggedOutput::Response,
            "",
            Some(&collected.token_ids),
            Some(&finish_reason),
        );
    }

    Ok(GenerateResponse {
        request_id,
        model: response_model,
        created,
        usage: Usage::from_token_usage(collected.usage, enable_prompt_tokens_details, None),
        output_mode,
        choices: vec![GenerateResponseChoice {
            index: 0,
            text: (output_mode == GenerateOutputMode::Text).then_some(collected.text),
            logprobs,
            finish_reason: Some(finish_reason),
            stop_reason,
            token_ids: collected.token_ids,
            routed_experts: collected.routed_experts.as_ref().map(npy_base64).transpose()?,
            sampling_mask: collected.sampling_mask.map(|mask| mask.rows),
            weight_versions: collected.weight_versions,
        }],
        prompt_logprobs,
        prompt_token_id_logprobs: collected
            .prompt_token_id_logprobs
            .as_ref()
            .map(npy_base64)
            .transpose()?,
        prompt_token_ids: return_token_ids.then(|| collected.prompt_token_ids.to_vec()),
        mm_placeholders,
        mm_hashes,
        kv_transfer_params: collected.kv_transfer_params,
        ec_transfer_params: collected.ec_transfer_params,
        metrics: collected.spec_decode_metrics.map(|metrics| PerRequestMetrics {
            speculative_decoding: SpeculativeDecodingMetrics::from(metrics),
        }),
    })
}

/// Placeholder ranges and cache keys per modality, in prompt order. A hash and
/// its range are sorted together so the two lists stay parallel.
fn extract_mm_response_info(features: Option<&[MmFeatureSpec]>) -> Option<MmResponseInfo> {
    let features = features?;
    if features.is_empty() {
        return None;
    }

    let mut by_modality = HashMap::<&str, Vec<(PlaceholderRangeInfo, &str)>>::new();
    for feature in features {
        by_modality.entry(feature.modality.as_str()).or_default().push((
            PlaceholderRangeInfo {
                offset: feature.mm_position.offset,
                length: feature.mm_position.length,
                is_embed: (feature.mm_position.is_embed.as_ref())
                    .and_then(|mask| mask.data.as_raw_view())
                    .map(|bytes| bytes.iter().map(|&b| b != 0).collect()),
            },
            feature.identifier.as_str(),
        ));
    }

    let mut info = MmResponseInfo::default();
    for (modality, mut items) in by_modality {
        items.sort_by_key(|(range, _)| range.offset);
        let (ranges, hashes): (Vec<_>, Vec<_>) = items.into_iter().unzip();
        info.mm_placeholders.insert(modality.to_owned(), ranges);
        info.mm_hashes.insert(
            modality.to_owned(),
            hashes.into_iter().map(str::to_owned).collect(),
        );
    }
    Some(info)
}

/// The choice's output logprobs at its response level: decoded token strings at
/// the `text` level, token IDs at the `tokens` level.
fn choice_logprobs(
    logprobs: Option<&DecodedLogprobs>,
    output_mode: GenerateOutputMode,
    return_tokens_as_token_ids: bool,
) -> Result<GenerateChoiceLogProbs, ApiError> {
    let logprobs = logprobs.ok_or_else(|| {
        server_error!("raw generate response requested logprobs but generation returned none")
    })?;
    Ok(match output_mode {
        GenerateOutputMode::Tokens => {
            GenerateChoiceLogProbs::Tokens(raw_logprobs_to_generate(logprobs)?)
        }
        GenerateOutputMode::Text => {
            GenerateChoiceLogProbs::Text(text_logprobs(logprobs, return_tokens_as_token_ids)?)
        }
    })
}

/// Like Python's generate `text` level: every candidate the engine returned,
/// with no cut, and no `bytes` for `token_id:N` placeholders.
fn text_logprobs(
    logprobs: &DecodedLogprobs,
    return_tokens_as_token_ids: bool,
) -> Result<ChatLogProbs, ApiError> {
    let mut logprobs = decoded_logprobs_to_openai_chat(logprobs, -1, return_tokens_as_token_ids)?;
    if return_tokens_as_token_ids {
        for content in logprobs.content.iter_mut().flatten() {
            content.bytes = None;
            for top in &mut content.top_logprobs {
                top.bytes = None;
            }
        }
    }
    Ok(logprobs)
}

fn raw_logprobs_to_generate(logprobs: &DecodedLogprobs) -> Result<GenerateLogProbs, ApiError> {
    let content = logprobs
        .positions
        .iter()
        .map(position_to_generate_logprobs_content)
        .collect::<Result<Vec<_>, _>>()?;

    Ok(GenerateLogProbs {
        content: Some(content),
        ..Default::default()
    })
}

/// Like Python's list, which starts with `None` for the first token and for
/// each row before `prompt_logprob_start` and gets the scored rows once prefill
/// completes. A one-token prompt has no row to score, and a request that ended
/// during prefill got none, so either keeps only the unscored positions.
fn raw_prompt_logprobs_to_maps(
    scored_positions: &[DecodedPositionLogprobs],
    prompt_logprob_start: u32,
) -> Vec<Option<HashMap<u32, GenerateLogprob>>> {
    std::iter::repeat_n(None, 1 + prompt_logprob_start as usize)
        .chain(scored_positions.iter().map(|position| Some(position_to_logprob_map(position))))
        .collect()
}

/// `top_logprobs` matches the Python generate server: every candidate the
/// engine returned (the sampled token first, then ranks 1..k) with the repeated
/// sampled entry dropped, and no cut. Derender applies each OpenAI endpoint's
/// cut.
fn position_to_generate_logprobs_content(
    position: &DecodedPositionLogprobs,
) -> Result<GenerateLogProbsContent, ApiError> {
    let chosen = position.entries.first().ok_or_else(|| {
        ApiError::server_error(
            "raw generate logprobs position unexpectedly had no token candidates".to_string(),
        )
    })?;

    // The engine row is the sampled token followed by the top k, which are
    // distinct; only the sampled token can repeat, at its own rank (anywhere in
    // 1..=k). Skip that repeat, as Python's dict does: linear, no allocation.
    Ok(GenerateLogProbsContent {
        token_id: chosen.token_id,
        logprob: clamp_logprob(chosen.logprob),
        rank: wire_rank(chosen.rank),
        top_logprobs: position
            .entries
            .iter()
            .enumerate()
            .filter(|(i, entry)| *i == 0 || entry.token_id != chosen.token_id)
            .map(|(_, entry)| GenerateLogProb {
                token_id: entry.token_id,
                logprob: clamp_logprob(entry.logprob),
                rank: wire_rank(entry.rank),
            })
            .collect(),
    })
}

/// The engine reports rank 0 for a sampled token whose logprob is NaN (no value
/// compares >= NaN). That is not a rank, so it goes on the wire as `None`, the
/// way `clamp_logprob` handles the logprob itself.
fn wire_rank(rank: u32) -> Option<u32> {
    (rank > 0).then_some(rank)
}

fn position_to_logprob_map(position: &DecodedPositionLogprobs) -> HashMap<u32, GenerateLogprob> {
    position
        .entries
        .iter()
        .map(|entry| {
            (
                entry.token_id,
                GenerateLogprob {
                    logprob: clamp_logprob(entry.logprob),
                    rank: Some(entry.rank),
                    decoded_token: Some(format_token_id(entry.token_id)),
                },
            )
        })
        .collect()
}

fn format_token_id(token_id: u32) -> String {
    format!("token_id:{token_id}")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::types::{MultiModalHashes, MultiModalPlaceholders};
    use futures::{TryStreamExt as _, stream};
    use vllm_engine_core_client::protocol::dtype::TensorDtype;
    use vllm_engine_core_client::protocol::multimodal::{MmModality, PlaceholderRange};
    use vllm_engine_core_client::protocol::output::{RequestSpecDecodeMetrics, StopReason};
    use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
    use vllm_engine_core_client::protocol::tensor::{WireNdArray, WireTensor};
    use vllm_llm::{
        AuxOutputRows, GenerateOutput, GeneratePromptInfo, PromptCacheUsage, TokenUsage,
        WeightVersionSpan, WeightVersions,
    };
    use vllm_text::output::decoded_text_event_stream;
    use vllm_text::tokenizer::UnavailableTokenizer;
    use vllm_text::{DecodedTokenLogprob, TextDecodeOptions};

    use super::logprobs_arrays::tests::{decode_arrays, engine_rows};
    use super::*;

    pub(super) fn position(entries: &[(u32, f32, u32)]) -> DecodedPositionLogprobs {
        DecodedPositionLogprobs {
            entries: entries
                .iter()
                .map(|&(token_id, logprob, rank)| DecodedTokenLogprob {
                    token_id,
                    token: String::new(),
                    logprob,
                    rank,
                })
                .collect(),
        }
    }

    fn top(position: &DecodedPositionLogprobs) -> Vec<(u32, Option<u32>)> {
        position_to_generate_logprobs_content(position)
            .unwrap()
            .top_logprobs
            .iter()
            .map(|entry| (entry.token_id, entry.rank))
            .collect()
    }

    #[test]
    fn generate_top_logprobs_drop_the_repeated_sampled_token() {
        // Sampled token 7 is also top-1: the engine row is [7, 7, 8].
        let pos = position(&[(7, -0.1, 1), (7, -0.1, 1), (8, -2.0, 2)]);
        assert_eq!(top(&pos), vec![(7, Some(1)), (8, Some(2))]);
    }

    #[test]
    fn generate_top_logprobs_keep_every_candidate_when_sampled_is_outside_top_k() {
        // Sampled token 50 has vocab rank 5 at logprobs=2: sampled first, then
        // ranks 1 and 2, all kept (derender cuts per endpoint).
        let pos = position(&[(50, -3.0, 5), (10, -0.2, 1), (20, -1.0, 2)]);
        assert_eq!(top(&pos), vec![(50, Some(5)), (10, Some(1)), (20, Some(2))]);
    }

    #[test]
    fn generate_top_logprobs_drop_the_sampled_repeat_at_its_own_rank() {
        // Sampled token 30 is rank 3: the engine row is [30, 10, 20, 30, 40],
        // so the repeat is at entries[3], not entries[1].
        let pos = position(&[
            (30, -1.0, 3),
            (10, -0.2, 1),
            (20, -0.5, 2),
            (30, -1.0, 3),
            (40, -2.0, 4),
        ]);
        assert_eq!(
            top(&pos),
            vec![(30, Some(3)), (10, Some(1)), (20, Some(2)), (40, Some(4))]
        );
    }

    #[test]
    fn generate_top_logprobs_full_vocab_is_linear() {
        // logprobs = -1 returns the whole vocabulary; deduping it must not be
        // quadratic in the number of entries.
        const VOCAB: u32 = 200_000;
        let mut entries = vec![(5, -0.5, 1)];
        entries.extend((0..VOCAB).map(|t| (t, -1.0 - t as f32, t + 1)));
        let pos = position(&entries);
        let start = std::time::Instant::now();
        let got = top(&pos);
        assert!(start.elapsed() < std::time::Duration::from_secs(5));
        assert_eq!(got.len(), VOCAB as usize);
        assert_eq!(got[0], (5, Some(1)));
    }

    #[test]
    fn generate_rank_zero_from_a_nan_logprob_is_none() {
        // The engine reports rank 0 for a sampled token whose logprob is NaN.
        let pos = position(&[(7, f32::NAN, 0), (8, -0.2, 1)]);
        let content = position_to_generate_logprobs_content(&pos).unwrap();
        assert_eq!(content.rank, None);
        assert_eq!(content.logprob, -9999.0);
        assert_eq!(top(&pos), vec![(7, None), (8, Some(1))]);
    }

    /// Like Python's text level: every engine candidate with `bytes`, and
    /// under `--return-tokens-as-token-ids` `token_id:N` placeholders without
    /// `bytes`.
    #[test]
    fn text_logprobs_keep_candidates_and_drop_bytes_for_placeholders() {
        let entry = |token_id: u32, token: &str, logprob: f32| DecodedTokenLogprob {
            token_id,
            token: token.to_string(),
            logprob,
            rank: 1,
        };
        let logprobs = DecodedLogprobs {
            positions: vec![DecodedPositionLogprobs {
                entries: vec![
                    entry(7, "a", -0.5),
                    entry(8, "b", -1.0),
                    entry(9, "c", -2.0),
                ],
            }],
        };
        let json = |as_token_ids| {
            serde_json::to_value(text_logprobs(&logprobs, as_token_ids).unwrap()).unwrap()
        };

        assert_eq!(
            json(false),
            serde_json::json!({"content": [{
                "token": "a", "logprob": -0.5, "bytes": [b'a'],
                "top_logprobs": [
                    {"token": "a", "logprob": -0.5, "bytes": [b'a']},
                    {"token": "b", "logprob": -1.0, "bytes": [b'b']},
                    {"token": "c", "logprob": -2.0, "bytes": [b'c']},
                ],
            }]})
        );
        assert_eq!(
            json(true),
            serde_json::json!({"content": [{
                "token": "token_id:7", "logprob": -0.5, "bytes": null,
                "top_logprobs": [
                    {"token": "token_id:7", "logprob": -0.5, "bytes": null},
                    {"token": "token_id:8", "logprob": -1.0, "bytes": null},
                    {"token": "token_id:9", "logprob": -2.0, "bytes": null},
                ],
            }]})
        );
    }

    /// Like Python, continuous usage counts tokens only, and the final usage
    /// chunk reports the cached prompt tokens.
    #[tokio::test]
    async fn generate_chunk_stream_reports_cached_prompt_tokens_in_final_usage_only() {
        let mut terminal = stream_output(None, vec![44], Some(FinishReason::stop_eos()));
        terminal.prompt_cache_usage = PromptCacheUsage {
            cached_token_count: 2,
            cache_creation_token_count: 0,
        };
        let outputs = vec![stream_output(Some(&[11, 22]), vec![33], None), terminal];

        let chunks: Vec<_> = generate_chunk_stream(
            text_events(outputs),
            "raw-stream".to_string(),
            ApiServerOptions {
                enable_prompt_tokens_details: true,
                ..Default::default()
            },
            ResponseOptions {
                include_usage: true,
                include_continuous_usage: true,
                ..Default::default()
            },
            None,
        )
        .try_collect()
        .await
        .expect("collect chunks");

        let usage: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                let usage = chunk.usage.as_ref().expect("usage");
                (
                    usage.prompt_tokens,
                    usage.completion_tokens,
                    usage.prompt_tokens_details.as_ref().map(|details| details.cached_tokens),
                )
            })
            .collect();
        assert_eq!(
            usage,
            [
                (2, Some(1), None),
                (2, Some(2), None),
                (2, Some(2), Some(2))
            ]
        );
    }

    fn stream_output(
        prompt_token_ids: Option<&[u32]>,
        token_ids: Vec<u32>,
        finish_reason: Option<FinishReason>,
    ) -> GenerateOutput {
        let weight_versions = WeightVersions::new(None, token_ids.len());
        GenerateOutput {
            request_id: String::new(),
            prompt_info: prompt_token_ids.map(|ids| {
                Box::new(GeneratePromptInfo {
                    prompt_token_ids: Arc::from(ids),
                    prompt_logprobs: None,
                    prompt_token_id_logprobs: None,
                })
            }),
            token_ids,
            logprobs: None,
            finish_reason,
            prompt_cache_usage: Default::default(),
            kv_transfer_params: None,
            ec_transfer_params: None,
            sampling_mask: None,
            spec_decode_metrics: None,
            weight_versions,
            routed_experts: Default::default(),
            timestamps: Default::default(),
        }
    }

    /// Run engine outputs through the text layer as the streaming route does,
    /// without stop strings, so nothing is decoded.
    fn text_events(outputs: Vec<GenerateOutput>) -> impl TextOutputStream {
        decoded_text_event_stream(
            "raw-stream".to_string(),
            Arc::new(UnavailableTokenizer::new(0)),
            stream::iter(outputs.into_iter().map(Ok)),
            TextDecodeOptions {
                detokenize: false,
                ..Default::default()
            },
            true,
        )
    }

    fn collected(
        prompt_token_ids: &[u32],
        token_ids: Vec<u32>,
        finish_reason: FinishReason,
    ) -> CollectedTextOutput {
        CollectedTextOutput {
            text: String::new(),
            prompt_token_ids: Arc::from(prompt_token_ids),
            prompt_logprobs: None,
            prompt_token_id_logprobs: None,
            logprobs: None,
            usage: TokenUsage {
                prompt_token_count: prompt_token_ids.len(),
                output_token_count: token_ids.len(),
                prompt_cache_usage: Default::default(),
            },
            token_ids,
            finish_reason,
            timestamps: Default::default(),
            kv_transfer_params: None,
            ec_transfer_params: None,
            sampling_mask: None,
            spec_decode_metrics: None,
            weight_versions: None,
            routed_experts: None,
        }
    }

    async fn collect_chunks(
        outputs: Vec<GenerateOutput>,
        return_token_ids: bool,
        mm_info: Option<MmResponseInfo>,
    ) -> Vec<GenerateStreamResponse> {
        generate_chunk_stream(
            text_events(outputs),
            "raw-stream".to_string(),
            ApiServerOptions::default(),
            ResponseOptions {
                return_token_ids,
                ..Default::default()
            },
            mm_info,
        )
        .try_collect()
        .await
        .expect("collect chunks")
    }

    #[tokio::test]
    async fn generate_chunk_stream_returns_sampling_mask() {
        // Like Python, each chunk carries the rows of its own tokens.
        let mut first = stream_output(Some(&[11]), vec![33], None);
        first.sampling_mask = Some(SamplingMask {
            rows: vec![vec![33, 44]],
        });
        let mut last = stream_output(None, vec![55], Some(FinishReason::Length));
        last.sampling_mask = Some(SamplingMask {
            rows: vec![vec![55]],
        });

        let chunks = collect_chunks(vec![first, last], false, None).await;

        let sampling_masks: Vec<_> =
            chunks.iter().map(|chunk| chunk.choices[0].sampling_mask.clone()).collect();
        assert_eq!(
            sampling_masks,
            [Some(vec![vec![33, 44]]), Some(vec![vec![55]])]
        );
    }

    #[tokio::test]
    async fn generate_chunk_stream_returns_weight_versions_on_final_chunk_only() {
        let span = |version: &str, start, end| WeightVersionSpan {
            version: version.into(),
            start,
            end,
        };
        let mut first = stream_output(Some(&[11]), vec![33], None);
        first.weight_versions = WeightVersions::new(Some("v1".into()), 1);
        let mut last = stream_output(None, vec![44], Some(FinishReason::Length));
        last.weight_versions = WeightVersions::new(Some("v2".into()), 1);

        let chunks = collect_chunks(vec![first, last], false, None).await;

        let weight_versions: Vec<_> =
            chunks.iter().map(|chunk| chunk.choices[0].weight_versions.clone()).collect();
        assert_eq!(
            weight_versions,
            [None, Some(vec![span("v1", 0, 1), span("v2", 1, 2)])]
        );
    }

    #[tokio::test]
    async fn generate_chunk_stream_omits_prompt_metadata_by_default() {
        let chunks = collect_chunks(
            vec![
                stream_output(Some(&[11, 22]), vec![33], None),
                stream_output(Some(&[11, 22]), vec![44], Some(FinishReason::stop_eos())),
            ],
            false,
            Some(MmResponseInfo {
                mm_placeholders: MultiModalPlaceholders::from([(
                    "image".to_string(),
                    vec![PlaceholderRangeInfo {
                        offset: 1,
                        length: 4,
                        is_embed: None,
                    }],
                )]),
                mm_hashes: MultiModalHashes::from([("image".to_string(), vec!["h".to_string()])]),
            }),
        )
        .await;

        assert_eq!(chunks.len(), 2);
        assert!(chunks.iter().all(|c| c.prompt_token_ids.is_none()));
        assert!(chunks.iter().all(|c| c.mm_placeholders.is_none() && c.mm_hashes.is_none()));
    }

    #[tokio::test]
    async fn generate_chunk_stream_sends_mm_hashes_with_placeholders_on_first_chunk() {
        let info = MmResponseInfo {
            mm_placeholders: MultiModalPlaceholders::from([(
                "image".to_string(),
                vec![PlaceholderRangeInfo {
                    offset: 1,
                    length: 4,
                    is_embed: None,
                }],
            )]),
            mm_hashes: MultiModalHashes::from([(
                "image".to_string(),
                vec!["content:h".to_string()],
            )]),
        };
        let chunks = collect_chunks(
            vec![
                stream_output(Some(&[11, 22]), vec![33], None),
                stream_output(Some(&[11, 22]), vec![44], Some(FinishReason::stop_eos())),
            ],
            true,
            Some(info.clone()),
        )
        .await;

        assert_eq!(
            chunks[0].mm_placeholders.as_ref(),
            Some(&info.mm_placeholders)
        );
        assert_eq!(chunks[0].mm_hashes.as_ref(), Some(&info.mm_hashes));
        assert!(chunks[1..].iter().all(|c| c.mm_hashes.is_none()));
    }

    #[tokio::test]
    async fn generate_chunk_stream_sends_prompt_metadata_on_first_emitted_chunk() {
        // An empty first output is skipped and must not consume the metadata.
        let chunks = collect_chunks(
            vec![
                stream_output(Some(&[11, 22]), Vec::new(), None),
                stream_output(Some(&[11, 22]), vec![33], None),
                stream_output(Some(&[11, 22]), vec![44], Some(FinishReason::stop_eos())),
            ],
            true,
            None,
        )
        .await;

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].prompt_token_ids, Some(vec![11, 22]));
        assert!(chunks[0].mm_placeholders.is_none() && chunks[0].mm_hashes.is_none());
        assert!(chunks[1].prompt_token_ids.is_none());
        assert!(chunks[1].mm_placeholders.is_none() && chunks[1].mm_hashes.is_none());
    }

    #[tokio::test]
    async fn generate_chunk_stream_returns_terminal_spec_decode_metrics() {
        let metrics = RequestSpecDecodeMetrics {
            num_spec_tokens: 3,
            histogram: vec![0, 1, 1, 0],
            num_draft_tokens: 6,
            num_verified_tokens: 5,
            ..Default::default()
        };
        let mut output = stream_output(Some(&[11]), Vec::new(), Some(FinishReason::stop_eos()));
        output.spec_decode_metrics = Some(Box::new(metrics.clone()));

        for include_usage in [false, true] {
            let chunks: Vec<_> = generate_chunk_stream(
                text_events(vec![output.clone()]),
                "raw-stream".to_string(),
                ApiServerOptions::default(),
                ResponseOptions {
                    include_usage,
                    ..Default::default()
                },
                None,
            )
            .try_collect()
            .await
            .expect("collect chunks");
            assert_eq!(chunks.len(), 1 + usize::from(include_usage));
            assert!(chunks[0].metrics.is_none());
            if include_usage {
                assert!(chunks[1].choices.is_empty());
                assert_eq!(
                    chunks[1].metrics,
                    Some(PerRequestMetrics {
                        speculative_decoding: StreamingSpeculativeDecodingMetrics::from(
                            SpeculativeDecodingMetrics::from(metrics.clone())
                        )
                    })
                );
                let json = serde_json::to_value(&chunks[1]).expect("serialize chunk");
                let stats = &json["metrics"]["speculative_decoding"];
                assert_eq!(stats.as_object().expect("metrics object").len(), 8);
                assert_eq!(stats["num_draft_tokens"], 6);
                assert_eq!(stats["num_verified_draft_tokens"], 5);
                assert_eq!(stats["num_accepted_draft_tokens"], 3);
                assert_eq!(stats["mean_acceptance_length"], 2.5);
                assert_eq!(
                    stats["acceptance_histogram"],
                    serde_json::json!([0, 1, 1, 0])
                );
                assert!(stats.get("per_step_accepted").is_none());
            }
        }
    }

    #[test]
    fn spec_decode_metrics_zero_steps_and_detailed() {
        let empty = SpeculativeDecodingMetrics::from(RequestSpecDecodeMetrics {
            num_spec_tokens: 2,
            histogram: vec![0, 0, 0],
            ..Default::default()
        });
        assert_eq!(empty.mean_acceptance_length, 1.0);
        assert_eq!(empty.draft_acceptance_rate, 0.0);
        assert_eq!(empty.per_step_accepted, None);

        let detailed = SpeculativeDecodingMetrics::from(RequestSpecDecodeMetrics {
            num_spec_tokens: 2,
            histogram: vec![0, 1, 1],
            num_draft_tokens: 4,
            per_step_accepted: vec![1, 2],
            per_step_drafted: vec![2, 2],
            num_verified_tokens: 3,
            per_step_verified: vec![2, 1],
        });
        assert_eq!(detailed.per_step_accepted, Some(vec![1, 2]));
        assert_eq!(detailed.per_step_drafted, Some(vec![2, 2]));
        assert_eq!(detailed.num_verified_draft_tokens, 3);
        assert_eq!(detailed.per_step_verified, Some(vec![2, 1]));
    }

    #[test]
    fn collect_generate_omits_prompt_metadata_by_default() {
        let mut output = collected(&[10, 20], vec![30], FinishReason::stop_eos());
        output.sampling_mask = Some(SamplingMask {
            rows: vec![vec![30, 40]],
        });

        let response = collect_generate(
            output,
            "raw-1".to_string(),
            "model".to_string(),
            0,
            ApiServerOptions::default(),
            ResponseOptions::default(),
            Some(MmResponseInfo {
                mm_placeholders: MultiModalPlaceholders::from([(
                    "image".to_string(),
                    vec![PlaceholderRangeInfo {
                        offset: 0,
                        length: 1,
                        is_embed: None,
                    }],
                )]),
                mm_hashes: MultiModalHashes::from([("image".to_string(), vec!["h".to_string()])]),
            }),
        )
        .expect("response");

        assert!(response.prompt_token_ids.is_none());
        assert!(response.mm_placeholders.is_none() && response.mm_hashes.is_none());
        assert_eq!(response.choices[0].sampling_mask, Some(vec![vec![30, 40]]));
    }

    #[tokio::test]
    async fn generate_chunk_stream_returns_routed_experts_on_final_chunk() {
        // Each output carries its own rows; the final chunk joins them.
        let rows = |start: u8| {
            AuxOutputRows::from(WireNdArray::from_raw(
                TensorDtype::U8,
                vec![1, 3, 2],
                (start..start + 6).collect(),
            ))
        };
        let mut first = stream_output(Some(&[11]), vec![33], None);
        first.routed_experts = rows(0);
        let mut terminal = stream_output(None, vec![44], Some(FinishReason::Length));
        terminal.routed_experts = rows(6);

        let chunks = collect_chunks(vec![first, terminal], false, None).await;

        assert_eq!(chunks[0].choices[0].routed_experts, None);
        let all_rows = WireNdArray::from_raw(TensorDtype::U8, vec![2, 3, 2], (0..12).collect());
        assert_eq!(
            chunks[1].choices[0].routed_experts,
            Some(npy_base64(&all_rows).unwrap())
        );
    }

    #[test]
    fn collect_generate_returns_spec_decode_metrics() {
        let metrics = RequestSpecDecodeMetrics {
            num_spec_tokens: 3,
            histogram: vec![0, 1, 1, 0],
            num_draft_tokens: 6,
            ..Default::default()
        };
        let mut output = collected(&[10], vec![30], FinishReason::stop_eos());
        output.spec_decode_metrics = Some(metrics.clone());

        let response = collect_generate(
            output,
            "raw-metrics".to_string(),
            "model".to_string(),
            0,
            ApiServerOptions::default(),
            ResponseOptions::default(),
            None,
        )
        .expect("response");

        assert_eq!(
            response.metrics,
            Some(PerRequestMetrics {
                speculative_decoding: SpeculativeDecodingMetrics::from(metrics)
            })
        );
        let json = serde_json::to_value(&response).expect("serialize response");
        let stats = &json["metrics"]["speculative_decoding"];
        assert_eq!(stats.as_object().expect("metrics object").len(), 11);
        assert!(stats["per_step_accepted"].is_null());
        assert!(stats["per_step_drafted"].is_null());
        assert!(stats["per_step_verified"].is_null());
    }

    #[test]
    fn extract_mm_response_info_returns_none_without_features() {
        assert!(extract_mm_response_info(None).is_none());
        assert!(extract_mm_response_info(Some(&[])).is_none());
    }

    #[test]
    fn extract_mm_response_info_groups_ranges_and_hashes_in_prompt_order() {
        let feature = |modality: MmModality, offset: usize, length: usize| MmFeatureSpec {
            data: None,
            modality,
            identifier: format!("{}-{offset}", modality.as_str()),
            mm_position: PlaceholderRange {
                offset,
                length,
                is_embed: None,
            },
            mm_hash: None,
            is_metadata_only: false,
        };
        let features = vec![
            feature(MmModality::Image, 8, 2),
            feature(MmModality::Audio, 4, 3),
            feature(MmModality::Image, 1, 5),
        ];

        let info = extract_mm_response_info(Some(&features)).expect("metadata");
        let placeholders = &info.mm_placeholders;
        assert_eq!(info.mm_hashes["image"], ["image-1", "image-8"]);
        assert_eq!(info.mm_hashes["audio"], ["audio-4"]);

        assert_eq!(
            placeholders["image"],
            vec![
                PlaceholderRangeInfo {
                    offset: 1,
                    length: 5,
                    is_embed: None,
                },
                PlaceholderRangeInfo {
                    offset: 8,
                    length: 2,
                    is_embed: None,
                },
            ]
        );
        assert_eq!(
            placeholders["audio"],
            vec![PlaceholderRangeInfo {
                offset: 4,
                length: 3,
                is_embed: None,
            }]
        );
    }

    #[test]
    fn extract_mm_response_info_keeps_is_embed() {
        let mask = vec![false, true, true, false];
        let features = vec![MmFeatureSpec {
            data: None,
            modality: MmModality::Image,
            identifier: "image-0".to_string(),
            mm_position: PlaceholderRange {
                offset: 1,
                length: 4,
                is_embed: Some(WireTensor::from_bool(vec![4], mask.clone()).unwrap()),
            },
            mm_hash: None,
            is_metadata_only: false,
        }];

        let info = extract_mm_response_info(Some(&features)).expect("metadata");

        assert_eq!(info.mm_placeholders["image"][0].is_embed, Some(mask));
    }

    #[test]
    fn collect_generate_returns_mm_hashes_when_requested() {
        let info = MmResponseInfo {
            mm_placeholders: MultiModalPlaceholders::from([(
                "image".to_string(),
                vec![PlaceholderRangeInfo {
                    offset: 0,
                    length: 1,
                    is_embed: None,
                }],
            )]),
            mm_hashes: MultiModalHashes::from([(
                "image".to_string(),
                vec!["content:h".to_string()],
            )]),
        };

        let response = collect_generate(
            collected(&[10, 20], vec![30], FinishReason::stop_eos()),
            "raw-1".to_string(),
            "model".to_string(),
            0,
            ApiServerOptions::default(),
            ResponseOptions {
                return_token_ids: true,
                ..Default::default()
            },
            Some(info.clone()),
        )
        .expect("response");

        assert_eq!(response.mm_placeholders, Some(info.mm_placeholders));
        assert_eq!(response.mm_hashes, Some(info.mm_hashes));
    }

    #[test]
    fn collect_generate_returns_prompt_token_ids_when_requested() {
        let output = collected(&[10, 20], vec![30], FinishReason::stop_eos());

        let response = collect_generate(
            output,
            "raw-1".to_string(),
            "model".to_string(),
            0,
            ApiServerOptions::default(),
            ResponseOptions {
                return_token_ids: true,
                ..Default::default()
            },
            None,
        )
        .expect("response");

        assert_eq!(response.prompt_token_ids, Some(vec![10, 20]));
    }

    #[test]
    fn collect_generate_maps_prompt_logprobs_without_payload_to_unscored_positions() {
        // A one-token prompt has no row to score, and a request that ended
        // during prefill got none.
        for (output, prompt_logprob_start, expected_len) in [
            (collected(&[9707], vec![3], FinishReason::stop_eos()), 0, 1),
            (
                collected(&[9707, 11, 1879], vec![], FinishReason::Abort),
                0,
                1,
            ),
            (
                collected(&[9707, 11, 1879], vec![], FinishReason::Abort),
                1,
                2,
            ),
        ] {
            let prompt_token_ids = output.prompt_token_ids.clone();
            let response = collect_generate(
                output,
                "raw-1".to_string(),
                "model".to_string(),
                0,
                ApiServerOptions::default(),
                ResponseOptions {
                    include_prompt_logprobs: true,
                    prompt_logprob_start,
                    ..Default::default()
                },
                None,
            )
            .expect("response");
            let prompt_logprobs = response.prompt_logprobs.expect("prompt logprobs present");
            assert_eq!(prompt_logprobs.len(), expected_len, "{prompt_token_ids:?}");
            assert!(prompt_logprobs.iter().all(Option::is_none));
        }
    }

    #[test]
    fn raw_prompt_logprobs_pad_positions_before_prompt_logprob_start() {
        // A 5-token prompt with prompt_logprob_start=1 scores tokens 2..=4.
        let scored_positions = [33, 44, 55].map(|id| position(&[(id, -1.0, 1)]));
        let maps = raw_prompt_logprobs_to_maps(&scored_positions, 1);
        assert_eq!(maps.len(), 5);
        assert!(maps[..2].iter().all(Option::is_none));
        for (map, id) in maps[2..].iter().zip([33, 44, 55]) {
            assert!(map.as_ref().unwrap().contains_key(&id));
        }
    }

    #[tokio::test]
    async fn generate_chunk_stream_reports_stop_reason() {
        let chunks = collect_chunks(
            vec![
                stream_output(Some(&[11, 22]), vec![33], None),
                stream_output(
                    Some(&[11, 22]),
                    vec![44],
                    Some(FinishReason::Stop(Some(StopReason::Text(
                        "wor".to_string(),
                    )))),
                ),
            ],
            false,
            None,
        )
        .await;

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].choices[0].stop_reason, None);
        assert_eq!(chunks[1].choices[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(
            chunks[1].choices[0].stop_reason,
            Some(StopReason::Text("wor".to_string()))
        );
    }

    #[test]
    fn collect_generate_reports_stop_token_id() {
        let output = collected(
            &[10, 20],
            vec![30, 7],
            FinishReason::Stop(Some(StopReason::TokenId(7))),
        );

        let response = collect_generate(
            output,
            "raw-stop".to_string(),
            "model".to_string(),
            0,
            ApiServerOptions::default(),
            ResponseOptions::default(),
            None,
        )
        .expect("response");

        assert_eq!(response.choices[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(
            response.choices[0].stop_reason,
            Some(StopReason::TokenId(7))
        );
    }

    /// Like Python, the non-streaming envelope reports cached prompt tokens
    /// under `--enable-prompt-tokens-details`, which is what disaggregated
    /// serving reads from it.
    #[test]
    fn collect_generate_reports_cached_prompt_tokens_in_usage() {
        let mut output = collected(&[10, 20, 30, 40], vec![30], FinishReason::stop_eos());
        output.usage.prompt_cache_usage = PromptCacheUsage {
            cached_token_count: 3,
            cache_creation_token_count: 1,
        };

        let response = collect_generate(
            output,
            "raw-usage".to_string(),
            "model".to_string(),
            0,
            ApiServerOptions {
                enable_prompt_tokens_details: true,
                ..Default::default()
            },
            ResponseOptions::default(),
            None,
        )
        .expect("response");

        let usage = serde_json::to_value(&response.usage).expect("usage serializes");
        assert_eq!(usage["prompt_tokens"], 4);
        assert_eq!(usage["completion_tokens"], 1);
        assert_eq!(usage["total_tokens"], 5);
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 3);
    }

    /// One engine step carrying `rows` as raw engine logprobs.
    fn step(
        prompt_token_ids: Option<&[u32]>,
        token_ids: Vec<u32>,
        rows: Option<&[DecodedPositionLogprobs]>,
        finish_reason: Option<FinishReason>,
    ) -> GenerateOutput {
        let mut output = stream_output(prompt_token_ids, token_ids, finish_reason);
        output.logprobs = rows.map(|rows| vllm_llm::Logprobs {
            positions: rows
                .iter()
                .map(|row| vllm_llm::PositionLogprobs {
                    entries: row
                        .entries
                        .iter()
                        .map(|entry| vllm_llm::TokenLogprob {
                            token_id: entry.token_id,
                            logprob: entry.logprob,
                            rank: entry.rank,
                        })
                        .collect(),
                })
                .collect(),
        });
        output
    }

    /// The body of a non-streaming response with one choice per step list, or
    /// its status if it is an error.
    async fn response_body(
        choices: Vec<Vec<GenerateOutput>>,
        options: ResponseOptions,
    ) -> Result<String, axum::http::StatusCode> {
        let response = collect_response(
            choices.into_iter().map(text_events).collect(),
            "arrays-1".to_string(),
            "model".to_string(),
            0,
            ApiServerOptions::default(),
            options,
            None,
        )
        .await
        .unwrap_or_else(IntoResponse::into_response);
        if response.status() != axum::http::StatusCode::OK {
            return Err(response.status());
        }
        assert_eq!(
            response.headers().get("content-type").unwrap(),
            "application/json"
        );
        // Every response carries a Content-Length: set explicitly for the
        // streamed `arrays` body, from the exact size of a buffered one.
        let length = (response.headers().get("content-length"))
            .map(|length| length.to_str().unwrap().parse().unwrap())
            .or(http_body::Body::size_hint(response.body()).exact());
        let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.expect("body");
        assert_eq!(length, Some(body.len() as u64));
        Ok(String::from_utf8(body.to_vec()).unwrap())
    }

    fn arrays_options(k: usize) -> ResponseOptions {
        ResponseOptions {
            include_logprobs: true,
            arrays_logprobs: Some(k),
            ..Default::default()
        }
    }

    /// The JSON of `choices[0].logprobs` built from `arrays` of base64 `.npy`
    /// strings, the goldens being `np.save` output of the noted arrays.
    fn arrays_json(sampled: &str, token_ids: &str, logprobs: &str) -> String {
        format!(
            r#"{{"content":null,"arrays":{{"sampled":"{sampled}","token_ids":"{token_ids}","logprobs":"{logprobs}"}}}}"#
        )
    }

    #[tokio::test]
    async fn arrays_body_is_exact() {
        let steps = |row: &[(u32, f32, u32)]| {
            vec![vec![step(
                Some(&[11]),
                vec![7],
                Some(&[position(row)]),
                Some(FinishReason::Length),
            )]]
        };
        let body = response_body(
            steps(&[(7, -0.5, 1), (3, -1.0, 2), (9, -2.0, 3)]),
            arrays_options(2),
        )
        .await
        .expect("arrays response");
        assert_eq!(
            body,
            [
                r#"{"request_id":"arrays-1","model":"model","created":0,"usage":{"#,
                r#""prompt_tokens":1,"total_tokens":2,"completion_tokens":1,"#,
                r#""completion_tokens_details":null},"output_mode":"tokens","#,
                r#""choices":[{"index":0,"logprobs":"#,
                // [-0.5] <f4, [[3, 9]] <i4, [[-1.0, -2.0]] <f4
                &arrays_json(
                    "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDEsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAAC/",
                    "k05VTVBZAQB2AHsnZGVzY3InOiAnPGk0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDEsIDIpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoDAAAACQAAAA==",
                    "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDEsIDIpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAIC/AAAAwA==",
                ),
                r#","finish_reason":"length","stop_reason":null,"token_ids":[7],"#,
                r#""routed_experts":null,"sampling_mask":null,"weight_versions":null}],"#,
                r#""prompt_logprobs":null,"prompt_token_id_logprobs":null,"#,
                r#""prompt_token_ids":null,"mm_placeholders":null,"mm_hashes":null,"#,
                r#""kv_transfer_params":null,"ec_transfer_params":null,"metrics":null}"#,
            ]
            .concat()
        );
        // Raw engine bits: the NaN sampled logprob and -inf candidate are kept.
        let body = response_body(
            steps(&[(7, f32::NAN, 0), (3, f32::NEG_INFINITY, 1)]),
            arrays_options(1),
        )
        .await
        .expect("arrays response");
        // [nan] <f4, [[3]] <i4, [[-inf]] <f4
        let expected = arrays_json(
            "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDEsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAMB/",
            "k05VTVBZAQB2AHsnZGVzY3InOiAnPGk0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDEsIDEpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoDAAAA",
            "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDEsIDEpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAID/",
        );
        assert!(body.contains(&expected), "{body}");
    }

    #[tokio::test]
    async fn arrays_with_k_zero_and_no_tokens_keep_their_shapes() {
        // n = 2: one token, and a choice aborted before its first token.
        let choices = vec![
            vec![step(
                Some(&[11]),
                vec![7],
                Some(&[position(&[(7, -0.5, 1), (8, -0.9, 2)])]),
                Some(FinishReason::Length),
            )],
            vec![step(Some(&[11]), vec![], None, Some(FinishReason::Abort))],
        ];
        let body = response_body(choices, arrays_options(0)).await.expect("arrays response");
        let json: serde_json::Value = serde_json::from_str(&body).unwrap();
        let logprobs = |index: usize| json["choices"][index]["logprobs"].to_string();
        // [-0.5] <f4, zeros((1, 0)) <i4, zeros((1, 0)) <f4
        assert_eq!(
            logprobs(0),
            arrays_json(
                "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDEsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAAC/",
                "k05VTVBZAQB2AHsnZGVzY3InOiAnPGk0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDEsIDApLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAo=",
                "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDEsIDApLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAo=",
            )
        );
        // zeros((0,)) <f4, zeros((0, 0)) <i4, zeros((0, 0)) <f4
        assert_eq!(
            logprobs(1),
            arrays_json(
                "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDAsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAo=",
                "k05VTVBZAQB2AHsnZGVzY3InOiAnPGk0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDAsIDApLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAo=",
                "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDAsIDApLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAo=",
            )
        );
    }

    #[tokio::test]
    async fn arrays_match_default_render_and_streamed_chunks() {
        // Greedy rows (sampled token = top-1), so the default `top_logprobs`
        // and the engine columns 1..=k name the same candidates.
        let rows: Vec<DecodedPositionLogprobs> = (0..300_u32)
            .map(|i| {
                let mut entries = vec![(i, -0.1 - i as f32 * 1e-3, 1)];
                entries.extend((0..3).map(|j| (i + j * 1000, -0.1 - (i + j) as f32 * 1e-3, j + 1)));
                position(&entries)
            })
            .collect();
        let steps = || {
            vec![
                step(Some(&[11]), (0..100).collect(), Some(&rows[..100]), None),
                step(None, (100..300).collect(), Some(&rows[100..]), None),
                // Abort: terminal output with no new tokens or logprobs.
                step(None, vec![], None, Some(FinishReason::Abort)),
            ]
        };
        let parse = |body: String| serde_json::from_str::<serde_json::Value>(&body).unwrap();
        let default = parse(
            response_body(
                vec![steps()],
                ResponseOptions {
                    include_logprobs: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        // Two choices (n = 2), each with its own block.
        let arrays = parse(response_body(vec![steps(), steps()], arrays_options(3)).await.unwrap());

        let content = default["choices"][0]["logprobs"]["content"].as_array().unwrap();
        let default_top: Vec<(i32, f32)> = content
            .iter()
            .flat_map(|c| c["top_logprobs"].as_array().unwrap())
            .map(|entry| {
                (
                    entry["token_id"].as_i64().unwrap() as i32,
                    entry["logprob"].as_f64().unwrap() as f32,
                )
            })
            .collect();
        let choices = arrays["choices"].as_array().unwrap();
        assert_eq!(choices.len(), 2);
        let expected = engine_rows(&rows, 3);
        for choice in choices {
            let logprobs = &choice["logprobs"];
            assert!(logprobs["content"].is_null());
            assert_eq!(choice["token_ids"], default["choices"][0]["token_ids"]);
            assert_eq!(choice["finish_reason"], "abort");
            let decoded = decode_arrays(&logprobs["arrays"], 300, 3);
            assert_eq!(decoded, expected);
            let arrays_top: Vec<(i32, f32)> =
                decoded.1.into_iter().zip(decoded.2.into_iter().map(f32::from_bits)).collect();
            assert_eq!(arrays_top, default_top);
        }

        // Streamed chunks concatenate to the same arrays.
        let chunks: Vec<GenerateStreamResponse> = generate_chunk_stream(
            text_events(steps()),
            "raw-stream".to_string(),
            ApiServerOptions::default(),
            arrays_options(3),
            None,
        )
        .try_collect()
        .await
        .expect("collect chunks");
        let mut streamed = (Vec::new(), Vec::new(), Vec::new());
        for chunk in &chunks {
            let choice = serde_json::to_value(&chunk.choices[0]).unwrap();
            let decoded = decode_arrays(
                &choice["logprobs"]["arrays"],
                chunk.choices[0].token_ids.len(),
                3,
            );
            streamed.0.extend(decoded.0);
            streamed.1.extend(decoded.1);
            streamed.2.extend(decoded.2);
        }
        assert_eq!(streamed, expected);
        // The abort chunk: zeros((0,)) <f4, zeros((0, 3)) <i4, zeros((0, 3)) <f4
        let last = serde_json::to_value(&chunks.last().unwrap().choices[0]).unwrap();
        assert_eq!(last["token_ids"], serde_json::json!([]));
        assert_eq!(
            last["logprobs"].to_string(),
            arrays_json(
                "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDAsKSwgfSAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAo=",
                "k05VTVBZAQB2AHsnZGVzY3InOiAnPGk0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDAsIDMpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAo=",
                "k05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDAsIDMpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAo=",
            )
        );
    }

    /// Outputs the layout cannot represent fail the request with a 500.
    #[tokio::test]
    async fn arrays_malformed_outputs_fail_the_request() {
        let row = |id: u32, width: u32| {
            position(
                &(0..width)
                    .map(|slot| (id + slot, -0.25 * slot as f32, slot.max(1)))
                    .collect::<Vec<_>>(),
            )
        };
        let last = |token: u32, rows: &[DecodedPositionLogprobs]| {
            vec![step(
                Some(&[11]),
                vec![token],
                Some(rows),
                Some(FinishReason::Length),
            )]
        };
        let cases = [
            (
                "token id beyond int32",
                last(
                    1,
                    &[position(&[(1, -0.1, 1), (1 << 31, -0.2, 1), (2, -0.3, 2)])],
                ),
            ),
            (
                "token without payload",
                vec![
                    step(Some(&[11]), vec![1], None, None),
                    step(
                        None,
                        vec![2],
                        Some(&[row(2, 3)]),
                        Some(FinishReason::Length),
                    ),
                ],
            ),
            ("row narrower than k + 1", last(1, &[row(1, 2)])),
            (
                "empty row",
                last(1, &[DecodedPositionLogprobs { entries: vec![] }]),
            ),
        ];
        // Only emitted (slots `1..=k`) ids must fit int32; the sampled slot and the
        // padding are not checked.
        let wide = position(&[
            (u32::MAX, -0.1, 1),
            (1, -0.2, 1),
            (2, -0.3, 2),
            (u32::MAX, -1.0, 3),
        ]);
        assert!(response_body(vec![last(1, &[wide])], arrays_options(2)).await.is_ok());
        for (name, steps) in cases {
            let status = response_body(vec![steps], arrays_options(2)).await.expect_err(name);
            assert_eq!(
                status,
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "{name}"
            );
        }
    }
}
