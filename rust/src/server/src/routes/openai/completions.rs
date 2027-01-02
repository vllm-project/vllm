// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod convert;
mod types;
mod validate;

use std::result::Result;
use std::sync::Arc;

use asynk_strim_attr::{TryYielder, try_stream};
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use futures::future::Either;
use futures::{StreamExt as _, future, pin_mut};
use serde_json::Value;
use thiserror_ext::AsReport as _;
use tracing::{Instrument as _, debug, error, info};
use vllm_engine_core_client::protocol::output::StopReason;
use vllm_llm::WeightVersionSpan;
use vllm_text::tokenizer::{DynTokenizer, Tokenizer};
use vllm_text::{
    DecodedPromptLogprobs, DecodedTextEvent, FinishReason, PromptEcho, SampledDelta,
    TextOutputStream, TextOutputStreamExt as _, TextRequest,
};

use self::convert::{PreparedPrompt, ResponseOptions, prepare_completion_request};
pub(crate) use self::types::CompletionRequest;
use super::utils::logprobs::{
    collected_logprobs_to_openai, decoded_logprobs_to_openai, decoded_prompt_logprobs_to_openai,
    prompt_logprobs_to_maps, text_end_offset, text_len,
};
use super::utils::metrics::PerRequestMetrics;
use super::utils::types::{StreamResponseEnvelope, Usage};
use crate::config::ApiServerOptions;
use crate::error::{
    ApiError, bail_invalid_request, bail_server_error, engine_error, server_error,
    text_request_error,
};
use crate::lora::LoraModelResolution;
use crate::render::RenderContext;
use crate::routes::openai::completions::types::{
    CompletionChoice, CompletionResponse, CompletionSseChunk, CompletionStreamChoice,
    CompletionStreamResponse,
};
use crate::routes::openai::utils::choices::{
    ChoiceChunk, ChoiceResponse, merge_batch_choice_chunk_streams, merge_batch_choice_responses,
};
use crate::routes::openai::utils::types::LogProbs;
use crate::routes::openai::utils::usage::ContinuousUsage;
use crate::routes::openai::utils::{validate_max_output_tokens, validate_n_limit};
use crate::routes::output_log::LoggedOutput;
use crate::state::AppState;
use crate::utils::npy_base64;
use crate::utils::{
    InstrumentStreamExt as _, Json, ResolvedRequestContext, openai_sse_stream,
    resolve_request_context, sse_response, unix_timestamp,
};

/// Lower a completions request into one text request per prompt for
/// `/v1/completions/render`.
///
/// Render-only: rejects beam search, which a `GenerateRequest` cannot carry.
pub(crate) fn lower_completion_request(
    request: CompletionRequest,
    lora_resolution: &LoraModelResolution,
    ctx: ResolvedRequestContext,
    processors: &impl RenderContext,
) -> Result<Vec<TextRequest>, ApiError> {
    let prepared = prepare_completion_request(request, lora_resolution, ctx, processors)?;
    if prepared.beam_search.is_some() {
        bail_invalid_request!(
            param = "use_beam_search",
            "Beam search is not supported by the render endpoint"
        );
    }
    Ok(prepared.prompts.into_iter().map(|prompt| prompt.text_request).collect())
}

/// Validate one completions request and proxy it into the shared `vllm-text`
/// stack.
pub async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(body): Json<CompletionRequest>,
) -> Result<Response, ApiError> {
    let stream = body.stream;
    let request_context = resolve_request_context(&headers, "cmpl-", body.request_id.as_deref())?;
    let requested_model = body.model.as_deref().filter(|model| !model.is_empty());
    let lora_resolution = state.resolve_model_with_loras(requested_model).await;

    // Each prompt of a batch becomes its own engine request, so the bound sits
    // here, where they fan out; render leaves it to this route, like `n`.
    validate::validate_prompt_count(
        body.prompt.as_ref(),
        state.api_server_options.max_completion_prompts,
    )?;
    let prepared =
        prepare_completion_request(body, &lora_resolution, request_context, state.as_ref())?;
    validate_n_limit(prepared.n.get(), state.api_server_options.max_n_sequences)?;
    for prompt in &prepared.prompts {
        validate_max_output_tokens(
            "max_tokens",
            prompt.text_request.sampling_params.max_tokens,
            state.llm().info().max_model_len,
        )?;
    }
    // Without a tokenizer, string-form logprobs would key every candidate by
    // the same empty token string. The token-ID form needs no tokenizer.
    if !state.chat.text().has_tokenizer()
        && prepared.options.requested_logprobs.is_some()
        && !prepared
            .options
            .return_tokens_as_token_ids
            .unwrap_or(state.api_server_options.default_return_tokens_as_token_ids)
    {
        return Err(text_request_error(
            "invalid completion request",
            vllm_text::Error::TokenizerUnavailable,
        ));
    }
    let request_span = tracing::info_span!(
        "completions",
        request_id = %prepared.request_id,
        engine_request_id = tracing::field::Empty,
    );

    let created = unix_timestamp();
    let api_server_options = state.api_server_options;
    let tokenizer = state.chat.text().tokenizer();
    // Collect one choice's response. `Either` lets beam search streams share it.
    let collect_choice = |text_stream, echo| {
        collect_completion(
            text_stream,
            echo,
            tokenizer.clone(),
            prepared.request_id.clone(),
            prepared.response_model.clone(),
            created,
            state.system_fingerprint.clone(),
            api_server_options,
            prepared.options.clone(),
        )
    };
    if let Some(params) = prepared.beam_search {
        // Like Python, each prompt of a batch runs its own search. Each prompt
        // collects its own beams, so a failed prompt drops the other searches
        // at once, which aborts their steps.
        let responses = future::try_join_all(prepared.prompts.into_iter().map(
            |PreparedPrompt { text_request, echo }| {
                let search = state.chat.text().beam_search(text_request, params);
                async move {
                    let beams = search
                        .await
                        .map_err(|error| text_request_error("failed to run beam search", error))?;
                    future::try_join_all(
                        (beams.into_iter())
                            .map(|beam| collect_choice(Either::Right(beam), echo.clone())),
                    )
                    .await
                }
            },
        ))
        .instrument(request_span)
        .await?;
        return Ok(Json(merge_batch_choice_responses(responses)).into_response());
    }
    // A failed submission drops the streams of the earlier prompts, which
    // aborts them.
    let mut streams_by_prompt = Vec::with_capacity(prepared.prompts.len());
    for PreparedPrompt { text_request, echo } in prepared.prompts {
        let text_streams = state
            .chat
            .text()
            .generate_n(text_request, prepared.n)
            .instrument(request_span.clone())
            .await
            .map_err(|error| text_request_error("failed to submit completion request", error))?;
        streams_by_prompt.push((echo, text_streams));
    }

    if stream {
        let chunk_streams = streams_by_prompt
            .into_iter()
            .map(|(echo, text_streams)| {
                text_streams
                    .into_iter()
                    .map(|text_stream| {
                        completion_chunk_stream(
                            text_stream,
                            echo.clone(),
                            tokenizer.clone(),
                            prepared.request_id.clone(),
                            prepared.response_model.clone(),
                            created,
                            state.system_fingerprint.clone(),
                            api_server_options,
                            prepared.options.clone(),
                        )
                    })
                    .collect()
            })
            .collect();
        let sse_stream = openai_sse_stream(merge_batch_choice_chunk_streams(chunk_streams))
            .instrument_stream(request_span);

        Ok(sse_response(
            sse_stream,
            api_server_options.sse_keep_alive_interval,
        ))
    } else {
        let responses =
            future::try_join_all(streams_by_prompt.into_iter().map(|(echo, text_streams)| {
                future::try_join_all(
                    (text_streams.into_iter())
                        .map(|text_stream| collect_choice(Either::Left(text_stream), echo.clone())),
                )
            }))
            .instrument(request_span.clone())
            .await?;
        Ok(Json(merge_batch_choice_responses(responses)).into_response())
    }
}

impl ChoiceResponse for CompletionResponse {
    fn set_choice_index(&mut self, index: u32) {
        for choice in &mut self.choices {
            choice.index = index;
        }
    }

    fn usage_mut(&mut self) -> Option<&mut Usage> {
        self.usage.as_mut()
    }

    fn clear_metrics(&mut self) {
        self.metrics = None;
    }

    fn append_choices(&mut self, other: Self) {
        self.choices.extend(other.choices);
    }
}

impl ChoiceChunk for CompletionSseChunk {
    fn set_choice_index(&mut self, index: u32) {
        let (Self::Chunk(chunk) | Self::Usage(chunk)) = self;
        for choice in &mut chunk.choices {
            choice.index = index;
        }
    }

    fn final_usage_mut(&mut self) -> Option<&mut Usage> {
        match self {
            Self::Chunk(_) => None,
            Self::Usage(chunk) => chunk.usage.as_mut(),
        }
    }

    fn clear_metrics(&mut self) {
        let (Self::Chunk(chunk) | Self::Usage(chunk)) = self;
        chunk.metrics = None;
    }
}

async fn collect_completion(
    stream: impl TextOutputStream,
    echo: Option<PromptEcho>,
    tokenizer: DynTokenizer,
    request_id: String,
    response_model: String,
    created: u64,
    system_fingerprint: Option<String>,
    ApiServerOptions {
        enable_log_requests,
        log_outputs,
        enable_prompt_tokens_details,
        default_return_tokens_as_token_ids,
        enable_per_request_metrics,
        ..
    }: ApiServerOptions,
    ResponseOptions {
        // Ignored: non-streaming responses always include usage.
        include_usage: _,
        // Ignored: non-streaming responses are collected before usage is attached.
        include_continuous_usage: _,
        prompt_only,
        requested_logprobs,
        include_prompt_logprobs,
        return_token_ids,
        return_tokens_as_token_ids,
        return_weight_versions,
    }: ResponseOptions,
) -> Result<CompletionResponse, ApiError> {
    let return_tokens_as_token_ids =
        return_tokens_as_token_ids.unwrap_or(default_return_tokens_as_token_ids);
    let mut collected = stream
        .collect_output()
        .await
        .map_err(|error| text_request_error("completion stream failed", error))?;
    if prompt_only {
        // The one token sampled for a prompt-only echo only drives the engine
        // to a finish, so everything downstream sees no output: like Python,
        // the usage and `token_ids` count none, and the weight-version spans
        // cover the empty `token_ids`.
        collected.text.clear();
        collected.token_ids.clear();
        collected.usage.output_token_count = 0;
        collected.weight_versions = Some(Vec::new());
    }
    let finish_reason = collected.finish_reason.clone();
    let stop_reason = finish_reason.as_stop_reason().map(stop_reason_to_json);
    let finish_reason = completion_finish_reason_to_openai(&finish_reason)?.to_string();

    let logprobs = if requested_logprobs.is_some() {
        let (echoed_prompt_logprobs, completion_start) = echo
            .as_ref()
            .map(|prompt| {
                echoed_prompt_logprobs_to_openai(
                    prompt,
                    collected.prompt_logprobs.as_ref(),
                    &collected.prompt_token_ids,
                    tokenizer.as_ref(),
                    return_token_ids,
                    return_tokens_as_token_ids,
                )
            })
            .transpose()?
            .unzip();
        if prompt_only {
            echoed_prompt_logprobs
        } else {
            Some(collected_logprobs_to_openai(
                &collected,
                echoed_prompt_logprobs,
                completion_start.unwrap_or(0),
                return_tokens_as_token_ids,
            )?)
        }
    } else {
        None
    };
    let prompt_logprobs = if include_prompt_logprobs {
        Some(prompt_logprobs_to_maps(collected.prompt_logprobs.as_ref()))
    } else {
        None
    };
    if log_outputs.logs_complete() {
        log_outputs.log(
            LoggedOutput::Response,
            &collected.text,
            Some(&collected.token_ids),
            Some(&finish_reason),
        );
    }
    let text = match &echo {
        None => collected.text,
        Some(prompt) => format!("{}{}", prompt.text, collected.text),
    };
    let metrics = PerRequestMetrics::from_request(
        enable_per_request_metrics,
        collected.timestamps,
        collected.usage.output_token_count,
        collected.spec_decode_metrics,
        None,
    );
    let usage = Usage::from_token_usage(collected.usage, enable_prompt_tokens_details, None);

    if enable_log_requests {
        info!(
            model = %response_model,
            prompt_tokens = usage.prompt_tokens,
            output_tokens = usage.completion_tokens.unwrap_or(0),
            %finish_reason,
            "completion finished"
        );
    }

    Ok(CompletionResponse {
        id: request_id,
        object: "text_completion".to_string(),
        created,
        model: response_model,
        choices: vec![CompletionChoice {
            index: 0,
            text,
            logprobs,
            finish_reason: Some(finish_reason),
            stop_reason,
            prompt_logprobs,
            token_ids: return_token_ids.then(|| collected.token_ids.clone()),
            prompt_token_ids: return_token_ids.then(|| collected.prompt_token_ids.to_vec()),
            routed_experts: collected.routed_experts.as_ref().map(npy_base64).transpose()?,
            weight_versions: collected.weight_versions.filter(|_| return_weight_versions),
        }],
        service_tier: None,
        usage: Some(usage),
        metrics,
        system_fingerprint,
        kv_transfer_params: collected.kv_transfer_params,
        ec_transfer_params: collected.ec_transfer_params,
    })
}

/// Convert one internal decoded-text stream into OpenAI completions chunks.
#[try_stream]
async fn completion_chunk_stream(
    stream: impl TextOutputStream,
    echo: Option<PromptEcho>,
    tokenizer: DynTokenizer,
    request_id: String,
    response_model: String,
    created: u64,
    system_fingerprint: Option<String>,
    ApiServerOptions {
        enable_log_requests,
        log_outputs,
        enable_prompt_tokens_details,
        default_return_tokens_as_token_ids,
        enable_per_request_metrics,
        force_include_usage,
        ..
    }: ApiServerOptions,
    ResponseOptions {
        include_usage,
        include_continuous_usage,
        prompt_only,
        requested_logprobs,
        // Ignored: streaming prompt logprobs are rejected for Python parity.
        include_prompt_logprobs: _,
        return_token_ids,
        return_tokens_as_token_ids,
        return_weight_versions,
    }: ResponseOptions,
    mut y: TryYielder<CompletionSseChunk, ApiError>,
) -> Result<(), ApiError> {
    let return_tokens_as_token_ids =
        return_tokens_as_token_ids.unwrap_or(default_return_tokens_as_token_ids);
    let include_usage = include_usage || force_include_usage;
    let include_continuous_usage = include_continuous_usage || force_include_usage;
    pin_mut!(stream);
    let envelope = Arc::new(StreamResponseEnvelope::new(
        request_id,
        "text_completion",
        created,
        response_model,
    ));
    // Offset of the next reported token in the visible text, advanced by the
    // tokens reported so far rather than by the streamed text: text held back
    // for stop strings or incomplete UTF-8 lags the tokens.
    let mut next_text_offset = 0_u32;
    let mut first_chunk = true;
    let mut first_content_token_ts = None;
    // The prompt chunk of the first update, or the error building it, goes
    // out with that update's text, so an engine error on the update ends the
    // stream alone, like Python.
    let mut pending_prompt_chunk: Option<Result<CompletionStreamResponse, ApiError>> = None;
    let mut continuous_usage = ContinuousUsage::default();
    // The generated text so far, for the complete line of
    // `--enable-log-outputs`.
    let mut output_log = log_outputs.logs_complete().then(String::new);

    /// Yield a chunk with optional continuous usage attached.
    macro_rules! yield_chunk {
        ($chunk:expr) => {{
            let mut chunk = $chunk;
            if return_token_ids {
                for choice in &mut chunk.choices {
                    if choice.token_ids.is_none() {
                        choice.token_ids = Some(Vec::new());
                    }
                }
            }
            if include_continuous_usage {
                chunk.usage = Some(continuous_usage.to_usage());
            }
            y.yield_ok(CompletionSseChunk::Chunk(chunk)).await;
        }};
    }

    while let Some(next) = stream.next().await {
        match next {
            Ok(DecodedTextEvent::Start {
                prompt_token_ids,
                prompt_logprobs,
                ..
            }) => {
                debug!("completion stream started");
                continuous_usage.set_prompt_tokens(prompt_token_ids.len());
                if let Some(prompt) = echo.as_ref() {
                    // Like Python, the echoed prompt carries its own logprobs, and
                    // generated tokens start at the end of the echoed text.
                    let logprobs = requested_logprobs
                        .is_some()
                        .then(|| {
                            echoed_prompt_logprobs_to_openai(
                                prompt,
                                prompt_logprobs.as_ref(),
                                &prompt_token_ids,
                                tokenizer.as_ref(),
                                return_token_ids,
                                return_tokens_as_token_ids,
                            )
                        })
                        .transpose();
                    pending_prompt_chunk = Some(logprobs.map(|logprobs| {
                        let (logprobs, end) = logprobs.unzip();
                        next_text_offset = end.unwrap_or_else(|| text_len(&prompt.text));
                        let mut chunk = delta_chunk(&envelope, prompt.text.clone(), logprobs);
                        if return_token_ids && first_chunk {
                            if let Some(choice) = chunk.choices.first_mut() {
                                choice.prompt_token_ids = Some(prompt_token_ids.to_vec());
                            }
                            first_chunk = false;
                        }
                        chunk
                    }));
                } else if return_token_ids {
                    // Emit a chunk with prompt_token_ids in the first streaming response
                    let mut chunk = delta_chunk(&envelope, String::new(), None);
                    if let Some(choice) = chunk.choices.first_mut() {
                        choice.prompt_token_ids = Some(prompt_token_ids.to_vec());
                    }
                    first_chunk = false;
                    pending_prompt_chunk = Some(Ok(chunk));
                }
            }
            Ok(DecodedTextEvent::PrefillProgress(_)) => {}
            Ok(DecodedTextEvent::TextDelta {
                decoded,
                sampled:
                    SampledDelta {
                        timestamp,
                        token_ids,
                        logprobs,
                        ..
                    },
                finished,
            }) => {
                let delta = decoded.text;
                // Like Python, a terminal engine error ends the stream before
                // anything else its update carries, logprobs included.
                if let Some(finished) = &finished {
                    completion_finish_reason_to_openai(&finished.finish_reason)?;
                }
                if let Some(chunk) = pending_prompt_chunk.take() {
                    yield_chunk!(chunk?);
                }
                if first_content_token_ts.is_none()
                    && !prompt_only
                    && !delta.is_empty()
                    && timestamp > 0.0
                {
                    first_content_token_ts = Some(timestamp);
                }
                // Prompt-only streaming already emitted the echoed prompt in the Start chunk.
                // The one generated token is only used to drive the engine to a finished event,
                // so hide its delta and forward only the terminal finish/usage metadata.
                if prompt_only {
                    if let Some(mut finished) = finished {
                        // Like Python, the usage counts no output either, and
                        // the weight-version spans cover no tokens.
                        finished.usage.output_token_count = 0;
                        finished.weight_versions = Some(Vec::new());
                        if enable_log_requests {
                            info!(
                                stream = true,
                                model = %envelope.model(),
                                prompt_tokens = finished.usage.prompt_token_count,
                                output_tokens = finished.usage.output_token_count,
                                finish_reason = finished.finish_reason.as_str(),
                                "completion finished"
                            );
                        }
                        continuous_usage.set_final_counts(
                            finished.usage.prompt_token_count,
                            finished.usage.output_token_count,
                        );
                        let mut final_chunk = final_chunk(
                            &envelope,
                            finished.finish_reason,
                            finished.kv_transfer_params.map(|value| *value),
                            finished.weight_versions.filter(|_| return_weight_versions),
                        )?;
                        if !include_usage {
                            final_chunk.system_fingerprint = system_fingerprint.clone();
                        }
                        if let Some(output_log) = output_log.take() {
                            log_outputs.log(
                                LoggedOutput::StreamComplete,
                                &output_log,
                                None,
                                final_chunk.choices[0].finish_reason.as_deref(),
                            );
                        }
                        yield_chunk!(final_chunk);

                        if include_usage {
                            let metrics = PerRequestMetrics::from_request(
                                enable_per_request_metrics,
                                finished.timestamps,
                                finished.usage.output_token_count,
                                finished.spec_decode_metrics,
                                first_content_token_ts,
                            );
                            y.yield_ok(CompletionSseChunk::Usage(usage_chunk(
                                &envelope,
                                Usage::from_token_usage(
                                    finished.usage,
                                    enable_prompt_tokens_details,
                                    None,
                                ),
                                metrics,
                                system_fingerprint.clone(),
                            )))
                            .await;
                        }
                    }
                    continue;
                }
                let logprobs = if requested_logprobs.is_some() {
                    let logprobs = match logprobs.as_ref() {
                        Some(decoded_logprobs) => decoded_logprobs_to_openai(
                            decoded_logprobs,
                            next_text_offset,
                            return_tokens_as_token_ids,
                        )?,
                        // An update without new tokens, such as the abort of a
                        // request still in prefill, has no positions to report.
                        None if token_ids.is_empty() => LogProbs::default(),
                        None => bail_server_error!(
                            "completion stream requested logprobs but generation returned none"
                        ),
                    };
                    if let Some(offset) = text_end_offset(&logprobs) {
                        next_text_offset = offset;
                    }
                    Some(logprobs)
                } else {
                    None
                };
                if let Some(output_log) = output_log.as_mut() {
                    output_log.push_str(&delta);
                    if log_outputs.logs_deltas() && !delta.is_empty() {
                        log_outputs.log(
                            LoggedOutput::StreamDelta,
                            &delta,
                            Some(&token_ids),
                            finished.as_ref().and_then(|finished| {
                                completion_finish_reason_to_openai(&finished.finish_reason).ok()
                            }),
                        );
                    }
                }
                let mut chunk = delta_chunk(&envelope, delta, logprobs);
                let delta_token_count = token_ids.len();
                continuous_usage.add_output_tokens(delta_token_count);
                if return_token_ids && let Some(choice) = chunk.choices.first_mut() {
                    choice.token_ids = Some(token_ids);
                }
                yield_chunk!(chunk);

                if let Some(finished) = finished {
                    if enable_log_requests {
                        info!(
                            stream = true,
                            model = %envelope.model(),
                            prompt_tokens = finished.usage.prompt_token_count,
                            output_tokens = finished.usage.output_token_count,
                            finish_reason = finished.finish_reason.as_str(),
                            "completion finished"
                        );
                    }
                    continuous_usage.set_final_counts(
                        finished.usage.prompt_token_count,
                        finished.usage.output_token_count,
                    );
                    let mut final_chunk = final_chunk(
                        &envelope,
                        finished.finish_reason,
                        finished.kv_transfer_params.map(|value| *value),
                        finished.weight_versions.filter(|_| return_weight_versions),
                    )?;
                    // Like Python, the last chunk carries the fingerprint:
                    // this one, or the usage chunk that follows.
                    if !include_usage {
                        final_chunk.system_fingerprint = system_fingerprint.clone();
                    }
                    if let Some(output_log) = output_log.take() {
                        log_outputs.log(
                            LoggedOutput::StreamComplete,
                            &output_log,
                            None,
                            final_chunk.choices[0].finish_reason.as_deref(),
                        );
                    }
                    yield_chunk!(final_chunk);

                    if include_usage {
                        let metrics = PerRequestMetrics::from_request(
                            enable_per_request_metrics,
                            finished.timestamps,
                            finished.usage.output_token_count,
                            finished.spec_decode_metrics,
                            first_content_token_ts,
                        );
                        y.yield_ok(CompletionSseChunk::Usage(usage_chunk(
                            &envelope,
                            Usage::from_token_usage(
                                finished.usage,
                                enable_prompt_tokens_details,
                                None,
                            ),
                            metrics,
                            system_fingerprint.clone(),
                        )))
                        .await;
                    }
                }
            }
            Err(error) => {
                error!(
                    error = %error.as_report(),
                    "completion stream failed"
                );
                return Err(text_request_error("completion stream failed", error));
            }
        }
    }
    Ok(())
}

fn delta_chunk(
    envelope: &Arc<StreamResponseEnvelope>,
    text: String,
    logprobs: Option<LogProbs>,
) -> CompletionStreamResponse {
    let mut chunk = CompletionStreamResponse::new(envelope);
    chunk.choices.push(CompletionStreamChoice {
        text,
        logprobs,
        ..Default::default()
    });
    chunk
}

/// Build the terminal chunk carrying the finish reason and, like Python, the
/// request's KV transfer params.
fn final_chunk(
    envelope: &Arc<StreamResponseEnvelope>,
    finish_reason: FinishReason,
    kv_transfer_params: Option<Value>,
    weight_versions: Option<Vec<WeightVersionSpan>>,
) -> Result<CompletionStreamResponse, ApiError> {
    let stop_reason = finish_reason.as_stop_reason().map(stop_reason_to_json);
    let finish_reason = completion_finish_reason_to_openai(&finish_reason)?;

    let mut chunk = CompletionStreamResponse::new(envelope);
    chunk.choices.push(CompletionStreamChoice {
        finish_reason: Some(finish_reason.to_string()),
        stop_reason,
        weight_versions,
        ..Default::default()
    });
    chunk.kv_transfer_params = kv_transfer_params;
    Ok(chunk)
}

fn completion_finish_reason_to_openai(
    finish_reason: &FinishReason,
) -> Result<&'static str, ApiError> {
    match finish_reason {
        FinishReason::Stop(_) => Ok("stop"),
        FinishReason::Repetition(_) => Ok("repetition"),
        FinishReason::Length => Ok("length"),
        FinishReason::Abort => Ok("abort"),
        FinishReason::Error(error) => Err(engine_error(error.as_deref())),
    }
}

fn stop_reason_to_json(stop_reason: &StopReason) -> Value {
    serde_json::to_value(stop_reason).expect("StopReason must serialize to JSON")
}

/// Return the visible prompt logprobs and the starting offset of the completion.
///
/// With `return_token_ids` the prompt goes back as `prompt_token_ids` and is
/// left out of `text`, so it has no entries, like Python; `prompt_logprobs`
/// still carries its scores on non-streaming responses.
///
/// Without prompt logprobs from the engine, every prompt token gets a `null`
/// logprob and is decoded on its own, like Python's `_padded_prompt_logprobs`:
/// a one-token prompt has no position to score, and a request aborted before
/// its prefill finished got none.
fn echoed_prompt_logprobs_to_openai(
    prompt: &PromptEcho,
    prompt_logprobs: Option<&DecodedPromptLogprobs>,
    prompt_token_ids: &[u32],
    tokenizer: &dyn Tokenizer,
    return_token_ids: bool,
    return_tokens_as_token_ids: bool,
) -> Result<(LogProbs, u32), ApiError> {
    if return_token_ids {
        return Ok((LogProbs::default(), 0));
    }
    let mask = prompt.special_tokens_mask.as_slice();
    let omitted = if prompt.truncated { mask } else { &[] };
    let mut logprobs = match prompt_logprobs {
        Some(scores) => {
            decoded_prompt_logprobs_to_openai(scores, omitted, return_tokens_as_token_ids)?
        }
        None => unscored_prompt_logprobs(
            prompt_token_ids,
            omitted,
            tokenizer,
            return_tokens_as_token_ids,
        )?,
    };
    if return_tokens_as_token_ids {
        let end = text_end_offset(&logprobs).unwrap_or(0);
        return Ok((logprobs, end));
    }
    let end = text_len(&prompt.text);
    if mask.is_empty() {
        return Ok((logprobs, end));
    }

    // An inserted BOS keeps its logprob slot only on an untruncated prompt.
    // In either case it contributes no characters to the echo.
    let reported = prompt_token_ids
        .iter()
        .zip(mask)
        .filter(|&(_, &added)| !prompt.truncated || !added);
    let pieces = reported
        .clone()
        .zip(&logprobs.tokens)
        .map(|((_, &added), piece)| if added { "" } else { piece.as_str() });
    let mut offset = 0_u32;
    if pieces.clone().flat_map(str::bytes).eq(prompt.text.bytes()) {
        if !prompt.truncated {
            for (piece, start) in pieces.zip(&mut logprobs.text_offset) {
                *start = offset;
                offset = offset.saturating_add(text_len(piece));
            }
        }
        return Ok((logprobs, end));
    }

    // A hidden BOS changes how Metaspace decodes the first visible token.
    // Keep the scored pieces, but measure offsets in the echoed text.
    let mut decoder = tokenizer.create_decode_stream(&[], false, 0);
    for ((&id, &added), start) in reported.zip(&mut logprobs.text_offset) {
        *start = offset;
        if added {
            continue;
        }
        let before = decoder.output().len();
        decoder.push_token(id).map_err(|error| {
            server_error!(
                "failed to decode echoed prompt token {id}: {}",
                error.to_report_string()
            )
        })?;
        offset = offset.saturating_add(text_len(&decoder.output()[before..]));
    }
    Ok((logprobs, end))
}

fn unscored_prompt_logprobs(
    prompt_token_ids: &[u32],
    special_tokens_mask: &[bool],
    tokenizer: &dyn Tokenizer,
    return_tokens_as_token_ids: bool,
) -> Result<LogProbs, ApiError> {
    let mut logprobs = LogProbs {
        tokens: Vec::with_capacity(prompt_token_ids.len()),
        token_logprobs: Vec::with_capacity(prompt_token_ids.len()),
        top_logprobs: Vec::with_capacity(prompt_token_ids.len()),
        text_offset: Vec::with_capacity(prompt_token_ids.len()),
    };
    let mut text_offset = 0;
    for (index, &token_id) in prompt_token_ids.iter().enumerate() {
        if special_tokens_mask.get(index) == Some(&true) {
            continue;
        }
        let token = if return_tokens_as_token_ids {
            format!("token_id:{token_id}")
        } else {
            tokenizer.decode(&[token_id], false).map_err(|error| {
                server_error!(
                    "failed to decode echoed prompt token {token_id}: {}",
                    error.to_report_string()
                )
            })?
        };
        logprobs.token_logprobs.push(None);
        logprobs.top_logprobs.push(None);
        logprobs.text_offset.push(text_offset);
        text_offset = text_offset.saturating_add(text_len(&token));
        logprobs.tokens.push(token);
    }
    Ok(logprobs)
}

fn usage_chunk(
    envelope: &Arc<StreamResponseEnvelope>,
    usage: Usage,
    metrics: Option<PerRequestMetrics>,
    system_fingerprint: Option<String>,
) -> CompletionStreamResponse {
    let mut chunk = CompletionStreamResponse::new(envelope);
    chunk.usage = Some(usage);
    chunk.metrics = metrics.map(Into::into);
    chunk.system_fingerprint = system_fingerprint;
    chunk
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::sync::Arc;

    use futures::{StreamExt as _, stream};
    use itertools::Itertools as _;
    use vllm_engine_core_client::protocol::output::{RequestSpecDecodeMetrics, StopReason};
    use vllm_llm::WeightVersionSpan;
    use vllm_text::{
        DecodedLogprobs, DecodedPositionLogprobs, DecodedPromptLogprobs, DecodedText,
        DecodedTextEvent, DecodedTokenLogprob, FinishReason, Finished, SampledDelta,
    };

    use vllm_text::tokenizer::DynTokenizer;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::{
        ApiError, ApiServerOptions, CompletionSseChunk, CompletionStreamResponse, ResponseOptions,
        StreamResponseEnvelope, collect_completion, completion_chunk_stream, final_chunk,
    };

    /// Byte-level tokenizer in which `9707` spells `Hello`.
    fn test_tokenizer() -> DynTokenizer {
        Arc::new(TestTokenizer::new().with_regular_token("Hello", 9707))
    }

    fn decoded_delta(
        text: impl Into<String>,
        token_ids: Vec<u32>,
        logprobs: Option<DecodedLogprobs>,
        finished: Option<Finished>,
    ) -> DecodedTextEvent {
        DecodedTextEvent::TextDelta {
            decoded: DecodedText::unattributed(text),
            sampled: SampledDelta {
                timestamp: finished.as_ref().map_or(0.0, |value| value.timestamps.last_token_ts),
                token_ids,
                logprobs,
                sampling_mask: None,
            },
            finished: finished.map(Box::new),
        }
    }

    fn stream_envelope() -> Arc<StreamResponseEnvelope> {
        Arc::new(StreamResponseEnvelope::new(
            "cmpl-1".to_string(),
            "text_completion",
            1,
            "model".to_string(),
        ))
    }

    fn chunk_response(chunk: &CompletionSseChunk) -> &CompletionStreamResponse {
        match chunk {
            CompletionSseChunk::Chunk(response) | CompletionSseChunk::Usage(response) => response,
        }
    }

    #[test]
    fn final_chunk_maps_stop_finish_reason() {
        let chunk = final_chunk(&stream_envelope(), FinishReason::stop_eos(), None, None)
            .expect("finish reason valid");
        assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(chunk.choices[0].text, "");
    }

    #[test]
    fn final_chunk_maps_length_finish_reason() {
        let chunk = final_chunk(&stream_envelope(), FinishReason::Length, None, None)
            .expect("finish reason valid");
        assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("length"));
    }

    #[test]
    fn final_chunk_maps_abort_finish_reason() {
        let chunk = final_chunk(&stream_envelope(), FinishReason::Abort, None, None)
            .expect("finish reason valid");
        assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("abort"));
    }

    #[test]
    fn final_chunk_rejects_error_finish_reason() {
        final_chunk(&stream_envelope(), FinishReason::Error(None), None, None).unwrap_err();
    }

    #[tokio::test]
    async fn collected_completion_combines_timing_and_spec_decode_metrics() {
        let make_stream = |spec_decode_metrics| {
            stream::iter(vec![
                Ok(DecodedTextEvent::Start {
                    prompt_token_ids: vec![1].into(),
                    prompt_cache_usage: Default::default(),
                    prompt_logprobs: None,
                    prompt_token_id_logprobs: None,
                }),
                Ok(decoded_delta(
                    "hi",
                    vec![2],
                    None,
                    Some(Finished {
                        usage: vllm_llm::TokenUsage {
                            prompt_token_count: 1,
                            output_token_count: 1,
                            prompt_cache_usage: Default::default(),
                        },
                        finish_reason: FinishReason::stop_eos(),
                        kv_transfer_params: None,
                        ec_transfer_params: None,
                        spec_decode_metrics,
                        timestamps: vllm_llm::RequestTimestamps {
                            queued_ts: 10.0,
                            scheduled_ts: 10.2,
                            first_token_ts: 10.5,
                            last_token_ts: 10.5,
                        },
                        weight_versions: None,
                        routed_experts: None,
                        aux_objects: None,
                    }),
                )),
            ])
        };

        for enabled in [false, true] {
            let response = collect_completion(
                make_stream(None),
                None,
                test_tokenizer(),
                "cmpl-1".into(),
                "model".into(),
                1,
                None,
                ApiServerOptions {
                    enable_per_request_metrics: enabled,
                    ..Default::default()
                },
                ResponseOptions::default(),
            )
            .await
            .expect("completion response");
            let json = serde_json::to_value(response).expect("serializable response");
            if enabled {
                assert!(
                    (json["metrics"]["time_to_first_token_ms"].as_f64().unwrap() - 300.0).abs()
                        < 1e-9
                );
                assert_eq!(json["metrics"]["mean_itl_ms"], serde_json::Value::Null);
            } else {
                assert_eq!(json["metrics"], serde_json::Value::Null);
            }
        }

        let response = collect_completion(
            make_stream(Some(RequestSpecDecodeMetrics {
                num_spec_tokens: 3,
                histogram: vec![0, 1, 1, 0],
                num_draft_tokens: 6,
                ..Default::default()
            })),
            None,
            test_tokenizer(),
            "cmpl-1".into(),
            "model".into(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions::default(),
        )
        .await
        .expect("completion response");
        let json = serde_json::to_value(response).expect("serializable response");
        assert_eq!(
            json["metrics"]["time_to_first_token_ms"],
            serde_json::Value::Null
        );
        assert_eq!(
            json["metrics"]["speculative_decoding"]["num_draft_tokens"],
            6
        );
    }

    #[tokio::test]
    async fn completion_chunk_stream_maps_streaming_logprobs() {
        let mut outputs = vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![1, 2, 3, 4, 5].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                "h",
                vec![b'h' as u32],
                Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![
                            DecodedTokenLogprob::from_text(0, "h", -0.1, 1),
                            DecodedTokenLogprob::from_text(0, "H", -0.2, 1),
                        ],
                    }],
                }),
                None,
            )),
            Ok(decoded_delta(
                "",
                vec![b'!' as u32],
                Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![
                            DecodedTokenLogprob::from_text(0, "!", -0.3, 1),
                            DecodedTokenLogprob::from_text(0, "?", -0.4, 1),
                        ],
                    }],
                }),
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 5,
                        output_token_count: 2,
                        prompt_cache_usage: vllm_llm::PromptCacheUsage {
                            cached_token_count: 3,
                            cache_creation_token_count: 0,
                        },
                    },
                    finish_reason: FinishReason::Repetition(Some(StopReason::Text(
                        "repetition_detected".to_string(),
                    ))),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    spec_decode_metrics: Some(RequestSpecDecodeMetrics {
                        num_spec_tokens: 3,
                        histogram: vec![0, 1, 1, 0],
                        num_draft_tokens: 6,
                        ..Default::default()
                    }),
                    timestamps: vllm_llm::RequestTimestamps {
                        queued_ts: 10.0,
                        scheduled_ts: 10.2,
                        first_token_ts: 10.5,
                        last_token_ts: 11.0,
                    },
                    weight_versions: None,
                    routed_experts: None,
                    aux_objects: None,
                }),
            )),
        ];
        // Decoding can release text later than the first generated token.
        if let Ok(DecodedTextEvent::TextDelta { sampled, .. }) = &mut outputs[1] {
            sampled.timestamp = 10.75;
        }
        let stream = stream::iter(outputs);

        let chunks = completion_chunk_stream(
            stream,
            None,
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions {
                enable_prompt_tokens_details: true,
                enable_per_request_metrics: true,
                ..Default::default()
            },
            ResponseOptions {
                include_usage: true,
                requested_logprobs: Some(1),
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await;

        let chunks: Vec<_> = chunks.into_iter().try_collect().expect("stream should succeed");

        assert!(chunks.windows(2).all(|pair| {
            Arc::ptr_eq(
                &chunk_response(&pair[0]).envelope,
                &chunk_response(&pair[1]).envelope,
            )
        }));

        match &chunks[0] {
            CompletionSseChunk::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].text, "h");
                assert_eq!(
                    chunk.choices[0].logprobs.as_ref().expect("logprobs").tokens,
                    vec!["h".to_string()]
                );
                assert_eq!(
                    chunk.choices[0].logprobs.as_ref().expect("logprobs").text_offset,
                    vec![0]
                );
            }
            CompletionSseChunk::Usage(_) => panic!("expected regular chunk"),
        }

        match &chunks[1] {
            CompletionSseChunk::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].text, "");
                assert_eq!(
                    chunk.choices[0].logprobs.as_ref().expect("logprobs").tokens,
                    vec!["!".to_string()]
                );
                assert_eq!(
                    chunk.choices[0].logprobs.as_ref().expect("logprobs").text_offset,
                    vec![1]
                );
            }
            CompletionSseChunk::Usage(_) => panic!("expected regular chunk"),
        }

        match &chunks[2] {
            CompletionSseChunk::Chunk(chunk) => {
                assert_eq!(
                    chunk.choices[0].finish_reason.as_deref(),
                    Some("repetition")
                );
                assert_eq!(
                    chunk.choices[0].stop_reason,
                    Some(serde_json::json!("repetition_detected"))
                );
            }
            CompletionSseChunk::Usage(_) => panic!("expected regular chunk"),
        }

        match &chunks[3] {
            CompletionSseChunk::Usage(chunk) => {
                assert!(chunks[..3].iter().all(|chunk| chunk_response(chunk).metrics.is_none()));
                let metrics = chunk.metrics.as_ref().expect("per-request metrics");
                assert!((metrics.time_to_first_content_token_ms.unwrap() - 550.0).abs() < 1e-9);
                assert!((metrics.queue_time_ms.unwrap() - 200.0).abs() < 1e-9);
                assert!((metrics.tokens_per_second.unwrap() - 2.5).abs() < 1e-9);
                assert_eq!(
                    metrics
                        .speculative_decoding
                        .as_ref()
                        .expect("speculative decoding metrics")
                        .num_draft_tokens,
                    6
                );
                assert_eq!(
                    chunk
                        .usage
                        .as_ref()
                        .expect("usage")
                        .prompt_tokens_details
                        .as_ref()
                        .map(|details| details.cached_tokens),
                    Some(3)
                );
            }
            CompletionSseChunk::Chunk(_) => panic!("expected usage chunk"),
        }
    }

    /// Streamed `text_offset` follows the reported tokens, not the streamed text, which lags
    /// them while the detokenizer holds text back. Ported from Python's
    /// `test_stream_text_offset_matches_non_stream_with_stop_holdback`.
    #[tokio::test]
    async fn completion_chunk_stream_advances_text_offset_by_reported_tokens() {
        fn single_token_logprobs(token: &str) -> DecodedLogprobs {
            DecodedLogprobs {
                positions: vec![DecodedPositionLogprobs {
                    entries: vec![DecodedTokenLogprob::from_text(0, token, -1.0, 1)],
                }],
            }
        }

        let cases = [
            // One character held back for the stop string `"\n\n"` until the request finishes.
            (
                vec![("abc", "ab"), (" de", "c d"), ("!", "e!")],
                vec![0, 3, 6],
            ),
            // A two-byte character split across two tokens: the first token streams no text.
            (
                vec![("\u{fffd}", ""), ("\u{fffd}", "é"), ("x", "x")],
                vec![0, 1, 2],
            ),
        ];

        for (deltas, expected_offsets) in cases {
            let last = deltas.len() - 1;
            let events = std::iter::once(Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![9].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }))
            .chain(deltas.iter().enumerate().map(|(i, (token, text))| {
                Ok(decoded_delta(
                    *text,
                    vec![i as u32],
                    Some(single_token_logprobs(token)),
                    (i == last).then(|| Finished {
                        usage: vllm_llm::TokenUsage::default(),
                        finish_reason: FinishReason::Stop(None),
                        kv_transfer_params: None,
                        ec_transfer_params: None,
                        spec_decode_metrics: None,
                        weight_versions: None,
                        routed_experts: None,
                        aux_objects: None,
                        timestamps: vllm_llm::RequestTimestamps::default(),
                    }),
                ))
            }))
            .collect::<Vec<_>>();

            let chunks = completion_chunk_stream(
                stream::iter(events),
                None,
                test_tokenizer(),
                "cmpl-1".to_string(),
                "model".to_string(),
                1,
                None,
                ApiServerOptions::default(),
                ResponseOptions {
                    requested_logprobs: Some(0),
                    ..Default::default()
                },
            )
            .collect::<Vec<_>>()
            .await;
            let chunks: Vec<_> = chunks.into_iter().try_collect().expect("stream should succeed");

            let offsets = chunks
                .iter()
                .filter_map(|chunk| chunk_response(chunk).choices[0].logprobs.as_ref())
                .flat_map(|logprobs| logprobs.text_offset.clone())
                .collect::<Vec<_>>();
            assert_eq!(offsets, expected_offsets, "deltas: {deltas:?}");
        }
    }

    #[tokio::test]
    async fn completion_stream_puts_kv_transfer_params_on_finish_chunk_only() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![1, 2].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta("a", vec![7], None, None)),
            Ok(decoded_delta(
                "b",
                vec![8],
                None,
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 2,
                        output_token_count: 2,
                        prompt_cache_usage: Default::default(),
                    },
                    finish_reason: FinishReason::Length,
                    kv_transfer_params: Some(Box::new(
                        serde_json::json!({"remote_block_ids": [1, 2]}),
                    )),
                    ec_transfer_params: None,
                    spec_decode_metrics: None,
                    weight_versions: None,
                    routed_experts: None,
                    aux_objects: None,
                    timestamps: Default::default(),
                }),
            )),
        ]);

        let chunks = completion_chunk_stream(
            stream,
            None,
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                include_usage: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await;

        let chunks: Vec<_> = chunks.into_iter().try_collect().expect("stream should succeed");
        let payloads: Vec<_> = chunks
            .iter()
            .map(|chunk| serde_json::to_value(chunk).expect("chunk should serialize"))
            .collect();

        // Two text deltas, finish, usage.
        assert_eq!(payloads.len(), 4);
        assert_eq!(
            payloads[2]["choices"][0]["finish_reason"],
            serde_json::json!("length")
        );
        assert_eq!(
            payloads[2]["kv_transfer_params"],
            serde_json::json!({"remote_block_ids": [1, 2]})
        );
        for index in [0, 1, 3] {
            assert!(payloads[index].get("kv_transfer_params").is_none());
        }
    }

    #[tokio::test]
    async fn completion_stream_serializes_requested_token_ids_on_every_choice() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![1, 2].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                "ok",
                vec![7, 8],
                None,
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 2,
                        output_token_count: 2,
                        prompt_cache_usage: Default::default(),
                    },
                    finish_reason: FinishReason::Length,
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    spec_decode_metrics: None,
                    weight_versions: None,
                    routed_experts: None,
                    aux_objects: None,
                    timestamps: Default::default(),
                }),
            )),
        ]);

        let chunks = completion_chunk_stream(
            stream,
            None,
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                return_token_ids: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await;

        let chunks: Vec<_> = chunks.into_iter().try_collect().expect("stream should succeed");
        let payloads: Vec<_> = chunks
            .iter()
            .map(|chunk| serde_json::to_value(chunk).expect("chunk should serialize"))
            .collect();

        assert_eq!(payloads.len(), 3);
        assert_eq!(
            payloads[0]["choices"][0]["prompt_token_ids"],
            serde_json::json!([1, 2])
        );
        assert_eq!(
            payloads[0]["choices"][0]["token_ids"],
            serde_json::json!([])
        );
        assert_eq!(
            payloads[1]["choices"][0]["token_ids"],
            serde_json::json!([7, 8])
        );
        assert_eq!(
            payloads[2]["choices"][0]["token_ids"],
            serde_json::json!([])
        );
    }

    #[tokio::test]
    async fn collect_completion_hides_internal_prompt_only_token() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![1, 2].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                " leaked",
                vec![3],
                None,
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 2,
                        output_token_count: 1,
                        prompt_cache_usage: Default::default(),
                    },
                    finish_reason: FinishReason::Length,
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    spec_decode_metrics: None,
                    // The engine labels its internal sample too.
                    weight_versions: Some(vec![WeightVersionSpan {
                        version: "v1".into(),
                        start: 0,
                        end: 1,
                    }]),
                    routed_experts: None,
                    aux_objects: None,
                    timestamps: Default::default(),
                }),
            )),
        ]);

        let response = super::collect_completion(
            stream,
            Some("hello".into()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                prompt_only: true,
                return_token_ids: true,
                return_weight_versions: true,
                ..Default::default()
            },
        )
        .await
        .expect("collect completion");

        assert_eq!(response.choices[0].text, "hello");
        assert_eq!(response.choices[0].token_ids.as_deref(), Some(&[][..]));
        assert_eq!(response.choices[0].weight_versions, Some(vec![]));
        assert_eq!(
            response.choices[0].prompt_token_ids.as_deref(),
            Some(&[1, 2][..])
        );
        let usage = response.usage.expect("usage");
        assert_eq!(usage.prompt_tokens, 2);
        assert_eq!(usage.completion_tokens, Some(0));
        assert_eq!(usage.total_tokens, 2);
    }

    #[tokio::test]
    async fn collect_completion_maps_prompt_logprobs_for_single_token_prompt() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![9707].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                " leaked",
                vec![3],
                None,
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 1,
                        output_token_count: 1,
                        prompt_cache_usage: Default::default(),
                    },
                    finish_reason: FinishReason::Length,
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    spec_decode_metrics: None,
                    weight_versions: None,
                    routed_experts: None,
                    aux_objects: None,
                    timestamps: Default::default(),
                }),
            )),
        ]);

        let response = super::collect_completion(
            stream,
            Some("Hello".into()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                prompt_only: true,
                requested_logprobs: Some(1),
                include_prompt_logprobs: true,
                ..Default::default()
            },
        )
        .await
        .expect("collect completion");

        let choice = &response.choices[0];
        assert_eq!(choice.text, "Hello");
        assert_eq!(choice.prompt_logprobs, Some(vec![None]));
        let logprobs = choice.logprobs.as_ref().expect("logprobs");
        assert_eq!(logprobs.tokens, vec!["Hello".to_string()]);
        assert_eq!(logprobs.token_logprobs, vec![None]);
        assert_eq!(logprobs.top_logprobs, vec![None]);
        assert_eq!(logprobs.text_offset, vec![0]);
        let usage = response.usage.expect("usage");
        assert_eq!(usage.prompt_tokens, 1);
        assert_eq!(usage.completion_tokens, Some(0));
        assert_eq!(usage.total_tokens, 1);
    }

    #[tokio::test]
    async fn completion_chunk_stream_hides_internal_prompt_only_token() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![1, 2].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                " leaked",
                vec![3],
                None,
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 2,
                        output_token_count: 1,
                        prompt_cache_usage: Default::default(),
                    },
                    finish_reason: FinishReason::Length,
                    kv_transfer_params: Some(Box::new(
                        serde_json::json!({"remote_block_ids": [1, 2]}),
                    )),
                    ec_transfer_params: None,
                    spec_decode_metrics: None,
                    // The engine labels its internal sample too.
                    weight_versions: Some(vec![WeightVersionSpan {
                        version: "v1".into(),
                        start: 0,
                        end: 1,
                    }]),
                    routed_experts: None,
                    aux_objects: None,
                    timestamps: vllm_llm::RequestTimestamps {
                        queued_ts: 10.0,
                        scheduled_ts: 10.2,
                        first_token_ts: 10.5,
                        last_token_ts: 10.5,
                    },
                }),
            )),
        ]);

        let chunks = completion_chunk_stream(
            stream,
            Some("hello".into()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions {
                enable_per_request_metrics: true,
                ..Default::default()
            },
            ResponseOptions {
                include_usage: true,
                include_continuous_usage: true,
                prompt_only: true,
                return_token_ids: true,
                return_weight_versions: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await;

        let chunks: Vec<_> = chunks.into_iter().try_collect().expect("stream should succeed");
        assert_eq!(chunks.len(), 3);

        match &chunks[0] {
            CompletionSseChunk::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].text, "hello");
                assert_eq!(
                    chunk.choices[0].prompt_token_ids.as_deref(),
                    Some(&[1, 2][..])
                );
            }
            CompletionSseChunk::Usage(_) => panic!("expected prompt chunk"),
        }
        match &chunks[1] {
            CompletionSseChunk::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].text, "");
                assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("length"));
                assert_eq!(chunk.choices[0].token_ids.as_deref(), Some(&[][..]));
                assert_eq!(chunk.choices[0].weight_versions, Some(vec![]));
                assert_eq!(
                    chunk.kv_transfer_params,
                    Some(serde_json::json!({"remote_block_ids": [1, 2]}))
                );
                let usage = chunk.usage.as_ref().expect("continuous usage");
                assert_eq!(usage.completion_tokens, Some(0));
                assert_eq!(usage.total_tokens, 2);
            }
            CompletionSseChunk::Usage(_) => panic!("expected final chunk"),
        }
        match &chunks[2] {
            CompletionSseChunk::Usage(chunk) => {
                let usage = chunk.usage.as_ref().expect("usage");
                let metrics = chunk.metrics.as_ref().expect("metrics");
                assert!(metrics.time_to_first_token_ms.is_some());
                assert_eq!(metrics.time_to_first_content_token_ms, None);
                assert_eq!(metrics.tokens_per_second, Some(0.0));
                assert_eq!(usage.prompt_tokens, 2);
                assert_eq!(usage.completion_tokens, Some(0));
                assert_eq!(usage.total_tokens, 2);
            }
            CompletionSseChunk::Chunk(_) => panic!("expected usage chunk"),
        }
    }

    #[tokio::test]
    async fn completion_chunk_stream_maps_prompt_logprobs_for_single_token_prompt() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![9707].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                " leaked",
                vec![3],
                None,
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 1,
                        output_token_count: 1,
                        prompt_cache_usage: Default::default(),
                    },
                    finish_reason: FinishReason::Length,
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    spec_decode_metrics: None,
                    weight_versions: None,
                    routed_experts: None,
                    aux_objects: None,
                    timestamps: Default::default(),
                }),
            )),
        ]);

        let chunks = completion_chunk_stream(
            stream,
            Some("Hello".into()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                prompt_only: true,
                requested_logprobs: Some(1),
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await;

        let chunks: Vec<_> = chunks.into_iter().try_collect().expect("stream should succeed");
        assert_eq!(chunks.len(), 2);

        match &chunks[0] {
            CompletionSseChunk::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].text, "Hello");
                let logprobs = chunk.choices[0].logprobs.as_ref().expect("logprobs");
                assert_eq!(logprobs.tokens, vec!["Hello".to_string()]);
                assert_eq!(logprobs.token_logprobs, vec![None]);
                assert_eq!(logprobs.top_logprobs, vec![None]);
                assert_eq!(logprobs.text_offset, vec![0]);
            }
            CompletionSseChunk::Usage(_) => panic!("expected prompt chunk"),
        }
        match &chunks[1] {
            CompletionSseChunk::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].text, "");
                assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("length"));
            }
            CompletionSseChunk::Usage(_) => panic!("expected final chunk"),
        }
    }

    /// The terminal event of a request the engine finished without generating,
    /// like an abort during prefill.
    fn finished_without_output(prompt_token_count: usize, finish_reason: FinishReason) -> Finished {
        Finished {
            usage: vllm_llm::TokenUsage {
                prompt_token_count,
                output_token_count: 0,
                prompt_cache_usage: Default::default(),
            },
            finish_reason,
            kv_transfer_params: None,
            ec_transfer_params: None,
            spec_decode_metrics: None,
            weight_versions: None,
            routed_experts: None,
            aux_objects: None,
            timestamps: Default::default(),
        }
    }

    /// Metaspace decodes the first visible token as " a" after BOS, but as
    /// "a" when the tokenizer-inserted BOS is left out of the echo.
    #[test]
    fn truncated_echo_measures_offsets_in_visible_text() {
        let prompt = super::PromptEcho {
            text: "ab".into(),
            special_tokens_mask: vec![true, false, false],
            truncated: true,
        };
        let scores = DecodedPromptLogprobs {
            first_token_id: 256,
            first_token: "<bos>".into(),
            detokenized: true,
            scored_positions: [(97, " a"), (98, "b")]
                .into_iter()
                .map(|(id, piece)| DecodedPositionLogprobs {
                    entries: vec![DecodedTokenLogprob::from_text(id, piece, -0.5, 1)],
                })
                .collect(),
        };

        let (logprobs, end) = super::echoed_prompt_logprobs_to_openai(
            &prompt,
            Some(&scores),
            &[256, 97, 98],
            test_tokenizer().as_ref(),
            false,
            false,
        )
        .unwrap();

        assert_eq!(logprobs.tokens, [" a", "b"]);
        assert_eq!(logprobs.token_logprobs, [Some(-0.5); 2]);
        assert_eq!(logprobs.text_offset, [0, 1]);
        assert_eq!(end, 2);
    }

    /// The prompt ends partway through a UTF-8 character. Its decoded
    /// text includes a replacement character that the last score lacks.
    #[test]
    fn truncated_echo_counts_incomplete_utf8_at_the_prompt_boundary() {
        let scores = DecodedPromptLogprobs {
            first_token_id: 97,
            first_token: "a".into(),
            detokenized: true,
            scored_positions: vec![DecodedPositionLogprobs {
                entries: vec![DecodedTokenLogprob::from_text(0xe4, "", -0.5, 1)],
            }],
        };
        let (logprobs, end) = super::echoed_prompt_logprobs_to_openai(
            &"a\u{fffd}".into(),
            Some(&scores),
            &[97, 0xe4],
            test_tokenizer().as_ref(),
            false,
            false,
        )
        .unwrap();

        assert_eq!(logprobs.text_offset, [0, 1]);
        assert_eq!(end, 2);
    }

    /// A request aborted before its prefill finished gets no prompt logprobs.
    /// Like Python, the echoed prompt still has one entry per token, each with
    /// a `null` logprob and its own decoding.
    #[tokio::test]
    async fn collect_completion_pads_echoed_prompt_logprobs_of_request_aborted_mid_prefill() {
        let prompt = "Hi!";
        let prompt_token_ids: Vec<u32> = prompt.bytes().map(u32::from).collect();
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: prompt_token_ids.clone().into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                "",
                vec![],
                None,
                Some(finished_without_output(
                    prompt_token_ids.len(),
                    FinishReason::Abort,
                )),
            )),
        ]);

        let response = collect_completion(
            stream,
            Some(prompt.into()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            // Echo asks the engine for prompt logprobs, so the response
            // reports them too.
            ResponseOptions {
                requested_logprobs: Some(0),
                include_prompt_logprobs: true,
                ..Default::default()
            },
        )
        .await
        .expect("collect completion");

        let choice = &response.choices[0];
        assert_eq!(choice.finish_reason.as_deref(), Some("abort"));
        assert_eq!(choice.prompt_logprobs, Some(vec![None]));
        assert_eq!(choice.text, prompt);
        let logprobs = choice.logprobs.as_ref().expect("logprobs");
        assert_eq!(logprobs.tokens, ["H", "i", "!"]);
        assert_eq!(logprobs.token_logprobs, [None, None, None]);
        assert_eq!(logprobs.top_logprobs, [None, None, None]);
        assert_eq!(logprobs.text_offset, [0, 1, 2]);
    }

    #[tokio::test]
    async fn completion_chunk_stream_pads_echoed_prompt_logprobs_of_request_aborted_mid_prefill() {
        let prompt_token_ids = [9, 1, 2, 3];
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: prompt_token_ids.into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                "",
                vec![],
                None,
                Some(finished_without_output(
                    prompt_token_ids.len(),
                    FinishReason::Abort,
                )),
            )),
        ]);

        let chunks = completion_chunk_stream(
            stream,
            Some("Hi".into()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                requested_logprobs: Some(0),
                return_tokens_as_token_ids: Some(true),
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await;

        let chunks: Vec<_> = chunks.into_iter().try_collect().expect("stream should succeed");
        let chunks: Vec<_> = chunks
            .iter()
            .map(|chunk| match chunk {
                CompletionSseChunk::Chunk(chunk) => &chunk.choices[0],
                CompletionSseChunk::Usage(_) => panic!("usage was not requested"),
            })
            .collect();
        let (prompt, last) = (chunks[0], chunks[chunks.len() - 1]);
        assert_eq!(prompt.text, "Hi");
        let logprobs = prompt.logprobs.as_ref().expect("logprobs");
        assert_eq!(
            logprobs.tokens,
            ["token_id:9", "token_id:1", "token_id:2", "token_id:3"]
        );
        assert_eq!(logprobs.token_logprobs, [None; 4]);
        assert_eq!(last.finish_reason.as_deref(), Some("abort"));
    }

    /// A one-token prompt has no position to score, so the engine sends no
    /// prompt logprobs even when the request completes normally.
    #[tokio::test]
    async fn collect_completion_echo_return_token_ids_leaves_single_token_prompt_out_of_logprobs() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![9707].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                "!",
                vec![b'!'.into()],
                Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob::from_text(b'!'.into(), "!", -0.5, 1)],
                    }],
                }),
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 1,
                        output_token_count: 1,
                        prompt_cache_usage: Default::default(),
                    },
                    ..finished_without_output(1, FinishReason::Length)
                }),
            )),
        ]);

        let response = collect_completion(
            stream,
            Some(Default::default()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                requested_logprobs: Some(0),
                return_token_ids: true,
                ..Default::default()
            },
        )
        .await
        .expect("collect completion");

        let choice = &response.choices[0];
        assert_eq!(choice.text, "!");
        let logprobs = choice.logprobs.as_ref().expect("logprobs");
        assert_eq!(logprobs.tokens, ["!"]);
        assert_eq!(logprobs.token_logprobs, [Some(-0.5)]);
        assert_eq!(logprobs.text_offset, [0]);
    }

    /// Streaming echo with `return_token_ids`: the prompt chunk carries no text
    /// and an empty logprobs entry, though the engine scored the prompt, and the
    /// generated tokens' offsets start at 0, like Python.
    #[tokio::test]
    async fn completion_chunk_stream_echo_return_token_ids_leaves_prompt_out_of_logprobs() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![b'H'.into(), b'i'.into()].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: Some(DecodedPromptLogprobs {
                    first_token_id: b'H'.into(),
                    first_token: "H".to_string(),
                    detokenized: true,
                    scored_positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob::from_text(b'i'.into(), "i", -1.0, 1)],
                    }],
                }),
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                "!",
                vec![b'!'.into()],
                Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob::from_text(b'!'.into(), "!", -0.5, 1)],
                    }],
                }),
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 2,
                        output_token_count: 1,
                        prompt_cache_usage: Default::default(),
                    },
                    ..finished_without_output(2, FinishReason::Length)
                }),
            )),
        ]);

        let chunks = completion_chunk_stream(
            stream,
            Some(Default::default()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                requested_logprobs: Some(0),
                return_token_ids: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await;

        let chunks: Vec<_> = chunks.into_iter().try_collect().expect("stream should succeed");
        let payloads: Vec<_> = chunks
            .iter()
            .map(|chunk| serde_json::to_value(chunk).expect("chunk should serialize"))
            .collect();
        let prompt = &payloads[0]["choices"][0];
        assert_eq!(prompt["text"], "");
        assert_eq!(prompt["prompt_token_ids"], serde_json::json!([72, 105]));
        assert_eq!(
            prompt["logprobs"],
            serde_json::json!({"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []})
        );
        let generated = &payloads[1]["choices"][0];
        assert_eq!(generated["text"], "!");
        assert_eq!(generated["logprobs"]["tokens"], serde_json::json!(["!"]));
        assert_eq!(generated["logprobs"]["text_offset"], serde_json::json!([0]));
    }

    /// Non-streaming echo with `return_token_ids` keeps a scored prompt out of
    /// `logprobs`, and `prompt_logprobs` still carries its scores.
    #[tokio::test]
    async fn collect_completion_echo_return_token_ids_keeps_prompt_scores_in_prompt_logprobs() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![b'H'.into(), b'i'.into()].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: Some(DecodedPromptLogprobs {
                    first_token_id: b'H'.into(),
                    first_token: "H".to_string(),
                    detokenized: true,
                    scored_positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob::from_text(b'i'.into(), "i", -1.0, 1)],
                    }],
                }),
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                "!",
                vec![b'!'.into()],
                Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob::from_text(b'!'.into(), "!", -0.5, 1)],
                    }],
                }),
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 2,
                        output_token_count: 1,
                        prompt_cache_usage: Default::default(),
                    },
                    ..finished_without_output(2, FinishReason::Length)
                }),
            )),
        ]);

        let response = collect_completion(
            stream,
            Some(Default::default()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                requested_logprobs: Some(0),
                include_prompt_logprobs: true,
                return_token_ids: true,
                ..Default::default()
            },
        )
        .await
        .expect("collect completion");

        let choice = serde_json::to_value(&response.choices[0]).expect("choice should serialize");
        assert_eq!(choice["text"], "!");
        assert_eq!(choice["logprobs"]["tokens"], serde_json::json!(["!"]));
        assert_eq!(choice["logprobs"]["text_offset"], serde_json::json!([0]));
        assert_eq!(choice["prompt_logprobs"][0], serde_json::Value::Null);
        assert_eq!(choice["prompt_logprobs"][1]["105"]["logprob"], -1.0);
    }

    /// Prompt-only echo with `return_token_ids` generates nothing and echoes no
    /// text, so its logprobs are an empty entry, like Python's empty object.
    #[tokio::test]
    async fn collect_completion_prompt_only_return_token_ids_has_empty_logprobs() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![1, 2].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                " leaked",
                vec![3],
                None,
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 2,
                        output_token_count: 1,
                        prompt_cache_usage: Default::default(),
                    },
                    finish_reason: FinishReason::Length,
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    spec_decode_metrics: None,
                    weight_versions: None,
                    routed_experts: None,
                    aux_objects: None,
                    timestamps: Default::default(),
                }),
            )),
        ]);

        let response = super::collect_completion(
            stream,
            Some(Default::default()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                prompt_only: true,
                requested_logprobs: Some(0),
                return_token_ids: true,
                ..Default::default()
            },
        )
        .await
        .expect("collect completion");

        let choice = &response.choices[0];
        assert_eq!(choice.text, "");
        assert_eq!(choice.prompt_token_ids.as_deref(), Some(&[1, 2][..]));
        let logprobs = choice.logprobs.as_ref().expect("empty logprobs, not null");
        assert!(logprobs.tokens.is_empty());
        assert!(logprobs.text_offset.is_empty());
    }

    /// Generated tokens without their requested logprobs are an engine
    /// failure, echoed or not.
    #[tokio::test]
    async fn collect_completion_rejects_echoed_generated_tokens_without_logprobs() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![b'H'.into(), b'i'.into()].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: Some(DecodedPromptLogprobs {
                    first_token_id: b'H'.into(),
                    first_token: "H".to_string(),
                    detokenized: true,
                    scored_positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob::from_text(b'i'.into(), "i", -1.0, 1)],
                    }],
                }),
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                "!",
                vec![b'!'.into()],
                None,
                Some(finished_without_output(2, FinishReason::Length)),
            )),
        ]);

        let error = collect_completion(
            stream,
            Some("Hi".into()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                requested_logprobs: Some(0),
                ..Default::default()
            },
        )
        .await
        .expect_err("generated tokens without logprobs");
        assert_matches!(error, ApiError::ServerError { .. }, "{error:?}");
    }

    #[tokio::test]
    async fn completion_chunk_stream_ends_with_terminal_error_before_its_text() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![1, 2].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta("Hello", vec![3], None, None)),
            Ok(decoded_delta(
                " world",
                vec![4],
                None,
                Some(Finished {
                    usage: Default::default(),
                    finish_reason: FinishReason::Error(None),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    spec_decode_metrics: None,
                    weight_versions: None,
                    routed_experts: None,
                    aux_objects: None,
                    timestamps: Default::default(),
                }),
            )),
        ]);
        let chunks = completion_chunk_stream(
            stream,
            None,
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions::default(),
        )
        .collect::<Vec<_>>()
        .await;
        assert_eq!(chunks.len(), 2);
        match &chunks[0] {
            Ok(CompletionSseChunk::Chunk(chunk)) => assert_eq!(chunk.choices[0].text, "Hello"),
            other => panic!("expected the earlier text chunk, got {other:?}"),
        }
        assert_matches!(&chunks[1], Err(ApiError::ServerError { .. }));
    }

    #[tokio::test]
    async fn completion_chunk_stream_maps_prompt_only_logprobs() {
        let stream = stream::iter(vec![
            Ok(DecodedTextEvent::Start {
                prompt_token_ids: vec![1, 2].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: Some(DecodedPromptLogprobs {
                    first_token_id: 1,
                    first_token: "he".to_string(),
                    detokenized: true,
                    scored_positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob::from_text(2, "llo", -0.2, 1)],
                    }],
                }),
                prompt_token_id_logprobs: None,
            }),
            Ok(decoded_delta(
                " leaked",
                vec![3],
                None,
                Some(Finished {
                    usage: vllm_llm::TokenUsage {
                        prompt_token_count: 2,
                        output_token_count: 1,
                        prompt_cache_usage: Default::default(),
                    },
                    finish_reason: FinishReason::Length,
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    spec_decode_metrics: None,
                    weight_versions: None,
                    routed_experts: None,
                    aux_objects: None,
                    timestamps: Default::default(),
                }),
            )),
        ]);

        let chunks = completion_chunk_stream(
            stream,
            Some("hello".into()),
            test_tokenizer(),
            "cmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            ResponseOptions {
                prompt_only: true,
                requested_logprobs: Some(1),
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await;

        let chunks: Vec<_> = chunks.into_iter().try_collect().expect("stream should succeed");
        assert_eq!(chunks.len(), 2);

        match &chunks[0] {
            CompletionSseChunk::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].text, "hello");
                let logprobs = chunk.choices[0].logprobs.as_ref().expect("logprobs");
                assert_eq!(logprobs.tokens, vec!["he".to_string(), "llo".to_string()]);
                assert_eq!(
                    logprobs.token_logprobs,
                    vec![None, Some(f64::from(-0.2_f32))]
                );
                assert_eq!(logprobs.text_offset, vec![0, 2]);
            }
            CompletionSseChunk::Usage(_) => panic!("expected prompt chunk"),
        }
        match &chunks[1] {
            CompletionSseChunk::Chunk(chunk) => {
                assert_eq!(chunk.choices[0].text, "");
                assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("length"));
            }
            CompletionSseChunk::Usage(_) => panic!("expected final chunk"),
        }
    }
}
