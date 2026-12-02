// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

pub(crate) mod convert;
mod types;
mod validate;

use std::convert::Infallible;
use std::result::Result;
use std::sync::Arc;
use std::time::Instant;

use asynk_strim_attr::{TryYielder, try_stream};
use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use futures::{Stream, StreamExt as _, TryStreamExt as _, future, pin_mut};
use serde_json::Value;
use thiserror_ext::AsReport as _;
use tracing::{debug, error, info, trace};
use tracing_futures::Instrument as _;
use vllm_chat::{
    AssistantBlockKind, AssistantMessageExt as _, ChatEvent, ChatEventStream, ChatEventStreamTrait,
    ChatRequest, CollectedAssistantMessage, FinishReason,
};
use vllm_engine_core_client::protocol::output::StopReason;
use vllm_llm::WeightVersionSpan;
use vllm_text::TextOutputStreamExt as _;

use self::convert::{ResponseOptions, prepare_chat_request};
pub(crate) use self::types::ChatCompletionRequest;
use crate::config::{ApiServerOptions, OutputLogConfig};
use crate::error::{ApiError, bail_server_error, chat_submit_error, engine_error, server_error};
use crate::lora::LoraModelResolution;
use crate::routes::openai::chat_completions::types::{
    AssistantRole, ChatCompletionChoice, ChatCompletionMessage, ChatCompletionResponse,
    ChatCompletionStreamChoice, ChatCompletionStreamPrompt, ChatCompletionStreamResponse,
    ChatMessageDelta,
};
use crate::routes::openai::utils::choices::{ChoiceChunk, merge_choice_chunk_streams};
use crate::routes::openai::utils::logprobs::{
    decoded_logprobs_to_openai_chat, prompt_logprobs_to_maps,
};
use crate::routes::openai::utils::metrics::{PerRequestMetrics, ServerTiming};
use crate::routes::openai::utils::types::{
    ChatLogProbs, FunctionCallDelta, FunctionCallResponse, StreamResponseEnvelope, ToolCall,
    ToolCallDelta, Usage,
};
use crate::routes::openai::utils::usage::ContinuousUsage;
use crate::routes::openai::utils::validated_json::ValidatedJson;
use crate::routes::openai::utils::{validate_max_output_tokens, validate_n_limit};
use crate::routes::output_log::{LoggedOutput, chat_output_text};
use crate::state::AppState;
use crate::utils::{
    ResolvedRequestContext, ResolvedRequestId, resolve_request_context, sse_response,
    unix_timestamp,
};

pub(crate) fn lower_chat_request(
    request: ChatCompletionRequest,
    lora_resolution: &LoraModelResolution,
    ctx: ResolvedRequestContext,
) -> Result<ChatRequest, ApiError> {
    prepare_chat_request(request, lora_resolution, ctx).map(|prepared| prepared.chat_request)
}

/// Validate one chat completion request and proxy it into the shared
/// `vllm-chat` stack.
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ValidatedJson(body): ValidatedJson<ChatCompletionRequest>,
) -> Response {
    let started = Instant::now();
    let request_context = resolve_request_context(&headers, body.request_id.as_deref());
    let request_id = ResolvedRequestId(request_context.request_id.clone());
    let mut response = respond_chat_completions(state, started, request_context, body).await;
    response.extensions_mut().insert(request_id);
    response
}

/// Answer one chat completion request whose request ID is resolved.
async fn respond_chat_completions(
    state: Arc<AppState>,
    started: Instant,
    request_context: ResolvedRequestContext,
    body: ChatCompletionRequest,
) -> Response {
    let stream = body.stream;
    let requested_model = body.model.as_deref().filter(|model| !model.is_empty());
    let lora_resolution = state.resolve_model_with_loras(requested_model).await;

    let prepared = match prepare_chat_request(body, &lora_resolution, request_context) {
        Ok(prepared) => prepared,
        Err(error) => return error.into_response(),
    };
    if let Err(error) = validate_n_limit(prepared.n.get(), state.api_server_options.max_n_sequences)
    {
        return error.into_response();
    }
    if let Err(error) = validate_max_output_tokens(
        "max_completion_tokens",
        prepared.chat_request.sampling_params.max_tokens,
        state.llm().info().max_model_len,
    ) {
        return error.into_response();
    }
    let request_span = tracing::info_span!(
        "chat_completions",
        request_id = %prepared.request_id,
        engine_request_id = tracing::field::Empty,
    );

    let created = unix_timestamp();
    let api_server_options = state.api_server_options;
    if prepared.prefill_only {
        return match chat_prefill(&state, prepared, created, started).instrument(request_span).await
        {
            Ok(response) => Json(response).into_response(),
            Err(error) => error.into_response(),
        };
    }
    // Like Python, report reasoning-token details only when a reasoning parser
    // is configured to count them.
    let count_reasoning_tokens = state.chat.reasoning_parser_name().is_some();

    let n = prepared.n;
    let chat_streams = match state
        .chat
        .chat_n(prepared.chat_request, n)
        .instrument(request_span.clone())
        .await
    {
        Ok(streams) => streams,
        Err(error) => {
            return chat_submit_error("failed to submit chat request", error).into_response();
        }
    };
    let server_timing =
        (api_server_options.enable_per_request_metrics).then(|| ServerTiming::submitted(started));

    if stream {
        let chunk_streams = chat_streams
            .into_iter()
            .map(|mut chat_stream| {
                let prompt_text = chat_stream.take_prompt_text();
                chat_completion_chunk_stream(
                    chat_stream,
                    prompt_text,
                    prepared.request_id.clone(),
                    prepared.response_model.clone(),
                    created,
                    state.system_fingerprint.clone(),
                    api_server_options,
                    count_reasoning_tokens,
                    prepared.options.clone(),
                )
            })
            .collect();
        // Only the final usage chunk carries metrics.
        let chunks = merge_choice_chunk_streams(chunk_streams).map_ok(move |mut chunk| {
            if let (Some(timing), Some(metrics)) = (server_timing, chunk.metrics.as_mut()) {
                metrics.record_server_timing(timing);
            }
            chunk
        });
        let sse_stream = chat_completion_sse_stream(chunks).instrument(request_span);

        sse_response(sse_stream, api_server_options.sse_keep_alive_interval)
    } else {
        let responses = future::try_join_all(chat_streams.into_iter().map(|chat_stream| {
            collect_chat_completion(
                chat_stream,
                prepared.request_id.clone(),
                prepared.response_model.clone(),
                created,
                state.system_fingerprint.clone(),
                api_server_options,
                count_reasoning_tokens,
                prepared.options.clone(),
            )
        }))
        .instrument(request_span.clone())
        .await;
        match responses {
            Ok(responses) => {
                let mut response = merge_choice_responses(responses);
                if let (Some(timing), Some(metrics)) = (server_timing, response.metrics.as_mut()) {
                    metrics.record_server_timing(timing);
                }
                Json(response).into_response()
            }
            Err(error) => error.into_response(),
        }
    }
}

/// Cache the prompt of a zero-token chat completion and answer with an empty
/// assistant message, like the Mallow Python frontend's
/// `_create_chat_prefill`. A prefill aborted before it completes answers the
/// same way with `finish_reason: "abort"`, like an aborted chat completion.
async fn chat_prefill(
    state: &AppState,
    prepared: convert::PreparedRequest,
    created: u64,
    started: Instant,
) -> Result<ChatCompletionResponse, ApiError> {
    let convert::PreparedRequest {
        request_id,
        response_model,
        options,
        chat_request,
        ..
    } = prepared;
    let (stream, prompt_text) = state
        .chat
        .prefill(chat_request)
        .await
        .map_err(|error| chat_submit_error("failed to submit chat prefill", error))?;
    let server_timing = ServerTiming::submitted(started);
    let collected = stream.collect_output().await.map_err(|error| {
        server_error!("chat prefill stream failed: {}", error.to_report_string())
    })?;
    let finish_reason = match collected.finish_reason {
        FinishReason::Stop(_) if collected.token_ids.is_empty() => "length",
        FinishReason::Abort if collected.token_ids.is_empty() => "abort",
        _ => bail_server_error!("The engine did not complete a zero-output prefill."),
    };
    // Like Python, a prefill always reports its prompt-token details.
    let usage = Usage::from_token_usage(collected.usage, true, None);
    // Unlike Python, which reports no metrics for a prefill.
    let metrics = state.api_server_options.enable_per_request_metrics.then(|| {
        let mut metrics = PerRequestMetrics::from_prefill_timestamps(collected.timestamps);
        metrics.record_server_timing(server_timing);
        metrics
    });
    if state.api_server_options.enable_log_requests {
        info!(
            model = %response_model,
            prompt_tokens = usage.prompt_tokens,
            finish_reason,
            "chat prefill finished"
        );
    }
    Ok(ChatCompletionResponse {
        id: request_id,
        object: "chat.completion".to_string(),
        created,
        model: response_model,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatCompletionMessage {
                role: AssistantRole,
                content: Some(String::new()),
                refusal: None,
                annotations: None,
                audio: None,
                function_call: None,
                tool_calls: Vec::new(),
                reasoning: None,
            },
            logprobs: None,
            finish_reason: Some(finish_reason.to_string()),
            stop_reason: None,
            token_ids: options.return_token_ids.then(Vec::new),
            routed_experts: None,
            weight_versions: None,
        }],
        service_tier: None,
        usage: Some(usage),
        metrics,
        system_fingerprint: state.system_fingerprint.clone(),
        prompt_logprobs: None,
        prompt_token_ids: options.return_token_ids.then(|| collected.prompt_token_ids.to_vec()),
        prompt_text,
        kv_transfer_params: None,
        ec_transfer_params: None,
    })
}

/// Merge the responses of a request's choices, in index order, like Python's
/// non-streaming response for `n > 1`: the prompt-level fields come from the
/// first choice, usage adds up per [`Usage::add_choice`], and per-request
/// metrics, which describe a single sample, are reported only for `n = 1`.
fn merge_choice_responses(responses: Vec<ChatCompletionResponse>) -> ChatCompletionResponse {
    let mut responses = responses.into_iter();
    let mut merged = responses.next().expect("a request has at least one choice");
    for (index, response) in (1..).zip(responses) {
        merged.metrics = None;
        if let (Some(usage), Some(other)) = (&mut merged.usage, &response.usage) {
            usage.add_choice(other);
        }
        merged.choices.extend(response.choices.into_iter().map(|mut choice| {
            choice.index = index;
            choice
        }));
    }
    merged
}

impl ChoiceChunk for ChatCompletionStreamResponse {
    fn set_choice_index(&mut self, index: u32) {
        for choice in &mut self.choices {
            choice.index = index;
        }
    }

    fn final_usage_mut(&mut self) -> Option<&mut Usage> {
        // OpenAI's final usage chunk is the one chunk without choices.
        self.choices.is_empty().then_some(self.usage.as_mut()).flatten()
    }

    fn clear_metrics(&mut self) {
        self.metrics = None;
    }
}

async fn collect_chat_completion(
    stream: ChatEventStream,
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
    count_reasoning_tokens: bool,
    ResponseOptions {
        // Ignored: non-streaming responses always include usage.
        include_usage: _,
        // Ignored: non-streaming responses are collected before usage is attached.
        include_continuous_usage: _,
        requested_logprobs,
        output_top_logprobs,
        include_prompt_logprobs,
        include_reasoning,
        echo,
        return_token_ids,
        return_tokens_as_token_ids,
        return_weight_versions,
        is_named_tool_choice,
    }: ResponseOptions,
) -> Result<ChatCompletionResponse, ApiError> {
    let return_tokens_as_token_ids =
        return_tokens_as_token_ids.unwrap_or(default_return_tokens_as_token_ids);
    let collected = stream.collect_message().await.map_err(|error| {
        server_error!(
            "failed to collect chat completion response: {}",
            error.to_report_string()
        )
    })?;
    let CollectedAssistantMessage {
        message,
        prompt_token_ids,
        prompt_text,
        prompt_logprobs,
        logprobs,
        token_ids,
        usage,
        timestamps,
        spec_decode_metrics,
        finish_reason,
        kv_transfer_params,
        ec_transfer_params,
        weight_versions,
    } = collected;
    let stop_reason = finish_reason.as_stop_reason().map(stop_reason_to_json);
    let saw_tool_calls = message.tool_calls().next().is_some();
    let reasoning = message.reasoning();
    // Output logprobs and token IDs cover the complete generated token stream.
    // When reasoning is hidden, omit them rather than leaking hidden reasoning
    // tokens through per-token metadata.
    let include_output_metadata = include_reasoning || reasoning.is_none();
    let finish_reason =
        chat_finish_reason_to_openai(&finish_reason, saw_tool_calls && !is_named_tool_choice)?
            .to_string();
    let tool_calls = message
        .tool_calls()
        .map(|call| ToolCall {
            id: call.id.clone(),
            tool_type: "function".to_string(),
            function: FunctionCallResponse {
                name: call.name.clone(),
                arguments: Some(call.arguments.clone()),
            },
        })
        .collect::<Vec<_>>();
    let logprobs = if requested_logprobs && include_output_metadata {
        Some(decoded_logprobs_to_openai_chat(
            logprobs.as_ref().ok_or_else(|| {
                server_error!("chat response requested logprobs but generation returned none")
            })?,
            output_top_logprobs,
            return_tokens_as_token_ids,
        )?)
    } else {
        None
    };
    let prompt_logprobs = if include_prompt_logprobs {
        Some(prompt_logprobs_to_maps(
            prompt_logprobs.as_ref(),
            &prompt_token_ids,
        )?)
    } else {
        None
    };
    let metrics = PerRequestMetrics::from_request(
        enable_per_request_metrics,
        timestamps,
        usage.output_token_count,
        spec_decode_metrics,
    );
    let usage = Usage::from_token_usage(
        usage.engine,
        enable_prompt_tokens_details,
        count_reasoning_tokens.then_some(usage.reasoning_tokens),
    );

    if enable_log_requests {
        info!(
            model = %response_model,
            prompt_tokens = usage.prompt_tokens,
            output_tokens = usage.completion_tokens.unwrap_or(0),
            finish_reason = %finish_reason,
            "chat completion finished"
        );
    }

    let content = match &echo {
        Some(prefix) => Some(format!("{prefix}{}", message.text())),
        None => Some(message.text()).filter(|t| !t.is_empty()),
    };
    if log_outputs.logs_complete() {
        let output = chat_output_text(
            content.as_deref().unwrap_or_default(),
            tool_calls.iter().map(|call| {
                (
                    call.function.name.as_str(),
                    call.function.arguments.as_deref().unwrap_or_default(),
                )
            }),
        );
        if !output.is_empty() {
            log_outputs.log(
                LoggedOutput::Response,
                &output,
                Some(&token_ids),
                Some(&finish_reason),
            );
        }
    }

    Ok(ChatCompletionResponse {
        id: request_id,
        object: "chat.completion".to_string(),
        created,
        model: response_model,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatCompletionMessage {
                role: AssistantRole,
                content,
                refusal: None,
                annotations: None,
                audio: None,
                function_call: None,
                tool_calls,
                reasoning: if include_reasoning { reasoning } else { None },
            },
            logprobs,
            finish_reason: Some(finish_reason),
            stop_reason,
            token_ids: (return_token_ids && include_output_metadata).then_some(token_ids),
            routed_experts: None,
            weight_versions: weight_versions.filter(|_| return_weight_versions),
        }],
        service_tier: None,
        usage: Some(usage),
        metrics,
        system_fingerprint,
        prompt_logprobs,
        prompt_token_ids: return_token_ids.then(|| prompt_token_ids.to_vec()),
        prompt_text,
        kv_transfer_params,
        ec_transfer_params,
    })
}

/// Convert one internal chat event stream into OpenAI chat-completion chunks.
#[try_stream]
async fn chat_completion_chunk_stream(
    mut stream: impl ChatEventStreamTrait + Unpin,
    mut prompt_text: Option<String>,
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
    count_reasoning_tokens: bool,
    ResponseOptions {
        include_usage,
        include_continuous_usage,
        requested_logprobs,
        output_top_logprobs,
        // Ignored: chat streaming prompt logprobs are rejected for Python parity.
        include_prompt_logprobs: _,
        include_reasoning,
        echo,
        return_token_ids,
        return_tokens_as_token_ids,
        return_weight_versions,
        is_named_tool_choice,
    }: ResponseOptions,
    mut y: TryYielder<ChatCompletionStreamResponse, ApiError>,
) -> Result<(), ApiError> {
    let return_tokens_as_token_ids =
        return_tokens_as_token_ids.unwrap_or(default_return_tokens_as_token_ids);
    let envelope = Arc::new(StreamResponseEnvelope::new(
        request_id,
        "chat.completion.chunk",
        created,
        response_model,
    ));
    let mut saw_tool_calls = false;
    // `LogprobsDelta` is emitted after all chat events for one decoded update.
    // If that update contains hidden reasoning, including delimiter-only block
    // starts or ends, omit its token metadata as well as its visible delta.
    let mut inside_hidden_reasoning = false;
    let mut suppress_current_update_metadata = false;
    let mut continuous_usage = ContinuousUsage::new(count_reasoning_tokens);
    let mut delta_log = log_outputs.logs_deltas().then(|| StreamDeltaLog::new(log_outputs));

    /// Yield a chunk with optional continuous usage attached.
    macro_rules! yield_chunk {
        ($chunk:expr) => {{
            let mut chunk = $chunk;
            if include_continuous_usage {
                chunk.usage = Some(continuous_usage.to_usage());
            }
            y.yield_ok(chunk).await;
        }};
    }

    // If the client requested logprobs or token_ids, we need to buffer chunks until
    // we receive the separate `LogprobsDelta` event, so that we can emit one
    // combined chunk with both the semantic delta and its per-update metadata.
    // Continuous usage also buffers so the token count from `LogprobsDelta` can
    // be attached to the matching semantic chunk.
    let mut pending_chunk = (requested_logprobs || return_token_ids || include_continuous_usage)
        .then(PendingChatChunk::default);

    while let Some(next) = stream.next().await {
        match next {
            Ok(ChatEvent::Start {
                prompt_token_ids, ..
            }) => {
                continuous_usage.set_prompt_tokens(prompt_token_ids.len());
                let mut chunk = start_chunk(&envelope);
                chunk.prompt = Some(ChatCompletionStreamPrompt {
                    prompt_token_ids: return_token_ids.then(|| prompt_token_ids.to_vec()),
                    prompt_text: prompt_text.take(),
                });
                yield_chunk!(chunk);
                // When echo=true, emit the last assistant message content as a delta chunk.
                if let Some(echo_text) = &echo {
                    yield_chunk!(block_delta_chunk(
                        &envelope,
                        AssistantBlockKind::Text,
                        echo_text.clone(),
                    ));
                }
            }
            Ok(ChatEvent::BlockDelta {
                kind,
                delta,
                token_count,
                ..
            }) => {
                // The count is per-delta and follows the decoder clock; it is
                // fed even when the reasoning delta itself is hidden from the
                // client (`include_reasoning=false`).
                if matches!(kind, AssistantBlockKind::Reasoning)
                    && let Some(token_count) = token_count
                {
                    continuous_usage.add_reasoning_tokens(token_count);
                }
                let include_delta =
                    include_reasoning || !matches!(kind, AssistantBlockKind::Reasoning);
                if include_delta {
                    if let Some(delta_log) = delta_log.as_mut() {
                        delta_log.current.push_block_delta(kind, &delta);
                    }
                    if let Some(pending_chunk) = pending_chunk.as_mut() {
                        pending_chunk.push_block_delta(kind, delta);
                    } else {
                        yield_chunk!(block_delta_chunk(&envelope, kind, delta));
                    }
                } else {
                    suppress_current_update_metadata = true;
                }
            }
            Ok(ChatEvent::LogprobsDelta {
                logprobs,
                token_ids,
            }) => {
                let delta_token_count = token_ids.len();
                continuous_usage.add_output_tokens(delta_token_count);
                if let Some(delta_log) = delta_log.as_mut() {
                    delta_log.end_update(&token_ids);
                }
                let include_metadata =
                    !suppress_current_update_metadata && !inside_hidden_reasoning;
                suppress_current_update_metadata = false;
                let openai_logprobs = if include_metadata {
                    logprobs
                        .as_ref()
                        .map(|lp| {
                            decoded_logprobs_to_openai_chat(
                                lp,
                                output_top_logprobs,
                                return_tokens_as_token_ids,
                            )
                        })
                        .transpose()?
                } else {
                    None
                };
                let openai_token_ids = include_metadata
                    .then_some(token_ids)
                    .and_then(|token_ids| return_token_ids.then_some(token_ids))
                    .filter(|t| !t.is_empty());
                if let Some(pending_chunk) = pending_chunk.as_mut() {
                    pending_chunk.logprobs = openai_logprobs;
                    pending_chunk.token_ids = openai_token_ids;
                    if let Some(chunk) = pending_chunk.take_chunk(&envelope) {
                        yield_chunk!(chunk);
                    }
                } else if let Some(logprobs) = openai_logprobs {
                    yield_chunk!(logprobs_only_chunk(&envelope, logprobs));
                }
            }
            Ok(ChatEvent::BlockStart { kind, .. }) => {
                debug!(?kind, "starting new block");
                if !include_reasoning && matches!(kind, AssistantBlockKind::Reasoning) {
                    inside_hidden_reasoning = true;
                    suppress_current_update_metadata = true;
                }
            }
            Ok(ChatEvent::BlockEnd { .. }) => {
                debug!("ending current block");
                if inside_hidden_reasoning {
                    inside_hidden_reasoning = false;
                    suppress_current_update_metadata = true;
                }
            }
            Ok(ChatEvent::ToolCallStart { index, id, name }) => {
                let tool_index = index as u32;
                saw_tool_calls = true;
                debug!(
                    tool_call_id = %id,
                    tool_call_name = %name,
                    "starting new tool call"
                );
                if let Some(pending_chunk) = pending_chunk.as_mut() {
                    pending_chunk.push_tool_call_start(tool_index, id, name);
                } else {
                    yield_chunk!(tool_call_start_chunk(&envelope, tool_index, id, name));
                }
            }
            Ok(ChatEvent::ToolCallArgumentsDelta { index, delta }) => {
                if let Some(delta_log) = delta_log.as_mut() {
                    delta_log.current.tool_arguments.push_str(&delta);
                }
                let tool_index = index as u32;
                if let Some(pending_chunk) = pending_chunk.as_mut() {
                    pending_chunk.push_tool_call_arguments(tool_index, delta);
                } else {
                    yield_chunk!(tool_call_arguments_chunk(&envelope, tool_index, delta));
                }
            }
            Ok(ChatEvent::ToolCallEnd { .. }) => {
                debug!("ending current tool call");
            }
            Ok(ChatEvent::Done {
                message,
                usage: final_usage,
                timestamps,
                spec_decode_metrics,
                finish_reason,
                kv_transfer_params,
                weight_versions,
                ..
            }) => {
                if enable_log_requests {
                    info!(
                        stream = true,
                        model = %envelope.model(),
                        prompt_tokens = final_usage.prompt_token_count,
                        output_tokens = final_usage.output_token_count,
                        finish_reason = finish_reason.as_str(),
                        "chat completion finished"
                    );
                }

                continuous_usage.set_final_counts(
                    final_usage.prompt_token_count,
                    final_usage.output_token_count,
                );
                // Converge the running reasoning count onto the authoritative
                // terminal value.
                continuous_usage.set_reasoning_tokens(final_usage.reasoning_tokens);

                if let Some(pending_chunk) = pending_chunk.as_mut()
                    && let Some(chunk) = pending_chunk.take_chunk(&envelope)
                {
                    yield_chunk!(chunk);
                }

                match final_chunk(
                    &envelope,
                    finish_reason,
                    saw_tool_calls && !is_named_tool_choice,
                    kv_transfer_params.map(|value| *value),
                    weight_versions.filter(|_| return_weight_versions),
                ) {
                    Ok(mut chunk) => {
                        // Like Python, the last chunk carries the fingerprint:
                        // this one, or the usage chunk that follows.
                        if !include_usage {
                            chunk.system_fingerprint = system_fingerprint.clone();
                        }
                        let finish_reason = chunk.choices[0].finish_reason.as_deref();
                        if let Some(delta_log) = delta_log.as_mut() {
                            delta_log.finish(finish_reason);
                        }
                        if log_outputs.logs_complete() {
                            log_outputs.log(
                                LoggedOutput::StreamComplete,
                                &chat_output_text(
                                    &message.text(),
                                    message
                                        .tool_calls()
                                        .map(|call| (call.name.as_str(), call.arguments.as_str())),
                                ),
                                None,
                                finish_reason,
                            );
                        }
                        yield_chunk!(chunk)
                    }
                    Err(error) => {
                        error!(
                            error = %error.to_error_response().error.message,
                            "invalid terminal finish reason"
                        );
                        return Err(error);
                    }
                }

                if include_usage {
                    let metrics = PerRequestMetrics::from_request(
                        enable_per_request_metrics,
                        *timestamps,
                        final_usage.output_token_count,
                        spec_decode_metrics,
                    );
                    y.yield_ok(usage_chunk(
                        &envelope,
                        Usage::from_token_usage(
                            final_usage.engine,
                            enable_prompt_tokens_details,
                            count_reasoning_tokens.then_some(final_usage.reasoning_tokens),
                        ),
                        metrics,
                        system_fingerprint,
                    ))
                    .await;
                }

                return Ok(());
            }
            Err(error) => {
                error!(
                    error = %error.as_report(),
                    "chat stream failed"
                );
                bail_server_error!("{}", error.to_report_string());
            }
        }
    }
    Ok(())
}

fn usage_chunk(
    envelope: &Arc<StreamResponseEnvelope>,
    usage: Usage,
    metrics: Option<PerRequestMetrics>,
    system_fingerprint: Option<String>,
) -> ChatCompletionStreamResponse {
    let mut chunk = ChatCompletionStreamResponse::new(envelope);
    chunk.usage = Some(usage);
    chunk.metrics = metrics.map(Into::into);
    chunk.system_fingerprint = system_fingerprint;
    chunk
}

/// Visible output of one decoded chat update, logged as one delta line by
/// `--enable-log-outputs`.
#[derive(Debug, Default)]
struct UpdateOutput {
    content: String,
    reasoning: String,
    tool_arguments: String,
}

impl UpdateOutput {
    /// Record one visible text or reasoning block delta.
    fn push_block_delta(&mut self, kind: AssistantBlockKind, delta: &str) {
        match kind {
            AssistantBlockKind::Text => self.content.push_str(delta),
            AssistantBlockKind::Reasoning => self.reasoning.push_str(delta),
            AssistantBlockKind::ToolCall => {
                unreachable!("tool calls must flow through dedicated tool-call events")
            }
        }
    }

    /// Append output released after this update ended.
    fn append(&mut self, other: Self) {
        self.content.push_str(&other.content);
        self.reasoning.push_str(&other.reasoning);
        self.tool_arguments.push_str(&other.tool_arguments);
    }

    /// Describe the update like Python: content, `[reasoning: ...]` and
    /// `[tool_calls: <arguments>]` joined by spaces. `None` when nothing was
    /// visible.
    fn describe(&self) -> Option<String> {
        let mut parts = Vec::new();
        if !self.content.is_empty() {
            parts.push(self.content.clone());
        }
        if !self.reasoning.is_empty() {
            parts.push(format!("[reasoning: {}]", self.reasoning));
        }
        if !self.tool_arguments.is_empty() {
            parts.push(format!("[tool_calls: {}]", self.tool_arguments));
        }
        (!parts.is_empty()).then(|| parts.join(" "))
    }
}

/// Per-update delta logging of one chat stream (`--enable-log-deltas`).
///
/// Each update is held until the next one ends or the stream finishes, so the
/// last delta line carries the finish reason: `vllm-chat` emits `Done` after
/// the last update's `LogprobsDelta`, and a parser may release held-back output
/// in between, which belongs to that last update.
#[derive(Debug)]
struct StreamDeltaLog {
    /// Where the deltas are logged.
    log_outputs: OutputLogConfig,
    /// Output of the update in progress.
    current: UpdateOutput,
    /// The last ended update and its output token IDs.
    ended: Option<(UpdateOutput, Vec<u32>)>,
}

impl StreamDeltaLog {
    fn new(log_outputs: OutputLogConfig) -> Self {
        Self {
            log_outputs,
            current: UpdateOutput::default(),
            ended: None,
        }
    }

    /// End the update in progress, whose output token IDs are `token_ids`,
    /// and log the update before it.
    fn end_update(&mut self, token_ids: &[u32]) {
        if let Some((output, token_ids)) = self.ended.take()
            && let Some(delta) = output.describe()
        {
            self.log_outputs.log(LoggedOutput::StreamDelta, &delta, Some(&token_ids), None);
        }
        self.ended = Some((std::mem::take(&mut self.current), token_ids.to_vec()));
    }

    /// Log the held update, with the stream's finish reason when it finished.
    fn finish(&mut self, finish_reason: Option<&str>) {
        let (mut output, token_ids) = match self.ended.take() {
            Some((output, token_ids)) => (output, Some(token_ids)),
            None => (UpdateOutput::default(), None),
        };
        output.append(std::mem::take(&mut self.current));
        if let Some(delta) = output.describe() {
            self.log_outputs.log(
                LoggedOutput::StreamDelta,
                &delta,
                token_ids.as_deref(),
                finish_reason,
            );
        }
    }
}

impl Drop for StreamDeltaLog {
    /// A stream that fails or is dropped before `Done` still logs the output
    /// already sent to the client.
    fn drop(&mut self) {
        self.finish(None);
    }
}

/// One in-flight chat-completions SSE chunk being assembled at the route layer.
///
/// `vllm-chat` emits semantic chat events first and `LogprobsDelta` separately,
/// because one decoded update may be rewritten into multiple chat events.
/// The OpenAI chat API, though, wants one streamed chunk to optionally carry
/// both the delta and its logprobs.
///
/// This small buffer accumulates the semantic delta first, then attaches the
/// following `LogprobsDelta` and flushes one combined chunk. It relies on the
/// current `vllm-chat` invariant that all semantic events from one decoded
/// update are emitted before that update's `LogprobsDelta`.
#[derive(Debug, Default)]
struct PendingChatChunk {
    /// The currently buffered OpenAI delta payload assembled from one or more
    /// chat semantic events belonging to the same decoded update.
    delta: ChatMessageDelta,
    /// The token-aligned logprobs for that same decoded update.
    logprobs: Option<ChatLogProbs>,
    /// Per-update output token IDs for the same decoded update.
    token_ids: Option<Vec<u32>>,
}

impl PendingChatChunk {
    /// Append one assistant text/reasoning block delta to the buffered OpenAI
    /// delta payload.
    fn push_block_delta(&mut self, kind: AssistantBlockKind, delta: String) {
        match kind {
            AssistantBlockKind::Text => append_delta_text(&mut self.delta.content, delta),
            AssistantBlockKind::Reasoning => append_delta_text(&mut self.delta.reasoning, delta),
            AssistantBlockKind::ToolCall => {
                unreachable!("tool calls must flow through dedicated tool-call chunks")
            }
        }
    }

    /// Append the OpenAI tool-call-start representation to the buffered delta.
    fn push_tool_call_start(&mut self, index: u32, id: String, name: String) {
        self.delta.tool_calls.get_or_insert_with(Vec::new).push(ToolCallDelta {
            index,
            id: Some(id),
            tool_type: Some("function".to_string()),
            function: Some(FunctionCallDelta {
                name: Some(name),
                arguments: None,
            }),
        });
    }

    /// Append one incremental tool-call arguments update to the buffered delta.
    fn push_tool_call_arguments(&mut self, index: u32, delta: String) {
        self.delta.tool_calls.get_or_insert_with(Vec::new).push(ToolCallDelta {
            index,
            id: None,
            tool_type: None,
            function: Some(FunctionCallDelta {
                name: None,
                arguments: Some(delta),
            }),
        });
    }

    /// Finalize the currently buffered SSE chunk, if it contains either a
    /// semantic delta or a logprobs payload.
    ///
    /// This may produce:
    /// - a combined delta + logprobs chunk
    /// - a delta-only chunk
    /// - a logprobs-only chunk
    ///
    /// The logprobs-only case is intentional: token-level metadata in one
    /// decoded update is correlated with the same update boundary, not
    /// necessarily with a visible/chat-semantic delta.
    fn take_chunk(
        &mut self,
        envelope: &Arc<StreamResponseEnvelope>,
    ) -> Option<ChatCompletionStreamResponse> {
        let has_delta = self.delta.content.is_some()
            || self.delta.reasoning.is_some()
            || self.delta.tool_calls.is_some();
        let logprobs = self.logprobs.take();
        let token_ids = self.token_ids.take();
        if !has_delta && logprobs.is_none() && token_ids.is_none() {
            return None;
        }

        let mut chunk = ChatCompletionStreamResponse::new(envelope);
        chunk.choices.push(ChatCompletionStreamChoice {
            delta: self.take_delta(),
            logprobs,
            token_ids,
            ..Default::default()
        });
        Some(chunk)
    }

    /// Take the currently buffered OpenAI delta payload and leave this pending
    /// chunk empty for the next decoded update.
    fn take_delta(&mut self) -> ChatMessageDelta {
        ChatMessageDelta {
            role: self.delta.role.take(),
            content: self.delta.content.take(),
            tool_calls: self.delta.tool_calls.take(),
            reasoning: self.delta.reasoning.take(),
        }
    }
}

/// Append one text fragment to an optional OpenAI delta string field.
fn append_delta_text(slot: &mut Option<String>, delta: String) {
    match slot {
        Some(existing) => existing.push_str(&delta),
        None => *slot = Some(delta),
    }
}

/// Convert one chunk stream into OpenAI-style SSE events.
///
/// OpenAI-style streaming errors are encoded as ordinary `data: {"error": ...}`
/// events followed by `data: [DONE]`, so the transport stream itself stays
/// infallible even when generation fails after the HTTP response has started.
#[try_stream]
async fn chat_completion_sse_stream(
    stream: impl Stream<Item = Result<ChatCompletionStreamResponse, ApiError>>,
    mut y: TryYielder<Event, Infallible>,
) -> Result<(), Infallible> {
    pin_mut!(stream);

    while let Some(next) = stream.next().await {
        match next {
            Ok(chunk) => y.yield_ok(to_sse_event(&chunk)).await,
            Err(error) => {
                y.yield_ok(to_error_sse_event(&error)).await;
                break;
            }
        }
    }

    y.yield_ok(done_sse_event()).await;
    Ok(())
}

/// Serialize one OpenAI chunk payload into one SSE `data:` event.
fn to_sse_event(chunk: &ChatCompletionStreamResponse) -> Event {
    trace!(?chunk, "chat completion emitting chunk");
    Event::default()
        .json_data(chunk)
        .expect("ChatCompletionStreamResponse must serialize to JSON")
}

/// Serialize one OpenAI error payload into one SSE `data:` event.
fn to_error_sse_event(error: &ApiError) -> Event {
    let response = error.to_error_response();
    trace!(?response, "chat completion emitting error");
    Event::default()
        .json_data(response)
        .expect("ErrorResponse must serialize to JSON")
}

/// Build the terminal OpenAI SSE sentinel event.
fn done_sse_event() -> Event {
    trace!("chat completion emitting done");
    Event::default().data("[DONE]")
}

/// Build the initial assistant-role SSE chunk required by the OpenAI streaming
/// protocol.
fn start_chunk(envelope: &Arc<StreamResponseEnvelope>) -> ChatCompletionStreamResponse {
    let mut chunk = ChatCompletionStreamResponse::new(envelope);
    chunk.choices.push(ChatCompletionStreamChoice {
        delta: ChatMessageDelta {
            role: Some(AssistantRole),
            ..Default::default()
        },
        ..Default::default()
    });
    chunk
}

/// Build one content-delta SSE chunk from one internal assistant block delta.
fn block_delta_chunk(
    envelope: &Arc<StreamResponseEnvelope>,
    kind: AssistantBlockKind,
    delta: String,
) -> ChatCompletionStreamResponse {
    let delta = match kind {
        AssistantBlockKind::Text => ChatMessageDelta {
            content: Some(delta),
            ..Default::default()
        },
        AssistantBlockKind::Reasoning => ChatMessageDelta {
            reasoning: Some(delta),
            ..Default::default()
        },
        AssistantBlockKind::ToolCall => {
            unreachable!("tool calls must flow through dedicated tool-call chunks")
        }
    };

    let mut chunk = ChatCompletionStreamResponse::new(envelope);
    chunk.choices.push(ChatCompletionStreamChoice {
        delta,
        ..Default::default()
    });
    chunk
}

fn tool_call_start_chunk(
    envelope: &Arc<StreamResponseEnvelope>,
    tool_index: u32,
    id: String,
    name: String,
) -> ChatCompletionStreamResponse {
    let mut chunk = ChatCompletionStreamResponse::new(envelope);
    chunk.choices.push(ChatCompletionStreamChoice {
        delta: ChatMessageDelta {
            tool_calls: Some(vec![ToolCallDelta {
                index: tool_index,
                id: Some(id),
                tool_type: Some("function".to_string()),
                function: Some(FunctionCallDelta {
                    name: Some(name),
                    arguments: None,
                }),
            }]),
            ..Default::default()
        },
        ..Default::default()
    });
    chunk
}

fn tool_call_arguments_chunk(
    envelope: &Arc<StreamResponseEnvelope>,
    tool_index: u32,
    delta: String,
) -> ChatCompletionStreamResponse {
    let mut chunk = ChatCompletionStreamResponse::new(envelope);
    chunk.choices.push(ChatCompletionStreamChoice {
        delta: ChatMessageDelta {
            tool_calls: Some(vec![ToolCallDelta {
                index: tool_index,
                id: None,
                tool_type: None,
                function: Some(FunctionCallDelta {
                    name: None,
                    arguments: Some(delta),
                }),
            }]),
            ..Default::default()
        },
        ..Default::default()
    });
    chunk
}

fn logprobs_only_chunk(
    envelope: &Arc<StreamResponseEnvelope>,
    logprobs: ChatLogProbs,
) -> ChatCompletionStreamResponse {
    let mut chunk = ChatCompletionStreamResponse::new(envelope);
    chunk.choices.push(ChatCompletionStreamChoice {
        logprobs: Some(logprobs),
        ..Default::default()
    });
    chunk
}

/// Build the terminal SSE chunk carrying the OpenAI finish reason and, like
/// Python, the request's KV transfer params.
fn final_chunk(
    envelope: &Arc<StreamResponseEnvelope>,
    finish_reason: FinishReason,
    use_tool_calls_finish_reason: bool,
    kv_transfer_params: Option<Value>,
    weight_versions: Option<Vec<WeightVersionSpan>>,
) -> Result<ChatCompletionStreamResponse, ApiError> {
    let stop_reason = finish_reason.as_stop_reason().map(stop_reason_to_json);
    let finish_reason = chat_finish_reason_to_openai(&finish_reason, use_tool_calls_finish_reason)?;

    debug!(
        finish_reason = %finish_reason,
        stop_reason = ?stop_reason,
        "chat stream finished"
    );

    let mut chunk = ChatCompletionStreamResponse::new(envelope);
    chunk.choices.push(ChatCompletionStreamChoice {
        finish_reason: Some(finish_reason.to_string()),
        stop_reason,
        weight_versions,
        ..Default::default()
    });
    chunk.kv_transfer_params = kv_transfer_params;
    Ok(chunk)
}

fn chat_finish_reason_to_openai(
    finish_reason: &FinishReason,
    use_tool_calls_finish_reason: bool,
) -> Result<&'static str, ApiError> {
    match finish_reason {
        FinishReason::Stop(_) if use_tool_calls_finish_reason => Ok("tool_calls"),
        FinishReason::Stop(_) => Ok("stop"),
        FinishReason::Length => Ok("length"),
        FinishReason::Abort => Ok("abort"),
        FinishReason::Repetition(_) => Ok("repetition"),
        FinishReason::Error(error) => Err(engine_error(error.as_deref())),
    }
}

/// Convert one internal stop reason into the OpenAI-compatible `stop_reason`
/// JSON shape.
fn stop_reason_to_json(stop_reason: &StopReason) -> Value {
    serde_json::to_value(stop_reason).expect("StopReason must serialize to JSON")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures::{StreamExt as _, stream};
    use serde_json::json;
    use vllm_chat::{
        AssistantBlockKind, AssistantContentBlock, AssistantToolCall, ChatEvent, ChatTokenUsage,
        FinishReason,
    };
    use vllm_engine_core_client::protocol::output::{RequestSpecDecodeMetrics, StopReason};
    use vllm_text::{DecodedLogprobs, DecodedPositionLogprobs, DecodedTokenLogprob};

    use super::{
        ApiServerOptions, ChatCompletionStreamResponse, ResponseOptions, StreamResponseEnvelope,
        UpdateOutput, block_delta_chunk, chat_completion_chunk_stream, final_chunk,
    };

    /// Terminal usage with the given engine-level counts and zero reasoning tokens.
    fn done_usage(
        prompt_tokens: usize,
        output_tokens: usize,
        cached_tokens: usize,
    ) -> ChatTokenUsage {
        vllm_llm::TokenUsage {
            prompt_token_count: prompt_tokens,
            output_token_count: output_tokens,
            prompt_cache_usage: vllm_llm::PromptCacheUsage {
                cached_token_count: cached_tokens,
                cache_creation_token_count: 0,
            },
        }
        .into()
    }

    fn stream_envelope() -> Arc<StreamResponseEnvelope> {
        Arc::new(StreamResponseEnvelope::new(
            "chatcmpl-1".to_string(),
            "chat.completion.chunk",
            1,
            "model".to_string(),
        ))
    }

    #[test]
    fn text_chunk_uses_content_only_delta() {
        let envelope = stream_envelope();
        let chunk = block_delta_chunk(&envelope, AssistantBlockKind::Text, "hello".to_string());
        assert_eq!(chunk.choices[0].delta.role, None);
        assert_eq!(chunk.choices[0].delta.content.as_deref(), Some("hello"));
        assert_eq!(chunk.choices[0].delta.reasoning, None);
    }

    #[test]
    fn reasoning_chunk_uses_reasoning_only_delta() {
        let envelope = stream_envelope();
        let chunk = block_delta_chunk(
            &envelope,
            AssistantBlockKind::Reasoning,
            "thinking".to_string(),
        );
        assert_eq!(chunk.choices[0].delta.role, None);
        assert_eq!(chunk.choices[0].delta.content, None);
        assert_eq!(
            chunk.choices[0].delta.reasoning.as_deref(),
            Some("thinking")
        );
    }

    #[test]
    fn update_output_describes_parts_and_appends_released_output() {
        let mut update = UpdateOutput::default();
        assert_eq!(update.describe(), None);
        update.push_block_delta(AssistantBlockKind::Reasoning, "Need tool.");
        update.push_block_delta(AssistantBlockKind::Text, "Hello");
        update.tool_arguments.push_str("{\"city\": ");
        assert_eq!(
            update.describe().as_deref(),
            Some("Hello [reasoning: Need tool.] [tool_calls: {\"city\": ]")
        );

        // Output a parser releases at finish continues the same parts.
        let mut released = UpdateOutput::default();
        released.push_block_delta(AssistantBlockKind::Text, "<tool_ca");
        update.append(released);
        assert_eq!(
            update.describe().as_deref(),
            Some("Hello<tool_ca [reasoning: Need tool.] [tool_calls: {\"city\": ]")
        );
    }

    #[test]
    fn final_chunk_maps_stop_finish_reason_and_stop_reason() {
        let envelope = stream_envelope();
        let chunk = final_chunk(
            &envelope,
            FinishReason::Stop(Some(StopReason::Text("stop".to_string()))),
            false,
            None,
            None,
        )
        .expect("finish reason is valid");

        assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(chunk.choices[0].stop_reason, Some(json!("stop")));
    }

    #[test]
    fn final_chunk_maps_length_finish_reason() {
        let chunk = final_chunk(&stream_envelope(), FinishReason::Length, false, None, None)
            .expect("finish reason is valid");

        assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("length"));
        assert_eq!(chunk.choices[0].stop_reason, None);
    }

    #[test]
    fn final_chunk_maps_abort_finish_reason() {
        let chunk = final_chunk(&stream_envelope(), FinishReason::Abort, false, None, None)
            .expect("abort is a valid finish reason");

        assert_eq!(chunk.choices[0].finish_reason.as_deref(), Some("abort"));
        assert_eq!(chunk.choices[0].stop_reason, None);
    }

    #[test]
    fn final_chunk_rejects_error_finish_reason() {
        assert!(
            final_chunk(
                &stream_envelope(),
                FinishReason::Error(None),
                false,
                None,
                None
            )
            .is_err()
        );
    }

    #[test]
    fn final_chunk_maps_stop_to_tool_calls_when_tool_calls_were_streamed() {
        let chunk = final_chunk(
            &stream_envelope(),
            FinishReason::stop_eos(),
            true,
            None,
            None,
        )
        .expect("finish reason is valid");

        assert_eq!(
            chunk.choices[0].finish_reason.as_deref(),
            Some("tool_calls")
        );
    }

    #[tokio::test]
    async fn chunk_stream_coalesces_text_delta_with_logprobs() {
        let stream = stream::iter(vec![
            Ok(ChatEvent::Start {
                prompt_token_ids: vec![].into(),
                prompt_logprobs: None,
            }),
            Ok(ChatEvent::BlockStart {
                index: 0,
                kind: AssistantBlockKind::Text,
            }),
            Ok(ChatEvent::BlockDelta {
                index: 0,
                kind: AssistantBlockKind::Text,
                delta: "hi".to_string(),
                token_count: None,
            }),
            Ok(ChatEvent::LogprobsDelta {
                logprobs: Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob {
                            token_id: 0,
                            token: "hi".to_string(),
                            logprob: -0.1,
                            rank: 1,
                        }],
                    }],
                }),
                token_ids: vec![],
            }),
            Ok(ChatEvent::Done {
                message: Default::default(),
                usage: done_usage(1, 1, 1),
                timestamps: Box::new(vllm_llm::RequestTimestamps {
                    queued_ts: 10.0,
                    scheduled_ts: 10.2,
                    first_token_ts: 10.5,
                    last_token_ts: 11.0,
                    ..Default::default()
                }),
                spec_decode_metrics: Some(RequestSpecDecodeMetrics {
                    num_spec_tokens: 3,
                    histogram: vec![0, 1, 1, 0],
                    num_draft_tokens: 6,
                    ..Default::default()
                }),
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
            }),
        ]);

        let chunks = chat_completion_chunk_stream(
            stream,
            None,
            "chatcmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions {
                enable_prompt_tokens_details: true,
                enable_per_request_metrics: true,
                ..Default::default()
            },
            false,
            ResponseOptions {
                include_usage: true,
                requested_logprobs: true,
                include_reasoning: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("stream chunks");

        assert_eq!(chunks.len(), 4);
        assert!(chunks.windows(2).all(|pair| Arc::ptr_eq(&pair[0].envelope, &pair[1].envelope)));
        assert_eq!(chunks[1].choices[0].delta.content.as_deref(), Some("hi"));
        let logprobs = chunks[1].choices[0].logprobs.as_ref().expect("logprobs");
        let content = logprobs.content.as_ref().expect("logprobs content");
        assert_eq!(content[0].token, "hi");
        assert_eq!(
            chunks[3]
                .usage
                .as_ref()
                .expect("usage")
                .prompt_tokens_details
                .as_ref()
                .map(|details| details.cached_tokens),
            Some(1)
        );
        assert!(chunks[..3].iter().all(|chunk| chunk.metrics.is_none()));
        let metrics = chunks[3].metrics.as_ref().expect("per-request metrics");
        assert!((metrics.time_to_first_token_ms.unwrap() - 300.0).abs() < 1e-9);
        assert!((metrics.tokens_per_second.unwrap() - 1.25).abs() < 1e-9);
        assert_eq!(
            metrics
                .speculative_decoding
                .as_ref()
                .expect("speculative decoding metrics")
                .num_draft_tokens,
            6
        );
    }

    #[tokio::test]
    async fn chunk_stream_coalesces_reasoning_delta_with_logprobs() {
        let stream = stream::iter(vec![
            Ok(ChatEvent::Start {
                prompt_token_ids: vec![].into(),
                prompt_logprobs: None,
            }),
            Ok(ChatEvent::BlockStart {
                index: 0,
                kind: AssistantBlockKind::Reasoning,
            }),
            Ok(ChatEvent::BlockDelta {
                index: 0,
                kind: AssistantBlockKind::Reasoning,
                delta: "think".to_string(),
                token_count: None,
            }),
            Ok(ChatEvent::LogprobsDelta {
                logprobs: Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob {
                            token_id: 0,
                            token: "think".to_string(),
                            logprob: -0.1,
                            rank: 1,
                        }],
                    }],
                }),
                token_ids: vec![],
            }),
            Ok(ChatEvent::Done {
                message: Default::default(),
                usage: done_usage(1, 1, 0),
                timestamps: Default::default(),
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
            }),
        ]);

        let chunks = chat_completion_chunk_stream(
            stream,
            None,
            "chatcmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            false,
            ResponseOptions {
                requested_logprobs: true,
                include_reasoning: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("stream chunks");

        assert_eq!(chunks.len(), 3);
        assert_eq!(
            chunks[1].choices[0].delta.reasoning.as_deref(),
            Some("think")
        );
        assert!(chunks[1].choices[0].logprobs.is_some());
    }

    #[tokio::test]
    async fn chunk_stream_puts_kv_transfer_params_on_finish_chunk_only() {
        let stream = stream::iter(vec![
            Ok(ChatEvent::Start {
                prompt_token_ids: vec![].into(),
                prompt_logprobs: None,
            }),
            Ok(ChatEvent::BlockDelta {
                index: 0,
                kind: AssistantBlockKind::Text,
                delta: "answer".to_string(),
                token_count: None,
            }),
            Ok(ChatEvent::Done {
                message: Default::default(),
                usage: done_usage(1, 1, 0),
                timestamps: Default::default(),
                spec_decode_metrics: None,
                weight_versions: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: Some(Box::new(json!({"remote_block_ids": [1, 2]}))),
                ec_transfer_params: None,
            }),
        ]);

        let chunks = chat_completion_chunk_stream(
            stream,
            None,
            "chatcmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            false,
            ResponseOptions {
                include_usage: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("stream chunks");
        let payloads: Vec<_> = chunks
            .iter()
            .map(|chunk| serde_json::to_value(chunk).expect("chunk serializes"))
            .collect();

        // Start, content, finish, usage.
        assert_eq!(payloads.len(), 4);
        assert_eq!(payloads[2]["choices"][0]["finish_reason"], json!("stop"));
        assert_eq!(
            payloads[2]["kv_transfer_params"],
            json!({"remote_block_ids": [1, 2]})
        );
        for index in [0, 1, 3] {
            assert!(payloads[index].get("kv_transfer_params").is_none());
        }
    }

    #[tokio::test]
    async fn chunk_stream_omits_reasoning_delta_when_disabled() {
        let stream = stream::iter(vec![
            Ok(ChatEvent::Start {
                prompt_token_ids: vec![].into(),
                prompt_logprobs: None,
            }),
            Ok(ChatEvent::BlockDelta {
                index: 0,
                kind: AssistantBlockKind::Reasoning,
                delta: "think".to_string(),
                token_count: None,
            }),
            Ok(ChatEvent::BlockDelta {
                index: 1,
                kind: AssistantBlockKind::Text,
                delta: "answer".to_string(),
                token_count: None,
            }),
            Ok(ChatEvent::Done {
                message: Default::default(),
                usage: done_usage(1, 2, 0),
                timestamps: Default::default(),
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
            }),
        ]);

        let chunks = chat_completion_chunk_stream(
            stream,
            None,
            "chatcmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            false,
            ResponseOptions::default(),
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("stream chunks");

        assert_eq!(chunks.len(), 3);
        assert_eq!(
            chunks[1].choices[0].delta.content.as_deref(),
            Some("answer")
        );
        assert!(
            chunks
                .iter()
                .all(|chunk| chunk.choices.iter().all(|choice| choice.delta.reasoning.is_none()))
        );
    }

    #[tokio::test]
    async fn chunk_stream_omits_logprobs_for_suppressed_reasoning() {
        let stream = stream::iter(vec![
            Ok(ChatEvent::Start {
                prompt_token_ids: vec![].into(),
                prompt_logprobs: None,
            }),
            Ok(ChatEvent::BlockDelta {
                index: 0,
                kind: AssistantBlockKind::Reasoning,
                delta: "think".to_string(),
                token_count: None,
            }),
            Ok(ChatEvent::LogprobsDelta {
                logprobs: Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob {
                            token_id: 11,
                            token: "think".to_string(),
                            logprob: -0.1,
                            rank: 1,
                        }],
                    }],
                }),
                token_ids: vec![11],
            }),
            Ok(ChatEvent::BlockDelta {
                index: 1,
                kind: AssistantBlockKind::Text,
                delta: "answer".to_string(),
                token_count: None,
            }),
            Ok(ChatEvent::LogprobsDelta {
                logprobs: Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob {
                            token_id: 22,
                            token: "answer".to_string(),
                            logprob: -0.2,
                            rank: 1,
                        }],
                    }],
                }),
                token_ids: vec![22],
            }),
            Ok(ChatEvent::Done {
                message: Default::default(),
                usage: done_usage(1, 2, 0),
                timestamps: Default::default(),
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
            }),
        ]);

        let chunks = chat_completion_chunk_stream(
            stream,
            None,
            "chatcmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            false,
            ResponseOptions {
                requested_logprobs: true,
                return_token_ids: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("stream chunks");

        assert_eq!(chunks.len(), 3);
        let choice = &chunks[1].choices[0];
        assert_eq!(choice.delta.content.as_deref(), Some("answer"));
        assert_eq!(choice.token_ids.as_deref(), Some(&[22][..]));
        let logprobs = choice.logprobs.as_ref().expect("answer logprobs");
        let content = logprobs.content.as_ref().expect("logprobs content");
        assert_eq!(content[0].token, "answer");
        assert!(chunks.iter().all(|chunk| {
            chunk.choices.iter().all(|choice| {
                choice.delta.reasoning.is_none()
                    && choice.token_ids.as_deref() != Some(&[11][..])
                    && choice
                        .logprobs
                        .as_ref()
                        .and_then(|logprobs| logprobs.content.as_ref())
                        .is_none_or(|content| content.iter().all(|entry| entry.token != "think"))
            })
        }));
    }

    #[tokio::test]
    async fn chunk_stream_omits_logprobs_for_hidden_reasoning_delimiters() {
        let stream = stream::iter(vec![
            Ok(ChatEvent::Start {
                prompt_token_ids: vec![].into(),
                prompt_logprobs: None,
            }),
            Ok(ChatEvent::BlockStart {
                index: 0,
                kind: AssistantBlockKind::Reasoning,
            }),
            Ok(ChatEvent::LogprobsDelta {
                logprobs: Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob {
                            token_id: 11,
                            token: "<think>".to_string(),
                            logprob: -0.1,
                            rank: 1,
                        }],
                    }],
                }),
                token_ids: vec![11],
            }),
            Ok(ChatEvent::BlockDelta {
                index: 0,
                kind: AssistantBlockKind::Reasoning,
                delta: "think".to_string(),
                token_count: None,
            }),
            Ok(ChatEvent::LogprobsDelta {
                logprobs: Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob {
                            token_id: 12,
                            token: "think".to_string(),
                            logprob: -0.2,
                            rank: 1,
                        }],
                    }],
                }),
                token_ids: vec![12],
            }),
            Ok(ChatEvent::BlockEnd {
                index: 0,
                block: AssistantContentBlock::Reasoning {
                    text: "think".to_string(),
                },
            }),
            Ok(ChatEvent::LogprobsDelta {
                logprobs: Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob {
                            token_id: 13,
                            token: "</think>".to_string(),
                            logprob: -0.3,
                            rank: 1,
                        }],
                    }],
                }),
                token_ids: vec![13],
            }),
            Ok(ChatEvent::BlockStart {
                index: 1,
                kind: AssistantBlockKind::Text,
            }),
            Ok(ChatEvent::BlockDelta {
                index: 1,
                kind: AssistantBlockKind::Text,
                delta: "answer".to_string(),
                token_count: None,
            }),
            Ok(ChatEvent::LogprobsDelta {
                logprobs: Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob {
                            token_id: 22,
                            token: "answer".to_string(),
                            logprob: -0.4,
                            rank: 1,
                        }],
                    }],
                }),
                token_ids: vec![22],
            }),
            Ok(ChatEvent::Done {
                message: Default::default(),
                usage: done_usage(1, 4, 0),
                timestamps: Default::default(),
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
            }),
        ]);

        let chunks = chat_completion_chunk_stream(
            stream,
            None,
            "chatcmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            false,
            ResponseOptions {
                requested_logprobs: true,
                return_token_ids: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("stream chunks");

        assert_eq!(chunks.len(), 3);
        let choice = &chunks[1].choices[0];
        assert_eq!(choice.delta.content.as_deref(), Some("answer"));
        assert_eq!(choice.token_ids.as_deref(), Some(&[22][..]));
        let logprobs = choice.logprobs.as_ref().expect("answer logprobs");
        let content = logprobs.content.as_ref().expect("logprobs content");
        assert_eq!(content[0].token, "answer");
        assert!(chunks.iter().all(|chunk| {
            chunk.choices.iter().all(|choice| {
                choice.delta.reasoning.is_none()
                    && !choice
                        .token_ids
                        .as_ref()
                        .is_some_and(|ids| matches!(ids.as_slice(), [11] | [12] | [13]))
                    && choice
                        .logprobs
                        .as_ref()
                        .and_then(|logprobs| logprobs.content.as_ref())
                        .is_none_or(|content| {
                            content.iter().all(|entry| {
                                !matches!(entry.token.as_str(), "<think>" | "think" | "</think>")
                            })
                        })
            })
        }));
    }

    #[tokio::test]
    async fn chunk_stream_preserves_tool_call_index_and_omits_id_from_arguments_delta() {
        let stream = stream::iter(vec![
            Ok(ChatEvent::Start {
                prompt_token_ids: vec![].into(),
                prompt_logprobs: None,
            }),
            Ok(ChatEvent::ToolCallStart {
                index: 3,
                id: "call_1".to_string(),
                name: "get_weather".to_string(),
            }),
            Ok(ChatEvent::ToolCallArgumentsDelta {
                index: 3,
                delta: r#"{"city":"Paris"}"#.to_string(),
            }),
            Ok(ChatEvent::ToolCallEnd {
                index: 3,
                call: AssistantToolCall {
                    id: "call_1".to_string(),
                    name: "get_weather".to_string(),
                    arguments: r#"{"city":"Paris"}"#.to_string(),
                },
            }),
            Ok(ChatEvent::Done {
                message: Default::default(),
                usage: done_usage(1, 1, 0),
                timestamps: Default::default(),
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
            }),
        ]);

        let chunks = chat_completion_chunk_stream(
            stream,
            None,
            "chatcmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            false,
            ResponseOptions {
                include_reasoning: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("stream chunks");

        assert_eq!(
            chunks[1].choices[0].delta.tool_calls.as_ref().unwrap()[0].index,
            3
        );
        assert_eq!(
            chunks[1].choices[0].delta.tool_calls.as_ref().unwrap()[0].id,
            Some("call_1".to_string())
        );
        assert_eq!(
            chunks[2].choices[0].delta.tool_calls.as_ref().unwrap()[0].index,
            3
        );
        assert_eq!(
            chunks[2].choices[0].delta.tool_calls.as_ref().unwrap()[0].id,
            None
        );
    }

    #[tokio::test]
    async fn chunk_stream_returns_prompt_token_ids_on_first_chunk_only() {
        let stream = stream::iter(vec![
            Ok(ChatEvent::Start {
                prompt_token_ids: vec![7, 8, 9].into(),
                prompt_logprobs: None,
            }),
            Ok(ChatEvent::BlockDelta {
                index: 0,
                kind: AssistantBlockKind::Text,
                delta: "hi".to_string(),
                token_count: None,
            }),
            Ok(ChatEvent::LogprobsDelta {
                logprobs: None,
                token_ids: vec![20],
            }),
            Ok(ChatEvent::Done {
                message: Default::default(),
                usage: done_usage(3, 1, 0),
                timestamps: Default::default(),
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
            }),
        ]);

        let chunks = chat_completion_chunk_stream(
            stream,
            None,
            "chatcmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            false,
            ResponseOptions {
                return_token_ids: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("stream chunks");

        let chunks = chunks
            .iter()
            .map(|chunk| serde_json::to_value(chunk).expect("serialize chunk"))
            .collect::<Vec<_>>();
        assert_eq!(chunks[0]["prompt_token_ids"], json!([7, 8, 9]));
        assert_eq!(chunks[0].get("prompt_text"), Some(&serde_json::Value::Null));
        assert!(
            chunks[1..].iter().all(|chunk| chunk.get("prompt_token_ids").is_none()
                && chunk.get("prompt_text").is_none()),
            "{chunks:?}"
        );
    }

    /// Measured reasoning-token count of one chunk's continuous usage.
    fn chunk_reasoning_tokens(chunk: &ChatCompletionStreamResponse) -> Option<usize> {
        chunk
            .usage
            .as_ref()
            .and_then(|usage| usage.completion_tokens_details.as_ref())
            .map(|details| details.reasoning_tokens)
    }

    #[tokio::test]
    async fn chunk_stream_reports_reasoning_tokens_with_continuous_usage() {
        let stream = stream::iter(vec![
            Ok(ChatEvent::Start {
                prompt_token_ids: vec![7, 8, 9].into(),
                prompt_logprobs: None,
            }),
            Ok(ChatEvent::BlockDelta {
                index: 0,
                kind: AssistantBlockKind::Reasoning,
                delta: "think".to_string(),
                token_count: Some(2),
            }),
            Ok(ChatEvent::LogprobsDelta {
                logprobs: None,
                token_ids: vec![20, 21],
            }),
            Ok(ChatEvent::BlockDelta {
                index: 1,
                kind: AssistantBlockKind::Text,
                delta: "answer".to_string(),
                // A stray text-side count must not pollute reasoning usage.
                token_count: None,
            }),
            Ok(ChatEvent::Done {
                message: Default::default(),
                usage: ChatTokenUsage {
                    engine: vllm_llm::TokenUsage {
                        prompt_token_count: 3,
                        output_token_count: 3,
                        prompt_cache_usage: Default::default(),
                    },
                    reasoning_tokens: 2,
                },
                timestamps: Default::default(),
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
            }),
        ]);

        let chunks = chat_completion_chunk_stream(
            stream,
            None,
            "chatcmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            true,
            ResponseOptions {
                include_usage: true,
                include_continuous_usage: true,
                include_reasoning: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("stream chunks");

        // Role, reasoning delta, text delta, finish-reason chunk, usage chunk.
        assert_eq!(chunks.len(), 5);
        // The role chunk reports reasoning tokens from 0 onwards.
        let role_usage = chunks[0].usage.as_ref().expect("role chunk usage");
        assert_eq!(role_usage.prompt_tokens, 3);
        assert_eq!(role_usage.completion_tokens, Some(0));
        assert_eq!(chunk_reasoning_tokens(&chunks[0]), Some(0));
        // The reasoning delta contributes its per-delta measured count, fed by
        // the `BlockDelta` itself rather than the sampled-clock `LogprobsDelta`.
        assert_eq!(chunk_reasoning_tokens(&chunks[1]), Some(2));
        assert_eq!(
            chunks[1].usage.as_ref().and_then(|usage| usage.completion_tokens),
            Some(2)
        );
        // The text delta's own count does not pollute reasoning usage, and the
        // terminal usage chunk converges onto the authoritative final counts.
        assert_eq!(chunk_reasoning_tokens(&chunks[2]), Some(2));
        let final_usage = chunks[4].usage.as_ref().expect("final usage chunk");
        assert_eq!(final_usage.prompt_tokens, 3);
        assert_eq!(final_usage.completion_tokens, Some(3));
        assert_eq!(chunk_reasoning_tokens(&chunks[4]), Some(2));
    }

    #[tokio::test]
    async fn chunk_stream_reports_reasoning_tokens_when_reasoning_hidden() {
        let stream = stream::iter(vec![
            Ok(ChatEvent::Start {
                prompt_token_ids: vec![].into(),
                prompt_logprobs: None,
            }),
            Ok(ChatEvent::BlockDelta {
                index: 0,
                kind: AssistantBlockKind::Reasoning,
                delta: "think".to_string(),
                token_count: Some(2),
            }),
            Ok(ChatEvent::Done {
                message: Default::default(),
                usage: ChatTokenUsage {
                    engine: vllm_llm::TokenUsage {
                        prompt_token_count: 1,
                        output_token_count: 2,
                        prompt_cache_usage: Default::default(),
                    },
                    reasoning_tokens: 2,
                },
                timestamps: Default::default(),
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
            }),
        ]);

        let chunks = chat_completion_chunk_stream(
            stream,
            None,
            "chatcmpl-1".to_string(),
            "model".to_string(),
            1,
            None,
            ApiServerOptions::default(),
            true,
            ResponseOptions {
                include_usage: true,
                include_continuous_usage: true,
                ..Default::default()
            },
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("stream chunks");

        // The reasoning text stays hidden...
        assert!(
            chunks
                .iter()
                .all(|chunk| chunk.choices.iter().all(|choice| choice.delta.reasoning.is_none()))
        );
        // ...but the count is still reported, from 0 on the role chunk up to
        // the converged final usage.
        assert_eq!(chunk_reasoning_tokens(&chunks[0]), Some(0));
        let final_usage = chunks.last().unwrap().usage.as_ref().expect("final usage chunk");
        assert_eq!(final_usage.completion_tokens, Some(2));
        assert_eq!(chunk_reasoning_tokens(chunks.last().unwrap()), Some(2));
    }

    /// Like Python, a configured reasoning parser reports zero reasoning tokens
    /// for output without reasoning, while a server without one reports the
    /// details as `null`.
    #[tokio::test]
    async fn chunk_stream_reports_reasoning_token_details_only_with_reasoning_parser() {
        for (count_reasoning_tokens, expected) in
            [(true, json!({"reasoning_tokens": 0})), (false, json!(null))]
        {
            let stream = stream::iter(vec![
                Ok(ChatEvent::Start {
                    prompt_token_ids: vec![].into(),
                    prompt_logprobs: None,
                }),
                Ok(ChatEvent::BlockDelta {
                    index: 0,
                    kind: AssistantBlockKind::Text,
                    delta: "answer".to_string(),
                    token_count: None,
                }),
                Ok(ChatEvent::Done {
                    message: Default::default(),
                    usage: done_usage(1, 1, 0),
                    timestamps: Default::default(),
                    spec_decode_metrics: None,
                    finish_reason: FinishReason::stop_eos(),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                }),
            ]);

            let chunks = chat_completion_chunk_stream(
                stream,
                None,
                "chatcmpl-1".to_string(),
                "model".to_string(),
                1,
                None,
                ApiServerOptions::default(),
                count_reasoning_tokens,
                ResponseOptions {
                    include_usage: true,
                    include_continuous_usage: true,
                    ..Default::default()
                },
            )
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .expect("stream chunks");

            for chunk in &chunks {
                let usage = chunk.usage.as_ref().expect("usage");
                let json = serde_json::to_value(usage).expect("usage serializes");
                assert_eq!(json["completion_tokens_details"], expected);
            }
        }
    }
}
