// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `/v1/chat/completions/derender`: turn the response of
//! `/inference/v1/generate` for a request rendered by
//! `/v1/chat/completions/render` into the chat completion that
//! `/v1/chat/completions` returns, without an engine.
//!
//! Mirrors the non-streaming path of Python's
//! `vllm/entrypoints/scale_out/derender/serving.py`. The tokens replay through
//! [`ChatRequestProcessor::detokenize_stream`](vllm_chat::ChatRequestProcessor::detokenize_stream)
//! and the chat route's collector, as `Render.DerenderStream` does, so
//! decoding, stop strings, reasoning and tool-call parsing, logprobs and finish
//! reasons follow the chat route.
//!
//! Deviations from Python:
//! - `chat_request` is required: replaying without it has no request to parse
//!   with. Python falls back to plain detokenization when no parser is
//!   configured.
//! - Output `token_ids`, logprobs and `usage.completion_tokens` stop at a
//!   matched stop string, as on `/v1/chat/completions`. Python keeps every
//!   generated token.
//! - `metrics` and `ec_transfer_params` are not returned.
//! - Prompt logprobs are rejected, and so is non-streaming `echo`, which
//!   enables them as on `/v1/chat/completions`.
//!
//! TODO: streaming (`stream: true` with `stream_state`), prompt logprobs and
//! `/v1/completions/derender`.

use std::collections::BTreeSet;
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::HeaderMap;
use axum::response::{IntoResponse as _, Response};
use futures::{future, stream};
use serde::Deserialize;
use serde_json::Value;
use vllm_chat::{ChatRequest, DetokenizeChunk, FinishReason};
use vllm_engine_core_client::protocol::output::StopReason;
use vllm_llm::{Logprobs, PositionLogprobs, TokenLogprob};

use super::convert::PreparedRequest;
use super::types::ChatCompletionResponse;
use super::{ChatCompletionRequest, collect_chat_completion};
use crate::error::{ApiError, bail_invalid_request, chat_request_error, text_request_error};
use crate::render::RenderContext;
use crate::routes::inference::generate::GenerateOutputMode;
use crate::routes::openai::utils::choices::merge_choice_responses;
use crate::routes::openai::utils::types::PromptTokenUsageInfo;
use crate::routes::render::{LoweredChatRender, lower_chat_render_request};
use crate::utils::unix_timestamp;

/// Request for the `/v1/chat/completions/derender` endpoint (non-streaming).
///
/// Mirrors the Python vLLM `DerenderChatRequest` class.
#[derive(Debug, Deserialize)]
pub(crate) struct DerenderChatRequest {
    #[serde(default)]
    stream: bool,
    /// Served model name. Defaults to the server's served model name.
    model: Option<String>,
    /// The complete token-in / token-out engine response to derender.
    generate_response: GenerateTokensResponse,
    /// Prompt token count for usage. If omitted, falls back to
    /// `generate_response.usage.prompt_tokens`, then to 0.
    prompt_tokens: Option<usize>,
    /// Prompt token IDs (`GenerateRequest.token_ids` from /render), used when
    /// `generate_response.prompt_token_ids` is unset. Parsers derive their
    /// starting state from the prompt, so send the full list.
    prompt_token_ids: Option<Vec<u32>>,
    /// The chat completion request passed to /render.
    chat_request: Option<ChatCompletionRequest>,
}

/// The fields of the Python vLLM `GenerateTokensResponse` class that
/// derendering reads.
#[derive(Debug, Deserialize)]
struct GenerateTokensResponse {
    request_id: Option<String>,
    #[serde(default)]
    output_mode: GenerateOutputMode,
    usage: Option<GenerateUsage>,
    choices: Vec<GenerateTokensChoice>,
    prompt_token_ids: Option<Vec<u32>>,
    kv_transfer_params: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct GenerateUsage {
    #[serde(default)]
    prompt_tokens: usize,
    prompt_tokens_details: Option<GeneratePromptTokensDetails>,
}

#[derive(Debug, Deserialize)]
struct GeneratePromptTokensDetails {
    #[serde(default)]
    cached_tokens: usize,
    #[serde(default)]
    created_cache_tokens: usize,
}

#[derive(Debug, Deserialize)]
struct GenerateTokensChoice {
    index: u32,
    /// Python defaults an absent `finish_reason` to `"stop"`.
    #[serde(default = "default_finish_reason")]
    finish_reason: Option<String>,
    stop_reason: Option<WireStopReason>,
    token_ids: Option<Vec<u32>>,
    logprobs: Option<GenerateLogProbs>,
}

fn default_finish_reason() -> Option<String> {
    Some("stop".to_string())
}

/// The stop string or token ID that ended generation.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum WireStopReason {
    TokenId(u32),
    Text(String),
}

impl From<WireStopReason> for StopReason {
    fn from(reason: WireStopReason) -> Self {
        match reason {
            WireStopReason::TokenId(id) => Self::TokenId(id),
            WireStopReason::Text(text) => Self::Text(text),
        }
    }
}

#[derive(Debug, Deserialize)]
struct GenerateLogProbs {
    content: Option<Vec<GenerateLogProbsContent>>,
}

/// The sampled token at one position and the candidates, the sampled token
/// first, without the repeat of the sampled token at its own rank.
#[derive(Debug, Deserialize)]
struct GenerateLogProbsContent {
    token_id: u32,
    logprob: f32,
    rank: Option<u32>,
    #[serde(default)]
    top_logprobs: Vec<GenerateLogProb>,
}

#[derive(Debug, Deserialize)]
struct GenerateLogProb {
    token_id: u32,
    logprob: f32,
    rank: Option<u32>,
}

/// `/v1/chat/completions/derender` on both the render-only server and, with
/// `--enable-scale-out`, the engine-backed server.
pub(crate) async fn derender_chat<S: RenderContext>(
    State(state): State<Arc<S>>,
    headers: HeaderMap,
    body: Result<Json<DerenderChatRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = body?;
    if request.stream {
        bail_invalid_request!(
            param = "stream",
            "streaming derender is not supported yet; use Render.DerenderStream over gRPC."
        );
    }
    let requested_model = request.model.as_deref().filter(|model| !model.is_empty());
    let lora_resolution = state.resolve_model(requested_model).await;
    lora_resolution.model_names.check(requested_model)?;
    let response_model =
        requested_model.unwrap_or(lora_resolution.model_names.primary()).to_string();

    let Some(chat_request) = request.chat_request else {
        bail_invalid_request!(
            param = "chat_request",
            "chat_request is required: it is the request the output is parsed for."
        );
    };
    let generate_response = request.generate_response;
    if generate_response.output_mode != GenerateOutputMode::Tokens {
        bail_invalid_request!(
            param = "generate_response.output_mode",
            "only `tokens` generate responses can be derendered."
        );
    }
    let prompt_token_ids = generate_response
        .prompt_token_ids
        .clone()
        .or(request.prompt_token_ids)
        .unwrap_or_default();
    validate_bounds(state.as_ref(), &generate_response, &prompt_token_ids)?;

    let LoweredChatRender { prepared, .. } =
        lower_chat_render_request(state.as_ref(), chat_request, &headers).await?;
    let unsupported = [
        (prepared.options.include_prompt_logprobs, "prompt_logprobs"),
        (
            prepared.chat_request.return_prompt_text,
            "return_prompt_text",
        ),
        (
            prepared.options.return_weight_versions,
            "return_weight_versions",
        ),
    ];
    if let Some((_, param)) = unsupported.iter().find(|(requested, _)| *requested) {
        bail_invalid_request!(param = *param, "derender does not support `{param}` yet.");
    }
    let PreparedRequest {
        request_id,
        options,
        chat_request,
        ..
    } = prepared;

    let eos_token_ids = state
        .text_processor()
        .eos_token_ids()
        .map_err(|error| text_request_error("failed to derender chat response", error))?;
    let created = unix_timestamp();
    let request_id = generate_response.request_id.clone().unwrap_or(request_id);
    let num_cached_tokens = (generate_response.usage.as_ref())
        .and_then(|usage| usage.prompt_tokens_details.as_ref())
        .map_or(0, |details| details.cached_tokens);

    let mut wire_indexes = Vec::with_capacity(generate_response.choices.len());
    let mut choices = Vec::with_capacity(generate_response.choices.len());
    for choice in generate_response.choices {
        wire_indexes.push(choice.index);
        let replay = choice_replay(
            choice,
            chat_request.clone(),
            &eos_token_ids,
            num_cached_tokens,
            generate_response.kv_transfer_params.as_ref(),
        )?;
        let events = state
            .chat_processor()
            .detokenize_stream(
                replay.request,
                state.text_processor(),
                prompt_token_ids.clone(),
                stream::iter([replay.chunk]),
            )
            .map_err(|error| chat_request_error("failed to derender chat response", error))?;
        let collected = collect_chat_completion(
            events,
            request_id.clone(),
            response_model.clone(),
            created,
            None,
            state.api_server_options(),
            state.counts_reasoning_tokens(),
            options.clone(),
        );
        let is_named_tool_choice = options.is_named_tool_choice;
        choices.push(async move {
            let mut response = collected.await?;
            if replay.reported_stop_without_stop_token {
                report_stop(&mut response, is_named_tool_choice);
            }
            Ok::<_, ApiError>(response)
        });
    }
    if choices.is_empty() {
        bail_invalid_request!(
            param = "generate_response.choices",
            "generate_response must have at least one choice."
        );
    }
    let mut response = merge_choice_responses(future::try_join_all(choices).await?);

    for (choice, index) in response.choices.iter_mut().zip(wire_indexes) {
        choice.index = index;
    }
    if let Some(usage) = &mut response.usage {
        let generate_usage = generate_response.usage.as_ref();
        usage.prompt_tokens = request
            .prompt_tokens
            .or(generate_usage.map(|usage| usage.prompt_tokens))
            .unwrap_or(0);
        usage.total_tokens = checked_total_tokens(
            usage.prompt_tokens,
            usage.completion_tokens.unwrap_or_default(),
        )?;
        // Only the generate step knows the prefix cache hit.
        usage.prompt_tokens_details = generate_usage
            .and_then(|usage| usage.prompt_tokens_details.as_ref())
            .map(|details| PromptTokenUsageInfo {
                cached_tokens: details.cached_tokens,
                created_cache_tokens: details.created_cache_tokens,
            });
    }
    response.prompt_token_ids =
        generate_response.prompt_token_ids.filter(|_| options.return_token_ids);
    response.metrics = None;
    response.ec_transfer_params = None;
    Ok(Json(response).into_response())
}

/// One generate choice, ready to replay.
struct ChoiceReplay {
    request: ChatRequest,
    chunk: DetokenizeChunk,
    /// Whether the worker reported a `stop` that no stop token at the end
    /// explains, so the tokens replay as unfinished by a token and the choice
    /// reports `stop` unless the decoder matches a stop string.
    reported_stop_without_stop_token: bool,
}

fn choice_replay(
    choice: GenerateTokensChoice,
    mut request: ChatRequest,
    eos_token_ids: &(Option<u32>, BTreeSet<u32>),
    num_cached_tokens: usize,
    kv_transfer_params: Option<&Value>,
) -> Result<ChoiceReplay, ApiError> {
    let token_ids = choice.token_ids.unwrap_or_default();
    let Some(&last_token_id) = token_ids.last() else {
        bail_invalid_request!(
            param = "generate_response.choices",
            "choice {} has empty or null token_ids",
            choice.index
        );
    };
    let mut reported_stop_without_stop_token = false;
    let finish_reason = match choice.finish_reason.as_deref().unwrap_or("stop") {
        "length" => FinishReason::Length,
        "abort" => FinishReason::Abort,
        "repetition" => FinishReason::Repetition(choice.stop_reason.map(StopReason::from)),
        "stop" => match choice.stop_reason {
            Some(WireStopReason::TokenId(id)) if id == last_token_id => {
                FinishReason::Stop(Some(StopReason::TokenId(id)))
            }
            Some(WireStopReason::TokenId(id)) => bail_invalid_request!(
                param = "generate_response.choices",
                "choice {} reports stop token {id}, but its last token is {last_token_id}",
                choice.index
            ),
            // Cut at the stop string the worker reports, as Python does.
            Some(WireStopReason::Text(stop)) => {
                request.decode_options.stop_strings = Some(vec![stop]);
                reported_stop_without_stop_token = true;
                FinishReason::Length
            }
            // Current workers report no `stop_reason` for the primary EOS, and
            // older ones for any stop token, so check the last token the way
            // the engine's stop check does.
            None => {
                let (primary_eos, extra_eos) = eos_token_ids;
                let honor_eos = !request.sampling_params.ignore_eos;
                let stop_token_ids = request.sampling_params.stop_token_ids.as_deref();
                if honor_eos && *primary_eos == Some(last_token_id) {
                    FinishReason::stop_eos()
                } else if stop_token_ids.unwrap_or_default().contains(&last_token_id)
                    || (honor_eos && extra_eos.contains(&last_token_id))
                {
                    FinishReason::Stop(Some(StopReason::TokenId(last_token_id)))
                } else {
                    reported_stop_without_stop_token = true;
                    FinishReason::Length
                }
            }
        },
        other => bail_invalid_request!(
            param = "generate_response.choices",
            "choice {} has unsupported finish_reason {other:?}",
            choice.index
        ),
    };

    let logprobs = match choice.logprobs.and_then(|logprobs| logprobs.content) {
        Some(content) if content.len() != token_ids.len() => bail_invalid_request!(
            param = "generate_response.choices",
            "choice {} has {} logprobs for {} token_ids",
            choice.index,
            content.len(),
            token_ids.len()
        ),
        Some(content) => Some(output_logprobs(content)),
        None if request.sampling_params.logprobs.is_some() => bail_invalid_request!(
            param = "generate_response.choices",
            "choice {} has no logprobs, which chat_request requests",
            choice.index
        ),
        None => None,
    };

    Ok(ChoiceReplay {
        request,
        chunk: DetokenizeChunk {
            token_ids,
            logprobs,
            finish_reason: Some(finish_reason),
            num_cached_tokens,
            kv_transfer_params: kv_transfer_params.cloned().map(Box::new),
            ec_transfer_params: None,
        },
        reported_stop_without_stop_token,
    })
}

/// Rebuild the engine's logprob rows from the generate wire shape: the sampled
/// token, then the candidates. The chat route's top-k cut skips the repeat of
/// the sampled token.
fn output_logprobs(content: Vec<GenerateLogProbsContent>) -> Logprobs {
    let positions = content
        .into_iter()
        .map(|position| {
            let sampled = TokenLogprob {
                token_id: position.token_id,
                logprob: position.logprob,
                rank: position.rank.unwrap_or(0),
            };
            let candidates = position.top_logprobs.into_iter().map(|candidate| TokenLogprob {
                token_id: candidate.token_id,
                logprob: candidate.logprob,
                rank: candidate.rank.unwrap_or(0),
            });
            PositionLogprobs {
                entries: std::iter::once(sampled).chain(candidates).collect(),
            }
        })
        .collect();
    Logprobs { positions }
}

/// Report the worker's `stop` for a choice whose replay finished by length, as
/// Python's `resolve_finish_reason` does.
fn report_stop(response: &mut ChatCompletionResponse, is_named_tool_choice: bool) {
    for choice in &mut response.choices {
        if choice.finish_reason.as_deref() == Some("length") {
            let tool_calls = !choice.message.tool_calls.is_empty() && !is_named_tool_choice;
            choice.finish_reason = Some(if tool_calls { "tool_calls" } else { "stop" }.to_string());
        }
    }
}

/// Reject payloads that exceed resource bounds before decoding, like Python's
/// `_validate_derender_bounds`.
fn validate_bounds(
    state: &impl RenderContext,
    response: &GenerateTokensResponse,
    prompt_token_ids: &[u32],
) -> Result<(), ApiError> {
    let max_n = state.api_server_options().max_n_sequences;
    let max_model_len = state.text_processor().max_model_len() as usize;
    let max_logprobs = state.text_processor().max_logprobs();

    if i64::try_from(response.choices.len()).is_ok_and(|n| n > max_n) {
        bail_invalid_request!(
            param = "generate_response.choices",
            "choices count ({}) exceeds server maximum ({max_n}).",
            response.choices.len()
        );
    }
    if prompt_token_ids.len() > max_model_len {
        bail_invalid_request!(
            param = "prompt_token_ids",
            "prompt_token_ids length ({}) exceeds max_model_len ({max_model_len}).",
            prompt_token_ids.len()
        );
    }
    let vocab_size = state.text_processor().model_vocab_size();
    for choice in &response.choices {
        let num_tokens = choice.token_ids.as_ref().map_or(0, Vec::len);
        if let Some(&token_id) =
            (choice.token_ids.iter().flatten()).find(|&&token_id| token_id as usize >= vocab_size)
        {
            bail_invalid_request!(
                param = "generate_response.choices",
                "token ID {token_id} in choice {} is out of vocabulary (size {vocab_size}).",
                choice.index
            );
        }
        if num_tokens > max_model_len {
            bail_invalid_request!(
                param = "generate_response.choices",
                "token_ids length ({num_tokens}) in choice {} exceeds max_model_len \
                 ({max_model_len}).",
                choice.index
            );
        }
        let content = (choice.logprobs.as_ref()).and_then(|logprobs| logprobs.content.as_ref());
        // The sampled token can come on top of `max_logprobs` candidates.
        if max_logprobs >= 0
            && content
                .into_iter()
                .flatten()
                .any(|position| position.top_logprobs.len() > max_logprobs as usize + 1)
        {
            bail_invalid_request!(
                param = "generate_response.choices",
                "top_logprobs count in choice {} exceeds max_logprobs ({max_logprobs}).",
                choice.index
            );
        }
    }
    Ok(())
}

/// `prompt_tokens` is caller supplied, so the total can overflow.
fn checked_total_tokens(prompt_tokens: usize, completion_tokens: usize) -> Result<usize, ApiError> {
    prompt_tokens.checked_add(completion_tokens).ok_or_else(|| {
        ApiError::invalid_request(
            format!(
                "prompt_tokens ({prompt_tokens}) + completion_tokens ({completion_tokens}) \
                 overflows the token counter"
            ),
            Some("prompt_tokens"),
        )
    })
}
