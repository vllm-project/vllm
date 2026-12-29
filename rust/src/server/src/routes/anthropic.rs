// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod convert;
mod response;
mod stream;
mod types;
mod validate;

use std::sync::Arc;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use tracing::Instrument as _;
use vllm_chat::ChatTokenUsage;

use self::convert::prepare_chat_request;
pub(super) use self::convert::prepare_messages_request;
use self::response::{
    AnthropicError, OutputLimits, convert_output_blocks, convert_usage, messages_request_error,
    stop_delta,
};
pub(super) use self::types::MessagesRequest;
use self::types::{
    ContextManagement, CountTokensResponse, MessagesInput, MessagesResponse, MessagesStopReason,
};
use crate::config::ApiServerOptions;
use crate::error::{ApiError, chat_request_error, text_request_error};
use crate::routes::openai::utils::validate_max_output_tokens;
use crate::routes::output_log::{LoggedOutput, assistant_output_text};
use crate::state::AppState;
use crate::utils::{InstrumentStreamExt as _, Json, resolve_request_context, sse_response};

pub(super) async fn count_tokens(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<MessagesInput>, ApiError>,
) -> Result<impl IntoResponse, AnthropicError> {
    let Json(body) = body?;
    let model_resolution = state.resolve_model_with_loras(Some(&body.model)).await;
    let ctx = resolve_request_context(&headers, "msg_", None)?;
    let request = prepare_chat_request(body, &model_resolution, ctx)?;
    let text_request = state
        .chat
        .request_processor()
        .prepare_for_tokenization(request)
        .await
        .map_err(|error| chat_request_error("count_tokens failed", error))?;
    let tokens = state
        .chat
        .text()
        .request_processor()
        .tokenize(text_request)
        .map_err(|error| text_request_error("count_tokens failed", error))?;
    Ok(Json(CountTokensResponse {
        input_tokens: tokens.len(),
        context_management: ContextManagement {
            original_input_tokens: tokens.len(),
        },
    }))
}

pub(super) async fn messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Json<MessagesRequest>, ApiError>,
) -> Result<Response, AnthropicError> {
    let Json(body) = body?;
    let model_resolution = state
        .resolve_model_with_default_mm_loras(Some(&body.input.model), body.media_modalities())
        .await;
    let options = state.api_server_options;
    let limits = OutputLimits {
        max_tokens: body.max_tokens,
        max_model_len: state.chat.text().llm().info().max_model_len,
    };
    let count_reasoning_tokens = state.chat.reasoning_parser_name().is_some();
    let ctx = resolve_request_context(&headers, "msg_", None)?;
    let request = prepare_messages_request(body, &model_resolution, ctx)?;
    validate_max_output_tokens(
        "max_tokens",
        request.sampling_params.max_tokens,
        limits.max_model_len,
    )?;
    let stream_requested = request.intermediate;
    let request_id = request.request_id.clone();
    let response_model = model_resolution.response_model();
    let span = tracing::info_span!("messages", request_id = %request_id, engine_request_id = tracing::field::Empty);
    let event_stream = state
        .chat
        .chat(request)
        .instrument(span.clone())
        .await
        .map_err(|error| messages_request_error("failed to submit Messages request", error))?;
    if stream_requested {
        return Ok(sse_response(
            stream::messages_stream(
                event_stream,
                request_id,
                response_model,
                options,
                limits,
                count_reasoning_tokens,
            )
            .instrument_stream(span),
            options.sse_keep_alive_interval,
        ));
    }
    let response = async {
        let completion = event_stream
            .collect_message()
            .await
            .map_err(|error| chat_request_error("failed to collect Messages response", error))?;
        let stop = stop_delta(
            &completion.finish_reason,
            &completion.message,
            completion.usage.engine,
            limits,
        )?;
        let log_text = options
            .log_outputs
            .logs_complete()
            .then(|| assistant_output_text(&completion.message));
        let content = convert_output_blocks(completion.message.content, stop.stop_reason)?;
        log_message_completion(
            options,
            &response_model,
            log_text.as_deref(),
            completion.usage,
            stop.stop_reason,
            LoggedOutput::Response,
            Some(&completion.token_ids),
        );
        Ok::<_, ApiError>(MessagesResponse {
            id: request_id,
            role: "assistant",
            content,
            model: response_model,
            stop_reason: stop.stop_reason,
            stop_sequence: stop.stop_sequence,
            usage: convert_usage(
                completion.usage.engine,
                options.enable_prompt_tokens_details,
                count_reasoning_tokens.then_some(completion.usage.reasoning_tokens),
            ),
            kv_transfer_params: completion.kv_transfer_params,
            ec_transfer_params: completion.ec_transfer_params,
        })
    }
    .instrument(span)
    .await?;
    Ok(Json(response).into_response())
}

fn log_message_completion(
    options: ApiServerOptions,
    model: &str,
    log_text: Option<&str>,
    usage: ChatTokenUsage,
    reason: Option<MessagesStopReason>,
    kind: LoggedOutput,
    token_ids: Option<&[u32]>,
) {
    let logged_reason = reason.as_ref().map(MessagesStopReason::as_str);
    if options.enable_log_requests {
        tracing::info!(
            %model,
            prompt_tokens = usage.prompt_token_count,
            output_tokens = usage.output_token_count,
            finish_reason = logged_reason,
            "Messages finished"
        );
    }
    if let Some(text) = log_text.filter(|text| !text.is_empty()) {
        options.log_outputs.log(kind, text, token_ids, logged_reason);
    }
}
