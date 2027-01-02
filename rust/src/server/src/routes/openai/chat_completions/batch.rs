// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `/v1/chat/completions/batch`: several conversations in one request, each
//! answered as its own chat completion.

use std::result::Result;
use std::sync::Arc;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse as _, Response};
use futures::future;
use tracing::Instrument as _;

use super::collect_chat_completion;
use super::convert::{ResponseOptions, prepare_conversation};
use super::types::{BatchChatCompletionRequest, media_modalities};
use super::validate::validate_batch_request;
use crate::error::{ApiError, chat_request_error};
use crate::routes::openai::utils::choices::merge_batch_choice_responses;
use crate::routes::openai::utils::validate_max_output_tokens;
use crate::state::AppState;
use crate::utils::{Json, resolve_request_context, unix_timestamp};

/// Run the conversations of one request concurrently and return one choice per
/// conversation, in order.
pub async fn batch_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(mut body): Json<BatchChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let api_server_options = state.api_server_options;
    validate_batch_request(&body, api_server_options.max_completion_prompts)?;
    let request_context =
        resolve_request_context(&headers, "chatcmpl-", body.request_id.as_deref())?;
    let request_id = request_context.request_id.clone();
    let conversations = std::mem::take(&mut body.messages);
    let requested_model = body.model.as_deref().filter(|model| !model.is_empty());
    // Like Python, the response does not name an adapter that only the media of
    // one conversation selected.
    let response_model = state.resolve_model_with_loras(requested_model).await.response_model();

    let mut prepared = Vec::with_capacity(conversations.len());
    for messages in conversations {
        let lora_resolution = state
            .resolve_model_with_default_mm_loras(requested_model, media_modalities(&messages))
            .await;
        prepared.push(prepare_conversation(
            body.clone(),
            messages,
            &lora_resolution,
            request_context.clone(),
        )?);
    }

    let request_span = tracing::info_span!(
        "batch_chat_completions",
        request_id = %request_id,
        engine_request_id = tracing::field::Empty,
    );
    let mut chat_streams = Vec::with_capacity(prepared.len());
    for (index, conversation) in prepared.into_iter().enumerate() {
        let mut chat_request = conversation.chat_request;
        validate_max_output_tokens(
            "max_completion_tokens",
            chat_request.sampling_params.max_tokens,
            state.llm().info().max_model_len,
        )?;
        chat_request.request_id = format!("{request_id}_{index}");
        // `echo` asks for prompt logprobs, which the response has no place for.
        chat_request.sampling_params.prompt_logprobs = None;
        let options = ResponseOptions {
            include_prompt_logprobs: false,
            ..conversation.options
        };
        let chat_stream = state
            .chat
            .chat(chat_request)
            .instrument(request_span.clone())
            .await
            .map_err(|error| chat_request_error("failed to submit chat request", error))?;
        chat_streams.push((chat_stream, options));
    }

    let created = unix_timestamp();
    let count_reasoning_tokens = state.chat.reasoning_parser_name().is_some();
    let responses = future::try_join_all(chat_streams.into_iter().map(|(chat_stream, options)| {
        collect_chat_completion(
            chat_stream,
            request_id.clone(),
            response_model.clone(),
            created,
            state.system_fingerprint.clone(),
            api_server_options,
            count_reasoning_tokens,
            options,
        )
    }))
    .instrument(request_span)
    .await?;
    let mut response = merge_batch_choice_responses(
        responses.into_iter().map(|response| vec![response]).collect(),
    );
    // The first conversation's prompt; Python leaves the field empty.
    response.prompt_token_ids = None;
    Ok(Json(response).into_response())
}
