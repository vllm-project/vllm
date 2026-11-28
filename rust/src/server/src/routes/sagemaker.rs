// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! SageMaker's single inference entry point.
//!
//! Original Python definition:
//! <https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/serve/sagemaker/api_router.py>

use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::Response;
use serde_json::Value;

use crate::error::{ApiError, invalid_request};
use crate::routes::openai::{self, ChatCompletionRequest, CompletionRequest};
use crate::state::AppState;

/// For SageMaker, routes requests based on the request type.
///
/// The body goes to the first endpoint whose request type it parses as: chat
/// completions, then completions. If none fits, the body goes to the endpoint
/// of the first type whose required fields it has, i.e. the type the client
/// most likely meant, which reports the error as it would for its own route.
// TODO: also try the pooling request types once their endpoints exist.
pub async fn invocations(
    state: State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let chat = Json::<ChatCompletionRequest>::from_bytes(&body);
    if chat.is_ok() {
        return openai::chat_completions(state, headers, chat).await;
    }
    let completion = Json::<CompletionRequest>::from_bytes(&body);
    if completion.is_ok() {
        return openai::completions(state, headers, completion).await;
    }

    // `messages` is the only required field of a chat completion request; a
    // completion request has none, so it takes any other object.
    match serde_json::from_slice::<Value>(&body) {
        Ok(Value::Object(fields)) if fields.contains_key("messages") => {
            openai::chat_completions(state, headers, chat).await
        }
        Ok(Value::Object(_)) => openai::completions(state, headers, completion).await,
        Ok(_) => Err(invalid_request!(
            "Cannot find suitable handler for request. Expected one of: \
             ['ChatCompletionRequest', 'CompletionRequest']"
        )),
        // Not JSON at all: report the syntax error as the endpoints do.
        Err(_) => openai::chat_completions(state, headers, chat).await,
    }
}
