// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use serde::Deserialize;

use crate::error::ApiError;
use crate::state::AppState;
use crate::utils::utility_call_error;

/// One request ID or a list of them, as Python's `AbortRequestsRequest` takes.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum RequestIds {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
pub(crate) struct InferenceAbortRequestsRequest {
    request_ids: RequestIds,
}

/// `/inference/v1/abort_requests`: abort in-flight requests by the external IDs
/// their responses carry, such as `chatcmpl-{request_id}` or, for one prompt of
/// a batch, `cmpl-{request_id}-{index}`. Unknown or finished IDs are ignored,
/// and an empty list aborts nothing.
pub async fn abort_requests_by_id(
    State(state): State<Arc<AppState>>,
    body: Result<Json<InferenceAbortRequestsRequest>, JsonRejection>,
) -> Result<StatusCode, ApiError> {
    let Json(body) = body?;
    let request_ids = match body.request_ids {
        RequestIds::One(request_id) => vec![request_id],
        RequestIds::Many(request_ids) => request_ids,
    };
    if request_ids.is_empty() {
        return Ok(StatusCode::OK);
    }

    state
        .chat
        .abort(&request_ids)
        .await
        .map_err(|error| utility_call_error("abort_requests", error))?;

    Ok(StatusCode::OK)
}

#[derive(Debug, Deserialize)]
pub(crate) struct AbortRequestsRequest {
    request_ids: Option<Vec<String>>,
}

pub async fn abort_requests(
    State(state): State<Arc<AppState>>,
    body: Result<Json<AbortRequestsRequest>, JsonRejection>,
) -> Result<StatusCode, ApiError> {
    let Json(body) = body?;
    // Empty/missing `request_ids` aborts all in-flight requests.
    let request_ids = body.request_ids.unwrap_or_default();

    state
        .chat
        .abort(&request_ids)
        .await
        .map_err(|error| utility_call_error("abort_requests", error))?;

    Ok(StatusCode::OK)
}
