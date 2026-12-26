// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::extract::State;
use serde::{Deserialize, Serialize};

use crate::error::ApiError;
use crate::routes::openai::utils::types::StringOrArray;
use crate::state::AppState;
use crate::utils::Json;
use crate::utils::utility_call_error;

#[derive(Debug, Deserialize)]
pub(crate) struct AbortRequestsRequest {
    request_ids: Option<StringOrArray>,
}

#[derive(Debug, Serialize)]
pub(crate) struct AbortRequestsResponse {
    status: &'static str,
    /// The number of listed request IDs, or of engine requests in flight when
    /// aborting all.
    aborted: usize,
}

/// Abort in-flight requests without pausing the scheduler.
pub async fn abort_requests(
    State(state): State<Arc<AppState>>,
    Json(body): Json<AbortRequestsRequest>,
) -> Result<Json<AbortRequestsResponse>, ApiError> {
    // Empty/missing `request_ids` aborts all in-flight requests.
    let request_ids = body.request_ids.map(StringOrArray::into_vec).unwrap_or_default();

    let in_flight = state
        .chat
        .abort(&request_ids)
        .await
        .map_err(|error| utility_call_error("abort_requests", error))?;

    // Like Python, a listed ID counts even when nothing is in flight for it.
    let aborted = if request_ids.is_empty() {
        in_flight
    } else {
        request_ids.len()
    };
    Ok(Json(AbortRequestsResponse {
        status: "aborted",
        aborted,
    }))
}
