// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use serde::Deserialize;
use tracing::info;
use vllm_engine_core_client::Error as EngineCoreClientError;

use crate::error::ApiError;
use crate::state::AppState;
use crate::utils::Json;
use crate::utils::utility_call_error;

#[derive(Debug, Default, Deserialize)]
pub(crate) struct StartProfileRequest {
    profile_prefix: Option<String>,
    delay_iterations: Option<u64>,
    max_iterations: Option<u64>,
    profiler_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
}

/// Start profiling the engine.
pub async fn start_profile(
    State(state): State<Arc<AppState>>,
    body: Bytes,
) -> Result<StatusCode, ApiError> {
    let body = if body.is_empty() {
        StartProfileRequest::default()
    } else {
        Json::<Option<StartProfileRequest>>::from_bytes(&body)?.0.unwrap_or_default()
    };
    info!("starting profiler");
    state
        .engine_core_client()
        .start_profile(
            body.profile_prefix.as_deref(),
            body.delay_iterations,
            body.max_iterations,
            body.profiler_kwargs.as_ref(),
        )
        .await
        .map_err(|error| match error {
            EngineCoreClientError::ProfileAlreadyActive => ApiError::conflict(
                "A profiling session is already active. Call /stop_profile before starting \
                 another session."
                    .to_string(),
            ),
            EngineCoreClientError::InvalidProfilePrefix => {
                ApiError::invalid_request(error.to_string(), Some("profile_prefix"))
            }
            error => utility_call_error("start_profile", error),
        })?;
    info!("profiler started");
    Ok(StatusCode::OK)
}

/// Stop profiling the engine.
pub async fn stop_profile(State(state): State<Arc<AppState>>) -> Result<StatusCode, ApiError> {
    info!("stopping profiler");
    state
        .engine_core_client()
        .stop_profile(None)
        .await
        .map_err(|error| utility_call_error("stop_profile", error))?;
    info!("profiler stopped");
    Ok(StatusCode::OK)
}
