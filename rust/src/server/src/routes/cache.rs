// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use serde::{Deserialize, Serialize};

use crate::error::{ApiError, bail_invalid_request};
use crate::state::AppState;
use crate::utils::{Json, deserialize_query_bool, utility_call_error};

#[derive(Debug, Default, Deserialize)]
pub(crate) struct ResetPrefixCacheParams {
    #[serde(default, deserialize_with = "deserialize_query_bool")]
    reset_running_requests: bool,
    #[serde(default, deserialize_with = "deserialize_query_bool")]
    reset_external: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct ResetPrefixCacheResponse {
    success: bool,
}

/// Reset the local prefix cache and optionally the connector-managed external
/// cache.
pub async fn reset_prefix_cache(
    State(state): State<Arc<AppState>>,
    params: Result<Query<ResetPrefixCacheParams>, QueryRejection>,
) -> Result<Json<ResetPrefixCacheResponse>, ApiError> {
    let Query(params) = params?;
    let success = state
        .engine_core_client()
        .reset_prefix_cache(params.reset_running_requests, params.reset_external)
        .await
        .map_err(|error| utility_call_error("reset_prefix_cache", error))?;

    Ok(Json(ResetPrefixCacheResponse { success }))
}

/// Reset the multi-modal cache.
pub async fn reset_mm_cache(State(state): State<Arc<AppState>>) -> Result<StatusCode, ApiError> {
    // TODO: clear the cache of an external processor too.
    if state.chat.has_external_mm_processor() {
        bail_invalid_request!(
            "/reset_mm_cache is not supported with an external multimodal processor, whose cache \
             the Rust frontend cannot clear."
        );
    }
    state
        .engine_core_client()
        .reset_mm_cache()
        .await
        .map_err(|error| utility_call_error("reset_mm_cache", error))?;

    // Also clear the frontend-side (P0) shm cache so both sides stay in sync.
    if let Some(cache) = state.chat.mm_processor_cache() {
        cache.clear();
    }

    Ok(StatusCode::OK)
}

/// Reset the encoder cache.
pub async fn reset_encoder_cache(
    State(state): State<Arc<AppState>>,
) -> Result<StatusCode, ApiError> {
    state
        .engine_core_client()
        .reset_encoder_cache()
        .await
        .map_err(|error| utility_call_error("reset_encoder_cache", error))?;

    Ok(StatusCode::OK)
}
