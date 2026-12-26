// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::extract::State;
use serde::Serialize;

use crate::state::AppState;
use crate::utils::Json;

#[derive(Serialize)]
pub(crate) struct VersionResponse {
    version: String,
    rust_frontend_version: &'static str,
}

/// Get engine and Rust frontend version metadata.
pub async fn version(State(state): State<Arc<AppState>>) -> Json<VersionResponse> {
    let version = state.llm().info().vllm_version.clone();

    Json(VersionResponse {
        version,
        rust_frontend_version: vllm_build_info::version(),
    })
}
