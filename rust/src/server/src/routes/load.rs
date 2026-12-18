// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::extract::State;
use serde::Serialize;

use crate::state::AppState;
use crate::utils::Json;

#[derive(Serialize)]
pub(crate) struct ServerLoadResponse {
    server_load: u64,
}

pub async fn load(State(state): State<Arc<AppState>>) -> Json<ServerLoadResponse> {
    Json(ServerLoadResponse {
        server_load: state.server_load(),
    })
}
