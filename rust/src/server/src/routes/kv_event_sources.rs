// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::extract::State;
use vllm_engine_core_client::protocol::handshake::KvEventsConfig;

use crate::state::AppState;
use crate::utils::Json;

/// KV-event publisher config of each data-parallel rank, keyed by rank.
/// `_frontend_endpoint`, this frontend's private address, is reported as
/// `null`, as the Python frontend reports it.
pub async fn kv_event_sources(
    State(state): State<Arc<AppState>>,
) -> Json<BTreeMap<u32, KvEventsConfig>> {
    Json(
        state
            .engine_core_client()
            .ready_responses()
            .into_iter()
            .filter_map(|ready| {
                let mut config = ready.kv_events_config.clone()?;
                config.frontend_endpoint = None;
                Some((ready.data_parallel_rank, config))
            })
            .collect(),
    )
}
