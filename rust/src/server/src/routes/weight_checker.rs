// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use sha2::{Digest, Sha256};

use crate::error::{ApiError, invalid_request};
use crate::state::AppState;
use crate::utils::utility_call_error;
use vllm_engine_core_client::EngineCoreClient;

#[derive(Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WeightCheckerAction {
    Checksum,
    Reset,
    Compare,
    UpdateAttemptId,
}

#[derive(Debug, Deserialize)]
pub(crate) struct WeightCheckerRequest {
    action: WeightCheckerAction,
    #[serde(default)]
    baseline: Option<BTreeMap<String, String>>,
    update_attempt_id: Option<String>,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum WeightCheckerResponse {
    Checksums {
        checksums: BTreeMap<String, String>,
    },
    Reset {
        status: &'static str,
    },
    Compare {
        #[serde(rename = "match")]
        matched: bool,
        mismatches: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        update_attempt_id: Option<String>,
    },
    UpdateAttemptId {
        update_attempt_id: String,
    },
}

#[derive(Deserialize)]
struct EngineWeightSnapshot {
    dp_rank: u32,
    snapshot_id: String,
    checksums: BTreeMap<String, String>,
}

/// Checksum, reset, or compare model weights against a baseline.
pub async fn weight_checker(
    State(state): State<Arc<AppState>>,
    body: Result<Json<WeightCheckerRequest>, JsonRejection>,
) -> Result<Json<WeightCheckerResponse>, ApiError> {
    let Json(body) = body?;
    let client = state.engine_core_client();
    if body.update_attempt_id.is_some() && body.action != WeightCheckerAction::Compare {
        return Err(invalid_request!(
            param = Some("update_attempt_id"),
            "'update_attempt_id' requires action='compare'"
        ));
    }
    if body.action == WeightCheckerAction::UpdateAttemptId {
        return Ok(Json(WeightCheckerResponse::UpdateAttemptId {
            update_attempt_id: weight_snapshot(client, false).await?.0,
        }));
    }
    if body.action == WeightCheckerAction::Reset {
        client
            .collective_rpc(
                "reset_weights",
                None,
                Vec::<JsonValue>::new(),
                BTreeMap::<String, JsonValue>::new(),
            )
            .await
            .map_err(|error| utility_call_error("reset_weights", error))?;
        return Ok(Json(WeightCheckerResponse::Reset { status: "reset" }));
    }
    if body.action == WeightCheckerAction::Compare && body.baseline.is_none() {
        return Err(invalid_request!(
            param = Some("baseline"),
            "action='compare' requires a 'baseline' object"
        ));
    }

    let checksums = match &body.update_attempt_id {
        Some(expected) => checked_weight_checksums(client, expected).await?,
        None => weight_checksums(client).await?,
    };
    let Some(baseline) = body.baseline.filter(|_| body.action == WeightCheckerAction::Compare)
    else {
        return Ok(Json(WeightCheckerResponse::Checksums { checksums }));
    };
    let mismatches = mismatches(&checksums, &baseline);
    Ok(Json(WeightCheckerResponse::Compare {
        matched: mismatches.is_empty(),
        mismatches,
        update_attempt_id: body.update_attempt_id,
    }))
}

async fn weight_snapshot(
    client: &EngineCoreClient,
    include_checksums: bool,
) -> Result<(String, BTreeMap<String, String>), ApiError> {
    let unavailable = || ApiError::conflict("Weight update attempt identity is unavailable");
    let engine_indices = client.engine_indices();
    let per_engine: Vec<Option<EngineWeightSnapshot>> = client
        .call_utility("get_weight_checker_snapshot", (include_checksums,))
        .await
        .map_err(|error| utility_call_error("get_weight_checker_snapshot", error))?;
    if per_engine.is_empty()
        || per_engine.len() != engine_indices.len()
        || engine_indices.iter().collect::<BTreeSet<_>>().len() != engine_indices.len()
    {
        return Err(unavailable());
    }
    let mut snapshots = BTreeMap::new();
    let mut checksums = BTreeMap::new();
    for (engine, index) in per_engine.into_iter().zip(engine_indices) {
        let engine = engine.ok_or_else(unavailable)?;
        if engine.dp_rank != index {
            return Err(unavailable());
        }
        snapshots.insert(index, engine.snapshot_id);
        checksums.extend(engine.checksums);
    }
    let mut identity = Sha256::new();
    for (rank, snapshot_id) in snapshots {
        identity.update(format!("{rank}:{snapshot_id}\n"));
    }
    Ok((format!("{:x}", identity.finalize()), checksums))
}

async fn checked_weight_checksums(
    client: &EngineCoreClient,
    expected: &str,
) -> Result<BTreeMap<String, String>, ApiError> {
    let changed = || ApiError::conflict("Weight update attempt identity changed");
    let (before, _) = weight_snapshot(client, false).await?;
    if before != expected {
        return Err(changed());
    }
    let (during, checksums) = weight_snapshot(client, true).await?;
    let (after, _) = weight_snapshot(client, false).await?;
    if during != expected || after != expected {
        return Err(changed());
    }
    Ok(checksums)
}

/// Merge every worker's weight checksums, rejecting duplicate keys.
pub(crate) async fn weight_checksums(
    client: &EngineCoreClient,
) -> Result<BTreeMap<String, String>, ApiError> {
    let workers = client
        .collective_rpc(
            "compute_weight_checksums",
            None,
            Vec::<JsonValue>::new(),
            BTreeMap::<String, JsonValue>::new(),
        )
        .await
        .map_err(|error| utility_call_error("compute_weight_checksums", error))?;
    let mut checksums = BTreeMap::new();
    for worker in workers {
        let worker: BTreeMap<String, String> = rmpv::ext::from_value(worker).map_err(|error| {
            ApiError::server_error(format!("invalid weight checksums: {error}"))
        })?;
        for (key, digest) in worker {
            if checksums.contains_key(&key) {
                return Err(ApiError::server_error(format!(
                    "Duplicate weight checksum keys: {key}"
                )));
            }
            checksums.insert(key, digest);
        }
    }
    Ok(checksums)
}

/// Keys whose digest differs from the baseline or is missing on either side.
pub(crate) fn mismatches(
    checksums: &BTreeMap<String, String>,
    baseline: &BTreeMap<String, String>,
) -> Vec<String> {
    checksums
        .keys()
        .chain(baseline.keys())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .filter(|key| checksums.get(*key) != baseline.get(*key))
        .cloned()
        .collect()
}
