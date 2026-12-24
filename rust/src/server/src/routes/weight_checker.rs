// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use axum::extract::State;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::error::{ApiError, invalid_request};
use crate::state::AppState;
use crate::utils::Json;
use crate::utils::utility_call_error;
use vllm_engine_core_client::EngineCoreClient;

#[derive(Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WeightCheckerAction {
    Checksum,
    Reset,
    Compare,
}

#[derive(Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WeightCheckerModel {
    #[default]
    Target,
    Draft,
    Both,
}

impl WeightCheckerModel {
    /// Name the Python worker expects; serde would encode the enum as a tuple.
    fn as_str(&self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::Draft => "draft",
            Self::Both => "both",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WeightHashAlgorithm {
    #[default]
    Sha256,
    Blake3,
}

#[derive(Debug, Deserialize)]
pub(crate) struct WeightCheckerRequest {
    action: WeightCheckerAction,
    #[serde(default)]
    baseline: Option<BTreeMap<String, String>>,
    #[serde(default)]
    model: WeightCheckerModel,
    hash_algorithm: Option<WeightHashAlgorithm>,
    baseline_hash_algorithm: Option<WeightHashAlgorithm>,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum WeightCheckerResponse {
    Checksums {
        checksums: BTreeMap<String, String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        hash_algorithm: Option<WeightHashAlgorithm>,
    },
    Reset {
        status: &'static str,
    },
    Compare {
        #[serde(rename = "match")]
        matched: bool,
        mismatches: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        hash_algorithm: Option<WeightHashAlgorithm>,
    },
}

/// Checksum, reset, or compare model weights against a baseline.
pub async fn weight_checker(
    State(state): State<Arc<AppState>>,
    Json(body): Json<WeightCheckerRequest>,
) -> Result<Json<WeightCheckerResponse>, ApiError> {
    let client = state.engine_core_client();
    if body.action == WeightCheckerAction::Compare && body.baseline.is_none() {
        return Err(invalid_request!(
            param = Some("baseline"),
            "action='compare' requires a 'baseline' object"
        ));
    }
    if body.action == WeightCheckerAction::Compare {
        validate_baseline_hash_algorithm(body.hash_algorithm, body.baseline_hash_algorithm)?;
    }
    if body.model != WeightCheckerModel::Target {
        // Check every worker before any of them changes its weights.
        let reset = body.action == WeightCheckerAction::Reset;
        let conflicts = client
            .collective_rpc(
                "weight_checker_conflict",
                None,
                (body.model.as_str(), reset),
                BTreeMap::<String, JsonValue>::new(),
            )
            .await
            .map_err(|error| utility_call_error("weight_checker_conflict", error))?;
        if let Some(message) = conflicts.iter().find_map(|c| c.as_str()) {
            return Err(ApiError::Conflict {
                message: message.to_string(),
            });
        }
    }
    if body.action == WeightCheckerAction::Reset {
        client
            .collective_rpc(
                "reset_weights",
                None,
                (body.model.as_str(),),
                BTreeMap::<String, JsonValue>::new(),
            )
            .await
            .map_err(|error| utility_call_error("reset_weights", error))?;
        return Ok(Json(WeightCheckerResponse::Reset { status: "reset" }));
    }

    let checksums =
        weight_checksums(client, body.model, body.hash_algorithm.unwrap_or_default()).await?;
    let Some(baseline) = body.baseline.filter(|_| body.action == WeightCheckerAction::Compare)
    else {
        return Ok(Json(WeightCheckerResponse::Checksums {
            checksums,
            hash_algorithm: body.hash_algorithm,
        }));
    };
    let mismatches = mismatches(&checksums, &baseline);
    Ok(Json(WeightCheckerResponse::Compare {
        matched: mismatches.is_empty(),
        mismatches,
        hash_algorithm: body.hash_algorithm,
    }))
}

/// Legacy baselines use SHA-256; an opt-in BLAKE3 comparison must identify its baseline.
pub(crate) fn validate_baseline_hash_algorithm(
    hash_algorithm: Option<WeightHashAlgorithm>,
    baseline_hash_algorithm: Option<WeightHashAlgorithm>,
) -> Result<(), ApiError> {
    if hash_algorithm.unwrap_or_default() != baseline_hash_algorithm.unwrap_or_default() {
        return Err(invalid_request!(
            param = Some("baseline_hash_algorithm"),
            "baseline_hash_algorithm must match hash_algorithm"
        ));
    }
    Ok(())
}

/// Merge every worker's weight checksums, rejecting duplicate keys.
pub(crate) async fn weight_checksums(
    client: &EngineCoreClient,
    model: WeightCheckerModel,
    hash_algorithm: WeightHashAlgorithm,
) -> Result<BTreeMap<String, String>, ApiError> {
    let args = match hash_algorithm {
        WeightHashAlgorithm::Sha256 => vec![JsonValue::from(model.as_str())],
        WeightHashAlgorithm::Blake3 => {
            vec![JsonValue::from(model.as_str()), JsonValue::from("blake3")]
        }
    };
    let workers = client
        .collective_rpc(
            "compute_weight_checksums",
            None,
            args,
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
