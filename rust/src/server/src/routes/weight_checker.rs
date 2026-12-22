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

#[derive(Debug, Deserialize)]
pub(crate) struct WeightCheckerRequest {
    action: WeightCheckerAction,
    #[serde(default)]
    baseline: Option<BTreeMap<String, String>>,
    #[serde(default)]
    canonical: bool,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum WeightCheckerResponse {
    Checksums {
        checksums: BTreeMap<String, String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canonical: Option<bool>,
    },
    Reset {
        status: &'static str,
    },
    Compare {
        #[serde(rename = "match")]
        matched: bool,
        mismatches: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canonical: Option<bool>,
    },
}

/// Checksum, reset, or compare model weights against a baseline.
pub async fn weight_checker(
    State(state): State<Arc<AppState>>,
    Json(body): Json<WeightCheckerRequest>,
) -> Result<Json<WeightCheckerResponse>, ApiError> {
    if body.canonical
        && !matches!(
            body.action,
            WeightCheckerAction::Checksum | WeightCheckerAction::Compare
        )
    {
        return Err(invalid_request!(
            param = Some("canonical"),
            "canonical=true is only supported for 'checksum' and 'compare'"
        ));
    }
    if body.baseline.is_some() && body.action != WeightCheckerAction::Compare {
        return Err(invalid_request!(
            param = Some("baseline"),
            "baseline is only supported for action='compare'"
        ));
    }
    if body.action == WeightCheckerAction::Compare && body.baseline.is_none() {
        return Err(invalid_request!(
            param = Some("baseline"),
            "action='compare' requires a 'baseline' object"
        ));
    }

    let client = state.engine_core_client();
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

    let checksums = weight_checksums_with_options(client, body.canonical).await?;
    let canonical = body.canonical.then_some(true);
    let Some(baseline) = body.baseline.filter(|_| body.action == WeightCheckerAction::Compare)
    else {
        return Ok(Json(WeightCheckerResponse::Checksums {
            checksums,
            canonical,
        }));
    };
    let mismatches = mismatches(&checksums, &baseline);
    Ok(Json(WeightCheckerResponse::Compare {
        matched: mismatches.is_empty(),
        mismatches,
        canonical,
    }))
}

/// Merge every worker's weight checksums, rejecting duplicate keys.
pub(crate) async fn weight_checksums(
    client: &EngineCoreClient,
) -> Result<BTreeMap<String, String>, ApiError> {
    weight_checksums_with_options(client, false).await
}

async fn weight_checksums_with_options(
    client: &EngineCoreClient,
    canonical: bool,
) -> Result<BTreeMap<String, String>, ApiError> {
    let mut kwargs = BTreeMap::<String, JsonValue>::new();
    if canonical {
        kwargs.insert("canonical".to_string(), JsonValue::Bool(true));
    }
    let workers = client
        .collective_rpc(
            "compute_weight_checksums",
            None,
            Vec::<JsonValue>::new(),
            kwargs,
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
