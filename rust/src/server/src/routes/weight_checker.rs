// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::error::{ApiError, invalid_request};
use crate::state::AppState;
use crate::utils::utility_call_error;

#[derive(Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WeightCheckerAction {
    Checksum,
    Reset,
    Compare,
    Snapshot,
    CompareSnapshot,
}

#[derive(Debug, Deserialize)]
pub(crate) struct WeightCheckerRequest {
    action: WeightCheckerAction,
    #[serde(default)]
    baseline: Option<BTreeMap<String, String>>,
    #[serde(default)]
    canonical: bool,
    #[serde(default)]
    allow_quant_error: bool,
}

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct SnapshotMismatchDetail {
    max_abs_err: Option<f64>,
    mean_abs_err: Option<f64>,
    num_exceed: i64,
}

#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum WeightCheckerResponse {
    Checksums {
        checksums: BTreeMap<String, String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canonical: Option<bool>,
    },
    Status {
        status: &'static str,
    },
    Compare {
        #[serde(rename = "match")]
        matched: bool,
        mismatches: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canonical: Option<bool>,
    },
    CompareSnapshot {
        #[serde(rename = "match")]
        matched: bool,
        mismatches: Vec<String>,
        details: BTreeMap<String, SnapshotMismatchDetail>,
        comparison_mode: &'static str,
        allow_quant_error: bool,
    },
}

/// Checksum, reset, snapshot, or compare model weights.
pub async fn weight_checker(
    State(state): State<Arc<AppState>>,
    body: Result<Json<WeightCheckerRequest>, JsonRejection>,
) -> Result<Json<WeightCheckerResponse>, ApiError> {
    let Json(body) = body?;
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
    if body.allow_quant_error && body.action != WeightCheckerAction::CompareSnapshot {
        return Err(invalid_request!(
            param = Some("allow_quant_error"),
            "allow_quant_error=true requires action='compare_snapshot'"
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
    let no_args = || {
        (
            Vec::<JsonValue>::new(),
            BTreeMap::<String, JsonValue>::new(),
        )
    };

    if body.action == WeightCheckerAction::Reset {
        let (args, kwargs) = no_args();
        client
            .collective_rpc("reset_weights", None, args, kwargs)
            .await
            .map_err(|error| utility_call_error("reset_weights", error))?;
        return Ok(Json(WeightCheckerResponse::Status { status: "reset" }));
    }
    if body.action == WeightCheckerAction::Snapshot {
        let (args, kwargs) = no_args();
        client
            .collective_rpc("snapshot_weights", None, args, kwargs)
            .await
            .map_err(|error| utility_call_error("snapshot_weights", error))?;
        return Ok(Json(WeightCheckerResponse::Status { status: "snapshot" }));
    }
    if body.action == WeightCheckerAction::CompareSnapshot {
        let mut kwargs = BTreeMap::<String, JsonValue>::new();
        kwargs.insert(
            "allow_quant_error".to_string(),
            JsonValue::Bool(body.allow_quant_error),
        );
        let workers = client
            .collective_rpc("compare_weight_snapshot", None, Vec::new(), kwargs)
            .await
            .map_err(|error| utility_call_error("compare_weight_snapshot", error))?;
        let mut details = BTreeMap::new();
        for worker in workers {
            let worker: BTreeMap<String, SnapshotMismatchDetail> = rmpv::ext::from_value(worker)
                .map_err(|error| {
                    ApiError::server_error(format!("invalid weight snapshot result: {error}"))
                })?;
            for (key, detail) in worker {
                if details.contains_key(&key) {
                    return Err(ApiError::server_error(format!(
                        "Duplicate weight snapshot keys: {key}"
                    )));
                }
                details.insert(key, detail);
            }
        }
        let mismatches: Vec<String> = details.keys().cloned().collect();
        return Ok(Json(WeightCheckerResponse::CompareSnapshot {
            matched: mismatches.is_empty(),
            mismatches,
            details,
            comparison_mode: "snapshot",
            allow_quant_error: body.allow_quant_error,
        }));
    }

    let (args, mut kwargs) = no_args();
    if body.canonical {
        kwargs.insert("canonical".to_string(), JsonValue::Bool(true));
    }
    let workers = client
        .collective_rpc("compute_weight_checksums", None, args, kwargs)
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

    let canonical = body.canonical.then_some(true);
    let Some(baseline) = body.baseline.filter(|_| body.action == WeightCheckerAction::Compare)
    else {
        return Ok(Json(WeightCheckerResponse::Checksums {
            checksums,
            canonical,
        }));
    };
    let mismatches: Vec<String> = checksums
        .keys()
        .chain(baseline.keys())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .filter(|key| checksums.get(*key) != baseline.get(*key))
        .cloned()
        .collect();
    Ok(Json(WeightCheckerResponse::Compare {
        matched: mismatches.is_empty(),
        mismatches,
        canonical,
    }))
}
