// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use axum::extract::State;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

use crate::error::ApiError;
use crate::state::AppState;
use crate::utils::Json;
use crate::utils::utility_call_error;
use vllm_engine_core_client::{EngineCoreClient, Error as EngineCoreClientError};

// Require strings: externally tagged enums also accept objects like {"reset": null}.
#[derive(Debug, Deserialize)]
#[serde(variant_identifier, rename_all = "snake_case")]
enum WeightCheckerAction {
    Checksum,
    Reset,
    Compare,
}

#[derive(Debug, Default, Deserialize)]
#[serde(variant_identifier, rename_all = "snake_case")]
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

#[derive(Debug)]
pub(crate) struct WeightCheckerRequest {
    action: WeightCheckerAction,
    model: WeightCheckerModel,
    baseline: Option<BTreeMap<String, String>>,
}

// Require a JSON object with known fields only: derived Deserialize also accepts
// positional arrays like ["reset", "draft", null], even with deny_unknown_fields.
impl<'de> Deserialize<'de> for WeightCheckerRequest {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            Action,
            Model,
            Baseline,
        }

        struct RequestVisitor;

        impl<'de> serde::de::Visitor<'de> for RequestVisitor {
            type Value = WeightCheckerRequest;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a weight checker request object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut action = None;
                let mut model = None;
                let mut baseline = None;

                while let Some(key) = map.next_key::<Field>()? {
                    match key {
                        Field::Action => {
                            if action.is_some() {
                                return Err(serde::de::Error::duplicate_field("action"));
                            }
                            action = Some(map.next_value()?);
                        }
                        Field::Model => {
                            if model.is_some() {
                                return Err(serde::de::Error::duplicate_field("model"));
                            }
                            model = Some(map.next_value()?);
                        }
                        Field::Baseline => {
                            if baseline.is_some() {
                                return Err(serde::de::Error::duplicate_field("baseline"));
                            }
                            baseline = Some(map.next_value()?);
                        }
                    }
                }

                Ok(WeightCheckerRequest {
                    action: action.ok_or_else(|| serde::de::Error::missing_field("action"))?,
                    model: model.unwrap_or_default(),
                    baseline: baseline.flatten(),
                })
            }
        }

        deserializer.deserialize_map(RequestVisitor)
    }
}

const WEIGHT_CHECKER_CONFLICT_PREFIX: &str = "Weight checker conflict: ";
const MULTIPROC_ERROR_SUFFIX: &str = "', please check the stack trace above for the root cause";
const DISTRIBUTED_RESET_CONFLICT_NOTE: &str = "In distributed runs, other workers may already have reset their weights. Keep inference paused until all affected weights are restored.";

fn extract_weight_checker_conflict(error: &EngineCoreClientError) -> Option<String> {
    match error {
        EngineCoreClientError::UtilityCallFailed { message, .. } => {
            let (_, tail) = message.split_once(WEIGHT_CHECKER_CONFLICT_PREFIX)?;
            let reason = tail.lines().next().unwrap_or(tail);
            Some(reason.strip_suffix(MULTIPROC_ERROR_SUFFIX).unwrap_or(reason).to_string())
        }
        EngineCoreClientError::Shared(inner) => extract_weight_checker_conflict(inner),
        _ => None,
    }
}

fn weight_checker_error(method: &str, error: EngineCoreClientError, is_reset: bool) -> ApiError {
    if let Some(reason) = extract_weight_checker_conflict(&error) {
        let message = if is_reset {
            format!("{reason} {DISTRIBUTED_RESET_CONFLICT_NOTE}")
        } else {
            reason
        };
        return ApiError::Conflict { message };
    }
    utility_call_error(method, error)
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
    },
}

/// Checksum, reset, or compare model weights against a baseline.
pub async fn weight_checker(
    State(state): State<Arc<AppState>>,
    Json(body): Json<WeightCheckerRequest>,
) -> Result<Json<WeightCheckerResponse>, ApiError> {
    let client = state.engine_core_client();
    let response = match body.action {
        WeightCheckerAction::Checksum => WeightCheckerResponse::Checksums {
            checksums: weight_checksums(client, body.model).await?,
        },
        WeightCheckerAction::Compare => {
            let baseline = body.baseline.ok_or_else(|| {
                ApiError::json_parse_error("action='compare' requires a 'baseline' object", None)
            })?;
            let mismatches = mismatches(&weight_checksums(client, body.model).await?, &baseline);
            WeightCheckerResponse::Compare {
                matched: mismatches.is_empty(),
                mismatches,
            }
        }
        WeightCheckerAction::Reset => {
            client
                .collective_rpc(
                    "reset_weights",
                    None,
                    vec![JsonValue::String(body.model.as_str().to_string())],
                    BTreeMap::<String, JsonValue>::new(),
                )
                .await
                .map_err(|error| weight_checker_error("reset_weights", error, true))?;
            WeightCheckerResponse::Reset { status: "reset" }
        }
    };
    Ok(Json(response))
}

/// Merge every worker's weight checksums, rejecting duplicate keys.
pub(crate) async fn weight_checksums(
    client: &EngineCoreClient,
    model: WeightCheckerModel,
) -> Result<BTreeMap<String, String>, ApiError> {
    let workers = client
        .collective_rpc(
            "compute_weight_checksums",
            None,
            vec![JsonValue::String(model.as_str().to_string())],
            BTreeMap::<String, JsonValue>::new(),
        )
        .await
        .map_err(|error| weight_checker_error("compute_weight_checksums", error, false))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_checker_error_maps_conflicts_and_preserves_server_errors() {
        let reason = "Cannot reset weights during an active or incomplete weight update.";
        for message in [
            format!(
                "Call to collective_rpc method failed: {WEIGHT_CHECKER_CONFLICT_PREFIX}{reason}"
            ),
            format!(
                "Call to collective_rpc method failed: Worker failed with error '{WEIGHT_CHECKER_CONFLICT_PREFIX}{reason}{MULTIPROC_ERROR_SUFFIX}"
            ),
        ] {
            let make_err = || EngineCoreClientError::UtilityCallFailed {
                method: "collective_rpc".to_string(),
                call_id: 1_u64.into(),
                message: message.clone(),
            };
            match weight_checker_error("reset_weights", make_err(), true) {
                ApiError::Conflict { message } => {
                    assert_eq!(
                        message,
                        format!("{reason} {DISTRIBUTED_RESET_CONFLICT_NOTE}")
                    );
                }
                other => panic!("expected conflict for reset, got {other:?}"),
            }
            match weight_checker_error(
                "compute_weight_checksums",
                EngineCoreClientError::Shared(Arc::new(make_err())),
                false,
            ) {
                ApiError::Conflict { message } => assert_eq!(message, reason),
                other => panic!("expected conflict for checksum, got {other:?}"),
            }
        }

        let server_err = EngineCoreClientError::UtilityCallFailed {
            method: "collective_rpc".to_string(),
            call_id: 2_u64.into(),
            message: "Call to collective_rpc method failed: CUDA out of memory".to_string(),
        };
        assert!(matches!(
            weight_checker_error("reset_weights", server_err, true),
            ApiError::ServerError { .. }
        ));
    }
}
