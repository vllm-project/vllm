// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use axum::extract::State;
use serde::{Deserialize, Serialize};

use crate::error::ApiError;
use crate::state::AppState;
use crate::utils::Json;
use crate::utils::utility_call_error;
use vllm_engine_core_client::EngineCoreClient;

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

#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum WorkerChecksums {
    Ok { checksums: BTreeMap<String, String> },
    Conflict { error: String },
}

#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum WeightResetResult {
    Ok,
    Conflict { error: String },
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
            let results: Vec<WeightResetResult> = client
                .call_utility("reset_weights", (body.model.as_str(),))
                .await
                .map_err(|error| utility_call_error("reset_weights", error))?;
            for result in results {
                if let WeightResetResult::Conflict { error } = result {
                    return Err(ApiError::Conflict { message: error });
                }
            }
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
    let results: Vec<Vec<WorkerChecksums>> = client
        .call_utility("compute_weight_checksums", (model.as_str(),))
        .await
        .map_err(|error| utility_call_error("compute_weight_checksums", error))?;
    let mut checksums = BTreeMap::new();
    for worker in results.into_iter().flatten() {
        let worker = match worker {
            WorkerChecksums::Ok { checksums } => checksums,
            WorkerChecksums::Conflict { error } => {
                return Err(ApiError::Conflict { message: error });
            }
        };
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
