// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::extract::State;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use vllm_metrics::METRICS;

use crate::error::{ApiError, invalid_request};
use crate::routes::rl::weight_checker::{
    WeightCheckerModel, check_weight_checker_conflict, mismatches, weight_checksums,
};
use crate::state::AppState;
use crate::utils::Json;
use crate::utils::utility_call_error;

#[derive(Deserialize)]
pub(crate) struct InitWeightTransferRequest {
    init_info: Option<JsonValue>,
}

#[derive(Deserialize)]
pub(crate) struct UpdateWeightsRequest {
    update_info: Option<JsonValue>,
}

impl UpdateWeightsRequest {
    /// The backend-specific update info: one JSON object for every worker, or
    /// a list of per-worker objects.
    fn into_update_info(self) -> Result<JsonValue, ApiError> {
        self.update_info
            .filter(|info| {
                info.is_object()
                    || info.as_array().is_some_and(|items| items.iter().all(JsonValue::is_object))
            })
            .ok_or_else(|| {
                invalid_request!(
                    param = Some("update_info"),
                    "'update_info' must be a JSON object or a list of per-worker JSON objects",
                )
            })
    }
}

#[derive(Default, Deserialize)]
pub(crate) struct FinishWeightUpdateRequest {
    weight_version: Option<String>,
    baseline: Option<BTreeMap<String, String>>,
    #[serde(default)]
    model: WeightCheckerModel,
}

#[derive(Deserialize)]
pub(crate) struct UpdateWeightVersionRequest {
    new_version: String,
}

#[derive(Serialize)]
pub(crate) struct MessageResponse {
    message: &'static str,
}

#[derive(Serialize)]
pub(crate) struct FinishWeightUpdateResponse {
    message: &'static str,
    #[serde(rename = "match", skip_serializing_if = "Option::is_none")]
    matched: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mismatches: Option<Vec<String>>,
}

#[derive(Serialize)]
pub(crate) struct UpdateWeightVersionResponse {
    success: bool,
    new_version: String,
}

#[derive(Serialize)]
pub(crate) struct WeightInfoResponse {
    weight_version: String,
}

/// Initialize weight transfer for RL training.
pub async fn init_weight_transfer_engine(
    State(state): State<Arc<AppState>>,
    Json(body): Json<InitWeightTransferRequest>,
) -> Result<Json<MessageResponse>, ApiError> {
    let init_info = body.init_info.filter(JsonValue::is_object).ok_or_else(|| {
        invalid_request!(
            param = Some("init_info"),
            "'init_info' must be a JSON object"
        )
    })?;

    let _recorder = METRICS.api_server.record_weight_operation("init");
    state
        .engine_core_client()
        .init_weight_transfer_engine(init_info)
        .await
        .map_err(|error| utility_call_error("init_weight_transfer_engine", error))?;

    Ok(Json(MessageResponse {
        message: "Weight transfer initialized",
    }))
}

/// Release the trainer connection without shutting down inference.
pub async fn shutdown_weight_transfer_engine(
    State(state): State<Arc<AppState>>,
) -> Result<Json<MessageResponse>, ApiError> {
    let _recorder = METRICS.api_server.record_weight_operation("shutdown");
    state
        .engine_core_client()
        .shutdown_weight_transfer_engine()
        .await
        .map_err(|error| utility_call_error("shutdown_weight_transfer_engine", error))?;

    Ok(Json(MessageResponse {
        message: "Weight transfer shut down",
    }))
}

/// Stage the next weight version while the engines keep serving.
pub async fn stage_weights(
    State(state): State<Arc<AppState>>,
    Json(body): Json<UpdateWeightsRequest>,
) -> Result<Json<MessageResponse>, ApiError> {
    let update_info = body.into_update_info()?;

    let _recorder = METRICS.api_server.record_weight_operation("stage");
    state
        .engine_core_client()
        .stage_weights(update_info)
        .await
        .map_err(|error| utility_call_error("stage_weights", error))?;

    Ok(Json(MessageResponse {
        message: "Weights staged",
    }))
}

/// Start a weight update transaction.
pub async fn start_weight_update(
    State(state): State<Arc<AppState>>,
) -> Result<Json<MessageResponse>, ApiError> {
    let _recorder = METRICS.api_server.record_weight_operation("start");
    state
        .engine_core_client()
        .start_weight_update()
        .await
        .map_err(|error| utility_call_error("start_weight_update", error))?;

    Ok(Json(MessageResponse {
        message: "Weight update started",
    }))
}

/// Start a draft-model weight update transaction.
pub async fn start_draft_weight_update(
    State(state): State<Arc<AppState>>,
) -> Result<Json<MessageResponse>, ApiError> {
    let _recorder = METRICS.api_server.record_weight_operation("start_draft");
    state
        .engine_core_client()
        .start_draft_weight_update()
        .await
        .map_err(|error| utility_call_error("start_draft_weight_update", error))?;

    Ok(Json(MessageResponse {
        message: "Draft weight update started",
    }))
}

/// Update model weights with backend-specific transfer metadata.
pub async fn update_weights(
    State(state): State<Arc<AppState>>,
    Json(body): Json<UpdateWeightsRequest>,
) -> Result<Json<MessageResponse>, ApiError> {
    let update_info = body.into_update_info()?;

    let _recorder = METRICS.api_server.record_weight_operation("update");
    state
        .engine_core_client()
        .update_weights(update_info)
        .await
        .map_err(|error| utility_call_error("update_weights", error))?;

    Ok(Json(MessageResponse {
        message: "Weights updated",
    }))
}

/// Finish a weight update; with a baseline, verify before confirming and advancing version.
pub async fn finish_weight_update(
    State(state): State<Arc<AppState>>,
    body: Option<Json<FinishWeightUpdateRequest>>,
) -> Result<Json<FinishWeightUpdateResponse>, ApiError> {
    // HTTPVLLMWeightSyncClient omits the body when no field is supplied.
    let request = body.map(|Json(request)| request).unwrap_or_default();

    let client = state.engine_core_client();
    if request.baseline.is_some() {
        check_weight_checker_conflict(client, request.model, false).await?;
    }
    {
        // The comparison below is not part of the operation.
        let _recorder = METRICS.api_server.record_weight_operation("finish");
        if request.baseline.is_some() {
            client
                .collective_rpc(
                    "finish_weight_update",
                    None,
                    Vec::<JsonValue>::new(),
                    BTreeMap::from([(
                        "verify_model".to_string(),
                        JsonValue::String(request.model.as_str().to_string()),
                    )]),
                )
                .await
                .map_err(|error| utility_call_error("finish_weight_update", error))?;
        } else {
            client
                .finish_weight_update()
                .await
                .map_err(|error| utility_call_error("finish_weight_update", error))?;
            if let Some(version) = &request.weight_version {
                client
                    .set_weight_version(version)
                    .await
                    .map_err(|error| utility_call_error("set_weight_version", error))?;
            }
        }
    }
    let mismatches = match request.baseline {
        Some(baseline) => Some(mismatches(
            &weight_checksums(client, request.model).await?,
            &baseline,
        )),
        None => None,
    };
    let matched = mismatches.as_ref().map(Vec::is_empty);
    if matched == Some(true) {
        client
            .collective_rpc(
                "confirm_weight_update",
                None,
                Vec::<JsonValue>::new(),
                BTreeMap::<String, JsonValue>::new(),
            )
            .await
            .map_err(|error| utility_call_error("confirm_weight_update", error))?;
        if let Some(version) = request.weight_version {
            client
                .set_weight_version(&version)
                .await
                .map_err(|error| utility_call_error("set_weight_version", error))?;
        }
    }

    Ok(Json(FinishWeightUpdateResponse {
        message: "Weight update finished",
        matched,
        mismatches,
    }))
}

/// Update the weight version identifier.
pub async fn update_weight_version(
    State(state): State<Arc<AppState>>,
    Json(body): Json<UpdateWeightVersionRequest>,
) -> Result<Json<UpdateWeightVersionResponse>, ApiError> {
    state
        .engine_core_client()
        .set_weight_version(&body.new_version)
        .await
        .map_err(|error| utility_call_error("set_weight_version", error))?;

    Ok(Json(UpdateWeightVersionResponse {
        success: true,
        new_version: body.new_version,
    }))
}

/// Get current weight metadata.
pub async fn weight_info(
    State(state): State<Arc<AppState>>,
) -> Result<Json<WeightInfoResponse>, ApiError> {
    let weight_version = state
        .engine_core_client()
        .get_weight_version()
        .await
        .map_err(|error| utility_call_error("get_weight_version", error))?;

    Ok(Json(WeightInfoResponse { weight_version }))
}
