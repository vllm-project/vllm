// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::IntoResponse;
use serde::Deserialize;
use vllm_engine_core_client::Error as EngineCoreError;

use crate::error::ApiError;
use crate::state::AppState;
use crate::utils::utility_call_error;

#[derive(Debug, Default, Deserialize)]
pub(crate) struct KvConnectorRpcParams {
    /// Data-parallel rank of the engine to run the RPC on.
    dp_rank: Option<u32>,
    /// `MultiConnector` child to run the RPC on, or [`RPC_FANOUT`] for every
    /// child.
    connector: Option<String>,
}

/// Python `MultiConnector.RPC_FANOUT`.
const RPC_FANOUT: &str = "*";

/// The `kv_transfer_config` fields that RPC target validation reads.
#[derive(Debug, Deserialize)]
struct KvTransferConfig {
    kv_connector: Option<String>,
    #[serde(default)]
    kv_connector_extra_config: KvConnectorExtraConfig,
}

#[derive(Debug, Default, Deserialize)]
struct KvConnectorExtraConfig {
    #[serde(default)]
    connectors: Vec<MultiConnectorChild>,
}

#[derive(Debug, Deserialize)]
struct MultiConnectorChild {
    kv_connector: Option<String>,
}

impl KvTransferConfig {
    /// Validate the `connector` target of a connector RPC.
    ///
    /// A `MultiConnector` deployment must name a child connector (its
    /// `kv_connector` in the `connectors` config, unique among the children)
    /// or `RPC_FANOUT` (`"*"`) for every child; any other deployment must not
    /// set `connector`.
    ///
    /// Error messages follow Python `MultiConnector.check_rpc_target`.
    fn check_rpc_target(&self, connector: Option<&str>) -> Result<(), String> {
        if self.kv_connector.as_deref() != Some("MultiConnector") {
            if connector.is_some() {
                return Err(format!(
                    "connector selects a MultiConnector child, but the configured KV \
                     connector is {}.",
                    self.kv_connector.as_deref().unwrap_or("None")
                ));
            }
            return Ok(());
        }
        let names = self.rpc_child_names();
        let Some(connector) = connector else {
            return Err(format!(
                "connector is required with MultiConnector: pass one of {names:?} or {RPC_FANOUT:?}."
            ));
        };
        let matches = names.iter().filter(|name| **name == connector).count();
        if connector != RPC_FANOUT && matches != 1 {
            let reason = if matches > 1 {
                "is ambiguous"
            } else {
                "is unknown"
            };
            return Err(format!(
                "connector {connector:?} {reason} among MultiConnector children {names:?}."
            ));
        }
        Ok(())
    }

    /// Python `MultiConnector._rpc_child_names`: each child's `kv_connector`,
    /// in config order.
    ///
    /// A child without `kv_connector` cannot be targeted and renders as
    /// `None`, as in Python, so the names are plain strings rather than
    /// `Option`s and error messages stay readable.
    fn rpc_child_names(&self) -> Vec<&str> {
        self.kv_connector_extra_config
            .connectors
            .iter()
            .map(|child| child.kv_connector.as_deref().unwrap_or("None"))
            .collect()
    }
}

/// Deliver a generic control RPC to the scheduler-side KV connector.
///
/// The request body is the connector-defined request payload (raw bytes);
/// vLLM never parses it. The bytes are routed unchanged to the connector's
/// `on_rpc` hook running in the EngineCore scheduler process, and its
/// response bytes are returned verbatim.
///
/// The RPC runs on exactly one engine. With data parallelism, pass
/// `?dp_rank=N` to choose it; omitting `dp_rank` targets the single engine
/// this server fronts and is rejected if it fronts more than one.
///
/// With `MultiConnector`, `?connector=<name>` is required and selects the
/// child whose `kv_connector` is `name` (unique among the children), or
/// `?connector=*` sends the RPC to every child and returns a msgpack list of
/// per-child results (see `MultiConnector.decode_fanout_reply`). `connector`
/// must not be set for any other KV connector.
///
/// Registered only when `VLLM_SERVER_DEV_MODE` is set.
///
/// Limitations: a `MultiConnector` nested inside another cannot be targeted,
/// and a `MultiConnector` subclass or a connector loaded through
/// `kv_connector_module_path` is not recognized by the `connector` name check,
/// which rejects a target with 400. Children that share a `kv_connector` name
/// are ambiguous and reachable only together through `?connector=*`.
///
/// Experimental: this endpoint and the `KVConnectorBase_V1.on_rpc` hook are
/// experimental. Their path, parameters, status codes, and semantics may
/// change or be removed in any release without a deprecation period.
///
/// Status codes:
/// - 200: The connector handled the RPC. The body is the response bytes (an
///   empty body is a valid success/ack).
/// - 400: `dp_rank` is missing while this server fronts several engines,
///   names an engine this server does not front, or is not a non-negative
///   integer; or `connector` is missing, unknown, or ambiguous for this KV
///   connector.
/// - 404: No KV connector is configured.
/// - 501: The connector does not implement the RPC hook.
/// - 500: The connector's handler raised.
pub async fn kv_connector_rpc(
    State(state): State<Arc<AppState>>,
    params: Result<Query<KvConnectorRpcParams>, QueryRejection>,
    payload: Bytes,
) -> Result<impl IntoResponse, ApiError> {
    let Query(params) = params?;
    let client = state.engine_core_client();

    let kv_transfer_config =
        client.ready_response().vllm_config.as_ref().map(|config| {
            config.pointer("/kv_transfer_config").unwrap_or(&serde_json::Value::Null)
        });
    if let Some(kv_transfer_config) = kv_transfer_config {
        if kv_transfer_config.is_null() {
            return Err(ApiError::http_exception(
                StatusCode::NOT_FOUND,
                "No KV connector is configured.",
            ));
        }
        // A config this frontend cannot read is left to the engine to judge.
        if let Ok(kv_transfer_config) = KvTransferConfig::deserialize(kv_transfer_config) {
            kv_transfer_config
                .check_rpc_target(params.connector.as_deref())
                .map_err(|message| ApiError::http_exception(StatusCode::BAD_REQUEST, message))?;
        }
    }

    let reply = client
        .kv_connector_rpc(payload, params.dp_rank, params.connector.as_deref())
        .await
        .map_err(|error| {
            match error {
                // Only target resolution fails locally; connector handler errors
                // arrive from the engine as a failed utility call (500).
                EngineCoreError::InvalidUtilityTarget { message } => {
                    ApiError::http_exception(StatusCode::BAD_REQUEST, message)
                }
                error => utility_call_error("kv_connector_rpc", error),
            }
        })?;

    let Some(reply) = reply else {
        return Err(ApiError::http_exception(
            StatusCode::NOT_IMPLEMENTED,
            "The configured KV connector does not implement on_rpc().",
        ));
    };

    Ok(([(header::CONTENT_TYPE, "application/octet-stream")], reply))
}
