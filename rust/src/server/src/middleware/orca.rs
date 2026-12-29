// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! ORCA endpoint load reports on non-streaming OpenAI responses, like Python's
//! `vllm/entrypoints/serve/utils/orca_metrics.py`. Streaming responses carry
//! none, as in Python.
//!
//! ORCA proto: <https://github.com/cncf/xds/blob/main/xds/data/orca/v3/orca_load_report.proto>

use std::str::FromStr;
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderName, HeaderValue};
use axum::middleware::Next;
use axum::response::Response;
use itertools::Itertools as _;
use serde_json::{Value, json};
use vllm_engine_core_client::EngineLoadReport;

use crate::error::ApiError;
use crate::state::AppState;
use crate::utils::header_value;

/// Request header that asks for a load report and selects its format.
const ENDPOINT_LOAD_METRICS_FORMAT: &str = "endpoint-load-metrics-format";
/// Response header carrying the load report.
const ENDPOINT_LOAD_METRICS: HeaderName = HeaderName::from_static("endpoint-load-metrics");

/// Wire format of the load report, chosen case-insensitively by the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrcaFormat {
    Text,
    Json,
}

impl FromStr for OrcaFormat {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("text") {
            Ok(Self::Text)
        } else if s.eq_ignore_ascii_case("json") {
            Ok(Self::Json)
        } else {
            Err("expected TEXT or JSON")
        }
    }
}

/// Attach the `endpoint-load-metrics` header to a successful non-streaming
/// response when the request names a format, built from the engines' latest
/// load reports. It is left out when no engine has reported load, so a router
/// never reads an idle replica from missing data.
pub async fn report_orca_load(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let format = header_value::<OrcaFormat>(request.headers(), ENDPOINT_LOAD_METRICS_FORMAT)?;
    let mut response = next.run(request).await;
    // TODO: report load for a provided `Llm` once the trait exposes it.
    let Some(format) = format.filter(|_| state.has_engine_core_client()) else {
        return Ok(response);
    };
    // A stream is `text/event-stream`, and errors are not successes.
    let is_json = response
        .headers()
        .get(CONTENT_TYPE)
        .is_some_and(|value| value == "application/json");
    if !(response.status().is_success() && is_json) {
        return Ok(response);
    }
    if let Some(report) = state.engine_core_client().load_report() {
        let value = orca_header_value(&report, format);
        response.headers_mut().insert(ENDPOINT_LOAD_METRICS, value);
    }
    Ok(response)
}

/// Render the report's metrics as ORCA named metrics, like Python's
/// `create_orca_header`.
fn orca_header_value(report: &EngineLoadReport, format: OrcaFormat) -> HeaderValue {
    let value = match format {
        OrcaFormat::Text => {
            let Value::Object(metrics) = json!(report) else {
                unreachable!("a struct serializes to an object");
            };
            let metrics = (metrics.iter())
                .map(|(name, value)| format!("named_metrics.{name}={value}"))
                .join(", ");
            format!("TEXT {metrics}")
        }
        OrcaFormat::Json => format!("JSON {}", json!({ "named_metrics": report })),
    };
    HeaderValue::from_str(&value).expect("ORCA report is a valid header value")
}
