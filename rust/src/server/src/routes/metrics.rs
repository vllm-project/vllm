// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use axum::http::header::{ACCEPT, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use thiserror_ext::AsReport;
use vllm_metrics::{ExpositionFormat, METRICS};

const OPENMETRICS_CONTENT_TYPE: &str = "application/openmetrics-text; version=1.0.0; charset=utf-8";
const PROMETHEUS_TEXT_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

pub async fn scrape(headers: HeaderMap) -> Response {
    let format = negotiate_format(&headers);
    let content_type = match format {
        ExpositionFormat::PrometheusText => PROMETHEUS_TEXT_CONTENT_TYPE,
        ExpositionFormat::OpenMetricsText => OPENMETRICS_CONTENT_TYPE,
    };
    match METRICS.render_as(format) {
        Ok(body) => (
            [(CONTENT_TYPE, HeaderValue::from_static(content_type))],
            body,
        )
            .into_response(),

        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to render metrics: {}", error.as_report()),
        )
            .into_response(),
    }
}

/// Choose the exposition format of a scrape from its `Accept` header.
///
/// The default is the Prometheus text format, as on the Python frontend.
/// OpenMetrics is returned only when the header ranks it above plain text, as
/// the Prometheus server's does.
fn negotiate_format(headers: &HeaderMap) -> ExpositionFormat {
    // TODO: use `prometheus_client::encoding::negotiate` once a release after 0.26.0 has it.
    let (mut openmetrics, mut text) = (0.0_f32, 0.0_f32);
    let values = headers.get_all(ACCEPT).iter().filter_map(|value| value.to_str().ok());
    for range in values.flat_map(|value| value.split(',')) {
        let mut parts = range.split(';').map(str::trim);
        let media_type = parts.next().unwrap_or_default().to_ascii_lowercase();
        let quality = parts
            .find_map(|param| param.strip_prefix("q="))
            .and_then(|quality| quality.parse().ok())
            .unwrap_or(1.0);
        match media_type.as_str() {
            "application/openmetrics-text" => openmetrics = openmetrics.max(quality),
            "text/plain" | "text/*" | "*/*" => text = text.max(quality),
            _ => {}
        }
    }
    if openmetrics > text {
        ExpositionFormat::OpenMetricsText
    } else {
        ExpositionFormat::PrometheusText
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negotiate_format_follows_accept_ranking() {
        use ExpositionFormat::{OpenMetricsText, PrometheusText};

        let cases = [
            // Go's `net/http` client sends no `Accept` header.
            (None, PrometheusText),
            (Some("*/*"), PrometheusText),
            (
                Some("application/openmetrics-text; version=1.0.0"),
                OpenMetricsText,
            ),
            // The Prometheus server by default, then with text first in `scrape_protocols`.
            (
                Some(
                    "application/openmetrics-text;version=1.0.0;q=0.5,\
                     application/openmetrics-text;version=0.0.1;q=0.4,\
                     text/plain;version=0.0.4;q=0.3,*/*;q=0.2",
                ),
                OpenMetricsText,
            ),
            (
                Some(
                    "text/plain;version=0.0.4;q=0.4,\
                     application/openmetrics-text;version=1.0.0;q=0.3,*/*;q=0.2",
                ),
                PrometheusText,
            ),
            // The weights decide, not the order.
            (
                Some(
                    "text/plain;version=0.0.4;q=0.3,application/openmetrics-text;version=1.0.0;q=0.5",
                ),
                OpenMetricsText,
            ),
        ];
        for (accept, expected) in cases {
            let headers = accept
                .map(|accept| (ACCEPT, HeaderValue::from_static(accept)))
                .into_iter()
                .collect();
            assert_eq!(negotiate_format(&headers), expected, "{accept:?}");
        }
    }
}
