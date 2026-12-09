// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::http::HeaderMap;
use serde::Serialize;
use vllm_engine_core_client::protocol::output::RequestSpecDecodeMetrics;
use vllm_llm::{RequestTimestamps, TraceSlot};

use crate::config::ApiServerOptions;

/// HTTP request header that opts a request into inline tracing when the server
/// enables `--enable-per-request-metrics`.
pub const TRACE_HEADER: &str = "x-vllm-trace";
/// Standard W3C Trace Context header used only to correlate `trace_id`.
pub const TRACEPARENT_HEADER: &str = "traceparent";

/// Start a [`TraceSlot`] when the server enables `--enable-per-request-metrics`
/// and the request explicitly sends `X-Vllm-Trace: 1` or `true`.
///
/// An optional W3C `traceparent` header is used solely to populate `trace_id`;
/// it never enables tracing on its own. Cache-hit fields are gated on
/// `--enable-prompt-tokens-details`.
pub fn start_request_trace(
    headers: &HeaderMap,
    options: ApiServerOptions,
) -> Option<Arc<TraceSlot>> {
    if !options.enable_per_request_metrics {
        return None;
    }
    let enabled = headers
        .get(TRACE_HEADER)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .is_some_and(|value| value == "1" || value.eq_ignore_ascii_case("true"));
    if !enabled {
        return None;
    }
    let trace_id = headers
        .get(TRACEPARENT_HEADER)
        .and_then(|value| value.to_str().ok())
        .and_then(parse_traceparent_id)
        .map(str::to_owned);
    Some(TraceSlot::start(
        trace_id,
        options.enable_prompt_tokens_details,
    ))
}

/// Extract and validate `trace_id` from a W3C `traceparent` header
/// (`{version}-{trace_id}-{parent_id}-{flags}`).
fn parse_traceparent_id(raw: &str) -> Option<&str> {
    let mut parts = raw.trim().split('-');
    let (version, trace_id, parent_id, flags) =
        (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
    if (version == "00" && parts.next().is_some())
        || !is_lower_hex(version, 2)
        || version == "ff"
        || !is_lower_hex(trace_id, 32)
        || trace_id.bytes().all(|b| b == b'0')
        || !is_lower_hex(parent_id, 16)
        || parent_id.bytes().all(|b| b == b'0')
        || !is_lower_hex(flags, 2)
    {
        return None;
    }
    Some(trace_id)
}

fn is_lower_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Per-request response timing fields matching Python's `PerRequestMetrics`.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct PerRequestMetrics {
    pub time_to_first_token_ms: Option<f64>,
    pub time_to_first_content_token_ms: Option<f64>,
    pub generation_time_ms: Option<f64>,
    pub queue_time_ms: Option<f64>,
    pub mean_itl_ms: Option<f64>,
    pub tokens_per_second: Option<f64>,
    pub speculative_decoding: Option<SpeculativeDecodingMetrics>,
}

impl PerRequestMetrics {
    pub fn from_timestamps(
        times: RequestTimestamps,
        num_generation_tokens: usize,
        first_content_token_ts: Option<f64>,
    ) -> Self {
        let duration = |end: f64, start: f64| (end > 0.0 && start > 0.0).then_some(end - start);
        let decode = duration(times.last_token_ts, times.first_token_ts);
        let inference = duration(times.last_token_ts, times.scheduled_ts);

        Self {
            time_to_first_token_ms: duration(times.first_token_ts, times.scheduled_ts)
                .map(|seconds| seconds * 1000.0),
            time_to_first_content_token_ms: first_content_token_ts
                .and_then(|timestamp| duration(timestamp, times.scheduled_ts))
                .map(|seconds| seconds * 1000.0),
            generation_time_ms: decode.map(|seconds| seconds * 1000.0),
            queue_time_ms: duration(times.scheduled_ts, times.queued_ts)
                .map(|seconds| seconds * 1000.0),
            mean_itl_ms: decode
                .filter(|_| num_generation_tokens > 1)
                .map(|seconds| seconds * 1000.0 / (num_generation_tokens - 1) as f64),
            tokens_per_second: inference
                .filter(|seconds| *seconds > 0.0)
                .map(|seconds| num_generation_tokens as f64 / seconds),
            speculative_decoding: None,
        }
    }

    pub fn from_request(
        include_timing: bool,
        times: RequestTimestamps,
        num_generation_tokens: usize,
        spec_decode_metrics: Option<RequestSpecDecodeMetrics>,
        first_content_token_ts: Option<f64>,
    ) -> Option<Self> {
        let speculative_decoding = spec_decode_metrics.map(Into::into);
        (include_timing || speculative_decoding.is_some()).then(|| {
            let mut metrics = if include_timing {
                Self::from_timestamps(times, num_generation_tokens, first_content_token_ts)
            } else {
                Self::default()
            };
            metrics.speculative_decoding = speculative_decoding;
            metrics
        })
    }
}

/// Streaming form of [`PerRequestMetrics`].
///
/// Python serializes the final usage chunk with recursive `exclude_none=True`,
/// so unset fields are omitted instead of serialized as `null`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StreamPerRequestMetrics {
    pub time_to_first_token_ms: Option<f64>,
    pub time_to_first_content_token_ms: Option<f64>,
    pub generation_time_ms: Option<f64>,
    pub queue_time_ms: Option<f64>,
    pub mean_itl_ms: Option<f64>,
    pub tokens_per_second: Option<f64>,
    pub speculative_decoding: Option<StreamingSpeculativeDecodingMetrics>,
}

impl From<PerRequestMetrics> for StreamPerRequestMetrics {
    fn from(metrics: PerRequestMetrics) -> Self {
        let PerRequestMetrics {
            time_to_first_token_ms,
            time_to_first_content_token_ms,
            generation_time_ms,
            queue_time_ms,
            mean_itl_ms,
            tokens_per_second,
            speculative_decoding,
        } = metrics;
        Self {
            time_to_first_token_ms,
            time_to_first_content_token_ms,
            generation_time_ms,
            queue_time_ms,
            mean_itl_ms,
            tokens_per_second,
            speculative_decoding: speculative_decoding.map(Into::into),
        }
    }
}

/// Mirrors the Python vLLM `SpeculativeDecodingMetrics` class.
///
/// Derived from the raw engine accumulator the same way as Python
/// `RequestSpecDecodeMetrics.to_dict`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SpeculativeDecodingMetrics {
    pub mean_acceptance_length: f64,
    pub draft_acceptance_rate: f64,
    pub acceptance_histogram: Vec<u64>,
    pub num_spec_steps: u64,
    pub num_accepted_draft_tokens: u64,
    pub num_draft_tokens: u64,
    pub num_spec_tokens: u64,
    pub num_verified_draft_tokens: u64,
    pub per_step_accepted: Option<Vec<u64>>,
    pub per_step_drafted: Option<Vec<u64>>,
    pub per_step_verified: Option<Vec<u64>>,
}

impl From<RequestSpecDecodeMetrics> for SpeculativeDecodingMetrics {
    fn from(raw: RequestSpecDecodeMetrics) -> Self {
        let num_spec_steps: u64 = raw.histogram.iter().sum();
        let num_accepted_draft_tokens: u64 =
            (0u64..).zip(&raw.histogram).map(|(accepted, count)| accepted * count).sum();
        let ratio = |num: u64, den: u64| {
            if den == 0 {
                0.0
            } else {
                num as f64 / den as f64
            }
        };
        let detailed = !raw.per_step_accepted.is_empty();
        Self {
            mean_acceptance_length: if num_spec_steps == 0 {
                1.0
            } else {
                1.0 + ratio(num_accepted_draft_tokens, num_spec_steps)
            },
            draft_acceptance_rate: ratio(num_accepted_draft_tokens, raw.num_draft_tokens),
            acceptance_histogram: raw.histogram,
            num_spec_steps,
            num_accepted_draft_tokens,
            num_draft_tokens: raw.num_draft_tokens,
            num_spec_tokens: raw.num_spec_tokens,
            num_verified_draft_tokens: raw.num_verified_tokens,
            per_step_accepted: detailed.then_some(raw.per_step_accepted),
            per_step_drafted: detailed.then_some(raw.per_step_drafted),
            per_step_verified: detailed.then_some(raw.per_step_verified),
        }
    }
}

/// Streaming form omits detailed fields when summary metrics are requested.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StreamingSpeculativeDecodingMetrics {
    pub mean_acceptance_length: f64,
    pub draft_acceptance_rate: f64,
    pub acceptance_histogram: Vec<u64>,
    pub num_spec_steps: u64,
    pub num_accepted_draft_tokens: u64,
    pub num_draft_tokens: u64,
    pub num_spec_tokens: u64,
    pub num_verified_draft_tokens: u64,
    pub per_step_accepted: Option<Vec<u64>>,
    pub per_step_drafted: Option<Vec<u64>>,
    pub per_step_verified: Option<Vec<u64>>,
}

impl From<SpeculativeDecodingMetrics> for StreamingSpeculativeDecodingMetrics {
    fn from(metrics: SpeculativeDecodingMetrics) -> Self {
        Self {
            mean_acceptance_length: metrics.mean_acceptance_length,
            draft_acceptance_rate: metrics.draft_acceptance_rate,
            acceptance_histogram: metrics.acceptance_histogram,
            num_spec_steps: metrics.num_spec_steps,
            num_accepted_draft_tokens: metrics.num_accepted_draft_tokens,
            num_draft_tokens: metrics.num_draft_tokens,
            num_spec_tokens: metrics.num_spec_tokens,
            num_verified_draft_tokens: metrics.num_verified_draft_tokens,
            per_step_accepted: metrics.per_step_accepted,
            per_step_drafted: metrics.per_step_drafted,
            per_step_verified: metrics.per_step_verified,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_timing_formulas_and_missing_fields() {
        let times = RequestTimestamps {
            queued_ts: 10.0,
            scheduled_ts: 10.2,
            first_token_ts: 10.5,
            last_token_ts: 11.0,
        };
        let metrics = PerRequestMetrics::from_timestamps(times, 6, Some(10.75));
        assert!((metrics.time_to_first_content_token_ms.unwrap() - 550.0).abs() < 1e-9);
        assert!((metrics.time_to_first_token_ms.unwrap() - 300.0).abs() < 1e-9);
        assert_eq!(metrics.generation_time_ms, Some(500.0));
        assert!((metrics.queue_time_ms.unwrap() - 200.0).abs() < 1e-9);
        assert_eq!(metrics.mean_itl_ms, Some(100.0));
        assert!((metrics.tokens_per_second.unwrap() - 7.5).abs() < 1e-9);

        let single_token = PerRequestMetrics::from_timestamps(times, 1, None);
        assert_eq!(single_token.time_to_first_content_token_ms, None);
        assert_eq!(single_token.mean_itl_ms, None);

        let missing =
            PerRequestMetrics::from_timestamps(RequestTimestamps::default(), 0, Some(10.75));
        assert_eq!(missing.time_to_first_content_token_ms, None);
        assert_eq!(missing.time_to_first_token_ms, None);
        assert_eq!(missing.generation_time_ms, None);
        assert_eq!(missing.queue_time_ms, None);
        assert_eq!(missing.mean_itl_ms, None);
        assert_eq!(missing.tokens_per_second, None);
        assert_eq!(missing.speculative_decoding, None);
    }

    #[test]
    fn stream_serialization_omits_unset_fields() {
        let metrics = PerRequestMetrics::from_timestamps(
            RequestTimestamps {
                queued_ts: 10.0,
                scheduled_ts: 10.2,
                first_token_ts: 10.5,
                last_token_ts: 10.5,
            },
            1,
            None,
        );
        let value = serde_json::to_value(StreamPerRequestMetrics::from(metrics)).unwrap();
        let metrics = value.as_object().unwrap();
        assert_eq!(metrics.len(), 4);
        assert!(metrics.contains_key("time_to_first_token_ms"));
        assert!(metrics.contains_key("generation_time_ms"));
        assert!(metrics.contains_key("queue_time_ms"));
        assert!(metrics.contains_key("tokens_per_second"));
        assert!(!metrics.contains_key("mean_itl_ms"));
    }

    #[test]
    fn start_request_trace_requires_server_flag_and_explicit_header() {
        let sampled_tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let disabled = ApiServerOptions::default();
        let enabled = ApiServerOptions {
            enable_per_request_metrics: true,
            ..ApiServerOptions::default()
        };

        // Server flag off: always ignored, even with explicit header + sampled traceparent.
        let mut headers = HeaderMap::new();
        headers.insert(TRACE_HEADER, "1".parse().unwrap());
        headers.insert(TRACEPARENT_HEADER, sampled_tp.parse().unwrap());
        assert!(start_request_trace(&headers, disabled).is_none());

        // Server flag on: only explicit X-Vllm-Trace: 1/true activates; traceparent alone never does.
        assert!(start_request_trace(&HeaderMap::new(), enabled).is_none());
        let mut tp_only = HeaderMap::new();
        tp_only.insert(TRACEPARENT_HEADER, sampled_tp.parse().unwrap());
        assert!(start_request_trace(&tp_only, enabled).is_none());

        for truthy in ["1", "true", "TRUE", " True "] {
            let mut h = HeaderMap::new();
            h.insert(TRACE_HEADER, truthy.parse().unwrap());
            assert!(start_request_trace(&h, enabled).is_some(), "{truthy:?}");
        }
        for falsy in ["0", "false", "", "yes"] {
            let mut h = HeaderMap::new();
            h.insert(TRACE_HEADER, falsy.parse().unwrap());
            assert!(start_request_trace(&h, enabled).is_none(), "{falsy:?}");
        }

        // Strict W3C traceparent validation for trace_id correlation.
        assert_eq!(
            parse_traceparent_id(" 00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00 "),
            Some("4bf92f3577b34da6a3ce929d0e0e4736")
        );
        for bad in [
            "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "00-00000000000000000000000000000000-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",
            "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra",
            "not-a-traceparent",
        ] {
            assert!(parse_traceparent_id(bad).is_none(), "should reject {bad:?}");
        }
    }
}
