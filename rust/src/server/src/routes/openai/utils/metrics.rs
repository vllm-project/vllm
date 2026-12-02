// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::time::{Duration, Instant};

use serde::Serialize;
use vllm_engine_core_client::protocol::output::RequestSpecDecodeMetrics;
use vllm_llm::RequestTimestamps;

/// Per-request response timing fields matching Python's `PerRequestMetrics`.
///
/// The fields after `speculative_decoding` are Rust-only diagnostics. They are
/// omitted when unset, so they never show as `null`, and only timing metrics
/// (`--enable-per-request-metrics`) set them.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct PerRequestMetrics {
    pub time_to_first_token_ms: Option<f64>,
    pub generation_time_ms: Option<f64>,
    pub queue_time_ms: Option<f64>,
    pub mean_itl_ms: Option<f64>,
    pub tokens_per_second: Option<f64>,
    pub speculative_decoding: Option<SpeculativeDecodingMetrics>,
    /// Prompt tokens the engine computed, from its prefill stats.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_computed_tokens: Option<u32>,
    /// Prompt tokens served from cache: local plus external.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_cached_tokens: Option<u32>,
    /// Prompt tokens served from the local (GPU) prefix cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_local_cached_tokens: Option<u32>,
    /// Prompt tokens loaded through the KV connector, such as a CPU-tier cache.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_external_cached_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_preemptions: Option<u64>,
    /// See [`ServerTiming`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frontend_pre_ms: Option<f64>,
    /// See [`ServerTiming`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub server_total_ms: Option<f64>,
}

impl PerRequestMetrics {
    pub fn from_timestamps(times: RequestTimestamps, num_generation_tokens: usize) -> Self {
        let duration = |end: f64, start: f64| (end > 0.0 && start > 0.0).then_some(end - start);
        let decode = duration(times.last_token_ts, times.first_token_ts);
        let inference = duration(times.last_token_ts, times.scheduled_ts);
        let prefill_stats = times.prefill_stats;

        Self {
            time_to_first_token_ms: duration(times.first_token_ts, times.scheduled_ts)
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
            num_computed_tokens: prefill_stats.map(|stats| stats.num_computed_tokens),
            num_cached_tokens: prefill_stats.map(|stats| stats.num_cached_tokens),
            num_local_cached_tokens: prefill_stats.map(|stats| stats.num_local_cached_tokens),
            num_external_cached_tokens: prefill_stats.map(|stats| stats.num_external_cached_tokens),
            // Preemptions are counted from the same lifecycle events as
            // `queued_ts`; without them the count is unknown, not zero.
            num_preemptions: (times.queued_ts > 0.0).then_some(times.num_preemptions),
            frontend_pre_ms: None,
            server_total_ms: None,
        }
    }

    /// Timing metrics of a zero-token chat completion, which only prefills.
    ///
    /// The engine sends such a request one output, with no token: at the step
    /// that completes its prefill, carrying the prefill stats and the finish.
    /// That output's batch timestamp, `prefill_done_ts`, stands in for the first
    /// token's, so `time_to_first_token_ms` is scheduled to prefill done, the
    /// prefill time of a generating request, and the decode fields stay unset.
    pub fn from_prefill_timestamps(times: RequestTimestamps) -> Self {
        Self::from_timestamps(
            RequestTimestamps {
                first_token_ts: times.prefill_done_ts,
                last_token_ts: 0.0,
                ..times
            },
            0,
        )
    }

    /// Record the server's own time on the request.
    pub fn record_server_timing(&mut self, timing: ServerTiming) {
        let (frontend_pre_ms, server_total_ms) = timing.millis();
        self.frontend_pre_ms = Some(frontend_pre_ms);
        self.server_total_ms = Some(server_total_ms);
    }

    pub fn from_request(
        include_timing: bool,
        times: RequestTimestamps,
        num_generation_tokens: usize,
        spec_decode_metrics: Option<RequestSpecDecodeMetrics>,
    ) -> Option<Self> {
        let speculative_decoding = spec_decode_metrics.map(Into::into);
        (include_timing || speculative_decoding.is_some()).then(|| {
            let mut metrics = if include_timing {
                Self::from_timestamps(times, num_generation_tokens)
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
    pub generation_time_ms: Option<f64>,
    pub queue_time_ms: Option<f64>,
    pub mean_itl_ms: Option<f64>,
    pub tokens_per_second: Option<f64>,
    pub speculative_decoding: Option<StreamingSpeculativeDecodingMetrics>,
    pub num_computed_tokens: Option<u32>,
    pub num_cached_tokens: Option<u32>,
    pub num_local_cached_tokens: Option<u32>,
    pub num_external_cached_tokens: Option<u32>,
    pub num_preemptions: Option<u64>,
    pub frontend_pre_ms: Option<f64>,
    pub server_total_ms: Option<f64>,
}

impl StreamPerRequestMetrics {
    /// Record the server's own time on the request.
    pub fn record_server_timing(&mut self, timing: ServerTiming) {
        let (frontend_pre_ms, server_total_ms) = timing.millis();
        self.frontend_pre_ms = Some(frontend_pre_ms);
        self.server_total_ms = Some(server_total_ms);
    }
}

impl From<PerRequestMetrics> for StreamPerRequestMetrics {
    fn from(metrics: PerRequestMetrics) -> Self {
        let PerRequestMetrics {
            time_to_first_token_ms,
            generation_time_ms,
            queue_time_ms,
            mean_itl_ms,
            tokens_per_second,
            speculative_decoding,
            num_computed_tokens,
            num_cached_tokens,
            num_local_cached_tokens,
            num_external_cached_tokens,
            num_preemptions,
            frontend_pre_ms,
            server_total_ms,
        } = metrics;
        Self {
            time_to_first_token_ms,
            generation_time_ms,
            queue_time_ms,
            mean_itl_ms,
            tokens_per_second,
            speculative_decoding: speculative_decoding.map(Into::into),
            num_computed_tokens,
            num_cached_tokens,
            num_local_cached_tokens,
            num_external_cached_tokens,
            num_preemptions,
            frontend_pre_ms,
            server_total_ms,
        }
    }
}

/// Wall time the Rust server spends on one request, from the start of its
/// HTTP handler.
///
/// `frontend_pre_ms` runs until the request is handed to the engine client:
/// chat-template rendering, tokenization, building the engine request and
/// the ZMQ send. `server_total_ms` runs until the non-streaming response, or
/// the streaming final usage chunk, is built. A client's latency minus
/// `server_total_ms` is proxy and network time; `server_total_ms` minus the
/// engine's times is frontend time.
#[derive(Debug, Clone, Copy)]
pub struct ServerTiming {
    started: Instant,
    frontend_pre: Duration,
}

impl ServerTiming {
    /// Mark the request as handed to the engine client now.
    pub fn submitted(started: Instant) -> Self {
        Self {
            started,
            frontend_pre: started.elapsed(),
        }
    }

    /// `(frontend_pre_ms, server_total_ms)`, the total measured now.
    fn millis(self) -> (f64, f64) {
        (
            self.frontend_pre.as_secs_f64() * 1000.0,
            self.started.elapsed().as_secs_f64() * 1000.0,
        )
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
    pub per_step_accepted: Option<Vec<u64>>,
    pub per_step_drafted: Option<Vec<u64>>,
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
            per_step_accepted: detailed.then_some(raw.per_step_accepted),
            per_step_drafted: detailed.then_some(raw.per_step_drafted),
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
    pub per_step_accepted: Option<Vec<u64>>,
    pub per_step_drafted: Option<Vec<u64>>,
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
            per_step_accepted: metrics.per_step_accepted,
            per_step_drafted: metrics.per_step_drafted,
        }
    }
}

#[cfg(test)]
mod tests {
    use vllm_engine_core_client::protocol::stats::PrefillStats;

    use super::*;

    #[test]
    fn matches_python_timing_formulas_and_missing_fields() {
        let times = RequestTimestamps {
            queued_ts: 10.0,
            scheduled_ts: 10.2,
            first_token_ts: 10.5,
            last_token_ts: 11.0,
            ..Default::default()
        };
        let metrics = PerRequestMetrics::from_timestamps(times, 6);
        assert!((metrics.time_to_first_token_ms.unwrap() - 300.0).abs() < 1e-9);
        assert_eq!(metrics.generation_time_ms, Some(500.0));
        assert!((metrics.queue_time_ms.unwrap() - 200.0).abs() < 1e-9);
        assert_eq!(metrics.mean_itl_ms, Some(100.0));
        assert!((metrics.tokens_per_second.unwrap() - 7.5).abs() < 1e-9);

        let single_token = PerRequestMetrics::from_timestamps(times, 1);
        assert_eq!(single_token.mean_itl_ms, None);

        let missing = PerRequestMetrics::from_timestamps(RequestTimestamps::default(), 0);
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
                ..Default::default()
            },
            1,
        );
        let value = serde_json::to_value(StreamPerRequestMetrics::from(metrics)).unwrap();
        let metrics = value.as_object().unwrap();
        assert_eq!(metrics.len(), 5);
        assert!(metrics.contains_key("time_to_first_token_ms"));
        assert!(metrics.contains_key("generation_time_ms"));
        assert!(metrics.contains_key("queue_time_ms"));
        assert!(metrics.contains_key("tokens_per_second"));
        // Counted from the lifecycle events behind `queued_ts`.
        assert!(metrics.contains_key("num_preemptions"));
        assert!(!metrics.contains_key("mean_itl_ms"));
    }

    /// The prefill counts come from the engine's prefill stats, and the
    /// preemption count only with the lifecycle events it is counted from.
    #[test]
    fn reports_engine_counts_only_when_reported() {
        let times = RequestTimestamps {
            queued_ts: 10.0,
            scheduled_ts: 10.2,
            first_token_ts: 10.5,
            last_token_ts: 11.0,
            prefill_done_ts: 10.5,
            num_preemptions: 2,
            prefill_stats: Some(PrefillStats {
                num_prompt_tokens: 100,
                num_computed_tokens: 40,
                num_cached_tokens: 60,
                num_local_cached_tokens: 50,
                num_external_cached_tokens: 10,
                num_cache_creation_tokens: 40,
            }),
        };
        let metrics = PerRequestMetrics::from_timestamps(times, 6);
        assert_eq!(
            (
                metrics.num_computed_tokens,
                metrics.num_cached_tokens,
                metrics.num_local_cached_tokens,
                metrics.num_external_cached_tokens,
                metrics.num_preemptions,
            ),
            (Some(40), Some(60), Some(50), Some(10), Some(2))
        );

        let metrics = PerRequestMetrics::from_timestamps(RequestTimestamps::default(), 0);
        assert_eq!(
            (
                metrics.num_computed_tokens,
                metrics.num_preemptions,
                metrics.frontend_pre_ms,
                metrics.server_total_ms,
            ),
            (None, None, None, None)
        );
        // Unset diagnostics stay out of the non-streaming JSON, unlike the
        // Python fields.
        expect_test::expect![[r#"{"time_to_first_token_ms":null,"generation_time_ms":null,"queue_time_ms":null,"mean_itl_ms":null,"tokens_per_second":null,"speculative_decoding":null}"#]]
            .assert_eq(&serde_json::to_string(&metrics).unwrap());
    }

    /// A prefill's one output, which carries no token, ends its prefill time.
    #[test]
    fn prefill_reports_queue_and_prefill_time_without_decode() {
        let metrics = PerRequestMetrics::from_prefill_timestamps(RequestTimestamps {
            queued_ts: 10.0,
            scheduled_ts: 10.25,
            prefill_done_ts: 10.75,
            prefill_stats: Some(PrefillStats {
                num_computed_tokens: 8,
                ..Default::default()
            }),
            ..Default::default()
        });
        expect_test::expect![[r#"
            PerRequestMetrics {
                time_to_first_token_ms: Some(
                    500.0,
                ),
                generation_time_ms: None,
                queue_time_ms: Some(
                    250.0,
                ),
                mean_itl_ms: None,
                tokens_per_second: None,
                speculative_decoding: None,
                num_computed_tokens: Some(
                    8,
                ),
                num_cached_tokens: Some(
                    0,
                ),
                num_local_cached_tokens: Some(
                    0,
                ),
                num_external_cached_tokens: Some(
                    0,
                ),
                num_preemptions: Some(
                    0,
                ),
                frontend_pre_ms: None,
                server_total_ms: None,
            }
        "#]]
        .assert_debug_eq(&metrics);
    }

    #[test]
    fn server_timing_covers_submission_then_the_whole_request() {
        let started = Instant::now() - Duration::from_millis(30);
        let timing = ServerTiming::submitted(started);
        let mut metrics = StreamPerRequestMetrics::from(PerRequestMetrics::default());
        metrics.record_server_timing(timing);
        let frontend_pre_ms = metrics.frontend_pre_ms.unwrap();
        let server_total_ms = metrics.server_total_ms.unwrap();
        assert!(frontend_pre_ms >= 30.0, "{frontend_pre_ms}");
        assert!(server_total_ms >= frontend_pre_ms, "{server_total_ms}");

        let value = serde_json::to_value(metrics).unwrap();
        let mut keys: Vec<_> = value.as_object().unwrap().keys().collect();
        keys.sort();
        assert_eq!(keys, ["frontend_pre_ms", "server_total_ms"]);
    }
}
