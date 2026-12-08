// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Opt-in per-request trace built purely on the Rust frontend.
//!
//! When a request opts in via [`with_request_trace`], `RequestMetricsTracker`
//! records the engine index, prefill token breakdown, decode inter-token
//! latency statistics, and preemptions directly into the request's
//! [`TraceSlot`], flushing on finish or early drop. Requests that do not opt
//! in perform no allocations.

use std::future::Future;
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use serde::Serialize;
use vllm_engine_core_client::protocol::stats::PrefillStats;

use crate::RequestTimestamps;

tokio::task_local! {
    static ACTIVE_TRACE: Arc<TraceSlot>;
}

/// Per-request trace returned when `--enable-per-request-metrics` is enabled
/// and the caller sends `X-Vllm-Trace: 1` (or `true`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RequestTrace {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_id: Option<String>,
    pub engine: u32,
    pub latency_ms: LatencyMs,
    pub prefill: PrefillTrace,
    pub decode: DecodeTrace,
    pub preemptions: u64,
}

/// Request lifecycle latency breakdown in milliseconds.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LatencyMs {
    pub frontend: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft: Option<f64>,
    pub e2e: f64,
}

/// Prompt token count and optional KV-cache breakdown (gated on
/// `--enable-prompt-tokens-details`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct PrefillTrace {
    pub prompt_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub computed_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix_hit_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub external_hit_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<u32>,
}

/// Decode-phase token count and inter-token latency stability.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct DecodeTrace {
    pub output_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub itl_avg_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub itl_p95_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub itl_max_ms: Option<f64>,
}

/// Request-scoped handoff between the HTTP handler and `RequestMetricsTracker`.
///
/// Created only for traced single-choice requests; untraced requests never
/// allocate one.
#[derive(Debug)]
pub struct TraceSlot {
    started_at: Instant,
    include_cache_details: bool,
    state: Mutex<TraceSlotState>,
}

#[derive(Debug)]
struct TraceSlotState {
    trace_id: Option<String>,
    frontend_ms: f64,
    engine: u32,
    first_token_at: Option<Instant>,
    prefill: Option<PrefillStats>,
    itl: ItlStats,
    finished: Option<RequestTrace>,
}

impl TraceSlot {
    /// Start timing a traced request with an optional correlated W3C
    /// `trace_id`. Cache-hit breakdown fields are emitted only when
    /// `include_cache_details` is `true`.
    pub fn start(trace_id: Option<String>, include_cache_details: bool) -> Arc<Self> {
        Arc::new(Self {
            started_at: Instant::now(),
            include_cache_details,
            state: Mutex::new(TraceSlotState {
                trace_id,
                frontend_ms: 0.0,
                engine: 0,
                first_token_at: None,
                prefill: None,
                itl: ItlStats::new(),
                finished: None,
            }),
        })
    }

    fn mark_submitted(&self) {
        self.state.lock().frontend_ms = self.started_at.elapsed().as_secs_f64() * 1000.0;
    }

    pub(crate) fn bind_engine(&self, engine: u32) {
        self.state.lock().engine = engine;
    }

    pub(crate) fn observe_prefill(&self, stats: &PrefillStats) {
        self.state.lock().prefill = Some(stats.clone());
    }

    pub(crate) fn observe_first_token(&self) {
        self.state.lock().first_token_at.get_or_insert_with(Instant::now);
    }

    pub(crate) fn observe_itl_secs(&self, delta_secs: f64) {
        if delta_secs.is_finite() && delta_secs >= 0.0 {
            self.state.lock().itl.observe_ms(delta_secs * 1000.0);
        }
    }

    pub(crate) fn flush(
        &self,
        timestamps: RequestTimestamps,
        prompt_len: u32,
        cached_tokens: u32,
        output_tokens: u32,
        preemptions: u64,
    ) {
        let mut state = self.state.lock();
        let duration_ms = |end: f64, start: f64| {
            (end > 0.0 && start > 0.0 && end >= start).then(|| round_ms((end - start) * 1000.0))
        };
        let ttft = state.first_token_at.map(|at| {
            round_ms(at.saturating_duration_since(self.started_at).as_secs_f64() * 1000.0)
        });
        let prefill = if self.include_cache_details {
            match state.prefill.as_ref() {
                Some(stats) => PrefillTrace {
                    prompt_tokens: stats.num_prompt_tokens,
                    computed_tokens: Some(stats.num_computed_tokens),
                    prefix_hit_tokens: Some(stats.num_local_cached_tokens),
                    external_hit_tokens: (stats.num_external_cached_tokens > 0)
                        .then_some(stats.num_external_cached_tokens),
                    cache_write_tokens: Some(stats.num_cache_creation_tokens),
                },
                None => PrefillTrace {
                    prompt_tokens: prompt_len,
                    computed_tokens: Some(prompt_len.saturating_sub(cached_tokens)),
                    prefix_hit_tokens: Some(cached_tokens),
                    external_hit_tokens: None,
                    cache_write_tokens: Some(0),
                },
            }
        } else {
            PrefillTrace {
                prompt_tokens: state
                    .prefill
                    .as_ref()
                    .map_or(prompt_len, |stats| stats.num_prompt_tokens),
                ..PrefillTrace::default()
            }
        };
        let (itl_avg_ms, itl_p95_ms, itl_max_ms) = state.itl.summarize();
        state.finished = Some(RequestTrace {
            trace_id: None,
            engine: state.engine,
            latency_ms: LatencyMs {
                frontend: 0.0,
                queue: duration_ms(timestamps.scheduled_ts, timestamps.queued_ts),
                prefill: duration_ms(timestamps.first_token_ts, timestamps.scheduled_ts),
                decode: duration_ms(timestamps.last_token_ts, timestamps.first_token_ts),
                ttft,
                e2e: 0.0,
            },
            prefill,
            decode: DecodeTrace {
                output_tokens,
                itl_avg_ms,
                itl_p95_ms,
                itl_max_ms,
            },
            preemptions,
        });
    }

    /// Assemble the final [`RequestTrace`] at response completion.
    pub fn finish(&self) -> Option<RequestTrace> {
        let e2e_ms = round_ms(self.started_at.elapsed().as_secs_f64() * 1000.0);
        let mut state = self.state.lock();
        let mut trace = state.finished.take()?;
        trace.trace_id = state.trace_id.take();
        trace.latency_ms.frontend = round_ms(state.frontend_ms);
        trace.latency_ms.e2e = e2e_ms;
        Some(trace)
    }
}

/// Bind `slot` (when present) to the current async task while submitting a
/// request, recording the elapsed frontend preparation time on return.
pub async fn with_request_trace<F: Future>(slot: Option<&Arc<TraceSlot>>, fut: F) -> F::Output {
    match slot {
        Some(slot) => {
            let out = ACTIVE_TRACE.scope(Arc::clone(slot), fut).await;
            slot.mark_submitted();
            out
        }
        None => fut.await,
    }
}

/// Return the active [`TraceSlot`] bound to the current task, if any.
pub(crate) fn current_trace_slot() -> Option<Arc<TraceSlot>> {
    ACTIVE_TRACE.try_with(Arc::clone).ok()
}

/// Fixed-size log-linear histogram for decode inter-token latency (ms).
///
/// Tracks exact `count`, `sum`, `min`, and `max`, and estimates `p95` in O(1)
/// memory using 32 linear sub-buckets per power of two from `0.125 ms` (2^-3)
/// to `65536 ms` (2^16) (<= 1.6% relative error across the covered range).
#[derive(Debug)]
struct ItlStats {
    count: u32,
    sum_ms: f64,
    min_ms: f64,
    max_ms: f64,
    buckets: [u32; Self::NUM_BUCKETS],
}

impl ItlStats {
    // IEEE-754 f32 exponent bias is 127: 2^-3 = 0.125 ms -> 124, 2^16 = 65536 ms -> 143.
    const MIN_EXP_BIASED: u32 = 124;
    const NUM_OCTAVES: usize = 19;
    const SUB_BUCKETS: usize = 32;
    const NUM_BUCKETS: usize = 1 + Self::NUM_OCTAVES * Self::SUB_BUCKETS + 1;

    fn new() -> Self {
        Self {
            count: 0,
            sum_ms: 0.0,
            min_ms: f64::INFINITY,
            max_ms: 0.0,
            buckets: [0; Self::NUM_BUCKETS],
        }
    }

    fn observe_ms(&mut self, ms: f64) {
        self.count = self.count.saturating_add(1);
        self.sum_ms += ms;
        self.min_ms = self.min_ms.min(ms);
        self.max_ms = self.max_ms.max(ms);
        let v = ms as f32;
        let idx = if v < 0.125 {
            0
        } else if v >= 65536.0 {
            Self::NUM_BUCKETS - 1
        } else {
            let bits = v.to_bits();
            let exp_idx = ((bits >> 23) - Self::MIN_EXP_BIASED) as usize;
            let mant_idx = ((bits >> 18) & 0x1F) as usize;
            1 + exp_idx * Self::SUB_BUCKETS + mant_idx
        };
        self.buckets[idx] = self.buckets[idx].saturating_add(1);
    }

    fn bucket_midpoint(&self, idx: usize) -> f64 {
        let raw = if idx == 0 {
            0.0625
        } else if idx >= Self::NUM_BUCKETS - 1 {
            self.max_ms
        } else {
            let offset = (idx - 1) as u32;
            let exp_biased = Self::MIN_EXP_BIASED + (offset >> 5);
            let mant_idx = offset & 0x1F;
            f32::from_bits((exp_biased << 23) | (mant_idx << 18) | (1 << 17)) as f64
        };
        raw.clamp(self.min_ms, self.max_ms)
    }

    fn summarize(&self) -> (Option<f64>, Option<f64>, Option<f64>) {
        if self.count == 0 {
            return (None, None, None);
        }
        let avg = self.sum_ms / self.count as f64;
        let target = (self.count as usize * 95).div_ceil(100);
        let mut seen = 0usize;
        let mut p95 = self.max_ms;
        for (idx, &count) in self.buckets.iter().enumerate() {
            seen += count as usize;
            if seen >= target {
                p95 = self.bucket_midpoint(idx);
                break;
            }
        }
        (
            Some(round_ms(avg)),
            Some(round_ms(p95)),
            Some(round_ms(self.max_ms)),
        )
    }
}

fn round_ms(ms: f64) -> f64 {
    (ms * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn itl_histogram_computes_exact_avg_max_and_bounded_p95() {
        let mut stats = ItlStats::new();
        assert_eq!(stats.summarize(), (None, None, None));

        // 19 fast steps (20 ms) + 1 spike (220 ms): p95 stays near 20 ms while max exposes the spike.
        for _ in 0..19 {
            stats.observe_ms(20.0);
        }
        stats.observe_ms(220.0);
        let (avg, p95, max) = stats.summarize();
        assert_eq!(avg, Some(30.0));
        assert_eq!(max, Some(220.0));
        let p95 = p95.expect("p95 present");
        assert!((20.0..=20.5).contains(&p95), "unexpected p95: {p95}");

        // Identical values clamp to exact value; overflow bucket (>= 65536 ms) preserves exact max.
        let mut single = ItlStats::new();
        single.observe_ms(70_000.0);
        assert_eq!(
            single.summarize(),
            (Some(70_000.0), Some(70_000.0), Some(70_000.0))
        );
    }

    #[test]
    fn trace_slot_respects_cache_details_gate_and_omits_null_itl() {
        let prefill_stats = PrefillStats {
            num_prompt_tokens: 343,
            num_computed_tokens: 87,
            num_cached_tokens: 256,
            num_local_cached_tokens: 256,
            num_external_cached_tokens: 0,
            num_cache_creation_tokens: 87,
        };
        let ts = RequestTimestamps {
            queued_ts: 10.0,
            scheduled_ts: 11.0,
            first_token_ts: 11.25,
            last_token_ts: 11.49,
        };

        // With cache details enabled: full prefill breakdown except zero external_hit_tokens.
        let slot = TraceSlot::start(Some("4bf92f3577b34da6a3ce929d0e0e4736".into()), true);
        slot.mark_submitted();
        slot.bind_engine(2);
        slot.observe_prefill(&prefill_stats);
        slot.observe_first_token();
        slot.observe_itl_secs(0.020);
        slot.observe_itl_secs(0.220);
        slot.flush(ts, 343, 256, 3, 1);

        let trace = slot.finish().expect("trace recorded");
        assert_eq!(
            trace.trace_id.as_deref(),
            Some("4bf92f3577b34da6a3ce929d0e0e4736")
        );
        assert_eq!(trace.engine, 2);
        assert_eq!(trace.latency_ms.queue, Some(1000.0));
        assert_eq!(trace.latency_ms.prefill, Some(250.0));
        assert_eq!(trace.latency_ms.decode, Some(240.0));
        assert!(trace.latency_ms.ttft.is_some());
        assert_eq!(trace.decode.output_tokens, 3);
        assert_eq!(trace.decode.itl_avg_ms, Some(120.0));
        assert_eq!(trace.decode.itl_max_ms, Some(220.0));
        assert_eq!(trace.preemptions, 1);
        let value = serde_json::to_value(&trace).expect("serialize trace");
        assert_eq!(
            value["prefill"],
            serde_json::json!({
                "prompt_tokens": 343,
                "computed_tokens": 87,
                "prefix_hit_tokens": 256,
                "cache_write_tokens": 87,
            })
        );

        // With cache details disabled and 1 output token: only prompt_tokens & output_tokens emitted.
        let slot = TraceSlot::start(None, false);
        slot.observe_prefill(&prefill_stats);
        slot.observe_first_token();
        slot.flush(ts, 343, 256, 1, 0);
        let value = serde_json::to_value(slot.finish().expect("trace")).expect("serialize");
        assert!(value.get("trace_id").is_none());
        assert_eq!(
            value["prefill"],
            serde_json::json!({ "prompt_tokens": 343 })
        );
        assert_eq!(value["decode"], serde_json::json!({ "output_tokens": 1 }));
    }

    #[tokio::test]
    async fn task_local_trace_slot_is_absent_by_default_and_scoped() {
        assert!(current_trace_slot().is_none());
        let slot = TraceSlot::start(None, false);
        let seen = with_request_trace(Some(&slot), async { current_trace_slot() }).await;
        assert!(seen.is_some());
        assert!(current_trace_slot().is_none());
    }
}
