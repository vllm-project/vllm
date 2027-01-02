// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

pub mod calculator;
pub mod steady_state;

use serde::{Deserialize, Serialize};
pub use steady_state::SteadyStateMetrics;

/// In-flight count after each event. Treat successful requests as half-open
/// intervals: a completion frees its slot before a start at the same time.
fn concurrency_events(
    outputs: &[crate::backends::RequestFuncOutput],
) -> impl Iterator<Item = (f64, usize)> {
    let mut events = Vec::with_capacity(2 * outputs.len());
    for output in outputs.iter().filter(|o| o.success) {
        let start = output.start_time;
        let end = start + output.latency;
        if end > start {
            events.extend([(start, true), (end, false)]);
        }
    }
    events.sort_unstable_by(|(a, start_a), (b, start_b)| {
        a.total_cmp(b).then_with(|| start_a.cmp(start_b))
    });
    let mut active = 0usize;
    events.into_iter().map(move |(time, start)| {
        if start {
            active += 1;
        } else {
            active -= 1;
        }
        (time, active)
    })
}

fn peak_concurrency(outputs: &[crate::backends::RequestFuncOutput]) -> usize {
    concurrency_events(outputs).map(|(_, active)| active).max().unwrap_or(0)
}

/// Multi-turn benchmark metrics with overall and per-turn breakdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiTurnMetrics {
    pub overall: BenchmarkMetrics,
    pub per_turn: Vec<BenchmarkMetrics>,
    pub conversations_completed: usize,
    pub conversations_failed: usize,
    pub avg_turns_completed: f64,
    pub avg_conversation_duration_ms: f64,
}

/// Full benchmark metrics for generation tasks.
/// Matches Python's BenchmarkMetrics dataclass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkMetrics {
    pub completed: usize,
    pub failed: usize,
    pub total_input: usize,
    pub total_input_sequences: usize,
    pub total_output: usize,
    pub request_throughput: f64,
    pub input_sequence_throughput: f64,
    pub request_goodput: f64,
    pub input_throughput: f64,
    pub output_throughput: f64,
    pub total_token_throughput: f64,
    pub mean_ttft_ms: f64,
    pub median_ttft_ms: f64,
    pub std_ttft_ms: f64,
    pub percentiles_ttft_ms: Vec<(f64, f64)>,
    pub mean_tpot_ms: f64,
    pub median_tpot_ms: f64,
    pub std_tpot_ms: f64,
    pub percentiles_tpot_ms: Vec<(f64, f64)>,
    pub mean_itl_ms: f64,
    pub median_itl_ms: f64,
    pub std_itl_ms: f64,
    pub percentiles_itl_ms: Vec<(f64, f64)>,
    pub mean_e2el_ms: f64,
    pub median_e2el_ms: f64,
    pub std_e2el_ms: f64,
    pub percentiles_e2el_ms: Vec<(f64, f64)>,
    pub max_output_tokens_per_s: f64,
    pub max_concurrent_requests: usize,
    #[serde(default)]
    pub steady_state: Option<SteadyStateMetrics>,
    /// Time spent waiting for a `--max-concurrency` slot. Set only with
    /// `--max-concurrency`, as in Python.
    #[serde(default)]
    pub client_queue_time: Option<LatencyStats>,
    /// E2EL plus client queue time. Set only with `--max-concurrency` and a
    /// finite `--request-rate`, as in Python.
    #[serde(default)]
    pub e2el_including_client_queue: Option<LatencyStats>,
}

/// Mean, median, standard deviation and percentiles of one latency series (ms).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencyStats {
    pub mean_ms: f64,
    pub median_ms: f64,
    pub std_ms: f64,
    pub percentiles_ms: Vec<(f64, f64)>,
}
