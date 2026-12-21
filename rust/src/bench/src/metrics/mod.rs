// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

pub mod calculator;
pub mod steady_state;

use serde::{Deserialize, Serialize};
pub use steady_state::SteadyStateMetrics;

use crate::backends::RequestFuncOutput;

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

/// Prefix-cache reuse as the server reported it, summed over the requests that
/// carried a usage block with a positive `prompt_tokens`.
///
/// A request is `eligible` when the server reported its prompt count, because
/// only then does a cached count mean anything, and `valid` once it also
/// reported `prompt_tokens_details.cached_tokens`. The server sends that
/// breakdown only with `--enable-prompt-tokens-details`, so `eligible > valid`
/// is a missing server flag, not a cache miss.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrefixCacheMetrics {
    pub eligible_requests: usize,
    /// Sum of the server-reported prompt counts of the eligible requests.
    pub eligible_prompt_tokens: u64,
    pub valid_requests: usize,
    /// Sum of the prompt counts of the valid requests, i.e. the tokens the hit
    /// rate is computed over.
    pub covered_prompt_tokens: u64,
    pub cached_tokens: u64,
}

impl PrefixCacheMetrics {
    /// Fold one successful request into the totals.
    pub fn record(&mut self, output: &RequestFuncOutput) {
        let Some(prompt_tokens) = output.server_prompt_tokens else {
            return;
        };
        self.eligible_requests += 1;
        self.eligible_prompt_tokens += prompt_tokens;
        if let Some(cached) = output.cached_tokens {
            self.valid_requests += 1;
            self.covered_prompt_tokens += prompt_tokens;
            self.cached_tokens += cached;
        }
    }

    /// Share of the covered prompt tokens that the server served from cache.
    pub fn hit_rate_percent(&self) -> Option<f64> {
        (self.covered_prompt_tokens > 0)
            .then(|| 100.0 * self.cached_tokens as f64 / self.covered_prompt_tokens as f64)
    }

    /// Share of the requests whose cached count the server reported.
    pub fn request_coverage_percent(&self) -> Option<f64> {
        (self.eligible_requests > 0)
            .then(|| 100.0 * self.valid_requests as f64 / self.eligible_requests as f64)
    }

    /// Share of the reported prompt tokens the hit rate is computed over.
    pub fn token_coverage_percent(&self) -> Option<f64> {
        (self.eligible_prompt_tokens > 0)
            .then(|| 100.0 * self.covered_prompt_tokens as f64 / self.eligible_prompt_tokens as f64)
    }
}

/// Full benchmark metrics for generation tasks.
/// Matches Python's BenchmarkMetrics dataclass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkMetrics {
    pub completed: usize,
    pub failed: usize,
    pub total_input: usize,
    #[serde(default)]
    pub prefix_cache: PrefixCacheMetrics,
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
