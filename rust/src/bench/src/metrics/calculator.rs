// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use crate::backends::RequestFuncOutput;
use crate::config::GoodputConfig;
use crate::metrics::{BenchmarkMetrics, LatencyStats, MultiTurnMetrics, PrefixCacheMetrics};
use crate::multi_turn::ConversationOutput;

fn log_failed_requests(outputs: &[RequestFuncOutput]) {
    let failed_outputs: Vec<_> = outputs.iter().filter(|output| !output.success).collect();
    if failed_outputs.is_empty() {
        return;
    }

    tracing::warn!(
        failed_requests = failed_outputs.len(),
        displayed_errors = failed_outputs.len().min(10),
        "benchmark requests failed"
    );
    for (index, output) in failed_outputs.into_iter().take(10).enumerate() {
        tracing::warn!(index, error = %output.error, "benchmark request failed");
    }
}

/// Calculate benchmark metrics from request outputs.
///
/// Mirrors Python's `calculate_metrics()` from serve.py:392-599.
pub fn calculate_metrics(
    outputs: &[RequestFuncOutput],
    dur_s: f64,
    selected_percentiles: &[f64],
    _has_tokenizer: bool,
    goodput_config: &GoodputConfig,
) -> (BenchmarkMetrics, Vec<usize>) {
    let mut prefix_cache = PrefixCacheMetrics::default();
    let mut actual_output_lens: Vec<usize> = Vec::with_capacity(outputs.len());
    let mut total_input: usize = 0;
    let mut completed: usize = 0;
    let mut itls: Vec<f64> = Vec::new();
    let mut tpots: Vec<f64> = Vec::new();
    // Per-request TPOT for goodput SLO checking (parallel to ttfts/e2els).
    let mut all_tpots: Vec<f64> = Vec::new();
    let mut ttfts: Vec<f64> = Vec::new();
    let mut e2els: Vec<f64> = Vec::new();

    for output in outputs.iter() {
        if output.success {
            let output_len = if output.output_tokens > 0 {
                output.output_tokens
            } else {
                // Fallback: first token + ITL entries.
                // Python re-encodes generated_text when tokenizer is available,
                // but with vLLM's stream_options.include_usage=true,
                // output_tokens is always set so this path is rarely hit.
                1 + output.itl.len()
            };

            actual_output_lens.push(output_len);
            total_input += output.prompt_len;
            prefix_cache.record(output);

            if output_len > 1 {
                let latency_minus_ttft = output.latency - output.ttft;
                let tpot = latency_minus_ttft / (output_len as f64 - 1.0);
                tpots.push(tpot);
                all_tpots.push(tpot);
            } else {
                all_tpots.push(0.0);
            }

            itls.extend_from_slice(&output.itl);
            ttfts.push(output.ttft);
            e2els.push(output.latency);
            completed += 1;
        } else {
            actual_output_lens.push(0);
        }
    }

    let failed = outputs.len() - completed;

    log_failed_requests(outputs);

    // Calculate max output tokens per second and max concurrent requests
    let mut max_output_tokens_per_s = 0.0_f64;
    let mut max_concurrent_requests: usize = 0;

    let successful_outputs: Vec<&RequestFuncOutput> =
        outputs.iter().filter(|o| o.success).collect();

    if !successful_outputs.is_empty() {
        let min_start_time =
            successful_outputs.iter().map(|o| o.start_time).fold(f64::INFINITY, f64::min);
        let max_end_time = successful_outputs
            .iter()
            .map(|o| o.start_time + o.latency)
            .fold(f64::NEG_INFINITY, f64::max);

        let raw_duration = (max_end_time - min_start_time).ceil() as usize + 1;
        // Cap at 24 hours to prevent OOM from corrupted timing data
        let duration_seconds = raw_duration.min(86_400);
        let mut tokens_per_second = vec![0.0_f64; duration_seconds];
        let mut concurrent_per_second = vec![0usize; duration_seconds];

        for output in &successful_outputs {
            // Calculate token generation timestamps
            let mut token_times = vec![output.start_time + output.ttft];
            let mut current_time = token_times[0];
            for itl_value in &output.itl {
                current_time += itl_value;
                token_times.push(current_time);
            }

            // Add tokens to second buckets
            for token_time in &token_times {
                let bucket = (token_time - min_start_time) as usize;
                if bucket < duration_seconds {
                    tokens_per_second[bucket] += 1.0;
                }
            }

            // Track concurrent requests
            let start_second = (output.start_time - min_start_time) as usize;
            let end_second = ((output.start_time + output.latency) - min_start_time) as usize;
            for slot in concurrent_per_second
                .iter_mut()
                .take(end_second.min(duration_seconds - 1) + 1)
                .skip(start_second)
            {
                *slot += 1;
            }
        }

        max_output_tokens_per_s = tokens_per_second.iter().cloned().fold(0.0_f64, f64::max);
        max_concurrent_requests = *concurrent_per_second.iter().max().unwrap_or(&0);
    }

    let total_output: usize = actual_output_lens.iter().sum();

    // Compute goodput: count requests meeting ALL specified SLOs.
    // Mirrors Python serve.py:458-481.
    let good_completed = if !goodput_config.is_empty() {
        let mut good = 0usize;
        // ttfts, all_tpots, e2els are parallel (one per successful request)
        for i in 0..ttfts.len() {
            let mut is_good = true;
            if let Some(slo_ms) = goodput_config.ttft_ms
                && ttfts[i] * 1000.0 > slo_ms
            {
                is_good = false;
            }
            if let Some(slo_ms) = goodput_config.tpot_ms
                && all_tpots[i] * 1000.0 > slo_ms
            {
                is_good = false;
            }
            if let Some(slo_ms) = goodput_config.e2el_ms
                && e2els[i] * 1000.0 > slo_ms
            {
                is_good = false;
            }
            if is_good {
                good += 1;
            }
        }
        good
    } else {
        0
    };

    // Sort each metric array once, then compute median + percentiles from sorted data
    let sorted_ttfts = sort_clone(&ttfts);
    let sorted_tpots = sort_clone(&tpots);
    let sorted_itls = sort_clone(&itls);
    let sorted_e2els = sort_clone(&e2els);

    let request_goodput = if !goodput_config.is_empty() {
        good_completed as f64 / dur_s
    } else {
        0.0
    };

    let metrics = BenchmarkMetrics {
        completed,
        failed,
        total_input,
        prefix_cache,
        total_input_sequences: completed,
        total_output,
        request_throughput: completed as f64 / dur_s,
        input_sequence_throughput: completed as f64 / dur_s,
        request_goodput,
        input_throughput: total_input as f64 / dur_s,
        output_throughput: total_output as f64 / dur_s,
        total_token_throughput: (total_input + total_output) as f64 / dur_s,
        mean_ttft_ms: mean(&ttfts) * 1000.0,
        median_ttft_ms: median_sorted(&sorted_ttfts) * 1000.0,
        std_ttft_ms: std_dev(&ttfts) * 1000.0,
        percentiles_ttft_ms: percentiles_from_sorted(&sorted_ttfts, selected_percentiles),
        mean_tpot_ms: mean(&tpots) * 1000.0,
        median_tpot_ms: median_sorted(&sorted_tpots) * 1000.0,
        std_tpot_ms: std_dev(&tpots) * 1000.0,
        percentiles_tpot_ms: percentiles_from_sorted(&sorted_tpots, selected_percentiles),
        mean_itl_ms: mean(&itls) * 1000.0,
        median_itl_ms: median_sorted(&sorted_itls) * 1000.0,
        std_itl_ms: std_dev(&itls) * 1000.0,
        percentiles_itl_ms: percentiles_from_sorted(&sorted_itls, selected_percentiles),
        mean_e2el_ms: mean(&e2els) * 1000.0,
        median_e2el_ms: median_sorted(&sorted_e2els) * 1000.0,
        std_e2el_ms: std_dev(&e2els) * 1000.0,
        percentiles_e2el_ms: percentiles_from_sorted(&sorted_e2els, selected_percentiles),
        max_output_tokens_per_s,
        max_concurrent_requests,
        steady_state: None,
        client_queue_time: None,
        e2el_including_client_queue: None,
    };

    (metrics, actual_output_lens)
}

/// Attach Python's client-side queueing metrics, computed over successful
/// requests: `client_queue_time` with `--max-concurrency`, and
/// `e2el_including_client_queue` when the request rate is also finite.
pub fn attach_client_queue_metrics(
    metrics: &mut BenchmarkMetrics,
    outputs: &[RequestFuncOutput],
    max_concurrency: Option<usize>,
    request_rate: f64,
    selected_percentiles: &[f64],
) {
    if max_concurrency.is_none() {
        return;
    }
    let successful = outputs.iter().filter(|o| o.success);
    let queue_times: Vec<f64> = successful.clone().map(|o| o.client_queue_time).collect();
    metrics.client_queue_time = Some(latency_stats(&queue_times, selected_percentiles));
    if request_rate.is_finite() {
        let e2els: Vec<f64> = successful.map(|o| o.latency + o.client_queue_time).collect();
        metrics.e2el_including_client_queue = Some(latency_stats(&e2els, selected_percentiles));
    }
}

fn latency_stats(values_s: &[f64], selected_percentiles: &[f64]) -> LatencyStats {
    let sorted = sort_clone(values_s);
    LatencyStats {
        mean_ms: mean(values_s) * 1000.0,
        median_ms: median_sorted(&sorted) * 1000.0,
        std_ms: std_dev(values_s) * 1000.0,
        percentiles_ms: percentiles_from_sorted(&sorted, selected_percentiles),
    }
}

pub(crate) fn mean(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    data.iter().sum::<f64>() / data.len() as f64
}

pub(crate) fn sort_clone(data: &[f64]) -> Vec<f64> {
    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    sorted
}

pub(crate) fn median_sorted(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) / 2.0
    } else {
        sorted[mid]
    }
}

pub(crate) fn std_dev(data: &[f64]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let m = mean(data);
    let variance = data.iter().map(|x| (x - m).powi(2)).sum::<f64>() / data.len() as f64;
    variance.sqrt()
}

pub(crate) fn percentile_sorted(sorted_data: &[f64], p: f64) -> f64 {
    if sorted_data.is_empty() {
        return 0.0;
    }
    if sorted_data.len() == 1 {
        return sorted_data[0];
    }
    // Use the same interpolation as numpy (linear)
    let idx = p / 100.0 * (sorted_data.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    if lo == hi {
        sorted_data[lo]
    } else {
        sorted_data[lo] * (1.0 - frac) + sorted_data[hi] * frac
    }
}

fn percentiles_from_sorted(sorted: &[f64], percentiles: &[f64]) -> Vec<(f64, f64)> {
    if sorted.is_empty() {
        return percentiles.iter().map(|&p| (p, 0.0)).collect();
    }
    percentiles
        .iter()
        .map(|&p| (p, percentile_sorted(sorted, p) * 1000.0))
        .collect()
}

/// Calculate benchmark metrics for embedding/pooling requests.
///
/// Mirrors Python's `calculate_metrics_for_embeddings()` from serve.py.
/// Key differences from `calculate_metrics()`:
/// - Only computes E2EL (no TTFT/TPOT/ITL since pooling is non-streaming)
/// - `total_output` is 0 (pooling produces no output tokens)
/// - `total_token_throughput` = `total_input / dur_s` (input tokens only)
pub fn calculate_embedding_metrics(
    outputs: &[RequestFuncOutput],
    dur_s: f64,
    selected_percentiles: &[f64],
) -> BenchmarkMetrics {
    let mut total_input: usize = 0;
    let mut total_input_sequences: usize = 0;
    let mut completed: usize = 0;
    let mut e2els: Vec<f64> = Vec::new();

    for output in outputs {
        if output.success {
            e2els.push(output.latency);
            completed += 1;
            total_input += output.prompt_len;
            total_input_sequences += output.num_input_sequences;
        }
    }

    let failed = outputs.len() - completed;

    log_failed_requests(outputs);

    // Compute peak concurrent requests from start_time + latency windows
    let successful_outputs: Vec<&RequestFuncOutput> =
        outputs.iter().filter(|o| o.success).collect();
    let max_concurrent_requests = if !successful_outputs.is_empty() {
        let min_start =
            successful_outputs.iter().map(|o| o.start_time).fold(f64::INFINITY, f64::min);
        let max_end = successful_outputs
            .iter()
            .map(|o| o.start_time + o.latency)
            .fold(f64::NEG_INFINITY, f64::max);

        let raw_duration = (max_end - min_start).ceil() as usize + 1;
        let duration_seconds = raw_duration.min(86_400);
        let mut concurrent_per_second = vec![0usize; duration_seconds];

        for output in &successful_outputs {
            let start_second = (output.start_time - min_start) as usize;
            let end_second = ((output.start_time + output.latency) - min_start) as usize;
            for slot in concurrent_per_second
                .iter_mut()
                .take(end_second.min(duration_seconds - 1) + 1)
                .skip(start_second)
            {
                *slot += 1;
            }
        }

        *concurrent_per_second.iter().max().unwrap_or(&0)
    } else {
        0
    };

    let sorted_e2els = sort_clone(&e2els);

    BenchmarkMetrics {
        completed,
        failed,
        total_input,
        prefix_cache: PrefixCacheMetrics::default(),
        total_input_sequences,
        total_output: 0,
        request_throughput: completed as f64 / dur_s,
        input_sequence_throughput: total_input_sequences as f64 / dur_s,
        request_goodput: 0.0,
        input_throughput: total_input as f64 / dur_s,
        output_throughput: 0.0,
        total_token_throughput: total_input as f64 / dur_s,
        mean_ttft_ms: 0.0,
        median_ttft_ms: 0.0,
        std_ttft_ms: 0.0,
        percentiles_ttft_ms: Vec::new(),
        mean_tpot_ms: 0.0,
        median_tpot_ms: 0.0,
        std_tpot_ms: 0.0,
        percentiles_tpot_ms: Vec::new(),
        mean_itl_ms: 0.0,
        median_itl_ms: 0.0,
        std_itl_ms: 0.0,
        percentiles_itl_ms: Vec::new(),
        mean_e2el_ms: mean(&e2els) * 1000.0,
        median_e2el_ms: median_sorted(&sorted_e2els) * 1000.0,
        std_e2el_ms: std_dev(&e2els) * 1000.0,
        percentiles_e2el_ms: percentiles_from_sorted(&sorted_e2els, selected_percentiles),
        max_output_tokens_per_s: 0.0,
        max_concurrent_requests,
        steady_state: None,
        client_queue_time: None,
        e2el_including_client_queue: None,
    }
}

/// Calculate multi-turn benchmark metrics with per-turn breakdown.
///
/// 1. Flatten all turns' outputs → overall metrics
/// 2. Group by turn_index → per-turn metrics
/// 3. Conversation-level stats
pub fn calculate_multi_turn_metrics(
    conversation_outputs: &[ConversationOutput],
    dur_s: f64,
    selected_percentiles: &[f64],
    goodput_config: &GoodputConfig,
    max_turn_count: usize,
) -> MultiTurnMetrics {
    // Flatten all turns for overall metrics
    let mut all_outputs: Vec<RequestFuncOutput> = Vec::new();

    for conv in conversation_outputs {
        for turn in &conv.turns {
            all_outputs.push(turn.request_output.clone());
        }
    }

    let (overall, _) = calculate_metrics(
        &all_outputs,
        dur_s,
        selected_percentiles,
        true,
        goodput_config,
    );

    // Per-turn breakdown
    let mut per_turn: Vec<BenchmarkMetrics> = Vec::new();
    for turn_idx in 0..max_turn_count {
        let mut turn_outputs: Vec<RequestFuncOutput> = Vec::new();

        for conv in conversation_outputs {
            if let Some(turn) = conv.turns.get(turn_idx) {
                turn_outputs.push(turn.request_output.clone());
            }
        }

        if !turn_outputs.is_empty() {
            let (turn_metrics, _) = calculate_metrics(
                &turn_outputs,
                dur_s,
                selected_percentiles,
                true,
                goodput_config,
            );
            per_turn.push(turn_metrics);
        }
    }

    // Conversation-level stats
    let conversations_completed = conversation_outputs.iter().filter(|c| c.all_success).count();
    let conversations_failed = conversation_outputs.len() - conversations_completed;

    let avg_turns_completed = if conversation_outputs.is_empty() {
        0.0
    } else {
        conversation_outputs.iter().map(|c| c.turns.len() as f64).sum::<f64>()
            / conversation_outputs.len() as f64
    };

    let avg_conversation_duration_ms = if conversation_outputs.is_empty() {
        0.0
    } else {
        conversation_outputs.iter().map(|c| c.total_duration_ms).sum::<f64>()
            / conversation_outputs.len() as f64
    };

    MultiTurnMetrics {
        overall,
        per_turn,
        conversations_completed,
        conversations_failed,
        avg_turns_completed,
        avg_conversation_duration_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cached_output(
        success: bool,
        server_prompt_tokens: Option<u64>,
        cached_tokens: Option<u64>,
    ) -> RequestFuncOutput {
        RequestFuncOutput {
            success,
            latency: 1.0,
            server_prompt_tokens,
            cached_tokens,
            ..Default::default()
        }
    }

    /// Cached counts are summed only over the requests the server described, so
    /// a partial usage report narrows the coverage instead of skewing the rate.
    #[test]
    fn test_prefix_cache_sums_only_reported_requests() {
        let outputs = vec![
            cached_output(true, Some(4096), Some(4000)),
            cached_output(true, Some(100), Some(0)),
            cached_output(true, Some(1000), None),
            cached_output(false, Some(2048), Some(2048)),
        ];
        let metrics = calculate_metrics(&outputs, 1.0, &[50.0], true, &GoodputConfig::default()).0;
        let cache = &metrics.prefix_cache;

        assert_eq!(cache.eligible_requests, 3, "failed requests stay out");
        assert_eq!(cache.eligible_prompt_tokens, 4096 + 100 + 1000);
        assert_eq!(cache.valid_requests, 2);
        assert_eq!(cache.covered_prompt_tokens, 4096 + 100);
        assert_eq!(cache.cached_tokens, 4000);
        assert!((cache.hit_rate_percent().unwrap() - 95.328_884_65).abs() < 1e-6);
        assert!((cache.request_coverage_percent().unwrap() - 200.0 / 3.0).abs() < 1e-9);
        assert!((cache.token_coverage_percent().unwrap() - 100.0 * 4196.0 / 5196.0).abs() < 1e-9);
    }

    /// A server that reports no usage at all leaves every metric unknown.
    #[test]
    fn test_prefix_cache_absent_without_server_usage() {
        let outputs = vec![
            cached_output(true, None, None),
            cached_output(true, None, None),
        ];
        let metrics = calculate_metrics(&outputs, 1.0, &[50.0], true, &GoodputConfig::default()).0;
        let cache = &metrics.prefix_cache;

        assert_eq!(cache.eligible_requests, 0);
        assert_eq!(cache.hit_rate_percent(), None);
        assert_eq!(cache.request_coverage_percent(), None);
        assert_eq!(cache.token_coverage_percent(), None);
    }

    /// Eligible requests without a breakdown give a hit rate over the covered
    /// subset and a coverage below 100%, which is how a missing
    /// --enable-prompt-tokens-details shows up.
    #[test]
    fn test_prefix_cache_reports_partial_coverage_not_zero_hit_rate() {
        let outputs = vec![
            cached_output(true, Some(1000), None),
            cached_output(true, Some(1000), Some(500)),
        ];
        let metrics = calculate_metrics(&outputs, 1.0, &[50.0], true, &GoodputConfig::default()).0;
        let cache = &metrics.prefix_cache;

        assert!((cache.hit_rate_percent().unwrap() - 50.0).abs() < 1e-9);
        assert!((cache.request_coverage_percent().unwrap() - 50.0).abs() < 1e-9);
        assert!((cache.token_coverage_percent().unwrap() - 50.0).abs() < 1e-9);
    }

    /// Zero covered tokens has no meaningful rate.
    #[test]
    fn test_prefix_cache_hit_rate_undefined_without_covered_tokens() {
        let cache = PrefixCacheMetrics {
            eligible_requests: 1,
            eligible_prompt_tokens: 0,
            valid_requests: 1,
            covered_prompt_tokens: 0,
            cached_tokens: 0,
        };
        assert_eq!(cache.hit_rate_percent(), None);
        assert_eq!(cache.request_coverage_percent(), Some(100.0));
        assert_eq!(cache.token_coverage_percent(), None);
    }

    /// Python only reports client queueing with --max-concurrency, and the
    /// queue-inclusive E2EL only for a finite request rate.
    #[test]
    fn test_client_queue_metrics_gating() {
        let outputs: Vec<RequestFuncOutput> = [(true, 0.2), (true, 0.4), (false, 9.0)]
            .into_iter()
            .map(|(success, client_queue_time)| RequestFuncOutput {
                success,
                latency: 1.0,
                client_queue_time,
                ..Default::default()
            })
            .collect();
        let metrics = |max_concurrency, rate| {
            let mut m =
                calculate_metrics(&outputs, 1.0, &[50.0], true, &GoodputConfig::default()).0;
            attach_client_queue_metrics(&mut m, &outputs, max_concurrency, rate, &[50.0]);
            m
        };

        let m = metrics(None, 10.0);
        assert!(m.client_queue_time.is_none() && m.e2el_including_client_queue.is_none());

        let m = metrics(Some(2), f64::INFINITY);
        let queue = m.client_queue_time.unwrap();
        assert!(
            (queue.mean_ms - 300.0).abs() < 1e-9,
            "failed requests are excluded"
        );
        assert!(m.e2el_including_client_queue.is_none());

        let m = metrics(Some(2), 10.0);
        assert!((m.e2el_including_client_queue.unwrap().mean_ms - 1300.0).abs() < 1e-9);
    }

    #[test]
    fn test_mean_empty() {
        assert_eq!(mean(&[]), 0.0);
    }

    #[test]
    fn test_mean_values() {
        assert!((mean(&[1.0, 2.0, 3.0]) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_median_odd() {
        let sorted = sort_clone(&[3.0, 1.0, 2.0]);
        assert!((median_sorted(&sorted) - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_median_even() {
        let sorted = sort_clone(&[1.0, 2.0, 3.0, 4.0]);
        assert!((median_sorted(&sorted) - 2.5).abs() < 1e-10);
    }

    #[test]
    fn test_percentile_99() {
        let data: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let p99 = percentile_sorted(&data, 99.0);
        assert!((p99 - 98.01).abs() < 0.1);
    }

    /// Input-token totals come from each output's `prompt_len` (server-reported
    /// via `usage.prompt_tokens`), not the client-side request estimate.
    /// Mirrors Python's `serve.py`.
    #[test]
    fn test_total_input_uses_output_prompt_len() {
        let outputs = vec![
            RequestFuncOutput {
                success: true,
                prompt_len: 128,
                output_tokens: 3,
                ..Default::default()
            };
            2
        ];

        let (metrics, _) = calculate_metrics(&outputs, 1.0, &[], false, &GoodputConfig::default());

        assert_eq!(metrics.total_input, 256);
    }

    #[test]
    fn test_multi_turn_metrics_use_request_prompt_lengths() {
        let turn = |turn_index, prompt_len, output_tokens| crate::multi_turn::TurnOutput {
            turn_index,
            request_output: RequestFuncOutput {
                success: true,
                prompt_len,
                output_tokens,
                latency: 1.0,
                ttft: 0.1,
                ..Default::default()
            },
        };
        let conversation_outputs = [ConversationOutput {
            conversation_id: "conversation-0".to_string(),
            turns: vec![turn(0, 500, 200), turn(1, 1200, 200)],
            total_duration_ms: 2000.0,
            all_success: true,
        }];

        let metrics = calculate_multi_turn_metrics(
            &conversation_outputs,
            2.0,
            &[],
            &GoodputConfig::default(),
            2,
        );

        assert_eq!(metrics.overall.total_input, 1700);
        assert_eq!(metrics.overall.total_output, 400);
        assert_eq!(metrics.overall.input_throughput, 850.0);
        assert_eq!(metrics.overall.total_token_throughput, 1050.0);
        assert_eq!(metrics.per_turn.len(), 2);
        assert_eq!(metrics.per_turn[0].total_input, 500);
        assert_eq!(metrics.per_turn[1].total_input, 1200);
    }
}
