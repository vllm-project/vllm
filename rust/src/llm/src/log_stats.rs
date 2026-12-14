// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::fmt::Write;
use std::time::Duration;

use tokio::time::Instant;
use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, info};
use vllm_engine_core_client::protocol::stats::{DeferredReqsByReason, KvFetchReqsByStage};
use vllm_metrics::{
    CachingMetrics, EngineLabels, F64Gauge, KvFetchStageLabels, METRICS, PromptTokenSourceLabels,
    SchedulerLogStatsAccumulator, SchedulerLogStatsInterval, U64Counter, U64Gauge,
    WaitingReasonLabels,
};

use crate::request_metrics::RequestSuccessCounters;

const WAITING_REASON_DEFERRED: &str = "deferred";

/// Cached, cloned metric handles for one engine. Each clone shares the same
/// underlying `Arc<Atomic*>` as the prometheus `Family` entry, so reads go
/// straight to the atomic with no lock.
struct EngineMetrics {
    // Counters for throughput deltas.
    prompt_tokens_computed: U64Counter,
    generation_tokens: U64Counter,
    num_preemptions: U64Counter,
    request_success: RequestSuccessCounters,
    spec_decode_num_drafts: U64Counter,
    spec_decode_num_draft_tokens: U64Counter,
    spec_decode_num_accepted_tokens: U64Counter,
    spec_decode_num_verified_tokens: U64Counter,
    estimated_flops_per_gpu: U64Counter,
    estimated_read_bytes_per_gpu: U64Counter,
    estimated_write_bytes_per_gpu: U64Counter,
    log_stats: SchedulerLogStatsAccumulator,

    // Hit rates over the most recent requests.
    prefix_cache: CachingMetrics,
    external_prefix_cache: CachingMetrics,
    mm_cache: CachingMetrics,

    // Gauges for instantaneous scheduler state.
    scheduler_running: U64Gauge,
    scheduler_waiting: U64Gauge,
    scheduler_deferred: U64Gauge,
    /// One handle per `DeferredReqsByReason::REASONS` entry.
    scheduler_deferred_by_reason: [U64Gauge; 8],
    /// One handle per `KvFetchReqsByStage::STAGES` entry.
    scheduler_kv_fetch_by_stage: [U64Gauge; 3],
    kv_cache_usage: F64Gauge,
}

/// Accumulated snapshot values from the last logging interval, used to compute
/// deltas.
#[derive(Default)]
struct CounterSnapshot {
    prompt_tokens: u64,
    generation_tokens: u64,
    num_preemptions: u64,
    num_finished_reqs: u64,
    spec_decode_num_drafts: u64,
    spec_decode_num_draft_tokens: u64,
    spec_decode_num_accepted_tokens: u64,
    spec_decode_num_verified_tokens: u64,
    estimated_flops_per_gpu: u64,
    estimated_read_bytes_per_gpu: u64,
    estimated_write_bytes_per_gpu: u64,
}

/// Derived spec-decoding values for one logging interval.
struct SpecDecodingLogStats {
    mean_acceptance_length: f64,
    mean_draft_length: f64,
    accepted_throughput: f64,
    draft_throughput: f64,
    accepted_tokens: u64,
    draft_tokens: u64,
    verified_tokens: u64,
    per_position_acceptance_rates: Vec<f64>,
    draft_acceptance_rate: f64,
}

/// Derived MFU values for one logging interval.
struct MfuLogStats {
    tflops_per_gpu: f64,
    gbps_per_gpu: f64,
}

/// Periodic stats logger that mirrors Python vLLM's `LoggingStatLogger`.
///
/// Spawns a background task that logs throughput and scheduler state at a fixed
/// interval. When idle (both current and previous throughputs are zero), logs
/// at DEBUG level. When load drops to zero, emits one final INFO-level line
/// before going quiet.
pub(crate) struct StatsLogger {
    _task: AbortOnDropHandle<()>,
}

impl StatsLogger {
    /// Start the background stats logging task.
    pub(crate) fn start(model_name: String, engine_indices: Vec<u32>, interval: Duration) -> Self {
        let task = AbortOnDropHandle::new(tokio::spawn(async move {
            run_stats_logger(model_name, engine_indices, interval).await;
        }));
        Self { _task: task }
    }
}

/// Resolve and clone all metric handles once so the hot path is lock-free.
fn resolve_engine_metrics(model_name: &str, engine_indices: &[u32]) -> Vec<EngineMetrics> {
    let m = &METRICS;
    engine_indices
        .iter()
        .copied()
        .map(|engine| {
            let el = EngineLabels {
                model_name: model_name.to_string(),
                engine,
            };
            let pt = PromptTokenSourceLabels {
                model_name: model_name.to_string(),
                engine,
                source: "local_compute",
            };
            let deferred = WaitingReasonLabels {
                model_name: model_name.to_string(),
                engine,
                reason: WAITING_REASON_DEFERRED,
            };
            EngineMetrics {
                // Use "local_compute" source for prompt throughput (excludes
                // cached/transferred tokens), matching Python's
                // `iteration_stats.prompt_token_stats.computed`.
                prompt_tokens_computed: m.request.prompt_tokens_by_source.get_or_create_owned(&pt),
                generation_tokens: m.request.generation_tokens.get_or_create_owned(&el),
                num_preemptions: m.scheduler.state.num_preemptions.get_or_create_owned(&el),
                request_success: RequestSuccessCounters::resolve(model_name, engine),
                spec_decode_num_drafts: m.scheduler.spec_decode.num_drafts.get_or_create_owned(&el),
                spec_decode_num_draft_tokens: m
                    .scheduler
                    .spec_decode
                    .num_draft_tokens
                    .get_or_create_owned(&el),
                spec_decode_num_accepted_tokens: m
                    .scheduler
                    .spec_decode
                    .num_accepted_tokens
                    .get_or_create_owned(&el),
                spec_decode_num_verified_tokens: m
                    .scheduler
                    .spec_decode
                    .num_verified_tokens
                    .get_or_create_owned(&el),
                estimated_flops_per_gpu: m
                    .scheduler
                    .perf
                    .estimated_flops_per_gpu
                    .get_or_create_owned(&el),
                estimated_read_bytes_per_gpu: m
                    .scheduler
                    .perf
                    .estimated_read_bytes_per_gpu
                    .get_or_create_owned(&el),
                estimated_write_bytes_per_gpu: m
                    .scheduler
                    .perf
                    .estimated_write_bytes_per_gpu
                    .get_or_create_owned(&el),
                log_stats: m.scheduler.log_stats.get_or_create_owned(&el),
                prefix_cache: m.scheduler.prefix_cache.recent.get_or_create_owned(&el),
                external_prefix_cache: m
                    .scheduler
                    .prefix_cache
                    .external_recent
                    .get_or_create_owned(&el),
                mm_cache: m.mm_cache.recent.get_or_create_owned(&el),
                scheduler_running: m.scheduler.state.running.get_or_create_owned(&el),
                scheduler_waiting: m.scheduler.state.waiting.get_or_create_owned(&el),
                scheduler_deferred: m
                    .scheduler
                    .state
                    .waiting_by_reason
                    .get_or_create_owned(&deferred),
                scheduler_deferred_by_reason: DeferredReqsByReason::REASONS.map(|reason| {
                    m.scheduler.state.deferred_by_reason.get_or_create_owned(&WaitingReasonLabels {
                        model_name: model_name.to_string(),
                        engine,
                        reason,
                    })
                }),
                scheduler_kv_fetch_by_stage: KvFetchReqsByStage::STAGES.map(|stage| {
                    m.scheduler.state.kv_fetch_by_stage.get_or_create_owned(&KvFetchStageLabels {
                        model_name: model_name.to_string(),
                        engine,
                        stage,
                    })
                }),
                kv_cache_usage: m.scheduler.state.kv_cache_usage.get_or_create_owned(&el),
            }
        })
        .collect()
}

async fn run_stats_logger(model_name: String, engine_indices: Vec<u32>, interval: Duration) {
    let engines = resolve_engine_metrics(&model_name, &engine_indices);
    let log_prefix = log_prefix(&engine_indices);

    // A zero period panics, so round it up to the shortest one.
    let mut interval = tokio::time::interval(interval.max(Duration::from_nanos(1)));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // The first tick fires immediately; skip it so the first log is after one full
    // interval.
    interval.tick().await;

    let mut prev = read_counters(&engines);
    let mut last_log_time = Instant::now();
    let mut last_prompt_throughput: f64 = 0.0;
    let mut last_generation_throughput: f64 = 0.0;

    let mut msg = String::new();
    loop {
        interval.tick().await;

        let now = Instant::now();
        let elapsed = now.duration_since(last_log_time).as_secs_f64();
        if elapsed <= 0.0 {
            continue;
        }

        let curr = read_counters(&engines);
        let raw_log_stats = drain_scheduler_log_stats(&engines);

        let prompt_throughput =
            curr.prompt_tokens.wrapping_sub(prev.prompt_tokens) as f64 / elapsed;
        let generation_throughput =
            curr.generation_tokens.wrapping_sub(prev.generation_tokens) as f64 / elapsed;

        // Idle = both current and previous throughputs are zero.
        let is_idle = prompt_throughput == 0.0
            && generation_throughput == 0.0
            && last_prompt_throughput == 0.0
            && last_generation_throughput == 0.0;

        /// Emit one stats line at DEBUG while idle and INFO while active.
        macro_rules! log_stats_line {
            ($($arg:tt)*) => {
                if is_idle {
                    debug!($($arg)*);
                } else {
                    info!($($arg)*);
                }
            };
        }

        // Read scheduler gauges (aggregate across engines).
        let (num_running, num_waiting, kv_cache_usage) = read_scheduler_gauges(&engines);
        let num_deferred = read_deferred_waiting(&engines);
        let deferred_by_reason = read_deferred_by_reason(&engines);
        let [
            kv_fetch_waiting_to_start,
            kv_fetch_in_progress,
            kv_fetch_completed_waiting,
        ] = read_kv_fetch_by_stage(&engines);
        let delta_preemptions = curr.num_preemptions.wrapping_sub(prev.num_preemptions);
        let delta_finished_reqs = curr.num_finished_reqs.wrapping_sub(prev.num_finished_reqs);

        let spec_decoding_log_stats =
            spec_decoding_log_stats(&curr, &prev, elapsed, &raw_log_stats);
        let mfu_log_stats = mfu_log_stats(&curr, &prev, elapsed, engines.len());

        // Build the log line.
        msg.clear();
        write!(
            msg,
            "{log_prefix}Avg prompt throughput: {prompt_throughput:.1} tokens/s, \
             Avg generation throughput: {generation_throughput:.1} tokens/s, \
             Running: {num_running} reqs, \
             Waiting: {num_waiting} reqs"
        )
        .unwrap();
        if num_deferred > 0 {
            format_deferred(&mut msg, num_deferred, &deferred_by_reason);
        }
        write!(msg, ", Finished: {delta_finished_reqs} reqs").unwrap();
        if kv_fetch_waiting_to_start + kv_fetch_in_progress + kv_fetch_completed_waiting > 0 {
            write!(
                msg,
                ", KV fetch: {kv_fetch_waiting_to_start} waiting to start, \
                 {kv_fetch_in_progress} in progress, \
                 {kv_fetch_completed_waiting} completed waiting"
            )
            .unwrap();
        }
        if delta_preemptions > 0 {
            write!(msg, ", Preemptions: {delta_preemptions}").unwrap();
        }
        write!(
            msg,
            ", {} KV cache usage: {:.1}%",
            METRICS.scheduler.kv_cache_device(),
            kv_cache_usage * 100.0,
        )
        .unwrap();
        let hit_rates = [
            (
                "Prefix cache",
                CachingMetrics::hit_rate_percent(engines.iter().map(|e| &e.prefix_cache)),
            ),
            (
                "External prefix cache",
                CachingMetrics::hit_rate_percent(engines.iter().map(|e| &e.external_prefix_cache)),
            ),
            (
                "MM cache",
                CachingMetrics::hit_rate_percent(engines.iter().map(|e| &e.mm_cache)),
            ),
        ];
        for (cache, hit_rate) in hit_rates {
            if let Some(hit_rate) = hit_rate {
                write!(msg, ", {cache} hit rate: {hit_rate:.1}%").unwrap();
            }
        }

        log_stats_line!("{msg}");

        if let Some(spec_stats) = spec_decoding_log_stats {
            msg.clear();
            write!(
                msg,
                "SpecDecoding metrics: \
                 Mean acceptance length: {:.2}, \
                 Mean draft length: {:.2}, \
                 Accepted throughput: {:.2} tokens/s, \
                 Drafted throughput: {:.2} tokens/s, \
                 Accepted: {} tokens, \
                 Drafted: {} tokens, \
                 Verified: {} tokens",
                spec_stats.mean_acceptance_length,
                spec_stats.mean_draft_length,
                spec_stats.accepted_throughput,
                spec_stats.draft_throughput,
                spec_stats.accepted_tokens,
                spec_stats.draft_tokens,
                spec_stats.verified_tokens,
            )
            .unwrap();
            if !spec_stats.per_position_acceptance_rates.is_empty() {
                msg.push_str(", Per-position acceptance rate: ");
                format_position_rates(&mut msg, &spec_stats.per_position_acceptance_rates);
            }
            write!(
                msg,
                ", Avg Draft acceptance rate: {:.1}%",
                spec_stats.draft_acceptance_rate,
            )
            .unwrap();
            log_stats_line!("{msg}");
        }

        // `--cudagraph-metrics` summaries are not logged here; the vllm:cudagraph_*
        // Prometheus metrics carry the same steps.

        if let Some(mfu_stats) = mfu_log_stats {
            log_stats_line!(
                "{log_prefix}MFU: {:.1} TF/s/device {:.1} GB/s/device",
                mfu_stats.tflops_per_gpu,
                mfu_stats.gbps_per_gpu,
            );
        }

        last_prompt_throughput = prompt_throughput;
        last_generation_throughput = generation_throughput;
        last_log_time = now;
        prev = curr;
    }
}

/// Name the engines a stats line covers, like Python's `log_prefix`.
fn log_prefix(engine_indices: &[u32]) -> String {
    match engine_indices {
        [engine] => format!("Engine {engine:03}: "),
        engines => format!("{} Engines Aggregated: ", engines.len()),
    }
}

/// Read the current cumulative counter values for throughput computation.
fn read_counters(engines: &[EngineMetrics]) -> CounterSnapshot {
    let mut snap = CounterSnapshot::default();
    for e in engines {
        snap.prompt_tokens += e.prompt_tokens_computed.get();
        snap.generation_tokens += e.generation_tokens.get();
        snap.num_preemptions += e.num_preemptions.get();
        snap.num_finished_reqs += e.request_success.total();
        snap.spec_decode_num_drafts += e.spec_decode_num_drafts.get();
        snap.spec_decode_num_draft_tokens += e.spec_decode_num_draft_tokens.get();
        snap.spec_decode_num_accepted_tokens += e.spec_decode_num_accepted_tokens.get();
        snap.spec_decode_num_verified_tokens += e.spec_decode_num_verified_tokens.get();
        snap.estimated_flops_per_gpu += e.estimated_flops_per_gpu.get();
        snap.estimated_read_bytes_per_gpu += e.estimated_read_bytes_per_gpu.get();
        snap.estimated_write_bytes_per_gpu += e.estimated_write_bytes_per_gpu.get();
    }
    snap
}

/// Read the current scheduler gauge values, aggregated across engines.
fn read_scheduler_gauges(engines: &[EngineMetrics]) -> (u64, u64, f64) {
    let mut num_running = 0u64;
    let mut num_waiting = 0u64;
    let mut kv_cache_usage_sum = 0.0f64;

    for e in engines {
        num_running += e.scheduler_running.get();
        num_waiting += e.scheduler_waiting.get();
        kv_cache_usage_sum += e.kv_cache_usage.get();
    }

    let kv_cache_usage = if !engines.is_empty() {
        kv_cache_usage_sum / engines.len() as f64
    } else {
        0.0
    };

    (num_running, num_waiting, kv_cache_usage)
}

/// Read deferred waiting requests across all engines.
fn read_deferred_waiting(engines: &[EngineMetrics]) -> u64 {
    engines.iter().map(|e| e.scheduler_deferred.get()).sum()
}

/// Read deferred waiting requests per reason across all engines, in
/// `DeferredReqsByReason::REASONS` order.
fn read_deferred_by_reason(engines: &[EngineMetrics]) -> [u64; 8] {
    let mut counts = [0u64; 8];
    for e in engines {
        for (count, gauge) in counts.iter_mut().zip(&e.scheduler_deferred_by_reason) {
            *count += gauge.get();
        }
    }
    counts
}

/// Write the deferred count, then the non-zero reasons as `reason count`,
/// comma separated and in parentheses, as the Python frontend's stats line
/// does. The parentheses are left out when no reason is non-zero.
fn format_deferred(output: &mut String, num_deferred: u64, counts: &[u64; 8]) {
    write!(output, ", Deferred: {num_deferred} reqs").unwrap();
    let mut first = true;
    for (reason, count) in DeferredReqsByReason::REASONS.iter().zip(counts) {
        if *count == 0 {
            continue;
        }
        output.push_str(if first { " (" } else { ", " });
        first = false;
        write!(output, "{reason} {count}").unwrap();
    }
    if !first {
        output.push(')');
    }
}

/// Read waiting requests per async KV load stage across all engines, in
/// `KvFetchReqsByStage::STAGES` order.
fn read_kv_fetch_by_stage(engines: &[EngineMetrics]) -> [u64; 3] {
    let mut counts = [0u64; 3];
    for e in engines {
        for (count, gauge) in counts.iter_mut().zip(&e.scheduler_kv_fetch_by_stage) {
            *count += gauge.get();
        }
    }
    counts
}

/// Compute aggregate spec-decoding stats for one logging interval.
fn spec_decoding_log_stats(
    curr: &CounterSnapshot,
    prev: &CounterSnapshot,
    elapsed: f64,
    raw_log_stats: &SchedulerLogStatsInterval,
) -> Option<SpecDecodingLogStats> {
    let num_drafts = curr.spec_decode_num_drafts.wrapping_sub(prev.spec_decode_num_drafts);
    if num_drafts == 0 {
        return None;
    }

    let draft_tokens = curr
        .spec_decode_num_draft_tokens
        .wrapping_sub(prev.spec_decode_num_draft_tokens);
    let accepted_tokens = curr
        .spec_decode_num_accepted_tokens
        .wrapping_sub(prev.spec_decode_num_accepted_tokens);
    let verified_tokens = curr
        .spec_decode_num_verified_tokens
        .wrapping_sub(prev.spec_decode_num_verified_tokens);

    let (accepted_throughput, draft_throughput) = if elapsed > 0.0 {
        (
            accepted_tokens as f64 / elapsed,
            draft_tokens as f64 / elapsed,
        )
    } else {
        (0.0, 0.0)
    };
    let draft_acceptance_rate = if draft_tokens > 0 {
        accepted_tokens as f64 / draft_tokens as f64 * 100.0
    } else {
        f64::NAN
    };
    // Over the drafts that reached each position: a draft can be shorter than
    // num_speculative_tokens, e.g. under dynamic speculative decoding. A position
    // no draft reached is NaN, like the Python frontend.
    let per_position_acceptance_rates = raw_log_stats
        .spec_draft_tokens_per_pos
        .iter()
        .enumerate()
        .map(|(position, draft_tokens)| {
            let accepted_tokens =
                raw_log_stats.spec_accepted_tokens_per_pos.get(position).copied().unwrap_or(0);
            if *draft_tokens > 0 {
                accepted_tokens as f64 / *draft_tokens as f64
            } else {
                f64::NAN
            }
        })
        .collect();

    Some(SpecDecodingLogStats {
        mean_acceptance_length: 1.0 + accepted_tokens as f64 / num_drafts as f64,
        mean_draft_length: draft_tokens as f64 / num_drafts as f64,
        accepted_throughput,
        draft_throughput,
        accepted_tokens,
        draft_tokens,
        verified_tokens,
        per_position_acceptance_rates,
        draft_acceptance_rate,
    })
}

/// Compute average per-GPU MFU rates for one logging interval.
fn mfu_log_stats(
    curr: &CounterSnapshot,
    prev: &CounterSnapshot,
    elapsed: f64,
    engine_count: usize,
) -> Option<MfuLogStats> {
    let flops = curr.estimated_flops_per_gpu.wrapping_sub(prev.estimated_flops_per_gpu);
    let read_bytes = curr
        .estimated_read_bytes_per_gpu
        .wrapping_sub(prev.estimated_read_bytes_per_gpu);
    let write_bytes = curr
        .estimated_write_bytes_per_gpu
        .wrapping_sub(prev.estimated_write_bytes_per_gpu);

    if flops == 0 && read_bytes == 0 && write_bytes == 0 {
        return None;
    }

    let denominator = elapsed * engine_count.max(1) as f64;
    let (tflops_per_gpu, gbps_per_gpu) = if denominator > 0.0 {
        (
            flops as f64 / denominator / 1e12,
            (read_bytes as f64 + write_bytes as f64) / denominator / 1e9,
        )
    } else {
        (0.0, 0.0)
    };

    Some(MfuLogStats {
        tflops_per_gpu,
        gbps_per_gpu,
    })
}

/// Drain raw scheduler DTO stats for the configured model and engines.
fn drain_scheduler_log_stats(engines: &[EngineMetrics]) -> SchedulerLogStatsInterval {
    let mut interval = SchedulerLogStatsInterval::default();
    for engine in engines {
        interval.merge(engine.log_stats.drain());
    }
    interval
}

/// Append spec-decoding per-position acceptance rates like Python's logger.
fn format_position_rates(output: &mut String, rates: &[f64]) {
    for (position, rate) in rates.iter().enumerate() {
        if position > 0 {
            output.push_str(", ");
        }
        if rate.is_nan() {
            // Python formats NaN as "nan", Rust as "NaN".
            output.push_str("nan");
        } else {
            write!(output, "{rate:.3}").unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::{Arc, Mutex};

    use expect_test::expect;
    use vllm_metrics::{BaseCacheStats, FinishedReasonLabels, PrefixCacheStats};

    use super::*;

    /// Captures formatted log output in memory.
    #[derive(Clone, Default)]
    struct LogBuffer(Arc<Mutex<Vec<u8>>>);

    impl io::Write for LogBuffer {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Log one interval with traffic and one without, 10 s each.
    async fn log_two_intervals(model_name: &str, engine_indices: &[u32]) -> String {
        let buffer = LogBuffer::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer({
                let buffer = buffer.clone();
                move || buffer.clone()
            })
            .with_ansi(false)
            .without_time()
            .with_level(false)
            .with_target(false)
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);

        let engines = resolve_engine_metrics(model_name, engine_indices);
        let traffic = async {
            tokio::time::sleep(Duration::from_secs(5)).await;
            for &engine in engine_indices {
                let cache_stats = |hits| PrefixCacheStats {
                    base: BaseCacheStats {
                        requests: 1,
                        queries: 8,
                        hits,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                METRICS
                    .scheduler
                    .resolve_handles(model_name, engine, Default::default())
                    .prefix_cache
                    .record(&cache_stats(4), Some(&cache_stats(2)));
                METRICS.mm_cache.resolve(model_name, engine).record(4, 3);
            }
            for engine in &engines {
                engine.prompt_tokens_computed.inc_by(1000);
                engine.generation_tokens.inc_by(205);
                engine.estimated_flops_per_gpu.inc_by(20_000_000_000_000);
                engine.scheduler_running.set(2);
                engine.scheduler_waiting.set(1);
                engine.kv_cache_usage.set(0.125);
            }
            tokio::time::sleep(Duration::from_secs(10)).await;
            for engine in &engines {
                engine.scheduler_running.set(0);
                engine.scheduler_waiting.set(0);
                engine.kv_cache_usage.set(0.0);
            }
            tokio::time::sleep(Duration::from_secs(10)).await;
        };
        tokio::select! {
            _ = run_stats_logger(
                model_name.to_string(),
                engine_indices.to_vec(),
                Duration::from_secs(10),
            ) => unreachable!("the stats logger runs until it is aborted"),
            _ = traffic => {}
        }

        let logs = String::from_utf8(buffer.0.lock().unwrap().clone()).unwrap();
        logs.lines().map(str::trim_start).collect::<Vec<_>>().join("\n")
    }

    #[tokio::test(start_paused = true)]
    async fn stats_lines_are_worded_like_python() {
        expect![[r#"
            Engine 003: Avg prompt throughput: 100.0 tokens/s, Avg generation throughput: 20.5 tokens/s, Running: 2 reqs, Waiting: 1 reqs, Finished: 0 reqs, GPU KV cache usage: 12.5%, Prefix cache hit rate: 50.0%, External prefix cache hit rate: 25.0%, MM cache hit rate: 75.0%
            Engine 003: MFU: 2.0 TF/s/device 0.0 GB/s/device
            Engine 003: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 0.0 tokens/s, Running: 0 reqs, Waiting: 0 reqs, Finished: 0 reqs, GPU KV cache usage: 0.0%, Prefix cache hit rate: 50.0%, External prefix cache hit rate: 25.0%, MM cache hit rate: 75.0%"#]].assert_eq(&log_two_intervals("stats-lines-one-engine", &[3]).await);
        expect![[r#"
            2 Engines Aggregated: Avg prompt throughput: 200.0 tokens/s, Avg generation throughput: 41.0 tokens/s, Running: 4 reqs, Waiting: 2 reqs, Finished: 0 reqs, GPU KV cache usage: 12.5%, Prefix cache hit rate: 50.0%, External prefix cache hit rate: 25.0%, MM cache hit rate: 75.0%
            2 Engines Aggregated: MFU: 2.0 TF/s/device 0.0 GB/s/device
            2 Engines Aggregated: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 0.0 tokens/s, Running: 0 reqs, Waiting: 0 reqs, Finished: 0 reqs, GPU KV cache usage: 0.0%, Prefix cache hit rate: 50.0%, External prefix cache hit rate: 25.0%, MM cache hit rate: 75.0%"#]].assert_eq(&log_two_intervals("stats-lines-two-engines", &[0, 1]).await);
    }

    #[tokio::test]
    async fn stats_logger_runs_with_zero_interval() {
        let result = tokio::time::timeout(
            Duration::from_millis(20),
            run_stats_logger("model".to_string(), Vec::new(), Duration::ZERO),
        )
        .await;
        assert!(result.is_err(), "the stats logger runs until it is aborted");
    }

    #[test]
    fn read_counters_counts_requests_finished_for_any_reason() {
        let model_name = "read-counters-finished-reqs";
        let engines = resolve_engine_metrics(model_name, &[0, 1]);
        let prev = read_counters(&engines);

        for (engine, finished_reason) in [(0, "stop"), (0, "abort"), (1, "length")] {
            METRICS
                .request
                .request_success
                .get_or_create(&FinishedReasonLabels {
                    model_name: model_name.to_string(),
                    engine,
                    finished_reason,
                })
                .inc();
        }

        let curr = read_counters(&engines);
        assert_eq!(curr.num_finished_reqs - prev.num_finished_reqs, 3);
    }

    #[test]
    fn spec_decoding_log_stats_uses_interval_deltas() {
        // Two of the four drafts stopped short of the last position.
        let raw_log_stats = SchedulerLogStatsInterval {
            spec_draft_tokens_per_pos: vec![4, 4, 2],
            spec_accepted_tokens_per_pos: vec![4, 2, 1],
        };
        let prev = CounterSnapshot {
            spec_decode_num_drafts: 10,
            spec_decode_num_draft_tokens: 100,
            spec_decode_num_accepted_tokens: 40,
            spec_decode_num_verified_tokens: 90,
            ..Default::default()
        };
        let curr = CounterSnapshot {
            spec_decode_num_drafts: 14,
            spec_decode_num_draft_tokens: 120,
            spec_decode_num_accepted_tokens: 52,
            spec_decode_num_verified_tokens: 105,
            ..Default::default()
        };

        let stats = spec_decoding_log_stats(&curr, &prev, 2.0, &raw_log_stats).unwrap();

        assert_eq!(stats.mean_acceptance_length, 4.0);
        assert_eq!(stats.mean_draft_length, 5.0);
        assert_eq!(stats.accepted_throughput, 6.0);
        assert_eq!(stats.draft_throughput, 10.0);
        assert_eq!(stats.accepted_tokens, 12);
        assert_eq!(stats.draft_tokens, 20);
        assert_eq!(stats.verified_tokens, 15);
        assert_eq!(stats.per_position_acceptance_rates, vec![1.0, 0.5, 0.5]);
        assert_eq!(stats.draft_acceptance_rate, 60.0);
    }

    #[test]
    fn mfu_log_stats_averages_per_gpu_across_engines() {
        let prev = CounterSnapshot {
            estimated_flops_per_gpu: 10,
            estimated_read_bytes_per_gpu: 10,
            estimated_write_bytes_per_gpu: 10,
            ..Default::default()
        };
        let curr = CounterSnapshot {
            estimated_flops_per_gpu: 4_000_000_000_010,
            estimated_read_bytes_per_gpu: 2_000_000_010,
            estimated_write_bytes_per_gpu: 2_000_000_010,
            ..Default::default()
        };

        let stats = mfu_log_stats(&curr, &prev, 2.0, 2).unwrap();

        assert_eq!(stats.tflops_per_gpu, 1.0);
        assert_eq!(stats.gbps_per_gpu, 1.0);
    }

    #[test]
    fn format_deferred_lists_non_zero_reasons_in_order() {
        let mut output = String::new();
        format_deferred(&mut output, 6, &[1, 0, 2, 0, 0, 0, 0, 3]);
        assert_eq!(
            output,
            ", Deferred: 6 reqs (blocked 1, lora 2, same_step_cache_hit 3)"
        );
    }

    #[test]
    fn format_deferred_omits_parentheses_without_breakdown() {
        let mut output = String::new();
        format_deferred(&mut output, 3, &[0; 8]);
        assert_eq!(output, ", Deferred: 3 reqs");
    }

    #[test]
    fn format_position_rates_uses_three_decimal_places() {
        let mut output = String::new();

        format_position_rates(&mut output, &[1.0, 0.5, 0.25]);

        assert_eq!(output, "1.000, 0.500, 0.250");
    }

    #[test]
    fn format_position_rates_prints_undrafted_positions_like_python() {
        let mut output = String::new();

        format_position_rates(&mut output, &[0.5, f64::NAN]);

        assert_eq!(output, "0.500, nan");
    }
}
