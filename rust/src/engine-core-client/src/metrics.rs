// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;
use std::fmt::Write;

use parking_lot::Mutex;
use serde::Serialize;
use tracing::info;
use vllm_metrics::{
    EngineLabels, HistogramMetric, METRICS, RequestMetrics, SchedulerMetrics,
    SchedulerSeriesConfig, SchedulerStatsHandles,
};

use crate::protocol::stats::{SchedulerIterationDetails, SchedulerStats};
use crate::protocol::utility::SleepLevel;
use crate::transport::ConnectedEngine;

/// Engine sleep state exported as `vllm:engine_sleep_state`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EngineSleepState {
    Awake,
    Asleep(SleepLevel),
    /// After `release_kv_cache_memory`, which Python records like a level-0
    /// sleep.
    KvCacheReleased,
}

impl EngineSleepState {
    /// Gauge values for the `awake`, `weights_offloaded` and `discard_all`
    /// series, as Python's `PrometheusStatLogger.record_sleep_state` sets them.
    fn gauge_values(self) -> [u64; 3] {
        match self {
            Self::Awake => [1, 0, 0],
            Self::Asleep(SleepLevel::PauseOnly) | Self::KvCacheReleased => [0, 0, 0],
            Self::Asleep(SleepLevel::OffloadWeights) => [0, 1, 0],
            Self::Asleep(SleepLevel::DiscardAll) => [0, 0, 1],
        }
    }
}

/// Cached output-batch metric handles for one model and engine index.
pub(crate) struct IterationMetricHandles {
    pub iteration_tokens_total: HistogramMetric,
}

impl IterationMetricHandles {
    pub(crate) fn new(metrics: &RequestMetrics, model_name: &str, engine: u32) -> Self {
        let labels = EngineLabels {
            model_name: model_name.to_string(),
            engine,
        };
        Self {
            iteration_tokens_total: metrics.iteration_tokens_total.get_or_create_owned(&labels),
        }
    }
}

/// The latest load reported in scheduler stats, for load reports to routers
/// such as ORCA response headers. Serialized with the names those reports use.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct EngineLoadReport {
    /// Requests in model execution batches, as `vllm:num_requests_running`.
    pub num_requests_running: u64,
    /// Requests in the waiting queues, deferred ones included, as
    /// `vllm:num_requests_waiting`.
    pub num_requests_waiting: u64,
    /// KV-cache usage. `1.0` means 100% usage.
    #[serde(rename = "kv_cache_usage_perc")]
    pub kv_cache_usage: f64,
    /// GPU time of the latest timed iteration that was not a DP dummy batch.
    /// Only with `--enable-logging-iteration-details` and GPU iteration timing.
    pub step_latency_ms: Option<f64>,
    /// All tokens of the requests queued for prefill. Only with
    /// `--enable-logging-iteration-details`.
    pub prefill_tokens_queued: Option<u64>,
}

impl EngineLoadReport {
    /// Build the engine's report from one scheduler-stats payload. A timed
    /// iteration reaches the frontend some steps late and not in every
    /// payload, so a payload without one keeps the previous step latency.
    fn next(previous: Option<&Self>, stats: &SchedulerStats) -> Self {
        let step_latency_ms = (stats.iteration_records.iter().rev())
            .filter(|record| !record.is_dummy)
            .find_map(|record| record.elapsed_ms)
            .or_else(|| previous.and_then(|previous| previous.step_latency_ms));
        Self {
            num_requests_waiting: stats.num_waiting_reqs + stats.num_skipped_waiting_reqs,
            num_requests_running: stats.num_running_reqs,
            kv_cache_usage: stats.kv_cache_usage,
            step_latency_ms,
            prefill_tokens_queued: (stats.queued_workload.as_ref())
                .map(|workload| workload.sum_prefill_tokens),
        }
    }

    /// Combine the reports of data-parallel engines into one for the whole
    /// client: counts are summed, KV-cache usage is averaged, and the step
    /// latency is the slowest engine's, since the engines step together. A
    /// metric no engine reported stays `None`.
    fn combine(reports: &[Self]) -> Option<Self> {
        if reports.is_empty() {
            return None;
        }
        Some(Self {
            num_requests_running: reports.iter().map(|report| report.num_requests_running).sum(),
            num_requests_waiting: reports.iter().map(|report| report.num_requests_waiting).sum(),
            kv_cache_usage: reports.iter().map(|report| report.kv_cache_usage).sum::<f64>()
                / reports.len() as f64,
            step_latency_ms: (reports.iter())
                .filter_map(|report| report.step_latency_ms)
                .reduce(f64::max),
            prefill_tokens_queued: (reports.iter())
                .filter_map(|report| report.prefill_tokens_queued)
                .reduce(|a, b| a + b),
        })
    }
}

/// Cached scheduler-stats metric handles for all engines connected to one
/// frontend client, and the latest load report of each engine.
pub(crate) struct SchedulerStatsRecorder {
    engines: BTreeMap<u32, SchedulerStatsHandles>,
    /// `None` until the engine sends its first scheduler stats.
    load_reports: BTreeMap<u32, Mutex<Option<EngineLoadReport>>>,
}

impl SchedulerStatsRecorder {
    /// Resolve the fixed-label metric handles for the connected engines.
    pub(crate) fn new(
        metrics: &SchedulerMetrics,
        model_name: &str,
        engines: &[ConnectedEngine],
    ) -> Self {
        Self::record_cache_config_info(metrics, engines);
        if let Some(engine) = engines.first() {
            metrics.set_kv_cache_device(engine.ready_response.kv_cache_device());
        }
        let engines = engines
            .iter()
            .filter_map(|engine| {
                let ready = &engine.ready_response;
                let config = SchedulerSeriesConfig {
                    kv_connectors: &ready.kv_connectors,
                    is_kv_consumer: ready.is_kv_consumer,
                    kv_cache_metrics: ready.kv_cache_metrics,
                };
                let engine = engine.engine_id.engine_index()?;
                Some((engine, metrics.resolve_handles(model_name, engine, config)))
            })
            .collect::<BTreeMap<_, _>>();
        let load_reports = engines.keys().map(|&engine| (engine, Mutex::new(None))).collect();

        let recorder = Self {
            engines,
            load_reports,
        };
        // Engines start awake, as Python sets when it creates the stat logger.
        recorder.record_sleep_state(EngineSleepState::Awake);
        recorder
    }

    /// Export each engine's cache config as `vllm:cache_config_info`, which
    /// Python also creates with its stat logger.
    fn record_cache_config_info(metrics: &SchedulerMetrics, engines: &[ConnectedEngine]) {
        for engine in engines {
            let (Some(index), Some(info)) = (
                engine.engine_id.engine_index(),
                &engine.ready_response.cache_config_info,
            ) else {
                continue;
            };
            metrics.engine_state.record_cache_config_info(index, info);
        }
    }

    /// Record the sleep state of every connected engine. Sleep and wake are
    /// utility calls on all engines, so the state is not per engine.
    pub(crate) fn record_sleep_state(&self, state: EngineSleepState) {
        let values = state.gauge_values();
        for handles in self.engines.values() {
            handles.engine_sleep_state.record(values);
        }
    }

    /// The combined latest load reports of the engines that have sent
    /// scheduler stats, `None` if none has.
    pub(crate) fn load_report(&self) -> Option<EngineLoadReport> {
        let reports = (self.load_reports.values())
            .filter_map(|report| *report.lock())
            .collect::<Vec<_>>();
        EngineLoadReport::combine(&reports)
    }

    /// Record one scheduler-stats payload for the given engine index, handing
    /// each metric group its part.
    pub(crate) fn record(&self, engine_index: u32, stats: &SchedulerStats) {
        let Some(handles) = self.engines.get(&engine_index) else {
            return;
        };
        if let Some(report) = self.load_reports.get(&engine_index) {
            let mut report = report.lock();
            *report = Some(EngineLoadReport::next(report.as_ref(), stats));
        }

        handles.state.record(
            stats.num_running_reqs,
            stats.num_waiting_reqs,
            stats.num_skipped_waiting_reqs,
            &stats.num_kv_fetch_reqs_by_stage,
            stats.kv_cache_usage,
            stats.num_preempted_reqs,
        );
        handles.state.record_kv_fetch_durations(&stats.kv_fetch_stage_durations);
        for record in &stats.iteration_records {
            info!(
                "{}",
                iteration_log_line(engine_index, record, stats.kv_cache_usage)
            );
        }
        handles.prefix_cache.record(
            &stats.prefix_cache_stats,
            stats.connector_prefix_cache_stats.as_ref(),
        );

        if let Some(spec_decoding_stats) = &stats.spec_decoding_stats {
            handles.spec_decode.record(spec_decoding_stats);
            handles.log_stats.observe_spec_decode(
                &spec_decoding_stats.num_draft_tokens_per_pos,
                &spec_decoding_stats.num_accepted_tokens_per_pos,
            );
        }

        if let Some(perf_stats) = &stats.perf_stats {
            handles.perf.record(perf_stats);
        }

        if let Some(cudagraph_stats) = &stats.cudagraph_stats {
            handles.cudagraph.record(cudagraph_stats);
        }

        if let Some(kv_cache_residency) = &handles.kv_cache_residency {
            kv_cache_residency.record(&stats.kv_cache_eviction_events);
        }

        if let Some(kv_connector_stats) = &stats.kv_connector_stats {
            handles.kv_connector.record(kv_connector_stats);
        }
    }
}

/// One iteration-details line, as Python's `LoggingStatLogger` logs each record
/// of `--enable-logging-iteration-details`.
fn iteration_log_line(
    engine_index: u32,
    details: &SchedulerIterationDetails,
    kv_cache_usage: f64,
) -> String {
    let mut line = format!(
        "Engine {engine_index:03}: Iteration({}): {} context requests, {} context tokens, \
         {} generation requests, {} generation tokens",
        details.iteration_index,
        details.num_ctx_requests,
        details.num_ctx_tokens,
        details.num_generation_requests,
        details.num_generation_tokens,
    );
    if let Some(elapsed_ms) = details.elapsed_ms {
        write!(line, ", iteration elapsed time: {elapsed_ms:.2} ms").unwrap();
    }
    if details.is_dummy {
        line.push_str(" (dummy)");
    }
    write!(
        line,
        ", {} KV cache usage: {:.1}%",
        METRICS.scheduler.kv_cache_device(),
        kv_cache_usage * 100.0
    )
    .unwrap();
    if details.num_encoder_inputs > 0 {
        write!(
            line,
            ", encoder inputs: {}, encoder output embeddings: {}",
            details.num_encoder_inputs, details.num_encoder_output_tokens
        )
        .unwrap();
    }
    line
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::{Arc, Mutex};

    use expect_test::expect;
    use vllm_metrics::METRICS;

    use itertools::Itertools as _;

    use super::{EngineLoadReport, SchedulerStatsRecorder};
    use crate::mock_engine::default_ready_response;
    use crate::protocol::handshake::EngineCoreReadyResponse;
    use crate::protocol::stats::{QueuedWorkload, SchedulerIterationDetails, SchedulerStats};
    use crate::transport::{ConnectedEngine, EngineId};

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

    /// Each engine's ready response decides its startup series: the
    /// configured connector's at zero, and `vllm:kv_block_*` only with
    /// `--kv-cache-metrics`.
    #[test]
    fn startup_series_follow_each_engine_ready_response() {
        let metrics = vllm_metrics::Metrics::new();
        let engine = |index, kv_connectors: &[&str], kv_cache_metrics| ConnectedEngine {
            engine_id: EngineId::from_engine_index(index),
            ready_response: EngineCoreReadyResponse {
                kv_connectors: kv_connectors.iter().map(|name| name.to_string()).collect(),
                kv_cache_metrics,
                ..default_ready_response()
            },
        };
        SchedulerStatsRecorder::new(
            &metrics.scheduler,
            "model",
            &[engine(0, &["NixlConnector"], true), engine(1, &[], false)],
        );
        let series = metrics
            .render()
            .unwrap()
            .lines()
            .filter(|line| {
                line.starts_with("vllm:nixl_xfer_time_seconds_count")
                    || line.starts_with("vllm:kv_block_lifetime_seconds_count")
            })
            .sorted()
            .join("\n");

        expect![[r#"
            vllm:kv_block_lifetime_seconds_count{model_name="model",engine="0"} 0
            vllm:nixl_xfer_time_seconds_count{model_name="model",engine="0"} 0"#]]
        .assert_eq(&series);
    }

    /// A load report takes the step latency of the latest timed iteration that
    /// served requests, and keeps the previous one while payloads carry none.
    #[test]
    fn load_report_keeps_step_latency_until_a_newer_timed_iteration() {
        let timed = |elapsed_ms, is_dummy| SchedulerIterationDetails {
            elapsed_ms: Some(elapsed_ms),
            is_dummy,
            ..Default::default()
        };
        let stats = |iteration_records| SchedulerStats {
            num_running_reqs: 4,
            num_waiting_reqs: 2,
            num_skipped_waiting_reqs: 1,
            kv_cache_usage: 0.5,
            iteration_records,
            queued_workload: Some(QueuedWorkload {
                sum_prefill_tokens: 300,
            }),
            ..Default::default()
        };

        let first = EngineLoadReport::next(None, &stats(vec![timed(3.0, false), timed(9.0, true)]));
        assert_eq!(
            first,
            EngineLoadReport {
                num_requests_waiting: 3,
                num_requests_running: 4,
                kv_cache_usage: 0.5,
                step_latency_ms: Some(3.0),
                prefill_tokens_queued: Some(300),
            }
        );
        // An untimed record, as EngineCore sends without GPU iteration timing.
        let untimed = SchedulerIterationDetails::default();
        let second = EngineLoadReport::next(Some(&first), &stats(vec![untimed]));
        assert_eq!(second.step_latency_ms, Some(3.0));
        let third = EngineLoadReport::next(Some(&second), &stats(vec![timed(5.0, false)]));
        assert_eq!(third.step_latency_ms, Some(5.0));

        // Without `--enable-logging-iteration-details`.
        let plain = SchedulerStats {
            queued_workload: None,
            ..stats(vec![])
        };
        let report = EngineLoadReport::next(None, &plain);
        assert_eq!(report.step_latency_ms, None);
        assert_eq!(report.prefill_tokens_queued, None);
    }

    /// Data-parallel engines report as one client; metrics that need
    /// `--enable-logging-iteration-details` stay out until an engine has them.
    #[test]
    fn load_reports_combine_engines_and_serialize_reported_metrics() {
        let report = |running, waiting, kv_cache_usage| EngineLoadReport {
            num_requests_running: running,
            num_requests_waiting: waiting,
            kv_cache_usage,
            step_latency_ms: None,
            prefill_tokens_queued: None,
        };
        let plain = [report(4, 1, 0.5), report(2, 0, 0.25)];
        let detailed = [
            EngineLoadReport {
                step_latency_ms: Some(12.5),
                prefill_tokens_queued: Some(300),
                ..plain[0]
            },
            EngineLoadReport {
                step_latency_ms: Some(20.0),
                prefill_tokens_queued: Some(0),
                ..plain[1]
            },
        ];

        assert_eq!(EngineLoadReport::combine(&[]), None);
        let combined = [&plain[..], &detailed[..]]
            .map(|reports| serde_json::to_string(&EngineLoadReport::combine(reports)).unwrap())
            .join("\n");
        expect![[r#"
            {"num_requests_running":6,"num_requests_waiting":1,"kv_cache_usage_perc":0.375}
            {"num_requests_running":6,"num_requests_waiting":1,"kv_cache_usage_perc":0.375,"step_latency_ms":20.0,"prefill_tokens_queued":300}"#]].assert_eq(&combined);
    }

    #[test]
    fn kv_fetch_durations_are_recorded_only_for_consumers() {
        let metrics = vllm_metrics::Metrics::new();
        let engines = [0, 1].map(|index| ConnectedEngine {
            engine_id: EngineId::from_engine_index(index),
            ready_response: EngineCoreReadyResponse {
                is_kv_consumer: index == 1,
                ..default_ready_response()
            },
        });
        let recorder = SchedulerStatsRecorder::new(&metrics.scheduler, "model", &engines);
        let mut stats = SchedulerStats::default();
        stats.kv_fetch_stage_durations.in_progress = vec![0.125, 0.25];
        stats.kv_fetch_stage_durations.completed_waiting = vec![0.5];
        recorder.record(1, &stats);
        let sums = metrics
            .render()
            .unwrap()
            .lines()
            .filter(|line| line.starts_with("vllm:kv_fetch_stage_duration_seconds_sum"))
            .sorted()
            .join("\n");
        expect![[r#"
            vllm:kv_fetch_stage_duration_seconds_sum{model_name="model",engine="1",stage="completed_waiting"} 0.5
            vllm:kv_fetch_stage_duration_seconds_sum{model_name="model",engine="1",stage="in_progress"} 0.375
            vllm:kv_fetch_stage_duration_seconds_sum{model_name="model",engine="1",stage="waiting_to_start"} 0.0"#]]
        .assert_eq(&sums);
    }

    #[test]
    fn scheduler_stats_log_one_line_per_iteration_record_like_python() {
        let record =
            |iteration_index, ctx: (u64, u64), generation: (u64, u64)| SchedulerIterationDetails {
                iteration_index,
                num_ctx_requests: ctx.0,
                num_ctx_tokens: ctx.1,
                num_generation_requests: generation.0,
                num_generation_tokens: generation.1,
                ..Default::default()
            };
        // The first four are the cases of Python's
        // `test_iteration_lines_have_an_elapsed_time_only_when_timed`.
        let stats = SchedulerStats {
            kv_cache_usage: 0.125,
            iteration_records: vec![
                SchedulerIterationDetails {
                    elapsed_ms: Some(1.5),
                    ..record(0, (1, 8), (2, 2))
                },
                record(1, (0, 0), (2, 2)),
                SchedulerIterationDetails {
                    is_dummy: true,
                    ..record(2, (0, 0), (0, 0))
                },
                SchedulerIterationDetails {
                    elapsed_ms: Some(0.0),
                    is_dummy: true,
                    ..record(3, (0, 0), (0, 0))
                },
                SchedulerIterationDetails {
                    num_encoder_inputs: 2,
                    num_encoder_output_tokens: 128,
                    ..record(4, (2, 300), (1, 1))
                },
            ],
            ..Default::default()
        };
        let recorder = SchedulerStatsRecorder {
            engines: [(
                3,
                METRICS.scheduler.resolve_handles("iteration-log-test", 3, Default::default()),
            )]
            .into(),
            load_reports: Default::default(),
        };

        let buffer = LogBuffer::default();
        let subscriber = tracing_subscriber::fmt()
            .with_writer({
                let buffer = buffer.clone();
                move || buffer.clone()
            })
            .with_ansi(false)
            .without_time()
            .with_target(false)
            .finish();
        tracing::subscriber::with_default(subscriber, || recorder.record(3, &stats));

        let logs = String::from_utf8(buffer.0.lock().unwrap().clone()).unwrap();
        // The formatter pads `INFO` to the width of the longest level name.
        let logs = logs.lines().map(str::trim_start).collect::<Vec<_>>().join("\n");
        expect![[r#"
            INFO Engine 003: Iteration(0): 1 context requests, 8 context tokens, 2 generation requests, 2 generation tokens, iteration elapsed time: 1.50 ms, GPU KV cache usage: 12.5%
            INFO Engine 003: Iteration(1): 0 context requests, 0 context tokens, 2 generation requests, 2 generation tokens, GPU KV cache usage: 12.5%
            INFO Engine 003: Iteration(2): 0 context requests, 0 context tokens, 0 generation requests, 0 generation tokens (dummy), GPU KV cache usage: 12.5%
            INFO Engine 003: Iteration(3): 0 context requests, 0 context tokens, 0 generation requests, 0 generation tokens, iteration elapsed time: 0.00 ms (dummy), GPU KV cache usage: 12.5%
            INFO Engine 003: Iteration(4): 2 context requests, 300 context tokens, 1 generation requests, 1 generation tokens, GPU KV cache usage: 12.5%, encoder inputs: 2, encoder output embeddings: 128"#]].assert_eq(&logs);
    }
}
