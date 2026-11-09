// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write;

use tracing::info;
use vllm_metrics::{
    EngineLabels, HistogramMetric, LoraLoadTransitionLabels, LoraLoadedLabels, LoraLoadedLevel,
    METRICS, RequestMetrics, SchedulerMetrics, SchedulerSeriesConfig, SchedulerStatsHandles,
};

use crate::protocol::lora::LoraLoadEvent;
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

/// Cached scheduler-stats metric handles for all engines connected to one
/// frontend client.
pub(crate) struct SchedulerStatsRecorder {
    engines: BTreeMap<u32, SchedulerStatsHandles>,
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
                    kv_cache_metrics: ready.kv_cache_metrics,
                };
                let index = engine.engine_id.engine_index()?;
                if ready.supports_lora {
                    let labels = EngineLabels {
                        model_name: model_name.to_string(),
                        engine: index,
                    };
                    metrics
                        .engine_state
                        .lora_gpu_slots
                        .get_or_create(&labels)
                        .set(u64::from(ready.max_loras));
                    metrics
                        .engine_state
                        .lora_cpu_slots
                        .get_or_create(&labels)
                        .set(u64::from(ready.max_cpu_loras));
                }
                Some((index, metrics.resolve_handles(model_name, index, config)))
            })
            .collect();

        let recorder = Self { engines };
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

    /// Record one scheduler-stats payload for the given engine index, handing
    /// each metric group its part.
    pub(crate) fn record(&self, engine_index: u32, stats: &SchedulerStats) {
        let Some(handles) = self.engines.get(&engine_index) else {
            return;
        };

        handles.state.record(
            stats.num_running_reqs,
            stats.num_waiting_reqs,
            stats.num_skipped_waiting_reqs,
            &stats.num_kv_fetch_reqs_by_stage,
            stats.kv_cache_usage,
            stats.num_preempted_reqs,
        );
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
                spec_decoding_stats.num_drafts,
                &spec_decoding_stats.num_accepted_tokens_per_pos,
            );
        }

        if let Some(perf_stats) = &stats.perf_stats {
            handles.perf.record(perf_stats);
        }

        if let Some(cudagraph_stats) = &stats.cudagraph_stats {
            handles.log_stats.observe_cudagraph(
                cudagraph_stats.num_unpadded_tokens,
                cudagraph_stats.num_padded_tokens,
                cudagraph_stats.num_paddings,
                &cudagraph_stats.runtime_mode,
            );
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

/// Exports the loaded-LoRA-adapter gauges from
/// `LoraLoadEvent` snapshots.
///
/// Each event carries the complete current state for one engine, so the
/// exporter diffs against the previously emitted series to drop adapters
/// that were evicted since the last event.
#[derive(Default)]
pub(crate) struct LoraLoadedExporter {
    current: HashMap<u32, BTreeSet<LoraLoadedLabels>>,
}

impl LoraLoadedExporter {
    pub(crate) fn update(
        &mut self,
        metrics: &SchedulerMetrics,
        model_name: impl Into<String>,
        engine: u32,
        event: &LoraLoadEvent,
    ) {
        let model_name = model_name.into();

        for timing in &event.load_times {
            metrics
                .engine_state
                .lora_load_seconds
                .get_or_create(&LoraLoadTransitionLabels {
                    model_name: model_name.clone(),
                    engine,
                    transition: timing.transition.clone(),
                })
                .observe(timing.seconds);
        }

        let engine_labels = EngineLabels {
            model_name: model_name.clone(),
            engine,
        };
        metrics
            .engine_state
            .lora_gpu_adapters
            .get_or_create(&engine_labels)
            .set(event.gpu_adapters.len() as u64);
        metrics
            .engine_state
            .lora_cpu_adapters
            .get_or_create(&engine_labels)
            .set(event.cpu_adapters.len() as u64);

        let gpu: BTreeSet<&str> = event.gpu_adapters.iter().map(String::as_str).collect();
        let pinned: BTreeSet<&str> = event.pinned_adapters.iter().map(String::as_str).collect();
        let next: BTreeSet<LoraLoadedLabels> = event
            .cpu_adapters
            .iter()
            .map(|adapter_name| LoraLoadedLabels {
                model_name: model_name.clone(),
                engine,
                adapter_name: adapter_name.clone(),
                level: if gpu.contains(adapter_name.as_str()) {
                    LoraLoadedLevel::Gpu
                } else {
                    LoraLoadedLevel::Cpu
                },
                pinned: pinned.contains(adapter_name.as_str()),
                rank: event.ranks.get(adapter_name).copied().unwrap_or(0),
            })
            .collect();

        let prev = self.current.entry(engine).or_default();
        for stale in prev.difference(&next) {
            metrics.engine_state.lora_adapter_loaded.remove(stale);
        }
        for labels in &next {
            metrics.engine_state.lora_adapter_loaded.get_or_create(labels).set(1);
        }
        *prev = next;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io;
    use std::sync::{Arc, Mutex};

    use expect_test::expect;
    use itertools::Itertools as _;
    use vllm_metrics::{METRICS, Metrics};

    use itertools::Itertools as _;

    use super::SchedulerStatsRecorder;
    use crate::mock_engine::default_ready_response;
    use crate::protocol::handshake::EngineCoreReadyResponse;
    use crate::protocol::stats::{SchedulerIterationDetails, SchedulerStats};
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

    #[test]
    fn lora_load_timings_land_in_the_transition_histogram() {
        use crate::metrics::LoraLoadedExporter;
        use crate::protocol::lora::{LoraLoadEvent, LoraLoadTiming};

        let metrics = Metrics::new();
        let mut exporter = LoraLoadedExporter::default();
        exporter.update(
            &metrics.scheduler,
            "model",
            0,
            &LoraLoadEvent {
                gpu_adapters: vec!["a".to_string()],
                cpu_adapters: vec!["a".to_string()],
                load_times: vec![
                    LoraLoadTiming {
                        adapter_name: "a".to_string(),
                        transition: "load".to_string(),
                        seconds: 0.4,
                    },
                    LoraLoadTiming {
                        adapter_name: "a".to_string(),
                        transition: "activate".to_string(),
                        seconds: 0.05,
                    },
                ],
                ..Default::default()
            },
        );
        let rendered = metrics.render().unwrap();
        assert!(rendered.contains(
            r#"vllm:lora_adapter_load_seconds_count{model_name="model",engine="0",transition="load"} 1"#
        ));
        assert!(rendered.contains(
            r#"vllm:lora_adapter_load_seconds_sum{model_name="model",engine="0",transition="load"} 0.4"#
        ));
        assert!(rendered.contains(
            r#"vllm:lora_adapter_load_seconds_sum{model_name="model",engine="0",transition="activate"} 0.05"#
        ));
        // A residency-only event leaves the histogram untouched.
        exporter.update(
            &metrics.scheduler,
            "model",
            0,
            &LoraLoadEvent {
                gpu_adapters: vec![],
                cpu_adapters: vec!["a".to_string()],
                ..Default::default()
            },
        );
        assert!(metrics.render().unwrap().contains(
            r#"vllm:lora_adapter_load_seconds_count{model_name="model",engine="0",transition="load"} 1"#
        ));
    }

    #[test]
    fn lora_loaded_emits_levels_and_clears_stale() {
        use crate::metrics::LoraLoadedExporter;
        use crate::protocol::lora::LoraLoadEvent;

        let metrics = Metrics::new();
        let mut exporter = LoraLoadedExporter::default();

        // Family iteration order is not deterministic; sort for snapshots.
        let loaded_series = |rendered: &str| {
            let mut lines = rendered
                .lines()
                .filter(|l| l.starts_with("vllm:lora_adapter_loaded{"))
                .collect::<Vec<_>>();
            lines.sort_unstable();
            lines.join("\n")
        };

        // "a" active on GPU and pinned, "b" only in the CPU cache.
        exporter.update(
            &metrics.scheduler,
            "model",
            0,
            &LoraLoadEvent {
                gpu_adapters: vec!["a".to_string()],
                cpu_adapters: vec!["a".to_string(), "b".to_string()],
                pinned_adapters: vec!["a".to_string()],
                ranks: BTreeMap::from([("a".to_string(), 64)]),
                ..Default::default()
            },
        );
        let rendered = metrics.render().unwrap();
        expect![[r#"
            vllm:lora_adapter_loaded{model_name="model",engine="0",adapter_name="a",level="gpu",pinned="true",rank="64"} 1
            vllm:lora_adapter_loaded{model_name="model",engine="0",adapter_name="b",level="cpu",pinned="false",rank="0"} 1"#]]
        .assert_eq(&loaded_series(&rendered));
        assert!(
            rendered
                .contains(r#"vllm:num_gpu_loaded_lora_adapters{model_name="model",engine="0"} 1"#)
        );
        assert!(
            rendered
                .contains(r#"vllm:num_cpu_loaded_lora_adapters{model_name="model",engine="0"} 2"#)
        );

        // "a" evicted from GPU to CPU (and unpinned), "b" evicted entirely:
        // the stale series must disappear.
        exporter.update(
            &metrics.scheduler,
            "model",
            0,
            &LoraLoadEvent {
                gpu_adapters: vec![],
                cpu_adapters: vec!["a".to_string()],
                pinned_adapters: vec![],
                ..Default::default()
            },
        );
        let rendered = metrics.render().unwrap();
        expect![[r#"vllm:lora_adapter_loaded{model_name="model",engine="0",adapter_name="a",level="cpu",pinned="false",rank="0"} 1"#]]
        .assert_eq(&loaded_series(&rendered));
        assert!(
            rendered
                .contains(r#"vllm:num_gpu_loaded_lora_adapters{model_name="model",engine="0"} 0"#)
        );
        assert!(
            rendered
                .contains(r#"vllm:num_cpu_loaded_lora_adapters{model_name="model",engine="0"} 1"#)
        );
    }

    #[test]
    fn slot_capacity_is_published_per_engine_at_startup() {
        use crate::transport::{ConnectedEngine, EngineId};

        let metrics = Metrics::new();
        let mut ready = default_ready_response();
        ready.supports_lora = true;
        ready.max_loras = 4;
        ready.max_cpu_loras = 16;
        let _recorder = SchedulerStatsRecorder::new(
            &metrics.scheduler,
            "test-model",
            &[ConnectedEngine {
                engine_id: EngineId::from_engine_index(0),
                ready_response: ready,
            }],
        );

        let rendered = metrics.render().expect("render metrics");
        let slots = rendered.lines().filter(|l| l.starts_with("vllm:max_")).sorted().join("\n");
        expect![[r#"
            vllm:max_cpu_lora_adapters{model_name="test-model",engine="0"} 16
            vllm:max_gpu_lora_adapters{model_name="test-model",engine="0"} 4"#]]
        .assert_eq(&slots);
    }

    #[test]
    fn slot_capacity_is_not_published_without_lora() {
        use crate::transport::{ConnectedEngine, EngineId};

        let metrics = Metrics::new();
        let _recorder = SchedulerStatsRecorder::new(
            &metrics.scheduler,
            "test-model",
            &[ConnectedEngine {
                engine_id: EngineId::from_engine_index(0),
                ready_response: default_ready_response(),
            }],
        );

        let rendered = metrics.render().expect("render metrics");
        assert!(
            !rendered.lines().any(|l| l.starts_with("vllm:max_")),
            "{rendered}"
        );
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
