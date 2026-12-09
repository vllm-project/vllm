// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Per-engine state that does not come from `SchedulerStats`: the sleep
//! state, LoRA info and cache config info.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{SystemTime, UNIX_EPOCH};

use itertools::Itertools as _;
use prometheus_client::encoding::{EncodeLabelSet, EncodeLabelValue, LabelValueEncoder};
use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;

use super::SchedulerMetrics;
use crate::{EngineLabels, F64Gauge, Histogram, U64Gauge};

/// Labels for `vllm:engine_sleep_state`: one series per engine and state,
/// `awake`, `weights_offloaded` (sleep level 1) or `discard_all` (level 2).
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct EngineSleepStateLabels {
    pub model_name: String,
    pub engine: u32,
    pub sleep_state: &'static str,
}

/// Adapter names encoded as a deterministic comma-joined Prometheus label value.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct LoraAdapterNames(pub BTreeSet<String>);

impl EncodeLabelValue for LoraAdapterNames {
    fn encode(&self, encoder: &mut LabelValueEncoder) -> Result<(), std::fmt::Error> {
        EncodeLabelValue::encode(&self.0.iter().join(","), encoder)
    }
}

/// Labels for `vllm:lora_requests_info`. Field order is the exposition order,
/// which matches Python's (sorted by name).
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct LoraInfoLabels {
    /// The engine's `max_loras`, constant for the server's lifetime.
    pub max_lora: u32,
    pub running_lora_adapters: LoraAdapterNames,
    pub waiting_lora_adapters: LoraAdapterNames,
}

/// Where a LoRA adapter is resident, encoded as the `level` label value.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub enum LoraLoadedLevel {
    /// Active in a GPU slot.
    Gpu,
    /// Only resident in the host cache.
    Cpu,
}

impl EncodeLabelValue for LoraLoadedLevel {
    fn encode(&self, encoder: &mut LabelValueEncoder) -> Result<(), std::fmt::Error> {
        EncodeLabelValue::encode(
            &match self {
                Self::Gpu => "gpu",
                Self::Cpu => "cpu",
            },
            encoder,
        )
    }
}

/// Labels for `vllm:lora_adapter_load_seconds`.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct LoraLoadTransitionLabels {
    pub model_name: String,
    pub engine: u32,
    /// `load` (disk into the CPU cache) or `activate` (host time to start the
    /// copy from the CPU cache into a GPU slot).
    pub transition: String,
}

pub type LoraLoadTransitionHistogramFamily =
    Family<LoraLoadTransitionLabels, Histogram, fn() -> Histogram>;

const LORA_LOAD_SECONDS_BUCKETS: [f64; 10] =
    [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0];

fn lora_load_seconds_histogram() -> Histogram {
    Histogram::new(LORA_LOAD_SECONDS_BUCKETS.iter().copied())
}

/// Labels for `vllm:lora_adapter_loaded`, one series per resident adapter.
#[derive(Clone, Debug, Hash, PartialEq, Eq, PartialOrd, Ord, EncodeLabelSet)]
pub struct LoraLoadedLabels {
    pub model_name: String,
    pub engine: u32,
    pub adapter_name: String,
    pub level: LoraLoadedLevel,
    /// Whether the adapter is pinned in the caches.
    pub pinned: bool,
    /// The adapter's LoRA rank (0 when the worker did not report one).
    pub rank: u32,
}

/// Per-engine state that does not come from `SchedulerStats`.
pub struct EngineStateMetrics {
    /// `vllm:engine_sleep_state`, set by the engine client's sleep and wake
    /// calls rather than from `SchedulerStats`.
    pub engine_sleep_state: Family<EngineSleepStateLabels, U64Gauge>,

    /// `vllm:lora_requests_info`. Value is the emit-time unix timestamp in
    /// seconds.
    pub lora_info: Family<LoraInfoLabels, F64Gauge>,

    /// `vllm:cache_config_info`, one series per engine, always `1`. Labeled
    /// with every `CacheConfig.metrics_info()` field plus `engine`.
    pub cache_config_info: Family<Vec<(String, String)>, F64Gauge>,

    // Worker-side LoRA adapter cache residency, driven by `LoraLoadEvent`
    // snapshots.
    pub lora_gpu_adapters: Family<EngineLabels, U64Gauge>,
    pub lora_cpu_adapters: Family<EngineLabels, U64Gauge>,
    pub lora_gpu_slots: Family<EngineLabels, U64Gauge>,
    pub lora_cpu_slots: Family<EngineLabels, U64Gauge>,
    pub lora_adapter_loaded: Family<LoraLoadedLabels, U64Gauge>,
    pub lora_load_seconds: LoraLoadTransitionHistogramFamily,
}

impl EngineStateMetrics {
    pub(super) fn register(registry: &mut Registry) -> Self {
        let engine_sleep_state = Family::default();
        registry.register(
            "vllm:engine_sleep_state",
            "Engine sleep state; awake = 0 means engine is sleeping; \
             awake = 1 means engine is awake; \
             weights_offloaded = 1 means sleep level 1; \
             discard_all = 1 means sleep level 2.",
            engine_sleep_state.clone(),
        );

        let lora_info = Family::default();
        registry.register(
            "vllm:lora_requests_info",
            "Running stats on lora requests. \
             DEPRECATED: encodes adapter names into comma-separated \
             label values; superseded by vllm:lora_adapter_loaded, \
             vllm:num_gpu_loaded_lora_adapters and \
             vllm:num_cpu_loaded_lora_adapters.",
            lora_info.clone(),
        );

        let cache_config_info = Family::default();
        registry.register(
            "vllm:cache_config_info",
            "Information of the LLMEngine CacheConfig",
            cache_config_info.clone(),
        );

        let lora_gpu_adapters = Family::default();
        registry.register(
            "vllm:num_gpu_loaded_lora_adapters",
            "Number of LoRA adapters currently loaded into GPU slots.",
            lora_gpu_adapters.clone(),
        );

        let lora_cpu_adapters = Family::default();
        registry.register(
            "vllm:num_cpu_loaded_lora_adapters",
            "Number of LoRA adapters currently resident in the worker's CPU cache (superset of the GPU-loaded set).",
            lora_cpu_adapters.clone(),
        );

        let lora_gpu_slots = Family::default();
        registry.register(
            "vllm:max_gpu_lora_adapters",
            "Number of GPU LoRA slots (max_loras).",
            lora_gpu_slots.clone(),
        );

        let lora_cpu_slots = Family::default();
        registry.register(
            "vllm:max_cpu_lora_adapters",
            "Number of CPU cache LoRA slots (max_cpu_loras).",
            lora_cpu_slots.clone(),
        );

        let lora_adapter_loaded = Family::default();
        registry.register(
            "vllm:lora_adapter_loaded",
            "Residency of individual LoRA adapters in the worker's adapter caches. The series exists (value 1) while the adapter is resident; 'level' is 'gpu' when the adapter is active in a GPU slot and 'cpu' when it is only in the host cache.",
            lora_adapter_loaded.clone(),
        );
        let lora_load_seconds =
            Family::new_with_constructor(lora_load_seconds_histogram as fn() -> Histogram);
        registry.register(
            "vllm:lora_adapter_load_seconds",
            "Histogram of LoRA adapter transition time on the worker in seconds. 'transition' is 'load' for a read from disk into the CPU cache and 'activate' for the host time to start the copy from the CPU cache into a GPU slot; the copy itself runs asynchronously and is not included.",
            lora_load_seconds.clone(),
        );

        Self {
            engine_sleep_state,
            lora_info,
            cache_config_info,
            lora_gpu_adapters,
            lora_cpu_adapters,
            lora_gpu_slots,
            lora_cpu_slots,
            lora_adapter_loaded,
            lora_load_seconds,
        }
    }

    pub(super) fn resolve(&self, labels: &EngineLabels) -> EngineSleepStateHandles {
        EngineSleepStateHandles(SLEEP_STATES.map(|sleep_state| {
            self.engine_sleep_state.get_or_create_owned(&EngineSleepStateLabels {
                model_name: labels.model_name.clone(),
                engine: labels.engine,
                sleep_state,
            })
        }))
    }

    /// Export one engine's cache config as `vllm:cache_config_info`, which
    /// Python also creates with its stat logger.
    pub fn record_cache_config_info(&self, engine: u32, info: &BTreeMap<String, String>) {
        let mut labels = info.clone();
        labels.insert("engine".to_string(), engine.to_string());
        self.cache_config_info.get_or_create(&labels.into_iter().collect()).set(1.0);
    }
}

/// `sleep_state` label values of `vllm:engine_sleep_state`, in the order of
/// the values [`EngineSleepStateHandles::record`] takes.
pub const SLEEP_STATES: [&str; 3] = ["awake", "weights_offloaded", "discard_all"];

/// One handle per [`SLEEP_STATES`] entry.
pub struct EngineSleepStateHandles([U64Gauge; 3]);

impl EngineSleepStateHandles {
    /// Record the engine's sleep state, one gauge value per [`SLEEP_STATES`]
    /// entry.
    pub fn record(&self, values: [u64; 3]) {
        for (gauge, value) in self.0.iter().zip(values) {
            gauge.set(value);
        }
    }
}

/// Exports `vllm:lora_requests_info` as a single series covering all LoRA
/// requests tracked by this client across every engine in the replica.
///
/// The engine's `SchedulerStats` never carries adapter names: the Python
/// frontend fills them in from per-request lifecycle events tracked by
/// `LoRARequestStates` in `vllm/v1/engine/output_processor.py`. The Rust
/// frontend mirrors that, deriving the sets from the request registry.
pub struct LoraInfoExporter {
    /// The engines' `max_loras`, reported as the `max_lora` label.
    max_lora: u32,
    current: Option<LoraInfoLabels>,
}

impl LoraInfoExporter {
    pub fn new(max_lora: u32) -> Self {
        Self {
            max_lora,
            current: None,
        }
    }

    pub fn update(
        &mut self,
        metrics: &SchedulerMetrics,
        running: BTreeSet<String>,
        waiting: BTreeSet<String>,
    ) {
        let next = (!running.is_empty() || !waiting.is_empty()).then_some(LoraInfoLabels {
            max_lora: self.max_lora,
            running_lora_adapters: LoraAdapterNames(running),
            waiting_lora_adapters: LoraAdapterNames(waiting),
        });

        if self.current != next
            && let Some(prev) = &self.current
        {
            metrics.engine_state.lora_info.remove(prev);
        }

        // Python sets this gauge to the current time on every record.
        if let Some(labels) = &next {
            metrics.engine_state.lora_info.get_or_create(labels).set(now_unix_secs());
        }

        self.current = next;
    }
}

fn now_unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use expect_test::expect;

    use super::LoraInfoExporter;
    use crate::Metrics;

    fn names(values: &[&str]) -> BTreeSet<String> {
        values.iter().map(|name| (*name).to_string()).collect()
    }

    /// The `lora_requests_info` series with the non-deterministic timestamp
    /// value replaced by `<ts>`, one line per series.
    fn lora_series(rendered: &str) -> String {
        rendered
            .lines()
            .filter(|l| l.starts_with("vllm:lora_requests_info{"))
            .map(|l| match l.rsplit_once("} ") {
                Some((labels, _value)) => format!("{labels}}} <ts>"),
                None => l.to_string(),
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn lora_info_emits_clears_stale_and_drains() {
        let metrics = Metrics::new();
        let mut exporter = LoraInfoExporter::new(4);

        // No adapters: nothing emitted.
        exporter.update(&metrics.scheduler, names(&[]), names(&[]));
        expect![[""]].assert_eq(&lora_series(&metrics.render().unwrap()));

        // Two running (sorted), one waiting.
        exporter.update(&metrics.scheduler, names(&["b", "a"]), names(&["c"]));
        expect![[
            r#"vllm:lora_requests_info{max_lora="4",running_lora_adapters="a,b",waiting_lora_adapters="c"} <ts>"#
        ]]
        .assert_eq(&lora_series(&metrics.render().unwrap()));

        // "c" gets scheduled and "d" arrives: the stale series is replaced.
        exporter.update(&metrics.scheduler, names(&["a", "b", "c"]), names(&["d"]));
        expect![[
            r#"vllm:lora_requests_info{max_lora="4",running_lora_adapters="a,b,c",waiting_lora_adapters="d"} <ts>"#
        ]]
        .assert_eq(&lora_series(&metrics.render().unwrap()));

        // Everything but "d" finishes.
        exporter.update(&metrics.scheduler, names(&["d"]), names(&[]));
        expect![[
            r#"vllm:lora_requests_info{max_lora="4",running_lora_adapters="d",waiting_lora_adapters=""} <ts>"#
        ]]
        .assert_eq(&lora_series(&metrics.render().unwrap()));

        // All requests done: series removed entirely.
        exporter.update(&metrics.scheduler, names(&[]), names(&[]));
        expect![[""]].assert_eq(&lora_series(&metrics.render().unwrap()));
    }
}
