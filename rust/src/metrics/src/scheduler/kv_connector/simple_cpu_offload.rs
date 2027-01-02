// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;

use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::family::{Family, MetricConstructor};
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};

use crate::{EngineLabels, F64Gauge, Histogram, U64Counter, U64Gauge};

/// Same age buckets as Python `BLOCK_AGE_BUCKETS` /
/// OffloadingConnector `CPU_CHUNK_AGE_BUCKETS`.
const BLOCK_AGE_BUCKETS: &[f64] = &[
    1.0, 5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0, 14400.0, 86400.0,
];

/// Same buckets as Python `BLOCK_TTFD_BUCKETS` /
/// OffloadingConnector `CPU_CHUNK_TIME_TO_FIRST_DEMAND_BUCKETS`.
const BLOCK_TTFD_BUCKETS: &[f64] = &[
    0.1, 0.5, 1.0, 5.0, 15.0, 60.0, 300.0, 1800.0, 3600.0, 14400.0,
];

/// Constructor of histograms with fixed bucket bounds.
#[derive(Clone, Copy, Debug)]
struct FixedBuckets(&'static [f64]);

impl MetricConstructor<Histogram> for FixedBuckets {
    fn new_metric(&self) -> Histogram {
        Histogram::new(self.0.iter().copied())
    }
}

/// SimpleCPUOffload connector telemetry.
///
/// Unlike the NIXL, Mooncake and UMBP payloads (one field per counter or
/// sample list), Python sends the offloading connectors' self-describing
/// envelope (also `OffloadingConnectorStats`): `{"types": {name: kind},
/// "data": {name: {label_values: value}}}`, keyed by Prometheus metric name
/// and then by the label values as a tuple (`()` when unlabeled). The kind
/// of each metric is fixed by its name, so only `data` is read, and the
/// fixed-size array keys check each metric's label count when decoding.
///
/// Original Python definition: `SimpleCPUOffloadStats` in
/// `vllm/v1/simple_kv_offload/metrics.py`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SimpleCpuOffloadStats {
    pub data: SimpleCpuOffloadData,
}

/// SimpleCPUOffload samples of one interval, keyed by metric name and then
/// by the metric's label values (a Python tuple, empty when unlabeled).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SimpleCpuOffloadData {
    /// Store admission counter increments by `outcome`.
    #[serde(default, rename = "vllm:simple_kv_offload_save_outcomes_total")]
    pub save_outcomes: BTreeMap<[String; 1], u64>,
    /// Counter increment of blocks loaded back to GPU.
    #[serde(default, rename = "vllm:simple_kv_offload_load_blocks_total")]
    pub load_blocks: BTreeMap<[String; 0], u64>,
    /// Pinned offload-pool blocks. Python sets it on every interval, which
    /// also tells this payload apart from other connectors' `types`/`data`
    /// payloads.
    #[serde(rename = "vllm:simple_kv_offload_used_blocks")]
    pub used_blocks: BTreeMap<[String; 0], u64>,
    /// Offload blocks in pending stores.
    #[serde(default, rename = "vllm:simple_kv_offload_pending_store_blocks")]
    pub pending_store_blocks: BTreeMap<[String; 0], u64>,
    /// Deployment facts as labels (`backend`, `page_cache`, `lazy_offload`,
    /// `capacity_blocks`); the value is always 1.
    #[serde(default, rename = "vllm:simple_kv_offload_info")]
    pub info: BTreeMap<[String; 4], u64>,
    /// Hashed blocks eligible for hits (warm occupancy numerator).
    #[serde(default, rename = "vllm:simple_kv_offload_cpu_cache_resident_blocks")]
    pub cpu_cache_resident_blocks: BTreeMap<[String; 0], u64>,
    /// Usable pool slots (warm occupancy denominator; null block excluded).
    #[serde(default, rename = "vllm:simple_kv_offload_cpu_cache_usable_blocks")]
    pub cpu_cache_usable_blocks: BTreeMap<[String; 0], u64>,
    /// `resident_blocks / usable_blocks`.
    #[serde(default, rename = "vllm:simple_kv_offload_cpu_cache_resident_perc")]
    pub cpu_cache_resident_perc: BTreeMap<[String; 0], f64>,
    /// Lifetime samples from readiness to capacity eviction.
    #[serde(default, rename = "vllm:simple_kv_offload_block_lifetime_seconds")]
    pub block_lifetime_seconds: BTreeMap<[String; 0], Vec<f64>>,
    /// Idle-before-evict samples for ever_used blocks.
    #[serde(
        default,
        rename = "vllm:simple_kv_offload_block_idle_before_evict_seconds"
    )]
    pub block_idle_before_evict_seconds: BTreeMap<[String; 0], Vec<f64>>,
    /// Time-to-first-demand samples from readiness to first load admission.
    #[serde(
        default,
        rename = "vllm:simple_kv_offload_block_time_to_first_demand_seconds"
    )]
    pub block_time_to_first_demand_seconds: BTreeMap<[String; 0], Vec<f64>>,
    /// Capacity evictions by whether a load admission ever demanded the block.
    #[serde(default, rename = "vllm:simple_kv_offload_block_evictions")]
    pub block_evictions: BTreeMap<[String; 1], u64>,
}

/// Labels for `vllm:simple_kv_offload_save_outcomes`.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct SimpleCpuOffloadOutcomeLabels {
    model_name: String,
    engine: u32,
    outcome: String,
}

/// Labels for `vllm:simple_kv_offload_info`, whose label values are the
/// connector's deployment facts.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct SimpleCpuOffloadInfoLabels {
    model_name: String,
    engine: u32,
    backend: String,
    page_cache: String,
    lazy_offload: String,
    capacity_blocks: String,
}

/// Labels for `vllm:simple_kv_offload_block_evictions`.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct SimpleCpuOffloadEvictionLabels {
    model_name: String,
    engine: u32,
    ever_used: String,
}

/// SimpleCPUOffload connector telemetry. Mirrors `SimpleCPUOffloadPromMetrics`.
#[derive(Clone)]
pub(super) struct SimpleCpuOffloadMetrics {
    save_outcomes_total: Family<SimpleCpuOffloadOutcomeLabels, U64Counter>,
    load_blocks_total: Family<EngineLabels, U64Counter>,
    used_blocks: Family<EngineLabels, U64Gauge>,
    pending_store_blocks: Family<EngineLabels, U64Gauge>,
    info: Family<SimpleCpuOffloadInfoLabels, U64Gauge>,
    cpu_cache_resident_blocks: Family<EngineLabels, U64Gauge>,
    cpu_cache_usable_blocks: Family<EngineLabels, U64Gauge>,
    cpu_cache_resident_perc: Family<EngineLabels, F64Gauge>,
    block_lifetime_seconds: Family<EngineLabels, Histogram, FixedBuckets>,
    block_idle_before_evict_seconds: Family<EngineLabels, Histogram, FixedBuckets>,
    block_time_to_first_demand_seconds: Family<EngineLabels, Histogram, FixedBuckets>,
    block_evictions: Family<SimpleCpuOffloadEvictionLabels, U64Counter>,
}

impl SimpleCpuOffloadMetrics {
    pub(super) fn register(registry: &mut Registry) -> Self {
        let save_outcomes_total = Family::default();
        registry.register(
            "vllm:simple_kv_offload_save_outcomes",
            "Store admission decisions in SimpleCPUOffloadConnector, by outcome. Outcomes \
             classify eager-mode boundary hand-off stores; lazy-mode stores are not classified",
            save_outcomes_total.clone(),
        );

        let load_blocks_total = Family::default();
        registry.register(
            "vllm:simple_kv_offload_load_blocks",
            "KV blocks restored to GPU from the offload pool, counted when a load finishes. This \
             is prefill work avoided through offload cache hits",
            load_blocks_total.clone(),
        );

        let used_blocks = Family::default();
        registry.register(
            "vllm:simple_kv_offload_used_blocks",
            "Offload-pool blocks currently pinned by in-flight transfers or cache hits (capacity \
             minus free). Evictable cached blocks are not counted; capacity_blocks is on \
             vllm:simple_kv_offload_info",
            used_blocks.clone(),
        );

        let pending_store_blocks = Family::default();
        registry.register(
            "vllm:simple_kv_offload_pending_store_blocks",
            "Offload blocks in pending stores: queued for dispatch, issued to workers, or \
             awaiting release after a cache reset. A persistently growing value indicates a stuck \
             transfer",
            pending_store_blocks.clone(),
        );

        let info = Family::default();
        registry.register(
            "vllm:simple_kv_offload_info",
            "SimpleCPUOffloadConnector deployment facts. Value is always 1. backend is cpu or \
             disk; page_cache and lazy_offload are true/false; capacity_blocks is the offload \
             pool size",
            info.clone(),
        );

        let cpu_cache_resident_blocks = Family::default();
        registry.register(
            "vllm:simple_kv_offload_cpu_cache_resident_blocks",
            "Hashed SimpleCPU offload blocks eligible for hits (warm occupancy numerator). \
             Unlike vllm:simple_kv_offload_used_blocks, this includes evictable cached blocks, \
             not only blocks pinned by in-flight transfers",
            cpu_cache_resident_blocks.clone(),
        );

        let cpu_cache_usable_blocks = Family::default();
        registry.register(
            "vllm:simple_kv_offload_cpu_cache_usable_blocks",
            "Usable SimpleCPU offload pool slots (warm occupancy denominator): capacity_blocks \
             from vllm:simple_kv_offload_info minus the null block",
            cpu_cache_usable_blocks.clone(),
        );

        let cpu_cache_resident_perc = Family::default();
        registry.register(
            "vllm:simple_kv_offload_cpu_cache_resident_perc",
            "resident_blocks / usable_blocks (0.0 = empty, 1.0 = full). Named _perc to mirror \
             vllm:kv_offload_cpu_cache_resident_perc",
            cpu_cache_resident_perc.clone(),
        );

        let block_lifetime_seconds = Family::new_with_constructor(FixedBuckets(BLOCK_AGE_BUCKETS));
        registry.register(
            "vllm:simple_kv_offload_block_lifetime_seconds",
            "Seconds from SimpleCPU block readiness (store completion / hash insert) to capacity \
             eviction. Prefix-cache resets do not record observations. Mirrors \
             vllm:kv_offload_cpu_chunk_lifetime_seconds",
            block_lifetime_seconds.clone(),
        );

        let block_idle_before_evict_seconds =
            Family::new_with_constructor(FixedBuckets(BLOCK_AGE_BUCKETS));
        registry.register(
            "vllm:simple_kv_offload_block_idle_before_evict_seconds",
            "Seconds from the last CPU->GPU load admission of a hashed block to its capacity \
             eviction. Observed only for ever_used blocks. Mirrors \
             vllm:kv_offload_cpu_chunk_idle_before_evict_seconds",
            block_idle_before_evict_seconds.clone(),
        );

        let block_time_to_first_demand_seconds =
            Family::new_with_constructor(FixedBuckets(BLOCK_TTFD_BUCKETS));
        registry.register(
            "vllm:simple_kv_offload_block_time_to_first_demand_seconds",
            "Seconds from SimpleCPU block readiness to its first CPU->GPU load admission. \
             Mirrors vllm:kv_offload_cpu_chunk_time_to_first_demand_seconds",
            block_time_to_first_demand_seconds.clone(),
        );

        let block_evictions = Family::default();
        registry.register(
            "vllm:simple_kv_offload_block_evictions",
            "Capacity evictions of hashed SimpleCPU blocks, labeled by whether a CPU->GPU load \
             ever admitted the block (ever_used). Lookup-only pins do not count. Mirrors \
             vllm:kv_offload_cpu_chunk_evictions",
            block_evictions.clone(),
        );

        Self {
            save_outcomes_total,
            load_blocks_total,
            used_blocks,
            pending_store_blocks,
            info,
            cpu_cache_resident_blocks,
            cpu_cache_usable_blocks,
            cpu_cache_resident_perc,
            block_lifetime_seconds,
            block_idle_before_evict_seconds,
            block_time_to_first_demand_seconds,
            block_evictions,
        }
    }

    pub(super) fn record(&self, labels: &EngineLabels, stats: &SimpleCpuOffloadStats) {
        let data = &stats.data;
        for ([outcome], value) in &data.save_outcomes {
            let outcome_labels = SimpleCpuOffloadOutcomeLabels {
                model_name: labels.model_name.clone(),
                engine: labels.engine,
                outcome: outcome.clone(),
            };
            self.save_outcomes_total.get_or_create(&outcome_labels).inc_by(*value);
        }
        for value in data.load_blocks.values() {
            self.load_blocks_total.get_or_create(labels).inc_by(*value);
        }
        for value in data.used_blocks.values() {
            self.used_blocks.get_or_create(labels).set(*value);
        }
        for value in data.pending_store_blocks.values() {
            self.pending_store_blocks.get_or_create(labels).set(*value);
        }
        for ([backend, page_cache, lazy_offload, capacity_blocks], value) in &data.info {
            let info_labels = SimpleCpuOffloadInfoLabels {
                model_name: labels.model_name.clone(),
                engine: labels.engine,
                backend: backend.clone(),
                page_cache: page_cache.clone(),
                lazy_offload: lazy_offload.clone(),
                capacity_blocks: capacity_blocks.clone(),
            };
            self.info.get_or_create(&info_labels).set(*value);
        }
        for value in data.cpu_cache_resident_blocks.values() {
            self.cpu_cache_resident_blocks.get_or_create(labels).set(*value);
        }
        for value in data.cpu_cache_usable_blocks.values() {
            self.cpu_cache_usable_blocks.get_or_create(labels).set(*value);
        }
        for value in data.cpu_cache_resident_perc.values() {
            self.cpu_cache_resident_perc.get_or_create(labels).set(*value);
        }
        for observations in data.block_lifetime_seconds.values() {
            let histogram = self.block_lifetime_seconds.get_or_create(labels);
            for value in observations {
                histogram.observe(*value);
            }
        }
        for observations in data.block_idle_before_evict_seconds.values() {
            let histogram = self.block_idle_before_evict_seconds.get_or_create(labels);
            for value in observations {
                histogram.observe(*value);
            }
        }
        for observations in data.block_time_to_first_demand_seconds.values() {
            let histogram = self.block_time_to_first_demand_seconds.get_or_create(labels);
            for value in observations {
                histogram.observe(*value);
            }
        }
        for ([ever_used], value) in &data.block_evictions {
            let eviction_labels = SimpleCpuOffloadEvictionLabels {
                model_name: labels.model_name.clone(),
                engine: labels.engine,
                ever_used: ever_used.clone(),
            };
            self.block_evictions.get_or_create(&eviction_labels).inc_by(*value);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use expect_test::expect;
    use itertools::Itertools as _;

    use super::{SimpleCpuOffloadData, SimpleCpuOffloadStats};
    use crate::{KvConnectorStats, Metrics, MultiConnectorStats};

    #[test]
    fn simple_cpu_offload_stats_are_recorded_into_simple_kv_offload_metrics() {
        let metrics = Metrics::new();
        let handles = metrics.scheduler.resolve_handles("model", 0, Default::default());
        // Series of one family render in hash order, so sort them.
        let simple_kv_offload_series = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| {
                    line.starts_with("vllm:simple_kv_offload_") && !line.contains("_bucket{")
                })
                .sorted()
                .join("\n")
        };

        // Like Python, no series before the connector reports.
        expect![[""]].assert_eq(&simple_kv_offload_series());

        let interval = |stored, used_blocks, resident_perc| SimpleCpuOffloadStats {
            data: SimpleCpuOffloadData {
                save_outcomes: BTreeMap::from([
                    (["stored".to_string()], stored),
                    (["dropped_cpu_full".to_string()], 2),
                ]),
                load_blocks: BTreeMap::from([([], 4)]),
                used_blocks: BTreeMap::from([([], used_blocks)]),
                pending_store_blocks: BTreeMap::from([([], 2)]),
                info: BTreeMap::from([(["cpu", "false", "true", "64"].map(String::from), 1)]),
                cpu_cache_resident_blocks: BTreeMap::from([([], 4)]),
                cpu_cache_usable_blocks: BTreeMap::from([([], 4)]),
                cpu_cache_resident_perc: BTreeMap::from([([], resident_perc)]),
                block_lifetime_seconds: BTreeMap::from([([], vec![30.0, 30.0])]),
                block_idle_before_evict_seconds: BTreeMap::from([([], vec![20.0])]),
                block_time_to_first_demand_seconds: BTreeMap::from([([], vec![10.0, 10.0])]),
                block_evictions: BTreeMap::from([
                    (["true".to_string()], 1),
                    (["false".to_string()], 1),
                ]),
            },
        };
        // Once as the only connector, once as a `MultiConnector` child:
        // counters add up, gauges keep the latest value, histograms accumulate.
        for kv_connector_stats in [
            KvConnectorStats::SimpleCpuOffload(interval(3, 9, 1.0)),
            KvConnectorStats::Multi(Box::new(MultiConnectorStats {
                simple_cpu_offload: Some(interval(1, 5, 0.5)),
                ..Default::default()
            })),
        ] {
            handles.kv_connector.record(&kv_connector_stats);
        }

        expect![[r#"
            vllm:simple_kv_offload_block_evictions_total{model_name="model",engine="0",ever_used="false"} 2
            vllm:simple_kv_offload_block_evictions_total{model_name="model",engine="0",ever_used="true"} 2
            vllm:simple_kv_offload_block_idle_before_evict_seconds_count{model_name="model",engine="0"} 2
            vllm:simple_kv_offload_block_idle_before_evict_seconds_sum{model_name="model",engine="0"} 40.0
            vllm:simple_kv_offload_block_lifetime_seconds_count{model_name="model",engine="0"} 4
            vllm:simple_kv_offload_block_lifetime_seconds_sum{model_name="model",engine="0"} 120.0
            vllm:simple_kv_offload_block_time_to_first_demand_seconds_count{model_name="model",engine="0"} 4
            vllm:simple_kv_offload_block_time_to_first_demand_seconds_sum{model_name="model",engine="0"} 40.0
            vllm:simple_kv_offload_cpu_cache_resident_blocks{model_name="model",engine="0"} 4
            vllm:simple_kv_offload_cpu_cache_resident_perc{model_name="model",engine="0"} 0.5
            vllm:simple_kv_offload_cpu_cache_usable_blocks{model_name="model",engine="0"} 4
            vllm:simple_kv_offload_info{model_name="model",engine="0",backend="cpu",page_cache="false",lazy_offload="true",capacity_blocks="64"} 1
            vllm:simple_kv_offload_load_blocks_total{model_name="model",engine="0"} 8
            vllm:simple_kv_offload_pending_store_blocks{model_name="model",engine="0"} 2
            vllm:simple_kv_offload_save_outcomes_total{model_name="model",engine="0",outcome="dropped_cpu_full"} 4
            vllm:simple_kv_offload_save_outcomes_total{model_name="model",engine="0",outcome="stored"} 4
            vllm:simple_kv_offload_used_blocks{model_name="model",engine="0"} 5"#]].assert_eq(&simple_kv_offload_series());
    }
}
