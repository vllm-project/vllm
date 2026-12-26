// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Scheduler-scoped metrics, exported from the engine's `SchedulerStats`.
//!
//! Each metric group has its own module, which keeps its part of the
//! `SchedulerStats` payload, its Prometheus families, its per-engine handles
//! and its recording together. KV connector telemetry has one module per
//! connector in `kv_connector`.
//! The `SchedulerStats` envelope stays with the engine protocol, which also
//! routes on it; the engine client hands each group its part.

use std::sync::{Arc, OnceLock};

use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;

use crate::buckets::BucketConfig;

mod cudagraph;
mod ec_connector;
mod engine_state;
mod kv_cache_residency;
mod kv_connector;
mod log_stats;
mod perf;
mod prefix_cache;
mod spec_decode;
mod state;

pub use cudagraph::{
    CudagraphHandles, CudagraphLabels, CudagraphMetrics, CudagraphRuntimeMode, CudagraphStats,
};
use ec_connector::EcConnectorMetrics;
pub use ec_connector::{EcConnectorHandles, EcConnectorStats, EcCpuSample, EcCpuStats};
pub use engine_state::{
    EngineSleepStateHandles, EngineSleepStateLabels, EngineStateMetrics, LoraAdapterNames,
    LoraInfoExporter, LoraInfoLabels, SLEEP_STATES,
};
pub use kv_cache_residency::{
    KvCacheEvictionEvent, KvCacheResidencyHandles, KvCacheResidencyMetrics,
};
pub use kv_connector::KvConnectorHandles;
use kv_connector::KvConnectorMetrics;
pub use kv_connector::{
    Hf3fsStats, HiSparseStats, KvConnectorStats, MooncakeRecord, MooncakeStats,
    MooncakeTransferStats, MultiConnectorStats, NixlStats, OffloadingSample, OffloadingStats,
    SimpleCpuOffloadData, SimpleCpuOffloadStats, UmbpOperationCounts, UmbpStats,
};
pub use log_stats::{SchedulerLogStatsAccumulator, SchedulerLogStatsInterval};
pub use perf::{DebugPerfStats, PerfHandles, PerfMetrics, PerfStats};
pub use prefix_cache::{
    BaseCacheStats, CacheHitSourceLabels, CachedTokensBySource, PrefixCacheHandles,
    PrefixCacheMetrics, PrefixCacheStats,
};
pub use spec_decode::{
    EnginePositionLabels, SpecDecodeHandles, SpecDecodeMetrics, SpecDecodingStats,
};
pub use state::{
    KvFetchReqsByStage, KvFetchStageLabels, SchedulerStateHandles, SchedulerStateMetrics,
    WaitingReasonLabels,
};

/// What an engine reports at startup that decides which scheduler series
/// exist before its first stats, as Python's stat logger decides from its
/// `VllmConfig`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SchedulerSeriesConfig<'a> {
    /// The configured KV connectors, by `kv_connector` name, with a
    /// `MultiConnector`'s children in its place.
    pub kv_connectors: &'a [String],
    /// The configured encoder cache connector, by `ec_connector` name.
    pub ec_connector: Option<&'a str>,
    /// Whether `--kv-cache-metrics` enables the KV-cache residency metrics.
    pub kv_cache_metrics: bool,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct EngineLabels {
    pub model_name: String,
    pub engine: u32,
}

/// Scheduler/batch-scoped Prometheus families exported from `SchedulerStats`.
pub struct SchedulerMetrics {
    pub state: SchedulerStateMetrics,
    pub engine_state: EngineStateMetrics,
    pub prefix_cache: PrefixCacheMetrics,
    pub spec_decode: SpecDecodeMetrics,
    pub perf: PerfMetrics,
    pub cudagraph: CudagraphMetrics,
    pub kv_cache_residency: KvCacheResidencyMetrics,
    kv_connector: KvConnectorMetrics,
    ec_connector: EcConnectorMetrics,

    /// Non-Prometheus interval accumulators for periodic text-log helpers.
    pub log_stats: Family<EngineLabels, SchedulerLogStatsAccumulator>,
    /// Device name the text logs print before `KV cache usage` (`GPU`, `CPU`,
    /// ...), set once from the engines' ready response.
    kv_cache_device: OnceLock<String>,
}

impl SchedulerMetrics {
    /// Register the scheduler-oriented metric families into the shared
    /// registry.
    pub(crate) fn register(registry: &mut Registry, buckets: &Arc<BucketConfig>) -> Self {
        Self {
            state: SchedulerStateMetrics::register(registry),
            engine_state: EngineStateMetrics::register(registry),
            prefix_cache: PrefixCacheMetrics::register(registry),
            spec_decode: SpecDecodeMetrics::register(registry),
            perf: PerfMetrics::register(registry),
            cudagraph: CudagraphMetrics::register(registry, buckets),
            kv_cache_residency: KvCacheResidencyMetrics::register(registry, buckets),
            kv_connector: KvConnectorMetrics::register(registry, buckets),
            ec_connector: EcConnectorMetrics::register(registry),
            log_stats: Family::default(),
            kv_cache_device: OnceLock::new(),
        }
    }

    /// Set the device name of the text logs. The registry is process-global and
    /// serves one deployment, whose engines share one device, so only the first
    /// call takes effect.
    pub fn set_kv_cache_device(&self, device: String) {
        let _ = self.kv_cache_device.set(device);
    }

    /// The device name of the text logs, `GPU` until set.
    pub fn kv_cache_device(&self) -> &str {
        self.kv_cache_device.get().map_or("GPU", String::as_str)
    }

    /// Resolve all fixed-label scheduler metrics for one engine, creating the
    /// series Python creates at startup for the engine's configuration.
    pub fn resolve_handles(
        &self,
        model_name: &str,
        engine: u32,
        config: SchedulerSeriesConfig<'_>,
    ) -> SchedulerStatsHandles {
        let labels = EngineLabels {
            model_name: model_name.to_string(),
            engine,
        };
        self.kv_connector.create_series(&labels, config);
        self.ec_connector.create_series(&labels, config);
        SchedulerStatsHandles {
            state: self.state.resolve(&labels),
            engine_sleep_state: self.engine_state.resolve(&labels),
            prefix_cache: self.prefix_cache.resolve(&labels),
            spec_decode: self.spec_decode.resolve(&labels),
            log_stats: self.log_stats.get_or_create_owned(&labels),
            perf: self.perf.resolve(&labels),
            cudagraph: self.cudagraph.resolve(&labels),
            kv_cache_residency: config
                .kv_cache_metrics
                .then(|| self.kv_cache_residency.resolve(&labels)),
            kv_connector: KvConnectorHandles {
                metrics: self.kv_connector.clone(),
                labels: labels.clone(),
            },
            ec_connector: EcConnectorHandles {
                metrics: self.ec_connector.clone(),
                labels,
            },
        }
    }
}

/// Per-engine cached metric handles used while recording `SchedulerStats`,
/// one field per metric group.
pub struct SchedulerStatsHandles {
    pub state: SchedulerStateHandles,
    pub engine_sleep_state: EngineSleepStateHandles,
    pub prefix_cache: PrefixCacheHandles,
    pub spec_decode: SpecDecodeHandles,
    pub perf: PerfHandles,
    pub cudagraph: CudagraphHandles,
    /// Only with `--kv-cache-metrics`, without which the engine samples no
    /// evictions.
    pub kv_cache_residency: Option<KvCacheResidencyHandles>,
    pub kv_connector: KvConnectorHandles,
    pub ec_connector: EcConnectorHandles,

    // Non-Prometheus interval accumulator for periodic text-log helpers.
    pub log_stats: SchedulerLogStatsAccumulator,
}

#[cfg(test)]
mod tests {
    use crate::Metrics;

    #[test]
    fn kv_cache_device_is_gpu_until_set_and_set_once() {
        let metrics = Metrics::new();
        assert_eq!(metrics.scheduler.kv_cache_device(), "GPU");
        metrics.scheduler.set_kv_cache_device("CPU".to_string());
        metrics.scheduler.set_kv_cache_device("XPU".to_string());
        assert_eq!(metrics.scheduler.kv_cache_device(), "CPU");
    }
}
