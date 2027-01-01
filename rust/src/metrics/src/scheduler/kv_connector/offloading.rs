// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `OffloadingConnector` telemetry: the `vllm:kv_offload_*` families, and the
//! families of built-in secondary tiers such as `vllm:kvcr_*`.
//!
//! Python declares these families as metadata tables, the connector's own
//! (`get_connector_metric_definitions`), each offloading spec's and each
//! secondary tier's (`build_metric_definitions`), and keys its stats payload
//! by metric name. [`DEFINITIONS`] mirrors the tables of the built-in specs
//! and tiers, so a family reviews against its Python definition row by row.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use prometheus_client::metrics::family::{Family, MetricConstructor};
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};

use crate::{EngineLabels, F64Counter, F64Gauge, Histogram};

/// OffloadingConnector telemetry.
///
/// The `types`/`data` envelope of [`SimpleCpuOffloadStats`], plus `info`.
/// The families depend on the configured offloading spec, so `data` stays
/// keyed by metric name and each name is resolved against [`DEFINITIONS`];
/// `types` is not read.
///
/// Original Python definition: `OffloadingConnectorStats` in
/// `vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py`.
///
/// [`SimpleCpuOffloadStats`]: super::SimpleCpuOffloadStats
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OffloadingStats {
    /// Samples of one interval, keyed by metric name and then by the
    /// metric's label values (a Python tuple, empty when unlabeled).
    pub data: BTreeMap<String, BTreeMap<Vec<String>, OffloadingSample>>,
    /// `vllm:kv_offload_config_info` facts, one mapping of label name to
    /// value per series, with the values already stringified by Python. The
    /// scheduler sends them once; `None` otherwise.
    #[serde(default)]
    pub info: Option<Vec<BTreeMap<String, String>>>,
}

/// One OffloadingConnector sample: a counter increment or gauge value, or
/// the observations of a histogram.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OffloadingSample {
    Value(f64),
    Observations(Vec<f64>),
}

const LOAD_BYTES: &str = "vllm:kv_offload_load_bytes";
const LOAD_TIME: &str = "vllm:kv_offload_load_time";
const LOAD_SIZE: &str = "vllm:kv_offload_load_size";
const STORE_BYTES: &str = "vllm:kv_offload_store_bytes";
const STORE_TIME: &str = "vllm:kv_offload_store_time";
const STORE_SIZE: &str = "vllm:kv_offload_store_size";

const TRANSFER_SIZE_BUCKETS: &[f64] =
    &[1e6, 5e6, 10e6, 20e6, 40e6, 60e6, 80e6, 100e6, 150e6, 200e6];
const LOOKUP_SYNC_DELAY_BUCKETS: &[f64] = &[
    0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0,
];
const LOOKUP_ASYNC_DELAY_BUCKETS: &[f64] = &[
    0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0,
];
const DEFERRED_RELEASE_HOLD_BUCKETS: &[f64] = &[
    0.01, 0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0,
];
const PROMOTION_LATENCY_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];
const CPU_ALLOCATION_SIZE_BUCKETS: &[f64] = &[
    1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0, 262144.0,
];
const CPU_CHUNK_AGE_BUCKETS: &[f64] = &[
    1.0, 5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0, 3600.0, 14400.0, 86400.0,
];
const CPU_CHUNK_TIME_TO_FIRST_DEMAND_BUCKETS: &[f64] = &[
    0.1, 0.5, 1.0, 5.0, 15.0, 60.0, 300.0, 1800.0, 3600.0, 14400.0,
];
/// `prometheus_client`'s default buckets, for histograms whose Python
/// definition names none.
const PROMETHEUS_CLIENT_DEFAULT_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
];

/// Kind of one family, which fixes the shape of its samples.
#[derive(Clone, Copy, Debug)]
enum Kind {
    Counter,
    Gauge,
    Histogram(&'static [f64]),
}

/// One family, as Python's `OffloadingMetricMetadata` declares it.
#[derive(Debug)]
struct Definition {
    name: &'static str,
    help: &'static str,
    /// Label names after `model_name` and `engine`.
    labels: &'static [&'static str],
    kind: Kind,
}

/// The families of `get_connector_metric_definitions` and of the built-in
/// specs' and secondary tiers' `build_metric_definitions`.
const DEFINITIONS: &[Definition] = &[
    // `get_connector_metric_definitions`.
    Definition {
        name: LOAD_BYTES,
        help: "Total bytes loaded from offload storage to GPU",
        labels: &[],
        kind: Kind::Counter,
    },
    Definition {
        name: LOAD_TIME,
        help: "Total load time from offload storage to GPU, in seconds",
        labels: &[],
        kind: Kind::Counter,
    },
    Definition {
        name: LOAD_SIZE,
        help: "Histogram of KV offload load operation size, in bytes",
        labels: &[],
        kind: Kind::Histogram(TRANSFER_SIZE_BUCKETS),
    },
    Definition {
        name: STORE_BYTES,
        help: "Total bytes stored from GPU to offload storage",
        labels: &[],
        kind: Kind::Counter,
    },
    Definition {
        name: STORE_TIME,
        help: "Total store time from GPU to offload storage, in seconds",
        labels: &[],
        kind: Kind::Counter,
    },
    Definition {
        name: STORE_SIZE,
        help: "Histogram of KV offload store operation size, in bytes",
        labels: &[],
        kind: Kind::Histogram(TRANSFER_SIZE_BUCKETS),
    },
    Definition {
        name: "vllm:kv_offload_lookup_sync_delay_seconds",
        help: "Histogram of the time spent in a single offload lookup call, in seconds",
        labels: &[],
        kind: Kind::Histogram(LOOKUP_SYNC_DELAY_BUCKETS),
    },
    Definition {
        name: "vllm:kv_offload_lookup_async_delay_seconds",
        help: "Histogram of time between a request's offload lookup first deferring and the \
               following lookup resolving, or request finish, in seconds",
        labels: &[],
        kind: Kind::Histogram(LOOKUP_ASYNC_DELAY_BUCKETS),
    },
    Definition {
        name: "vllm:kv_offload_ready",
        help: "1 once the connector looks up and stores KV, else 0. Under async_init it reads 0 \
               until every worker has finished its setup",
        labels: &[],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_allocation_failure",
        help: "Number of KV offload store allocation attempts that failed",
        labels: &[],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_dropped_chunks",
        help: "Number of KV offload chunks dropped because a source block was reused before the \
               chunk could be stored",
        labels: &[],
        kind: Kind::Counter,
    },
    // `CPUOffloadingSpec.build_metric_definitions`.
    Definition {
        name: "vllm:kv_offload_hint_actions",
        help: "KV hint actions the CPU offloading tier acted on, labeled by action type and \
               outcome (applied, ignored, rejected)",
        labels: &["action_type", "outcome"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_hint_keys",
        help: "Keys targeted by applied KV hint actions, labeled by action type and outcome \
               (applied, not_cached, lease_limit, retained)",
        labels: &["action_type", "outcome"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_cpu_cache_usage_perc",
        help: "Fraction of CPU KV-cache space currently pinned by active transfers (0.0 = idle, \
               1.0 = saturated). Sustained high values indicate transfers (stores or promotions) \
               may be dropped due to insufficient capacity",
        labels: &[],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_cpu_cache_write_usage_perc",
        help: "Fraction of CPU KV-cache space currently pinned by in-flight stores that have not \
               yet completed (0.0 = idle, 1.0 = saturated)",
        labels: &[],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_cpu_cache_read_usage_perc",
        help: "Fraction of CPU KV-cache space currently pinned by in-flight loads that have not \
               yet completed (0.0 = idle, 1.0 = saturated)",
        labels: &[],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_cpu_cache_retained_perc",
        help: "Fraction of the CPU KV-cache pool whose chunks carry a live retention lease (0.0 = \
               nothing retained, 1.0 = the whole pool is). Subtract it from \
               vllm:kv_offload_cpu_cache_resident_perc to get the share a hinted store can still \
               claim. Unlike CPU_CACHE_USAGE_PERC, it counts resident chunks rather than chunks \
               pinned by active transfers",
        labels: &[],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_cpu_cache_resident_perc",
        help: "Fraction of the CPU KV-cache pool that holds KV at all: allocated chunks minus the \
               free ones, whether they are leased or idle (0.0 = empty, 1.0 = the pool is full). \
               A full pool with a falling vllm:kv_offload_cpu_cache_retained_perc means leased KV \
               is being evicted to make room",
        labels: &[],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_cpu_allocation_size",
        help: "Histogram of physical CPU slots requested by each KV offload prepare_store call",
        labels: &[],
        kind: Kind::Histogram(CPU_ALLOCATION_SIZE_BUCKETS),
    },
    Definition {
        name: "vllm:kv_offload_cpu_chunk_idle_before_evict_seconds",
        help: "Seconds from the last demand of a CPU chunk to its capacity eviction. Not observed \
               for unused chunks",
        labels: &[],
        kind: Kind::Histogram(CPU_CHUNK_AGE_BUCKETS),
    },
    Definition {
        name: "vllm:kv_offload_cpu_chunk_lifetime_seconds",
        help: "Seconds from CPU chunk readiness to its removal, by whether a capacity eviction or \
               a cpu.invalidate hint removed it",
        labels: &["reason"],
        kind: Kind::Histogram(CPU_CHUNK_AGE_BUCKETS),
    },
    Definition {
        name: "vllm:kv_offload_cpu_chunk_evictions",
        help: "Physical CPU slots removed by capacity eviction, by whether a GPU load or a peer \
               ever demanded the owning key",
        labels: &["ever_used"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_cpu_chunk_time_to_first_demand_seconds",
        help: "Seconds from CPU chunk readiness to its first demand",
        labels: &[],
        kind: Kind::Histogram(CPU_CHUNK_TIME_TO_FIRST_DEMAND_BUCKETS),
    },
    // Declared only with `store_threshold >= 2`, which only then reports it.
    Definition {
        name: "vllm:kv_offload_stores_skipped",
        help: "Number of KV offload stores skipped because the reuse threshold was not reached",
        labels: &[],
        kind: Kind::Counter,
    },
    // `TieringOffloadingSpec.build_metric_definitions`, on top of the CPU
    // spec's and each built-in secondary tier's (below).
    Definition {
        name: "vllm:kv_offload_tiering_lookup_sync_delay_seconds",
        help: "Histogram of blocking time spent in a per-chunk tier lookup that resolved as a \
               hit or miss, labeled by tier, in seconds. DEPRECATED in v0.36.0, hidden in \
               v0.37.0 and removed in v0.38.0. Use \
               vllm:kv_offload_tiering_lookup_sync_time_seconds and \
               vllm:kv_offload_tiering_lookup_keys_queried instead",
        labels: &["tier"],
        kind: Kind::Histogram(LOOKUP_SYNC_DELAY_BUCKETS),
    },
    Definition {
        name: "vllm:kv_offload_tiering_lookup_sync_time_seconds",
        help: "Total blocking time spent in tier lookup calls, whatever their result, in \
               seconds, labeled by tier",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_lookup_keys_queried",
        help: "Number of keys covered by the lookup calls timed in \
               vllm:kv_offload_tiering_lookup_sync_time_seconds, labeled by tier",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_lookup_async_delay_seconds",
        help: "Histogram of wall-clock time from a per-chunk tier lookup first returning \
               retry until that same tier lookup resolves as a hit or miss, labeled by tier, \
               in seconds",
        labels: &["tier"],
        kind: Kind::Histogram(LOOKUP_ASYNC_DELAY_BUCKETS),
    },
    Definition {
        name: "vllm:kv_offload_tiering_promoted_chunk_evictions",
        help: "Physical CPU slots evicted after promotion, by source tier and whether a GPU \
               load or peer ever demanded the key",
        labels: &["tier", "ever_used"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_read_bytes",
        help: "Total bytes read from secondary tiers into the primary tier, labeled by tier",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_read_time",
        help: "Total time spent reading from secondary tiers into the primary tier, in \
               seconds, labeled by tier. Tiers that do not report per-job transfer time have \
               no series here. Use vllm:kv_offload_tiering_promotion_latency_seconds for \
               tier-independent promotion timing",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_write_bytes",
        help: "Total bytes written from the primary tier to secondary tiers, labeled by tier",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_write_time",
        help: "Total time spent writing from the primary tier to secondary tiers, in seconds, \
               labeled by tier. Tiers that do not report per-job transfer time have no series \
               here",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_promotion_job_failures",
        help: "Number of failed secondary-tier promotion jobs, labeled by tier",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_cascade_job_failures",
        help: "Number of failed secondary-tier cascade jobs, labeled by tier",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_chunk_queries",
        help: "Number of chunk lookup queries sent to a tier, labeled by tier",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_chunk_hits",
        help: "Number of chunk lookup hits in a tier, labeled by tier",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_promotion_allocation_failures",
        help: "Number of promotion attempts that failed because the primary tier could not \
               allocate space. DEPRECATED in v0.37.0, hidden in v0.38.0 and removed in v0.39.0. \
               Use vllm:kv_offload_tiering_promotion_failed_requests instead",
        labels: &[],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_promotion_failed_requests",
        help: "Number of requests with a failed promotion, labeled by reason: no_space if the \
               primary tier had no space for it, transfer_error if its transfer failed. A request \
               counts once per reason, and so does each fetch of a P2P peer",
        labels: &["reason"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_primary_write_usage_perc",
        help: "Current fraction of primary-tier space used by writes from secondary tiers, \
               labeled by tier",
        labels: &["tier"],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_tiering_primary_read_usage_perc",
        help: "Current fraction of primary-tier space used by reads to secondary tiers, \
               labeled by tier",
        labels: &["tier"],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_tiering_active_promotion_jobs",
        help: "Number of active secondary-tier promotion jobs, labeled by tier",
        labels: &["tier"],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_tiering_active_cascade_jobs",
        help: "Number of active secondary-tier cascade jobs, labeled by tier",
        labels: &["tier"],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_tiering_deferred_release_chunks",
        help: "Number of primary-tier chunks of failed promotions whose release to the free \
               pool is deferred until the tier confirms its I/O can no longer write to them, \
               labeled by tier",
        labels: &["tier"],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_tiering_deferred_release_hold_seconds",
        help: "Histogram of how long a failed promotion's primary-tier chunks were held \
               before their deferred release completed, observed at release, labeled by tier, \
               in seconds",
        labels: &["tier"],
        kind: Kind::Histogram(DEFERRED_RELEASE_HOLD_BUCKETS),
    },
    Definition {
        name: "vllm:kv_offload_tiering_promotion_latency_seconds",
        help: "Histogram of per-job latency for secondary-tier promotion attempts, measured \
               from job creation until the tiering manager observes completion so that tier \
               queueing is included, labeled by tier and result, in seconds. Includes failed \
               attempts",
        labels: &["tier", "result"],
        kind: Kind::Histogram(PROMOTION_LATENCY_BUCKETS),
    },
    Definition {
        name: "vllm:kv_offload_tiering_backpressure_store_latency_ema",
        help: "Exponential moving average of store latency for back-pressure detection, in s/MiB",
        labels: &["tier"],
        kind: Kind::Gauge,
    },
    Definition {
        name: "vllm:kv_offload_tiering_backpressure_stores_dropped",
        help: "Number of store operations dropped due to back-pressure on a secondary tier",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_backpressure_blocks_dropped",
        help: "Number of blocks dropped due to back-pressure on a secondary tier",
        labels: &["tier"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kv_offload_tiering_tier_ready",
        help: "1 once the secondary tier takes lookups and stores, else 0, labeled by tier",
        labels: &["tier"],
        kind: Kind::Gauge,
    },
    // `KVCRSecondaryTierManager.build_metric_definitions`, declared only with
    // `enable_telemetry`, which only then reports them.
    Definition {
        name: "vllm:kvcr_duration_seconds",
        help: "KVCR operation and stage duration in seconds",
        labels: &["tier", "scope", "result"],
        kind: Kind::Histogram(PROMETHEUS_CLIENT_DEFAULT_BUCKETS),
    },
    Definition {
        name: "vllm:kvcr_transfer_bytes",
        help: "Bytes transferred by KVCR operations",
        labels: &["tier", "operation"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kvcr_transfer_blocks",
        help: "KV blocks transferred by successful KVCR operations",
        labels: &["tier", "operation"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kvcr_unserved_blocks",
        help: "KV blocks a KVCR remote operation could not serve",
        labels: &["tier", "scope", "reason"],
        kind: Kind::Counter,
    },
    Definition {
        name: "vllm:kvcr_state",
        help: "Current KVCR metadata and operation counts",
        labels: &["tier", "resource"],
        kind: Kind::Gauge,
    },
];

/// Constructor of histograms with fixed bucket bounds.
#[derive(Clone, Copy, Debug)]
struct FixedBuckets(&'static [f64]);

impl MetricConstructor<Histogram> for FixedBuckets {
    fn new_metric(&self) -> Histogram {
        Histogram::new(self.0.iter().copied())
    }
}

/// Label set of these families, whose label names vary by family.
type Labels = Vec<(String, String)>;

#[derive(Clone, Debug)]
enum OffloadFamily {
    Counter(Family<Labels, F64Counter>),
    Gauge(Family<Labels, F64Gauge>),
    Histogram(Family<Labels, Histogram, FixedBuckets>),
}

/// The OffloadingConnector families. Mirrors `OffloadPromMetrics`.
#[derive(Clone, Debug)]
pub(super) struct OffloadingMetrics {
    families: HashMap<&'static str, (&'static Definition, OffloadFamily)>,
    // Deprecated predecessors of the flat transfer families, labeled by
    // `transfer_type`.
    total_bytes: Family<Labels, F64Counter>,
    total_time: Family<Labels, F64Counter>,
    size: Family<Labels, Histogram, FixedBuckets>,
    config_info: Family<Labels, F64Gauge>,
}

impl OffloadingMetrics {
    pub(super) fn register(registry: &mut Registry) -> Self {
        let families = DEFINITIONS
            .iter()
            .map(|definition| {
                let family = match definition.kind {
                    Kind::Counter => {
                        let family = Family::default();
                        registry.register(definition.name, definition.help, family.clone());
                        OffloadFamily::Counter(family)
                    }
                    Kind::Gauge => {
                        let family = Family::default();
                        registry.register(definition.name, definition.help, family.clone());
                        OffloadFamily::Gauge(family)
                    }
                    Kind::Histogram(buckets) => {
                        let family = Family::new_with_constructor(FixedBuckets(buckets));
                        registry.register(definition.name, definition.help, family.clone());
                        OffloadFamily::Histogram(family)
                    }
                };
                (definition.name, (definition, family))
            })
            .collect();

        let total_bytes = Family::default();
        registry.register(
            "vllm:kv_offload_total_bytes",
            "Number of bytes offloaded by KV connector",
            total_bytes.clone(),
        );
        let total_time = Family::default();
        registry.register(
            "vllm:kv_offload_total_time",
            "Total time measured by all KV offloading operations",
            total_time.clone(),
        );
        let size = Family::new_with_constructor(FixedBuckets(TRANSFER_SIZE_BUCKETS));
        registry.register(
            "vllm:kv_offload_size",
            "Histogram of KV offload transfer size, in bytes",
            size.clone(),
        );

        let config_info = Family::default();
        registry.register(
            "vllm:kv_offload_config_info",
            "Static configuration of the KV offload managers of this engine instance. The \
             configured offloading spec declares the label names, and each manager fills the \
             values, so a series appears from the first scheduler step of its engine. A manager \
             reports one series for each configuration it holds, and a label of its own tells \
             the series apart. Each engine reports its own configuration, not the instance total",
            config_info.clone(),
        );

        Self {
            families,
            total_bytes,
            total_time,
            size,
            config_info,
        }
    }

    pub(super) fn record(&self, engine: &EngineLabels, stats: &OffloadingStats) {
        if let Some(info) = &stats.info {
            self.record_config_info(engine, info);
        }
        for (name, samples) in &stats.data {
            for (label_values, sample) in samples {
                self.record_sample(engine, name, label_values, sample);
            }
        }
    }

    /// Record one family's sample. A family Rust does not define, a label
    /// count other than its definition's, or a sample of the wrong shape is
    /// dropped; Python asserts on all three.
    fn record_sample(
        &self,
        engine: &EngineLabels,
        name: &str,
        label_values: &[String],
        sample: &OffloadingSample,
    ) {
        let Some((definition, family)) = self.families.get(name) else {
            return;
        };
        if label_values.len() != definition.labels.len() {
            return;
        }
        let labels = engine_labels(engine)
            .chain(
                definition
                    .labels
                    .iter()
                    .zip(label_values)
                    .map(|(name, value)| ((*name).to_string(), value.clone())),
            )
            .collect();
        match (family, sample) {
            (OffloadFamily::Counter(family), OffloadingSample::Value(value)) => {
                family.get_or_create(&labels).inc_by(*value);
            }
            (OffloadFamily::Gauge(family), OffloadingSample::Value(value)) => {
                family.get_or_create(&labels).set(*value);
            }
            (OffloadFamily::Histogram(family), OffloadingSample::Observations(values)) => {
                let histogram = family.get_or_create(&labels);
                for value in values {
                    histogram.observe(*value);
                }
            }
            _ => return,
        }
        self.record_deprecated(engine, name, sample);
    }

    /// Create the deprecated `transfer_type` series, which Python's
    /// `OffloadPromMetrics` creates for every engine at startup.
    pub(super) fn create_series(&self, engine: &EngineLabels) {
        for transfer_type in ["CPU_to_GPU", "GPU_to_CPU"] {
            let labels = engine_labels(engine)
                .chain([("transfer_type".to_string(), transfer_type.to_string())])
                .collect();
            let _ = self.total_bytes.get_or_create(&labels);
            let _ = self.total_time.get_or_create(&labels);
            let _ = self.size.get_or_create(&labels);
        }
    }

    /// Feed the deprecated `transfer_type` families from the flat transfer
    /// families, as Python does for `CPUOffloadingSpec` and its subclasses,
    /// which cover every built-in spec.
    fn record_deprecated(&self, engine: &EngineLabels, name: &str, sample: &OffloadingSample) {
        let transfer_type = match name {
            LOAD_BYTES | LOAD_TIME | LOAD_SIZE => "CPU_to_GPU",
            STORE_BYTES | STORE_TIME | STORE_SIZE => "GPU_to_CPU",
            _ => return,
        };
        let labels = engine_labels(engine)
            .chain([("transfer_type".to_string(), transfer_type.to_string())])
            .collect();
        match (name, sample) {
            (LOAD_BYTES | STORE_BYTES, OffloadingSample::Value(value)) => {
                self.total_bytes.get_or_create(&labels).inc_by(*value);
            }
            (LOAD_TIME | STORE_TIME, OffloadingSample::Value(value)) => {
                self.total_time.get_or_create(&labels).inc_by(*value);
            }
            (LOAD_SIZE | STORE_SIZE, OffloadingSample::Observations(values)) => {
                let histogram = self.size.get_or_create(&labels);
                for value in values {
                    histogram.observe(*value);
                }
            }
            _ => {}
        }
    }

    /// Publish one engine's `vllm:kv_offload_config_info` series, one per
    /// mapping of label name to value, each set to 1.
    ///
    /// Python labels every series with the names the offloading spec declares,
    /// empty where a series fills none. Rust does not know the spec, so it
    /// takes the names the series fill; the two agree unless a declared name
    /// is filled by no series, which Python warns about.
    fn record_config_info(&self, engine: &EngineLabels, series: &[BTreeMap<String, String>]) {
        let names: BTreeSet<&String> = series.iter().flat_map(BTreeMap::keys).collect();
        for info in series {
            let labels = engine_labels(engine)
                .chain(names.iter().map(|name| {
                    let value = info.get(*name).cloned().unwrap_or_default();
                    ((*name).clone(), value)
                }))
                .collect();
            self.config_info.get_or_create(&labels).set(1.0);
        }
    }
}

fn engine_labels(engine: &EngineLabels) -> impl Iterator<Item = (String, String)> {
    [
        ("model_name".to_string(), engine.model_name.clone()),
        ("engine".to_string(), engine.engine.to_string()),
    ]
    .into_iter()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use expect_test::expect;
    use itertools::Itertools as _;

    use super::{OffloadingSample, OffloadingStats};
    use crate::{KvConnectorStats, Metrics, MultiConnectorStats};

    /// Records `OffloadingConnectorStats` payloads into the `vllm:kv_offload_*`
    /// families: the flat transfer families also feed their deprecated
    /// `transfer_type` predecessors, the config facts become
    /// `vllm:kv_offload_config_info`, and a family Rust does not define or a
    /// sample with the wrong label count is dropped.
    #[test]
    fn offloading_stats_are_recorded_into_kv_offload_metrics() {
        let metrics = Metrics::new();
        let handles = metrics.scheduler.resolve_handles("model", 0, Default::default());
        // Series of one family render in hash order, so sort them.
        let kv_offload_series = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| line.starts_with("vllm:kv_offload_") && !line.contains("_bucket{"))
                .sorted()
                .join("\n")
        };

        // Without the connector configured, no series before it reports.
        expect![[""]].assert_eq(&kv_offload_series());

        let value = |value| BTreeMap::from([(vec![], OffloadingSample::Value(value))]);
        let interval = |usage, info| OffloadingStats {
            data: BTreeMap::from([
                ("vllm:kv_offload_load_bytes".to_string(), value(4096.0)),
                ("vllm:kv_offload_dropped_chunks".to_string(), value(3.0)),
                (
                    "vllm:kv_offload_hint_actions".to_string(),
                    BTreeMap::from([(
                        vec!["cpu.retain".to_string(), "applied".to_string()],
                        OffloadingSample::Value(1.0),
                    )]),
                ),
                ("vllm:kv_offload_store_time".to_string(), value(0.25)),
                (
                    "vllm:kv_offload_store_size".to_string(),
                    BTreeMap::from([(vec![], OffloadingSample::Observations(vec![2e6, 3e6]))]),
                ),
                ("vllm:kv_offload_ready".to_string(), value(1.0)),
                (
                    "vllm:kv_offload_cpu_cache_resident_perc".to_string(),
                    value(usage),
                ),
                (
                    "vllm:kv_offload_cpu_cache_usage_perc".to_string(),
                    value(usage),
                ),
                (
                    "vllm:kv_offload_cpu_chunk_evictions".to_string(),
                    BTreeMap::from([(vec!["true".to_string()], OffloadingSample::Value(2.0))]),
                ),
                (
                    "vllm:kv_offload_cpu_chunk_lifetime_seconds".to_string(),
                    BTreeMap::from([(
                        vec!["eviction".to_string()],
                        OffloadingSample::Observations(vec![45.0]),
                    )]),
                ),
                // `TieringOffloadingSpec` families, labeled by tier.
                (
                    "vllm:kv_offload_tiering_chunk_hits".to_string(),
                    BTreeMap::from([(vec!["1:kvcr".to_string()], OffloadingSample::Value(3.0))]),
                ),
                (
                    "vllm:kv_offload_tiering_promoted_chunk_evictions".to_string(),
                    BTreeMap::from([
                        (
                            vec!["1:kvcr".to_string(), "false".to_string()],
                            OffloadingSample::Value(2.0),
                        ),
                        (
                            vec!["1:kvcr".to_string(), "true".to_string()],
                            OffloadingSample::Value(3.0),
                        ),
                    ]),
                ),
                (
                    "vllm:kv_offload_tiering_promotion_latency_seconds".to_string(),
                    BTreeMap::from([(
                        vec!["1:kvcr".to_string(), "success".to_string()],
                        OffloadingSample::Observations(vec![0.02]),
                    )]),
                ),
                (
                    "vllm:kv_offload_tiering_tier_ready".to_string(),
                    BTreeMap::from([(vec!["1:kvcr".to_string()], OffloadingSample::Value(1.0))]),
                ),
                // Wrong label count for an unlabeled family.
                (
                    "vllm:kv_offload_allocation_failure".to_string(),
                    BTreeMap::from([(vec!["x".to_string()], OffloadingSample::Value(1.0))]),
                ),
                // A family of a spec Rust does not know.
                ("vllm:kv_offload_custom_spec_total".to_string(), value(1.0)),
            ]),
            info,
        };
        let info = vec![BTreeMap::from([
            ("cpu_num_chunks".to_string(), "64".to_string()),
            ("cpu_kv_cache_size_tokens".to_string(), "None".to_string()),
        ])];
        // Once as the only connector, once as a `MultiConnector` child:
        // counters and histograms add up, gauges keep the latest value.
        for kv_connector_stats in [
            KvConnectorStats::Offloading(interval(0.5, Some(info))),
            KvConnectorStats::Multi(Box::new(MultiConnectorStats {
                offloading: Some(interval(0.75, None)),
                ..Default::default()
            })),
        ] {
            handles.kv_connector.record(&kv_connector_stats);
        }

        expect![[r#"
            vllm:kv_offload_config_info{model_name="model",engine="0",cpu_kv_cache_size_tokens="None",cpu_num_chunks="64"} 1.0
            vllm:kv_offload_cpu_cache_resident_perc{model_name="model",engine="0"} 0.75
            vllm:kv_offload_cpu_cache_usage_perc{model_name="model",engine="0"} 0.75
            vllm:kv_offload_cpu_chunk_evictions_total{model_name="model",engine="0",ever_used="true"} 4.0
            vllm:kv_offload_cpu_chunk_lifetime_seconds_count{model_name="model",engine="0",reason="eviction"} 2
            vllm:kv_offload_cpu_chunk_lifetime_seconds_sum{model_name="model",engine="0",reason="eviction"} 90.0
            vllm:kv_offload_dropped_chunks_total{model_name="model",engine="0"} 6.0
            vllm:kv_offload_hint_actions_total{model_name="model",engine="0",action_type="cpu.retain",outcome="applied"} 2.0
            vllm:kv_offload_load_bytes_total{model_name="model",engine="0"} 8192.0
            vllm:kv_offload_ready{model_name="model",engine="0"} 1.0
            vllm:kv_offload_size_count{model_name="model",engine="0",transfer_type="GPU_to_CPU"} 4
            vllm:kv_offload_size_sum{model_name="model",engine="0",transfer_type="GPU_to_CPU"} 10000000.0
            vllm:kv_offload_store_size_count{model_name="model",engine="0"} 4
            vllm:kv_offload_store_size_sum{model_name="model",engine="0"} 10000000.0
            vllm:kv_offload_store_time_total{model_name="model",engine="0"} 0.5
            vllm:kv_offload_tiering_chunk_hits_total{model_name="model",engine="0",tier="1:kvcr"} 6.0
            vllm:kv_offload_tiering_promoted_chunk_evictions_total{model_name="model",engine="0",tier="1:kvcr",ever_used="false"} 4.0
            vllm:kv_offload_tiering_promoted_chunk_evictions_total{model_name="model",engine="0",tier="1:kvcr",ever_used="true"} 6.0
            vllm:kv_offload_tiering_promotion_latency_seconds_count{model_name="model",engine="0",tier="1:kvcr",result="success"} 2
            vllm:kv_offload_tiering_promotion_latency_seconds_sum{model_name="model",engine="0",tier="1:kvcr",result="success"} 0.04
            vllm:kv_offload_tiering_tier_ready{model_name="model",engine="0",tier="1:kvcr"} 1.0
            vllm:kv_offload_total_bytes_total{model_name="model",engine="0",transfer_type="CPU_to_GPU"} 8192.0
            vllm:kv_offload_total_time_total{model_name="model",engine="0",transfer_type="GPU_to_CPU"} 0.5"#]].assert_eq(&kv_offload_series());
    }

    /// Records the `vllm:kvcr_*` families of the KVCR secondary tier, which
    /// arrive in the same `OffloadingConnectorStats` payload once the tier's
    /// `enable_telemetry` is set. The duration histogram has
    /// `prometheus_client`'s default buckets, as its Python definition names
    /// none, and the help text renders as Python's: the Rust client appends
    /// the period Python writes into it.
    #[test]
    fn kvcr_stats_are_recorded_into_kvcr_metrics() {
        let metrics = Metrics::new();
        let handles = metrics.scheduler.resolve_handles("model", 0, Default::default());
        let kvcr_series = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| {
                    line.starts_with("vllm:kvcr_") || line.starts_with("# HELP vllm:kvcr_")
                })
                .sorted()
                .join("\n")
        };

        let sample = |labels: &[&str], sample| {
            BTreeMap::from([(labels.iter().map(|l| l.to_string()).collect(), sample)])
        };
        let stats = OffloadingStats {
            data: BTreeMap::from([
                (
                    "vllm:kvcr_duration_seconds".to_string(),
                    sample(
                        &["1:kvcr", "remote_deliver", "success"],
                        OffloadingSample::Observations(vec![0.003, 0.2]),
                    ),
                ),
                (
                    "vllm:kvcr_transfer_bytes".to_string(),
                    sample(
                        &["1:kvcr", "remote_deliver"],
                        OffloadingSample::Value(8192.0),
                    ),
                ),
                (
                    "vllm:kvcr_transfer_blocks".to_string(),
                    sample(&["1:kvcr", "remote_deliver"], OffloadingSample::Value(2.0)),
                ),
                (
                    "vllm:kvcr_unserved_blocks".to_string(),
                    sample(
                        &["1:kvcr", "remote_deliver", "not_resident"],
                        OffloadingSample::Value(128.0),
                    ),
                ),
                (
                    "vllm:kvcr_state".to_string(),
                    sample(&["1:kvcr", "in_flight_ops"], OffloadingSample::Value(3.0)),
                ),
            ]),
            info: None,
        };
        handles.kv_connector.record(&KvConnectorStats::Offloading(stats));

        expect![[r##"
            # HELP vllm:kvcr_duration_seconds KVCR operation and stage duration in seconds.
            # HELP vllm:kvcr_state Current KVCR metadata and operation counts.
            # HELP vllm:kvcr_transfer_blocks KV blocks transferred by successful KVCR operations.
            # HELP vllm:kvcr_transfer_bytes Bytes transferred by KVCR operations.
            # HELP vllm:kvcr_unserved_blocks KV blocks a KVCR remote operation could not serve.
            vllm:kvcr_duration_seconds_bucket{le="+Inf",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 2
            vllm:kvcr_duration_seconds_bucket{le="0.005",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 1
            vllm:kvcr_duration_seconds_bucket{le="0.01",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 1
            vllm:kvcr_duration_seconds_bucket{le="0.025",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 1
            vllm:kvcr_duration_seconds_bucket{le="0.05",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 1
            vllm:kvcr_duration_seconds_bucket{le="0.075",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 1
            vllm:kvcr_duration_seconds_bucket{le="0.1",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 1
            vllm:kvcr_duration_seconds_bucket{le="0.25",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 2
            vllm:kvcr_duration_seconds_bucket{le="0.5",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 2
            vllm:kvcr_duration_seconds_bucket{le="0.75",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 2
            vllm:kvcr_duration_seconds_bucket{le="1.0",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 2
            vllm:kvcr_duration_seconds_bucket{le="10.0",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 2
            vllm:kvcr_duration_seconds_bucket{le="2.5",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 2
            vllm:kvcr_duration_seconds_bucket{le="5.0",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 2
            vllm:kvcr_duration_seconds_bucket{le="7.5",model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 2
            vllm:kvcr_duration_seconds_count{model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 2
            vllm:kvcr_duration_seconds_sum{model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",result="success"} 0.203
            vllm:kvcr_state{model_name="model",engine="0",tier="1:kvcr",resource="in_flight_ops"} 3.0
            vllm:kvcr_transfer_blocks_total{model_name="model",engine="0",tier="1:kvcr",operation="remote_deliver"} 2.0
            vllm:kvcr_transfer_bytes_total{model_name="model",engine="0",tier="1:kvcr",operation="remote_deliver"} 8192.0
            vllm:kvcr_unserved_blocks_total{model_name="model",engine="0",tier="1:kvcr",scope="remote_deliver",reason="not_resident"} 128.0"##]].assert_eq(&kvcr_series());
    }
}
