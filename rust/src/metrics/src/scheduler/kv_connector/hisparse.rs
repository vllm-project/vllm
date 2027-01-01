// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};

use crate::buckets::{BucketConfig, BucketFamily, FamilyHistogram};
use crate::{BucketHistogramFamily, EngineLabels, F64Gauge, U64Counter, U64Gauge};

/// HiSparse hot-buffer and host-tier telemetry.
///
/// Original Python definition: `HiSparseKVConnectorStats` in
/// `vllm/distributed/kv_transfer/kv_connector/v1/hisparse/stats.py`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HiSparseStats {
    /// Device hot-buffer hits of each counter snapshot interval.
    pub cache_hits: Vec<u64>,
    /// Device hot-buffer misses of each counter snapshot interval.
    pub cache_misses: Vec<u64>,
    /// Bytes moved from host KV storage to hot buffers in each snapshot interval.
    pub host_to_device_bytes: Vec<u64>,
    /// Host KV-cache usage levels; the last one is current.
    pub host_cache_usage_perc: Vec<f64>,
    /// Pending page transfer levels; the last one is current.
    pub pending_page_transfers: Vec<u64>,
    /// Lifetime from allocation to eviction of each sampled host block.
    pub host_block_lifetime_seconds: Vec<f64>,
    /// Idle time before eviction of each sampled host block.
    pub host_block_idle_before_evict_seconds: Vec<f64>,
    /// Time gaps between consecutive accesses of the sampled host blocks.
    pub host_block_reuse_gap_seconds: Vec<f64>,
}

/// HiSparse connector telemetry. Mirrors `HiSparsePromMetrics`.
#[derive(Clone)]
pub(super) struct HiSparseMetrics {
    cache_hits: Family<EngineLabels, U64Counter>,
    cache_misses: Family<EngineLabels, U64Counter>,
    host_to_device_bytes: Family<EngineLabels, U64Counter>,
    host_cache_usage_perc: Family<EngineLabels, F64Gauge>,
    pending_page_transfers: Family<EngineLabels, U64Gauge>,
    host_block_lifetime_seconds: BucketHistogramFamily,
    host_block_idle_before_evict_seconds: BucketHistogramFamily,
    host_block_reuse_gap_seconds: BucketHistogramFamily,
}

impl HiSparseMetrics {
    pub(super) fn register(registry: &mut Registry, buckets: &Arc<BucketConfig>) -> Self {
        let cache_hits = Family::default();
        registry.register(
            "vllm:hisparse_cache_hits",
            "Number of HiSparse device hot-buffer hits.",
            cache_hits.clone(),
        );

        let cache_misses = Family::default();
        registry.register(
            "vllm:hisparse_cache_misses",
            "Number of HiSparse device hot-buffer misses.",
            cache_misses.clone(),
        );

        let host_to_device_bytes = Family::default();
        registry.register(
            "vllm:hisparse_host_to_device_bytes",
            "Bytes transferred from host KV storage to HiSparse hot buffers.",
            host_to_device_bytes.clone(),
        );

        let host_cache_usage_perc = Family::default();
        registry.register(
            "vllm:hisparse_host_cache_usage_perc",
            "HiSparse host KV-cache usage. 1 means 100 percent usage. \
             Evictable cached blocks count as free.",
            host_cache_usage_perc.clone(),
        );

        let pending_page_transfers = Family::default();
        registry.register(
            "vllm:hisparse_pending_page_transfers",
            "HiSparse page transfers (write-backs and restores) not yet completed.",
            pending_page_transfers.clone(),
        );

        let host_block_lifetime_seconds = Family::new_with_constructor(FamilyHistogram::new(
            BucketFamily::KvCacheResidency,
            buckets,
        ));
        registry.register(
            "vllm:hisparse_host_block_lifetime_seconds",
            "Histogram of HiSparse host KV block lifetime from allocation to eviction. \
             Sampled metrics (controlled by --kv-cache-metrics-sample).",
            host_block_lifetime_seconds.clone(),
        );

        let host_block_idle_before_evict_seconds = Family::new_with_constructor(
            FamilyHistogram::new(BucketFamily::KvCacheResidency, buckets),
        );
        registry.register(
            "vllm:hisparse_host_block_idle_before_evict_seconds",
            "Histogram of HiSparse host KV block idle time before eviction. \
             Sampled metrics (controlled by --kv-cache-metrics-sample).",
            host_block_idle_before_evict_seconds.clone(),
        );

        let host_block_reuse_gap_seconds = Family::new_with_constructor(FamilyHistogram::new(
            BucketFamily::KvCacheResidency,
            buckets,
        ));
        registry.register(
            "vllm:hisparse_host_block_reuse_gap_seconds",
            "Histogram of time gaps between consecutive HiSparse host KV block accesses. \
             Sampled metrics (controlled by --kv-cache-metrics-sample).",
            host_block_reuse_gap_seconds.clone(),
        );

        Self {
            cache_hits,
            cache_misses,
            host_to_device_bytes,
            host_cache_usage_perc,
            pending_page_transfers,
            host_block_lifetime_seconds,
            host_block_idle_before_evict_seconds,
            host_block_reuse_gap_seconds,
        }
    }

    pub(super) fn record(&self, labels: &EngineLabels, stats: &HiSparseStats) {
        self.cache_hits.get_or_create(labels).inc_by(stats.cache_hits.iter().sum());
        self.cache_misses.get_or_create(labels).inc_by(stats.cache_misses.iter().sum());
        self.host_to_device_bytes
            .get_or_create(labels)
            .inc_by(stats.host_to_device_bytes.iter().sum());
        // Level values, not deltas: the most recent observation wins.
        if let Some(value) = stats.host_cache_usage_perc.last() {
            self.host_cache_usage_perc.get_or_create(labels).set(*value);
        }
        if let Some(value) = stats.pending_page_transfers.last() {
            self.pending_page_transfers.get_or_create(labels).set(*value);
        }
        // One lifetime sample per eviction. Create the three residency series together, so
        // reuse gaps show up (at zero) even when no evicted block was reused.
        if stats.host_block_lifetime_seconds.is_empty() {
            return;
        }
        let lifetime = self.host_block_lifetime_seconds.get_or_create(labels);
        for value in &stats.host_block_lifetime_seconds {
            lifetime.observe(*value);
        }
        let idle_before_evict = self.host_block_idle_before_evict_seconds.get_or_create(labels);
        for value in &stats.host_block_idle_before_evict_seconds {
            idle_before_evict.observe(*value);
        }
        let reuse_gap = self.host_block_reuse_gap_seconds.get_or_create(labels);
        for value in &stats.host_block_reuse_gap_seconds {
            reuse_gap.observe(*value);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use expect_test::expect;
    use itertools::Itertools as _;

    use crate::{KvConnectorStats, Metrics};

    /// Records bare `HiSparseConnector` payloads, in the shape Python's
    /// `HiSparseKVConnectorStats` sends, into the `vllm:hisparse_*` metrics:
    /// counters add up, gauges keep the latest level, and the residency
    /// histograms appear together with the first eviction.
    #[test]
    fn hisparse_stats_are_recorded_into_hisparse_metrics() {
        let metrics = Metrics::new();
        let handles = metrics.scheduler.resolve_handles("model", 0, Default::default());
        let hisparse_series = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| line.starts_with("vllm:hisparse_") && !line.contains("_bucket{"))
                .sorted()
                .join("\n")
        };
        let decode = |payload: serde_json::Value| -> KvConnectorStats {
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&payload).unwrap()).unwrap()
        };

        // Like Python, no series before the connector reports.
        expect![[""]].assert_eq(&hisparse_series());

        let stats = decode(serde_json::json!({
            "cache_hits": [10, 5], "cache_misses": [2, 1], "host_to_device_bytes": [8192, 4096],
            "host_cache_usage_perc": [0.25, 0.5], "pending_page_transfers": [7, 3],
            "host_block_lifetime_seconds": [], "host_block_idle_before_evict_seconds": [],
            "host_block_reuse_gap_seconds": []
        }));
        assert_matches!(stats, KvConnectorStats::HiSparse(_));
        handles.kv_connector.record(&stats);

        expect![[r#"
            vllm:hisparse_cache_hits_total{model_name="model",engine="0"} 15
            vllm:hisparse_cache_misses_total{model_name="model",engine="0"} 3
            vllm:hisparse_host_cache_usage_perc{model_name="model",engine="0"} 0.5
            vllm:hisparse_host_to_device_bytes_total{model_name="model",engine="0"} 12288
            vllm:hisparse_pending_page_transfers{model_name="model",engine="0"} 3"#]]
        .assert_eq(&hisparse_series());

        // The first eviction has no reuse gaps; the reuse-gap series still appears.
        let stats = decode(serde_json::json!({
            "cache_hits": [], "cache_misses": [], "host_to_device_bytes": [],
            "host_cache_usage_perc": [], "pending_page_transfers": [],
            "host_block_lifetime_seconds": [12.0], "host_block_idle_before_evict_seconds": [3.0],
            "host_block_reuse_gap_seconds": []
        }));
        handles.kv_connector.record(&stats);

        expect![[r#"
            vllm:hisparse_cache_hits_total{model_name="model",engine="0"} 15
            vllm:hisparse_cache_misses_total{model_name="model",engine="0"} 3
            vllm:hisparse_host_block_idle_before_evict_seconds_count{model_name="model",engine="0"} 1
            vllm:hisparse_host_block_idle_before_evict_seconds_sum{model_name="model",engine="0"} 3.0
            vllm:hisparse_host_block_lifetime_seconds_count{model_name="model",engine="0"} 1
            vllm:hisparse_host_block_lifetime_seconds_sum{model_name="model",engine="0"} 12.0
            vllm:hisparse_host_block_reuse_gap_seconds_count{model_name="model",engine="0"} 0
            vllm:hisparse_host_block_reuse_gap_seconds_sum{model_name="model",engine="0"} 0.0
            vllm:hisparse_host_cache_usage_perc{model_name="model",engine="0"} 0.5
            vllm:hisparse_host_to_device_bytes_total{model_name="model",engine="0"} 12288
            vllm:hisparse_pending_page_transfers{model_name="model",engine="0"} 3"#]]
        .assert_eq(&hisparse_series());

        // The scheduler side reports levels and eviction samples only.
        let stats = decode(serde_json::json!({
            "cache_hits": [], "cache_misses": [], "host_to_device_bytes": [],
            "host_cache_usage_perc": [0.75], "pending_page_transfers": [0],
            "host_block_lifetime_seconds": [12.0], "host_block_idle_before_evict_seconds": [3.0],
            "host_block_reuse_gap_seconds": [1.0, 2.0]
        }));
        handles.kv_connector.record(&stats);

        expect![[r#"
            vllm:hisparse_cache_hits_total{model_name="model",engine="0"} 15
            vllm:hisparse_cache_misses_total{model_name="model",engine="0"} 3
            vllm:hisparse_host_block_idle_before_evict_seconds_count{model_name="model",engine="0"} 2
            vllm:hisparse_host_block_idle_before_evict_seconds_sum{model_name="model",engine="0"} 6.0
            vllm:hisparse_host_block_lifetime_seconds_count{model_name="model",engine="0"} 2
            vllm:hisparse_host_block_lifetime_seconds_sum{model_name="model",engine="0"} 24.0
            vllm:hisparse_host_block_reuse_gap_seconds_count{model_name="model",engine="0"} 2
            vllm:hisparse_host_block_reuse_gap_seconds_sum{model_name="model",engine="0"} 3.0
            vllm:hisparse_host_cache_usage_perc{model_name="model",engine="0"} 0.75
            vllm:hisparse_host_to_device_bytes_total{model_name="model",engine="0"} 12288
            vllm:hisparse_pending_page_transfers{model_name="model",engine="0"} 0"#]].assert_eq(&hisparse_series());
    }
}
