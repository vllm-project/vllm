// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Sampled KV-cache residency histograms.

use std::sync::Arc;

use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};

use crate::buckets::{BucketConfig, BucketFamily, FamilyHistogram};
use crate::{BucketHistogramFamily, EngineLabels, HistogramMetric};

/// Single KV cache block eviction sample.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/v1/metrics/stats.py#L161-L167>
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KvCacheEvictionEvent {
    /// Lifetime from allocation to eviction.
    pub lifetime_seconds: f64,
    /// Time continuously unreferenced before eviction; zero if still referenced.
    pub idle_seconds: f64,
    /// Time gaps between consecutive prefix reuses, excluding transfer pins.
    pub reuse_gaps_seconds: Vec<f64>,
}

/// Sampled KV-cache residency histograms.
pub struct KvCacheResidencyMetrics {
    pub kv_block_lifetime_seconds: BucketHistogramFamily,
    pub kv_block_idle_before_evict_seconds: BucketHistogramFamily,
    pub kv_block_reuse_gap_seconds: BucketHistogramFamily,
}

impl KvCacheResidencyMetrics {
    pub(super) fn register(registry: &mut Registry, buckets: &Arc<BucketConfig>) -> Self {
        let kv_block_lifetime_seconds = Family::new_with_constructor(FamilyHistogram::new(
            BucketFamily::KvCacheResidency,
            buckets,
        ));
        registry.register(
            "vllm:kv_block_lifetime_seconds",
            "Histogram of KV block lifetime from allocation to prefix-cache eviction. Never-cached blocks are excluded. Sampled metrics (controlled by --kv-cache-metrics-sample).",
            kv_block_lifetime_seconds.clone(),
        );

        let kv_block_idle_before_evict_seconds = Family::new_with_constructor(
            FamilyHistogram::new(BucketFamily::KvCacheResidency, buckets),
        );
        registry.register(
            "vllm:kv_block_idle_before_evict_seconds",
            "Histogram of time continuously unreferenced before KV block eviction (zero if still referenced). Sampled metrics (controlled by --kv-cache-metrics-sample).",
            kv_block_idle_before_evict_seconds.clone(),
        );

        let kv_block_reuse_gap_seconds = Family::new_with_constructor(FamilyHistogram::new(
            BucketFamily::KvCacheResidency,
            buckets,
        ));
        registry.register(
            "vllm:kv_block_reuse_gap_seconds",
            "Histogram of time gaps between consecutive KV cache block prefix reuses, excluding transfer pins. Only the most recent reuses are recorded (ring buffer). Sampled metrics (controlled by --kv-cache-metrics-sample).",
            kv_block_reuse_gap_seconds.clone(),
        );

        Self {
            kv_block_lifetime_seconds,
            kv_block_idle_before_evict_seconds,
            kv_block_reuse_gap_seconds,
        }
    }

    pub(super) fn resolve(&self, labels: &EngineLabels) -> KvCacheResidencyHandles {
        KvCacheResidencyHandles {
            kv_block_lifetime_seconds: self.kv_block_lifetime_seconds.get_or_create_owned(labels),
            kv_block_idle_before_evict_seconds: self
                .kv_block_idle_before_evict_seconds
                .get_or_create_owned(labels),
            kv_block_reuse_gap_seconds: self.kv_block_reuse_gap_seconds.get_or_create_owned(labels),
        }
    }
}

pub struct KvCacheResidencyHandles {
    kv_block_lifetime_seconds: HistogramMetric,
    kv_block_idle_before_evict_seconds: HistogramMetric,
    kv_block_reuse_gap_seconds: HistogramMetric,
}

impl KvCacheResidencyHandles {
    pub fn record(&self, events: &[KvCacheEvictionEvent]) {
        for event in events {
            self.kv_block_lifetime_seconds.observe(event.lifetime_seconds);
            self.kv_block_idle_before_evict_seconds.observe(event.idle_seconds);
            for reuse_gap_seconds in &event.reuse_gaps_seconds {
                self.kv_block_reuse_gap_seconds.observe(*reuse_gap_seconds);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;

    use super::KvCacheEvictionEvent;
    use crate::{EngineLabels, Metrics};

    #[test]
    fn kv_residency_long_lifetimes() {
        let metrics = Metrics::new();
        let labels = EngineLabels {
            model_name: "model".to_string(),
            engine: 0,
        };
        let handles = metrics.scheduler.kv_cache_residency.resolve(&labels);
        handles.record(&[KvCacheEvictionEvent {
            lifetime_seconds: 5400.0,
            idle_seconds: 3600.0,
            reuse_gaps_seconds: vec![5.0],
        }]);

        let rendered = metrics.render().unwrap();
        let mut series = rendered
            .lines()
            .filter(|line| {
                line.starts_with("vllm:kv_block_")
                    && (line.contains("_sum{")
                        || line.contains("_count{")
                        || (line.contains("lifetime_seconds_bucket{")
                            && (line.contains("le=\"1800") || line.contains("le=\"7200"))))
            })
            .collect::<Vec<_>>();
        series.sort_unstable();
        expect![[r#"
            vllm:kv_block_idle_before_evict_seconds_count{model_name="model",engine="0"} 1
            vllm:kv_block_idle_before_evict_seconds_sum{model_name="model",engine="0"} 3600.0
            vllm:kv_block_lifetime_seconds_bucket{le="1800.0",model_name="model",engine="0"} 0
            vllm:kv_block_lifetime_seconds_bucket{le="7200.0",model_name="model",engine="0"} 1
            vllm:kv_block_lifetime_seconds_count{model_name="model",engine="0"} 1
            vllm:kv_block_lifetime_seconds_sum{model_name="model",engine="0"} 5400.0
            vllm:kv_block_reuse_gap_seconds_count{model_name="model",engine="0"} 1
            vllm:kv_block_reuse_gap_seconds_sum{model_name="model",engine="0"} 5.0"#]]
        .assert_eq(&series.join("\n"));
    }
}
