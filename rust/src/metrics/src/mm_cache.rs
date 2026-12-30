// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;

use crate::{BaseCacheStats, CachingMetrics, EngineLabels, U64Counter};

/// Multimodal processor cache counters, recorded by the frontend that owns the
/// sender side of the cache.
///
/// Original Python definition: `vllm/v1/metrics/loggers.py`.
pub struct MmCacheMetrics {
    pub queries: Family<EngineLabels, U64Counter>,
    pub hits: Family<EngineLabels, U64Counter>,
    /// Non-Prometheus hit rate for the periodic text logs.
    pub recent: Family<EngineLabels, CachingMetrics>,
}

impl MmCacheMetrics {
    /// Register the multimodal cache metric families into the shared registry.
    pub(crate) fn register(registry: &mut Registry) -> Self {
        let queries = Family::default();
        registry.register(
            "vllm:mm_cache_queries",
            "Multi-modal cache queries, in terms of number of queried items",
            queries.clone(),
        );

        let hits = Family::default();
        registry.register(
            "vllm:mm_cache_hits",
            "Multi-modal cache hits, in terms of number of cached items",
            hits.clone(),
        );

        Self {
            queries,
            hits,
            recent: Family::default(),
        }
    }

    /// Resolve the handles of one engine, creating its series at zero.
    pub fn resolve(&self, model_name: &str, engine: u32) -> MmCacheHandles {
        let labels = EngineLabels {
            model_name: model_name.to_string(),
            engine,
        };
        MmCacheHandles {
            queries: self.queries.get_or_create_owned(&labels),
            hits: self.hits.get_or_create_owned(&labels),
            recent: self.recent.get_or_create_owned(&labels),
        }
    }
}

/// Multimodal cache counters of one engine.
pub struct MmCacheHandles {
    queries: U64Counter,
    hits: U64Counter,
    recent: CachingMetrics,
}

impl MmCacheHandles {
    /// Record `queries` looked-up media items, `hits` of which were cached.
    pub fn record(&self, queries: u64, hits: u64) {
        self.queries.inc_by(queries);
        self.hits.inc_by(hits);
        self.recent.observe(&BaseCacheStats {
            reset: false,
            requests: 1,
            queries,
            hits,
        });
    }

    /// Restart the logged hit rate after the cache was cleared.
    pub fn reset_recent(&self) {
        self.recent.observe(&BaseCacheStats {
            reset: true,
            ..Default::default()
        });
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use prometheus_client::encoding::text::encode;
    use prometheus_client::registry::Registry;

    use super::MmCacheMetrics;

    #[test]
    fn mm_cache_counters_match_python_exposition() {
        let mut registry = Registry::default();
        let metrics = MmCacheMetrics::register(&mut registry);
        metrics.resolve("served-model", 0).record(3, 1);

        let mut rendered = String::new();
        encode(&mut rendered, &registry).unwrap();
        expect![[r##"
            # HELP vllm:mm_cache_queries Multi-modal cache queries, in terms of number of queried items.
            # TYPE vllm:mm_cache_queries counter
            vllm:mm_cache_queries_total{model_name="served-model",engine="0"} 3
            # HELP vllm:mm_cache_hits Multi-modal cache hits, in terms of number of cached items.
            # TYPE vllm:mm_cache_hits counter
            vllm:mm_cache_hits_total{model_name="served-model",engine="0"} 1
            # EOF
        "##]].assert_eq(&rendered);
    }
}
