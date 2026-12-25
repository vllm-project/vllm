// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Internal, non-Prometheus cache hit rates for the periodic text logs.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::BaseCacheStats;

/// The number of the most recent requests to aggregate.
const MAX_RECENT_REQUESTS: u64 = 1000;

/// Metrics for caching with a hit rate of the most recent N requests.
///
/// Original Python definition: `CachingMetrics` in `vllm/v1/metrics/stats.py`.
#[derive(Clone, Default)]
pub struct CachingMetrics {
    inner: Arc<Mutex<RecentRequests>>,
}

#[derive(Default)]
struct RecentRequests {
    /// The current aggregated values.
    requests: u64,
    queries: u64,
    hits: u64,
    /// `(requests, queries, hits)` for the most recent requests.
    window: VecDeque<(u64, u64, u64)>,
}

impl CachingMetrics {
    /// Observe the caching for a set of requests, dropping the oldest sets
    /// beyond the most recent N requests.
    pub fn observe(&self, stats: &BaseCacheStats) {
        let mut recent = self.inner.lock().expect("caching metrics poisoned");
        // The cache was reset before the current update.
        if stats.reset {
            *recent = RecentRequests::default();
        }
        // Skip empty stats so that they do not push useful ones out.
        if stats.requests == 0 {
            return;
        }
        recent.window.push_back((stats.requests, stats.queries, stats.hits));
        recent.requests += stats.requests;
        recent.queries += stats.queries;
        recent.hits += stats.hits;

        // The latest stats are kept regardless of their number of requests.
        while recent.window.len() > 1 && recent.requests > MAX_RECENT_REQUESTS {
            let (requests, queries, hits) = recent.window.pop_front().expect("more than one entry");
            recent.requests -= requests;
            recent.queries -= queries;
            recent.hits -= hits;
        }
    }

    /// The hit rate in percent over the recent requests of all `caches`, or
    /// `None` if no requests have been observed.
    pub fn hit_rate_percent<'a>(caches: impl IntoIterator<Item = &'a Self>) -> Option<f64> {
        let (mut requests, mut queries, mut hits) = (0, 0, 0);
        for cache in caches {
            let recent = cache.inner.lock().expect("caching metrics poisoned");
            requests += recent.requests;
            queries += recent.queries;
            hits += recent.hits;
        }
        (requests > 0).then(|| hits as f64 / queries.max(1) as f64 * 100.0)
    }
}

#[cfg(test)]
mod tests {
    use super::CachingMetrics;
    use crate::BaseCacheStats;

    fn stats(requests: u64, queries: u64, hits: u64) -> BaseCacheStats {
        BaseCacheStats {
            reset: false,
            requests,
            queries,
            hits,
        }
    }

    /// What Python's `test_metrics*` cases in
    /// `tests/v1/core/test_kv_cache_utils.py` cover.
    #[test]
    fn hit_rate_covers_recent_requests_like_python() {
        let cache = CachingMetrics::default();
        let hit_rate = || CachingMetrics::hit_rate_percent([&cache]);

        cache.observe(&stats(0, 0, 0));
        assert_eq!(hit_rate(), None);

        cache.observe(&stats(600, 100, 100));
        cache.observe(&stats(400, 100, 0));
        assert_eq!(hit_rate(), Some(50.0));

        // The oldest set leaves the window; empty stats leave it alone.
        cache.observe(&stats(1, 100, 50));
        cache.observe(&stats(0, 0, 0));
        assert_eq!(hit_rate(), Some(25.0));

        // A single set larger than the window is kept.
        cache.observe(&stats(5000, 10, 9));
        assert_eq!(hit_rate(), Some(90.0));

        cache.observe(&BaseCacheStats {
            reset: true,
            ..stats(1, 10, 2)
        });
        assert_eq!(hit_rate(), Some(20.0));
        cache.observe(&BaseCacheStats {
            reset: true,
            ..stats(0, 0, 0)
        });
        assert_eq!(hit_rate(), None);
    }
}
