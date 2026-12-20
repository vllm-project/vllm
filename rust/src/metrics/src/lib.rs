// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::fmt;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, LazyLock};

use prometheus_client::encoding::text::encode;
use prometheus_client::metrics::counter::Counter;
pub use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::registry::Registry;

use crate::buckets::BucketConfig;

mod api_server;
mod buckets;
mod caching;
mod histogram;
mod mm_cache;
mod parser;
#[cfg(target_os = "linux")]
mod process;
mod renderer;
mod request;
mod scheduler;

pub use api_server::*;
pub use buckets::{BucketFamily, CustomHistogramBuckets, FamilyHistogram};
pub use caching::CachingMetrics;
pub use histogram::Histogram;
pub use mm_cache::*;
pub use parser::*;
pub use renderer::*;
pub use request::*;
pub use scheduler::*;

// Note: `prometheus-client` appends the `_total` suffix automatically when
// encoding counters, so all counter family registration names in this crate
// must use the base metric name without a trailing `_total`.
pub type U64Counter = Counter<u64, AtomicU64>;
pub type F64Counter = Counter<f64, AtomicU64>;
pub type U64Gauge = Gauge<u64, AtomicU64>;
pub type F64Gauge = Gauge<f64, AtomicU64>;
/// Histogram metric handle cloned out of a Prometheus family.
pub type HistogramMetric = Histogram;
pub(crate) type HistogramFamily = Family<EngineLabels, Histogram, fn() -> Histogram>;
pub(crate) type BucketHistogramFamily = Family<EngineLabels, Histogram, FamilyHistogram>;

/// Shared Prometheus registry for frontend metrics.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/v1/metrics/loggers.py#L389-L1004>
pub struct Metrics {
    registry: Registry,
    buckets: Arc<BucketConfig>,
    pub scheduler: SchedulerMetrics,
    pub request: RequestMetrics,
    pub api_server: ApiServerMetrics,
    pub renderer: RendererMetrics,
    pub mm_cache: MmCacheMetrics,
    pub parser: ParserMetrics,
}

impl Metrics {
    /// Construct a new metrics registry.
    pub fn new() -> Self {
        let mut registry = Registry::default();
        let buckets = Arc::default();
        let scheduler = SchedulerMetrics::register(&mut registry, &buckets);
        let request = RequestMetrics::register(&mut registry, &buckets);
        let api_server = ApiServerMetrics::register(&mut registry);
        let renderer = RendererMetrics::register(&mut registry);
        let mm_cache = MmCacheMetrics::register(&mut registry);
        let parser = ParserMetrics::register(&mut registry);
        #[cfg(target_os = "linux")]
        process::ProcessCollector::register(&mut registry);

        Self {
            registry,
            buckets,
            scheduler,
            request,
            api_server,
            renderer,
            mm_cache,
            parser,
        }
    }

    /// Render the current metrics registry into Prometheus/OpenMetrics text
    /// format.
    pub fn render(&self) -> Result<String, fmt::Error> {
        let mut output = String::new();
        encode(&mut output, &self.registry)?;
        Ok(output)
    }

    /// Replace the default buckets of the families in `custom`, as
    /// `--custom-histogram-buckets` does.
    ///
    /// Must be called before the first histogram of those families is
    /// created; only the first call takes effect.
    pub fn set_custom_histogram_buckets(&self, custom: CustomHistogramBuckets) {
        self.buckets.set_custom(custom);
    }

    /// Return the registry owned by this metrics object.
    pub fn registry(&self) -> &Registry {
        &self.registry
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Process-global metrics registry shared by the frontend crates.
pub static METRICS: LazyLock<Metrics> = LazyLock::new(Metrics::new);
