// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Encoder cache (EC) connector telemetry carried by `SchedulerStats`: the
//! `vllm:ec_cpu_*` families of `ECCPUConnector` and `ECTieringConnector`.
//!
//! Python declares these families in two tables, `_COUNTER_METRICS` and
//! `_HISTOGRAM_METRICS`, and keys its stats payload by metric name.
//! [`COUNTERS`] and [`HISTOGRAMS`] mirror the tables, so a family reviews
//! against its Python definition row by row.

use std::collections::{BTreeMap, HashMap};

use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;
use rmpv::Value as OpaqueValue;
use serde::{Deserialize, Serialize};

use crate::{EngineLabels, F64Counter, Histogram, HistogramFamily, SchedulerSeriesConfig};

/// Connector-specific encoder cache telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EcConnectorStats {
    Cpu(EcCpuStats),
    /// Any other payload: connectors without a Rust telemetry implementation
    /// must not fail the decoding of the engine outputs that carry it.
    Other(OpaqueValue),
}

/// `ECCPUConnector` telemetry.
///
/// Original Python definition: `ECCPUConnectorStats` in
/// `vllm/distributed/ec_transfer/ec_connector/cpu/metrics.py`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EcCpuStats {
    /// Samples of one interval, keyed by metric name. Each name is resolved
    /// against [`COUNTERS`] and [`HISTOGRAMS`], so the payload's `types` is
    /// not read.
    pub data: BTreeMap<String, EcCpuSample>,
}

/// One `ECCPUConnector` sample: a counter increment, or the observations of a
/// histogram.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EcCpuSample {
    Value(f64),
    Observations(Vec<f64>),
}

/// Name and help of each counter.
const COUNTERS: &[(&str, &str)] = &[
    (
        "vllm:ec_cpu_remote_hits",
        "Remote embedding reads completed successfully, once per shared read",
    ),
    (
        "vllm:ec_cpu_remote_failures",
        "Terminal remote read failures including quarantined reads",
    ),
    (
        "vllm:ec_cpu_remote_retries",
        "Remote reads returned for retry",
    ),
    (
        "vllm:ec_cpu_local_fallbacks",
        "Unavailable remote items resolved to local input, including embeddings",
    ),
    (
        "vllm:ec_cpu_local_recomputes",
        "Local encoder inputs scheduled after remote fallback",
    ),
    (
        "vllm:ec_cpu_unavailable_requests",
        "Requests without usable local input after remote failure",
    ),
    (
        "vllm:ec_cpu_save_bytes",
        "Total bytes copied from GPU to the CPU mmap region (encoder cache save)",
    ),
    (
        "vllm:ec_cpu_save_time_seconds",
        "Total time spent copying GPU to CPU for encoder cache saves, in seconds",
    ),
    (
        "vllm:ec_cpu_load_bytes",
        "Total bytes copied from the CPU mmap region to GPU (encoder cache load)",
    ),
    (
        "vllm:ec_cpu_load_time_seconds",
        "Total time spent copying CPU to GPU for encoder cache loads, in seconds",
    ),
];

type HistogramConstructor = fn() -> Histogram;

/// Name, help and constructor of each histogram.
const HISTOGRAMS: &[(&str, &str, HistogramConstructor)] = &[
    (
        "vllm:ec_cpu_encoder_forward_seconds",
        "GPU time per scheduled encoder batch in seconds",
        encoder_time_histogram,
    ),
    (
        "vllm:ec_cpu_save_size_bytes",
        "Histogram of per-batch GPU->CPU encoder cache save size, in bytes",
        transfer_size_histogram,
    ),
    (
        "vllm:ec_cpu_load_size_bytes",
        "Histogram of per-batch CPU->GPU encoder cache load size, in bytes",
        transfer_size_histogram,
    ),
];

const ENCODER_TIME_BUCKETS: [f64; 13] = [
    0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0,
];
const TRANSFER_SIZE_BUCKETS: [f64; 9] = [0.5e6, 1e6, 2e6, 5e6, 10e6, 20e6, 50e6, 100e6, 250e6];

fn encoder_time_histogram() -> Histogram {
    Histogram::new(ENCODER_TIME_BUCKETS.iter().copied())
}

fn transfer_size_histogram() -> Histogram {
    Histogram::new(TRANSFER_SIZE_BUCKETS.iter().copied())
}

/// The EC connector families. Mirrors `ECCPUConnectorProm`.
#[derive(Clone)]
pub(super) struct EcConnectorMetrics {
    counters: HashMap<&'static str, Family<EngineLabels, F64Counter>>,
    histograms: HashMap<&'static str, HistogramFamily>,
}

/// One engine's EC connector recording. The families stay unresolved, since
/// only a configured or reporting connector has series.
pub struct EcConnectorHandles {
    pub(super) metrics: EcConnectorMetrics,
    pub(super) labels: EngineLabels,
}

impl EcConnectorHandles {
    pub fn record(&self, stats: &EcConnectorStats) {
        match stats {
            EcConnectorStats::Cpu(stats) => self.metrics.record(&self.labels, stats),
            EcConnectorStats::Other(_) => {}
        }
    }
}

impl EcConnectorMetrics {
    pub(super) fn register(registry: &mut Registry) -> Self {
        let counters = COUNTERS
            .iter()
            .map(|&(name, help)| {
                let family = Family::default();
                registry.register(name, help, family.clone());
                (name, family)
            })
            .collect();
        let histograms = HISTOGRAMS
            .iter()
            .map(|&(name, help, constructor)| {
                let family = Family::new_with_constructor(constructor);
                registry.register(name, help, family.clone());
                (name, family)
            })
            .collect();
        Self {
            counters,
            histograms,
        }
    }

    /// Create the configured connector's per-engine series at zero, as
    /// Python's `ECCPUConnectorProm` does at startup.
    pub(super) fn create_series(&self, labels: &EngineLabels, config: SchedulerSeriesConfig<'_>) {
        let Some("ECCPUConnector" | "ECTieringConnector") = config.ec_connector else {
            return;
        };
        for family in self.counters.values() {
            let _ = family.get_or_create(labels);
        }
        for family in self.histograms.values() {
            let _ = family.get_or_create(labels);
        }
    }

    /// Record one interval. A family Rust does not define, or a sample of the
    /// wrong shape, is dropped.
    fn record(&self, labels: &EngineLabels, stats: &EcCpuStats) {
        for (name, sample) in &stats.data {
            match sample {
                EcCpuSample::Value(value) => {
                    if let Some(family) = self.counters.get(name.as_str()) {
                        family.get_or_create(labels).inc_by(*value);
                    }
                }
                EcCpuSample::Observations(values) => {
                    if let Some(family) = self.histograms.get(name.as_str()) {
                        let histogram = family.get_or_create(labels);
                        for value in values {
                            histogram.observe(*value);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use itertools::Itertools as _;

    use super::{EcConnectorStats, OpaqueValue};
    use crate::{Metrics, SchedulerSeriesConfig};

    fn decode(payload: impl serde::Serialize) -> EcConnectorStats {
        rmp_serde::from_slice(&rmp_serde::to_vec_named(&payload).unwrap()).unwrap()
    }

    fn ec_series(metrics: &Metrics) -> String {
        metrics
            .render()
            .unwrap()
            .lines()
            .filter(|line| line.starts_with("vllm:ec_cpu_") && !line.contains("_bucket{"))
            .sorted()
            .join("\n")
    }

    #[test]
    fn ec_cpu_stats_are_recorded_into_series_created_at_startup() {
        let resolve = |metrics: &Metrics, connector| {
            let config = SchedulerSeriesConfig {
                ec_connector: Some(connector),
                ..Default::default()
            };
            metrics.scheduler.resolve_handles("model", 0, config)
        };
        let metrics = Metrics::new();
        let handles = resolve(&metrics, "ECCPUConnector");
        expect![[r#"
            vllm:ec_cpu_encoder_forward_seconds_count{model_name="model",engine="0"} 0
            vllm:ec_cpu_encoder_forward_seconds_sum{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_load_bytes_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_load_size_bytes_count{model_name="model",engine="0"} 0
            vllm:ec_cpu_load_size_bytes_sum{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_load_time_seconds_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_local_fallbacks_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_local_recomputes_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_remote_failures_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_remote_hits_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_remote_retries_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_save_bytes_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_save_size_bytes_count{model_name="model",engine="0"} 0
            vllm:ec_cpu_save_size_bytes_sum{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_save_time_seconds_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_unavailable_requests_total{model_name="model",engine="0"} 0.0"#]]
        .assert_eq(&ec_series(&metrics));

        // `ECTieringConnector` inherits the metrics.
        let tiering_metrics = Metrics::new();
        resolve(&tiering_metrics, "ECTieringConnector");
        assert_eq!(ec_series(&tiering_metrics), ec_series(&metrics));

        let stats = decode(serde_json::json!({
            "types": {
                "vllm:ec_cpu_save_bytes": "counter",
                "vllm:ec_cpu_save_time_seconds": "counter",
                "vllm:ec_cpu_save_size_bytes": "histogram",
                "vllm:ec_cpu_remote_hits": "counter",
                "vllm:ec_cpu_encoder_forward_seconds": "histogram",
                "vllm:ec_cpu_future_blocks": "counter",
            },
            "data": {
                "vllm:ec_cpu_save_bytes": 3_000_000,
                "vllm:ec_cpu_save_time_seconds": 0.25,
                "vllm:ec_cpu_save_size_bytes": [1_000_000, 2_000_000],
                "vllm:ec_cpu_remote_hits": 2,
                "vllm:ec_cpu_encoder_forward_seconds": [0.125],
                // A family Python adds later must not drop the others.
                "vllm:ec_cpu_future_blocks": 7,
            },
        }));
        handles.ec_connector.record(&stats);
        handles.ec_connector.record(&stats);
        expect![[r#"
            vllm:ec_cpu_encoder_forward_seconds_count{model_name="model",engine="0"} 2
            vllm:ec_cpu_encoder_forward_seconds_sum{model_name="model",engine="0"} 0.25
            vllm:ec_cpu_load_bytes_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_load_size_bytes_count{model_name="model",engine="0"} 0
            vllm:ec_cpu_load_size_bytes_sum{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_load_time_seconds_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_local_fallbacks_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_local_recomputes_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_remote_failures_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_remote_hits_total{model_name="model",engine="0"} 4.0
            vllm:ec_cpu_remote_retries_total{model_name="model",engine="0"} 0.0
            vllm:ec_cpu_save_bytes_total{model_name="model",engine="0"} 6000000.0
            vllm:ec_cpu_save_size_bytes_count{model_name="model",engine="0"} 4
            vllm:ec_cpu_save_size_bytes_sum{model_name="model",engine="0"} 6000000.0
            vllm:ec_cpu_save_time_seconds_total{model_name="model",engine="0"} 0.5
            vllm:ec_cpu_unavailable_requests_total{model_name="model",engine="0"} 0.0"#]]
        .assert_eq(&ec_series(&metrics));
    }

    /// Without the connector no series exist, and a payload that Rust does not
    /// know, here of a connector from `ec_connector_module_path`, is ignored.
    #[test]
    fn unknown_ec_connector_stats_are_ignored() {
        let metrics = Metrics::new();
        let config = SchedulerSeriesConfig {
            ec_connector: Some("CustomConnector"),
            ..Default::default()
        };
        let handles = metrics.scheduler.resolve_handles("model", 0, config);
        let map = OpaqueValue::Map;
        for payload in [
            map(vec![("custom_hits".into(), 3.into())]),
            map(vec![(
                "data".into(),
                map(vec![("tier".into(), "cpu".into())]),
            )]),
            map(vec![(1.into(), OpaqueValue::Ext(5, vec![1, 2]))]),
        ] {
            let stats = decode(payload);
            assert!(matches!(stats, EcConnectorStats::Other(_)));
            handles.ec_connector.record(&stats);
        }
        expect![[""]].assert_eq(&ec_series(&metrics));
    }
}
