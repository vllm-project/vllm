// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;

use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};

use crate::{EngineLabels, Histogram, U64Counter};

/// Interval counters of one UMBP store transfer operation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UmbpOperationCounts {
    /// Objects submitted.
    pub submitted: u64,
    /// Objects completed.
    pub completed: u64,
    /// Objects failed.
    pub failed: u64,
    /// Bytes in successfully completed transfer ranges.
    pub num_bytes: u64,
    /// Seconds each completed job waited for a transfer thread.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub queue_seconds: Vec<f64>,
    /// Seconds of runtime work of each completed job.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub execution_seconds: Vec<f64>,
}

/// UMBP store connector telemetry grouped by operation name.
///
/// Python records any operation name and exports it as a label, so names
/// stay strings here, as in [`MooncakeStats`]. The values must still be
/// operation counters, which keeps other connectors' payloads from
/// decoding as UMBP.
///
/// Original Python definition: `UMBPStoreConnectorStats` in
/// `vllm/distributed/kv_transfer/kv_connector/v1/umbp/stats.py`.
///
/// [`MooncakeStats`]: super::MooncakeStats
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct UmbpStats(pub BTreeMap<String, UmbpOperationCounts>);

/// Labels for per-operation UMBP store connector telemetry. `operation` is
/// dynamic, as in Mooncake store telemetry.
#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct UmbpOperationLabels {
    model_name: String,
    engine: u32,
    operation: String,
}

type UmbpOperationCounterFamily = Family<UmbpOperationLabels, U64Counter>;

// Buckets copied verbatim from the Python `UMBPStorePromMetrics` class so
// dashboards built against either frontend are interchangeable. The 30s
// bucket matches the default `timeout_ms`; both queueing and execution
// durations may exceed it and fall into +Inf, since the timeout makes a wait
// raise rather than stopping the transfer.
const TRANSFER_TIME_BUCKETS: [f64; 17] = [
    1e-4, 2.5e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2, 2.5e-2, 5e-2, 1e-1, 2.5e-1, 5e-1, 1.0, 2.5, 5.0,
    10.0, 30.0,
];

fn transfer_time_histogram() -> Histogram {
    Histogram::new(TRANSFER_TIME_BUCKETS.iter().copied())
}

type UmbpOperationHistogramFamily = Family<UmbpOperationLabels, Histogram, fn() -> Histogram>;

/// UMBP store connector telemetry. Mirrors `UMBPStorePromMetrics`.
#[derive(Clone)]
pub(super) struct UmbpMetrics {
    transfer_submitted_total: UmbpOperationCounterFamily,
    transfer_completed_total: UmbpOperationCounterFamily,
    transfer_failed_total: UmbpOperationCounterFamily,
    transfer_bytes_total: UmbpOperationCounterFamily,
    transfer_queue_time_seconds: UmbpOperationHistogramFamily,
    transfer_execution_time_seconds: UmbpOperationHistogramFamily,
}

impl UmbpMetrics {
    pub(super) fn register(registry: &mut Registry) -> Self {
        let transfer_submitted_total = Family::default();
        registry.register(
            "vllm:umbp_transfer_submitted",
            "Number of UMBP objects submitted",
            transfer_submitted_total.clone(),
        );

        let transfer_completed_total = Family::default();
        registry.register(
            "vllm:umbp_transfer_completed",
            "Number of UMBP objects completed",
            transfer_completed_total.clone(),
        );

        let transfer_failed_total = Family::default();
        registry.register(
            "vllm:umbp_transfer_failed",
            "Number of UMBP objects failed",
            transfer_failed_total.clone(),
        );

        let transfer_bytes_total = Family::default();
        registry.register(
            "vllm:umbp_transfer_bytes",
            "Bytes in successfully completed UMBP transfer ranges",
            transfer_bytes_total.clone(),
        );

        let transfer_queue_time_seconds =
            Family::new_with_constructor(transfer_time_histogram as fn() -> Histogram);
        registry.register(
            "vllm:umbp_transfer_queue_time_seconds",
            "Time a UMBP transfer job waited for a transfer thread, from job creation until \
             a transfer thread starts it. For operation=store this also covers preparing the \
             GPU ready events before the job is queued. Observed only for jobs that completed \
             every object they carried; failed, refused and cancelled jobs record no \
             duration, so this is a strict subset of the population of \
             vllm:umbp_transfer_bytes_total, which also counts the bytes a partly failed job \
             delivered",
            transfer_queue_time_seconds.clone(),
        );

        let transfer_execution_time_seconds =
            Family::new_with_constructor(transfer_time_histogram as fn() -> Histogram);
        registry.register(
            "vllm:umbp_transfer_execution_time_seconds",
            "Runtime work of a UMBP transfer job, from the start of the transfer until its \
             terminal status: the same span the job's deadline covers, which for \
             operation=store includes waiting on the GPU events that make the KV readable. \
             Observed only for jobs that completed every object they carried, a strict \
             subset of the population of vllm:umbp_transfer_bytes_total, so dividing those \
             bytes by this sum overstates bandwidth; pairing bytes with a duration over one \
             population is left to a later bandwidth metric. Excludes the scheduler-side \
             lookup before submission and the delay from completion to the worker observing \
             it",
            transfer_execution_time_seconds.clone(),
        );

        Self {
            transfer_submitted_total,
            transfer_completed_total,
            transfer_failed_total,
            transfer_bytes_total,
            transfer_queue_time_seconds,
            transfer_execution_time_seconds,
        }
    }

    pub(super) fn record(&self, labels: &EngineLabels, stats: &UmbpStats) {
        for (operation, counts) in &stats.0 {
            let labels = UmbpOperationLabels {
                model_name: labels.model_name.clone(),
                engine: labels.engine,
                operation: operation.clone(),
            };
            self.transfer_submitted_total.get_or_create(&labels).inc_by(counts.submitted);
            self.transfer_completed_total.get_or_create(&labels).inc_by(counts.completed);
            self.transfer_failed_total.get_or_create(&labels).inc_by(counts.failed);
            self.transfer_bytes_total.get_or_create(&labels).inc_by(counts.num_bytes);
            // Like Python, an operation reporting counters alone creates no
            // timing series.
            for seconds in &counts.queue_seconds {
                self.transfer_queue_time_seconds.get_or_create(&labels).observe(*seconds);
            }
            for seconds in &counts.execution_seconds {
                self.transfer_execution_time_seconds.get_or_create(&labels).observe(*seconds);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use itertools::Itertools as _;

    use crate::{KvConnectorStats, Metrics};

    /// Records a bare `UMBPStoreConnector` payload, in the shape Python's
    /// `UMBPStoreConnectorStats` sends, into the `vllm:umbp_transfer_*`
    /// counters, one series per reported operation.
    #[test]
    fn umbp_stats_are_recorded_into_umbp_transfer_metrics() {
        let metrics = Metrics::new();
        let handles = metrics.scheduler.resolve_handles("model", 0, Default::default());
        // Series of one family render in hash order, so sort them.
        let umbp_series = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| line.starts_with("vllm:umbp_transfer_"))
                .sorted()
                .join("\n")
        };

        // Like Python, no series before the connector reports an operation.
        expect![[""]].assert_eq(&umbp_series());

        let kv_connector_stats: KvConnectorStats = serde_json::from_value(serde_json::json!({
            "load": {"submitted": 3, "completed": 2, "failed": 1, "num_bytes": 8192},
            "store": {"submitted": 1, "completed": 0, "failed": 0, "num_bytes": 0},
        }))
        .unwrap();
        handles.kv_connector.record(&kv_connector_stats);
        handles.kv_connector.record(&kv_connector_stats);

        expect![[r#"
            vllm:umbp_transfer_bytes_total{model_name="model",engine="0",operation="load"} 16384
            vllm:umbp_transfer_bytes_total{model_name="model",engine="0",operation="store"} 0
            vllm:umbp_transfer_completed_total{model_name="model",engine="0",operation="load"} 4
            vllm:umbp_transfer_completed_total{model_name="model",engine="0",operation="store"} 0
            vllm:umbp_transfer_failed_total{model_name="model",engine="0",operation="load"} 2
            vllm:umbp_transfer_failed_total{model_name="model",engine="0",operation="store"} 0
            vllm:umbp_transfer_submitted_total{model_name="model",engine="0",operation="load"} 6
            vllm:umbp_transfer_submitted_total{model_name="model",engine="0",operation="store"} 2"#]]
        .assert_eq(&umbp_series());
    }

    /// Records the queueing and execution samples Python sends into the
    /// timing histograms, one series per reported operation. An operation
    /// that reports counters alone gets no timing series, as in Python.
    #[test]
    fn umbp_transfer_durations_are_recorded_into_timing_histograms() {
        let metrics = Metrics::new();
        let handles = metrics.scheduler.resolve_handles("model", 0, Default::default());
        let timing_series = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| {
                    line.contains("_time_seconds_sum") || line.contains("_time_seconds_count")
                })
                .sorted()
                .join("\n")
        };

        let kv_connector_stats: KvConnectorStats = serde_json::from_value(serde_json::json!({
            "load": {
                "submitted": 2, "completed": 2, "failed": 0, "num_bytes": 8192,
                "queue_seconds": [0.0002, 0.5], "execution_seconds": [0.003],
            },
            "store": {"submitted": 1, "completed": 1, "failed": 0, "num_bytes": 4096},
        }))
        .unwrap();
        handles.kv_connector.record(&kv_connector_stats);
        handles.kv_connector.record(&kv_connector_stats);

        expect![[r#"
            vllm:umbp_transfer_execution_time_seconds_count{model_name="model",engine="0",operation="load"} 2
            vllm:umbp_transfer_execution_time_seconds_sum{model_name="model",engine="0",operation="load"} 0.006
            vllm:umbp_transfer_queue_time_seconds_count{model_name="model",engine="0",operation="load"} 4
            vllm:umbp_transfer_queue_time_seconds_sum{model_name="model",engine="0",operation="load"} 1.0004"#]]
        .assert_eq(&timing_series());
    }
}
