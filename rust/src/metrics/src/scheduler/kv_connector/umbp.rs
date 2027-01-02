// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;

use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};

use crate::{EngineLabels, U64Counter, U64Gauge};

/// Interval counters and live job counts of one UMBP store transfer operation.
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
    /// Jobs submitted and not yet reaped, summed over the engine's ranks.
    /// A live count, not an interval count: Python sums it across ranks and
    /// drops it from the log line. Absent on a payload that predates it.
    #[serde(default)]
    pub in_flight: u64,
    /// Jobs no transfer thread has picked up, a subset of `in_flight`.
    #[serde(default)]
    pub queued: u64,
    /// Worker-local per-step store batches awaiting completion, summed over
    /// the engine's ranks; `store` reports it alone.
    #[serde(default)]
    pub backlog: u64,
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
type UmbpOperationGaugeFamily = Family<UmbpOperationLabels, U64Gauge>;

/// UMBP store connector telemetry. Mirrors `UMBPStorePromMetrics`.
#[derive(Clone)]
pub(super) struct UmbpMetrics {
    transfer_submitted_total: UmbpOperationCounterFamily,
    transfer_completed_total: UmbpOperationCounterFamily,
    transfer_failed_total: UmbpOperationCounterFamily,
    transfer_bytes_total: UmbpOperationCounterFamily,
    transfer_jobs_in_flight: UmbpOperationGaugeFamily,
    transfer_jobs_queued: UmbpOperationGaugeFamily,
    store_backlog_batches: Family<EngineLabels, U64Gauge>,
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

        let transfer_jobs_in_flight = Family::default();
        registry.register(
            "vllm:umbp_transfer_jobs_in_flight",
            "UMBP transfer jobs submitted to the runtime whose completion the worker \
             has not yet reaped, summed over the engine's ranks",
            transfer_jobs_in_flight.clone(),
        );

        let transfer_jobs_queued = Family::default();
        registry.register(
            "vllm:umbp_transfer_jobs_queued",
            "UMBP transfer jobs submitted to the runtime that no transfer thread has \
             picked up yet, summed over the engine's ranks. A sustained value means the \
             runtime's transfer threads are the bottleneck",
            transfer_jobs_queued.clone(),
        );

        let store_backlog_batches = Family::default();
        registry.register(
            "vllm:umbp_store_backlog_batches",
            "Worker-local per-step batches of UMBP stores whose completion the worker \
             has not yet reported to the scheduler, summed over the engine's ranks. One \
             scheduler store event becomes one batch per rank, so this counts \
             worker-local batches and not deduplicated logical store events",
            store_backlog_batches.clone(),
        );

        Self {
            transfer_submitted_total,
            transfer_completed_total,
            transfer_failed_total,
            transfer_bytes_total,
            transfer_jobs_in_flight,
            transfer_jobs_queued,
            store_backlog_batches,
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
            self.transfer_jobs_in_flight.get_or_create(&labels).set(counts.in_flight);
            self.transfer_jobs_queued.get_or_create(&labels).set(counts.queued);
        }
        // Only stores are batched per step, so only they carry a backlog.
        if let Some(counts) = stats.0.get("store") {
            self.store_backlog_batches.get_or_create(labels).set(counts.backlog);
        }
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use itertools::Itertools as _;

    use crate::{KvConnectorStats, Metrics};

    /// Records a bare `UMBPStoreConnector` payload, in the shape Python's
    /// `UMBPStoreConnectorStats` sends, into the `vllm:umbp_*` metrics: one
    /// counter series per reported operation, accumulated across payloads,
    /// and live job counts that each payload replaces rather than adds to.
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
                .filter(|line| line.starts_with("vllm:umbp_"))
                .sorted()
                .join("\n")
        };

        // Like Python, no series before the connector reports an operation.
        expect![[""]].assert_eq(&umbp_series());

        let kv_connector_stats: KvConnectorStats = serde_json::from_value(serde_json::json!({
            "load": {"submitted": 3, "completed": 2, "failed": 1, "num_bytes": 8192,
                     "in_flight": 4, "queued": 1},
            "store": {"submitted": 1, "completed": 0, "failed": 0, "num_bytes": 0,
                      "in_flight": 2, "queued": 2, "backlog": 3},
        }))
        .unwrap();
        handles.kv_connector.record(&kv_connector_stats);
        handles.kv_connector.record(&kv_connector_stats);

        expect![[r#"
            vllm:umbp_store_backlog_batches{model_name="model",engine="0"} 3
            vllm:umbp_transfer_bytes_total{model_name="model",engine="0",operation="load"} 16384
            vllm:umbp_transfer_bytes_total{model_name="model",engine="0",operation="store"} 0
            vllm:umbp_transfer_completed_total{model_name="model",engine="0",operation="load"} 4
            vllm:umbp_transfer_completed_total{model_name="model",engine="0",operation="store"} 0
            vllm:umbp_transfer_failed_total{model_name="model",engine="0",operation="load"} 2
            vllm:umbp_transfer_failed_total{model_name="model",engine="0",operation="store"} 0
            vllm:umbp_transfer_jobs_in_flight{model_name="model",engine="0",operation="load"} 4
            vllm:umbp_transfer_jobs_in_flight{model_name="model",engine="0",operation="store"} 2
            vllm:umbp_transfer_jobs_queued{model_name="model",engine="0",operation="load"} 1
            vllm:umbp_transfer_jobs_queued{model_name="model",engine="0",operation="store"} 2
            vllm:umbp_transfer_submitted_total{model_name="model",engine="0",operation="load"} 6
            vllm:umbp_transfer_submitted_total{model_name="model",engine="0",operation="store"} 2"#]]
        .assert_eq(&umbp_series());
    }

    /// A drained worker reports zeroed live counts, which must land on the
    /// existing series rather than leave it at its last non-zero reading.
    #[test]
    fn drained_live_counts_reset_the_umbp_gauges() {
        let metrics = Metrics::new();
        let handles = metrics.scheduler.resolve_handles("model", 0, Default::default());
        let record = |payload: serde_json::Value| {
            let stats: KvConnectorStats = serde_json::from_value(payload).unwrap();
            handles.kv_connector.record(&stats);
        };
        let gauges = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| {
                    line.starts_with("vllm:umbp_transfer_jobs_")
                        || line.starts_with("vllm:umbp_store_backlog_")
                })
                .sorted()
                .join("\n")
        };

        record(serde_json::json!({
            "store": {"submitted": 2, "completed": 0, "failed": 0, "num_bytes": 0,
                      "in_flight": 2, "queued": 1, "backlog": 1},
        }));
        record(serde_json::json!({
            "store": {"submitted": 0, "completed": 2, "failed": 0, "num_bytes": 64,
                      "in_flight": 0, "queued": 0, "backlog": 0},
        }));

        expect![[r#"
            vllm:umbp_store_backlog_batches{model_name="model",engine="0"} 0
            vllm:umbp_transfer_jobs_in_flight{model_name="model",engine="0",operation="store"} 0
            vllm:umbp_transfer_jobs_queued{model_name="model",engine="0",operation="store"} 0"#]]
        .assert_eq(&gauges());
    }

    /// A payload without the live counts still decodes as UMBP, so a worker
    /// that reports counters alone keeps its `vllm:umbp_transfer_*_total`.
    #[test]
    fn umbp_payload_without_live_counts_still_decodes() {
        let stats: KvConnectorStats = serde_json::from_value(serde_json::json!({
            "load": {"submitted": 1, "completed": 1, "failed": 0, "num_bytes": 32},
        }))
        .unwrap();
        let KvConnectorStats::Umbp(umbp) = &stats else {
            panic!("expected a UMBP payload, got {stats:?}");
        };
        expect![[r#"
            UmbpOperationCounts {
                submitted: 1,
                completed: 1,
                failed: 0,
                num_bytes: 32,
                in_flight: 0,
                queued: 0,
                backlog: 0,
            }
        "#]]
        .assert_debug_eq(&umbp.0["load"]);
    }
}
