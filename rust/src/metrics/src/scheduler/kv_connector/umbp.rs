// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;

use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};

use crate::{EngineLabels, U64Counter};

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
    /// Failed restore jobs grouped by the backend failure category.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub failed_jobs_by_reason: BTreeMap<String, u64>,
    /// Restore jobs that exceeded the runtime's deadline.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deadline_exceeded_jobs: Option<u64>,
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

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct RestoreFailureLabels {
    model_name: String,
    engine: u32,
    reason: String,
}

/// UMBP store connector telemetry. Mirrors `UMBPStorePromMetrics`.
#[derive(Clone)]
pub(super) struct UmbpMetrics {
    transfer_submitted_total: UmbpOperationCounterFamily,
    transfer_completed_total: UmbpOperationCounterFamily,
    transfer_failed_total: UmbpOperationCounterFamily,
    transfer_bytes_total: UmbpOperationCounterFamily,
    restore_failed_jobs: Family<RestoreFailureLabels, U64Counter>,
    restore_deadline_exceeded_jobs: Family<EngineLabels, U64Counter>,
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

        let restore_failed_jobs = Family::default();
        registry.register(
            "vllm:umbp_restore_failed_jobs",
            "Number of failed UMBP restore jobs by reason",
            restore_failed_jobs.clone(),
        );
        let restore_deadline_exceeded_jobs = Family::default();
        registry.register(
            "vllm:umbp_restore_deadline_exceeded_jobs",
            "Number of UMBP restore jobs that exceeded their deadline",
            restore_deadline_exceeded_jobs.clone(),
        );

        Self {
            transfer_submitted_total,
            transfer_completed_total,
            transfer_failed_total,
            transfer_bytes_total,
            restore_failed_jobs,
            restore_deadline_exceeded_jobs,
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
        }
        if let Some(load) = stats.0.get("load") {
            for (reason, &count) in &load.failed_jobs_by_reason {
                if count > 0 {
                    let failure_labels = RestoreFailureLabels {
                        model_name: labels.model_name.clone(),
                        engine: labels.engine,
                        reason: reason.clone(),
                    };
                    self.restore_failed_jobs.get_or_create(&failure_labels).inc_by(count);
                }
            }
            if let Some(count) = load.deadline_exceeded_jobs.filter(|&count| count > 0) {
                self.restore_deadline_exceeded_jobs.get_or_create(labels).inc_by(count);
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
                .filter(|line| line.starts_with("vllm:umbp_"))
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

    #[test]
    fn umbp_restore_metrics_count_load_jobs_with_reported_outcomes() {
        let metrics = Metrics::new();
        let handles = metrics.scheduler.resolve_handles("model", 1);
        let record = |payload| {
            let wire = rmp_serde::to_vec_named(&payload).unwrap();
            handles.kv_connector.record(&rmp_serde::from_slice(&wire).unwrap());
        };
        let series = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| line.starts_with("vllm:umbp_restore_"))
                .sorted()
                .join("\n")
        };
        let load = serde_json::json!({
            "submitted": 12, "completed": 0, "failed": 12, "num_bytes": 0,
            "failed_jobs_by_reason": {"backend_failure": 2, "backend_timeout": 1, "other": 0},
            "deadline_exceeded_jobs": 3
        });
        record(serde_json::json!({
            "store": load,
            "load": {
                "submitted": 0, "completed": 0, "failed": 0, "num_bytes": 0,
                "failed_jobs_by_reason": {"backend_failure": 0}, "deadline_exceeded_jobs": 0
            }
        }));
        expect![[""]].assert_eq(&series());

        record(serde_json::json!({"load": load}));
        record(serde_json::json!({"UMBPStoreConnector": {"load": load}}));
        expect![[r#"
            vllm:umbp_restore_deadline_exceeded_jobs_total{model_name="model",engine="1"} 6
            vllm:umbp_restore_failed_jobs_total{model_name="model",engine="1",reason="backend_failure"} 4
            vllm:umbp_restore_failed_jobs_total{model_name="model",engine="1",reason="backend_timeout"} 2"#]]
        .assert_eq(&series());
    }
}
