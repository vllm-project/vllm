// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;

use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};

use crate::{EngineLabels, F64Counter, U64Counter};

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
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct RpcTiming {
    calls: u64,
    wall_ns: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct LookupTiming {
    calls: u64,
    wall_ns: u64,
    cpu_ns: u64,
    rpcs: BTreeMap<String, RpcTiming>,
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
pub struct UmbpStats {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    lookup_timing: BTreeMap<String, LookupTiming>,
    /// Transfers retain their original top-level operation keys.
    #[serde(flatten)]
    pub transfers: BTreeMap<String, UmbpOperationCounts>,
}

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
struct LookupLabels {
    model_name: String,
    engine: u32,
    mode: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct RpcLabels {
    #[prometheus(flatten)]
    lookup: LookupLabels,
    rank: String,
}

/// UMBP store connector telemetry. Mirrors `UMBPStorePromMetrics`.
#[derive(Clone)]
pub(super) struct UmbpMetrics {
    transfer_submitted_total: UmbpOperationCounterFamily,
    transfer_completed_total: UmbpOperationCounterFamily,
    transfer_failed_total: UmbpOperationCounterFamily,
    transfer_bytes_total: UmbpOperationCounterFamily,
    lookup_calls: Family<LookupLabels, U64Counter>,
    lookup_seconds: Family<LookupLabels, F64Counter>,
    lookup_cpu_seconds: Family<LookupLabels, F64Counter>,
    rpc_calls: Family<RpcLabels, U64Counter>,
    rpc_seconds: Family<RpcLabels, F64Counter>,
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

        let lookup_calls = Family::default();
        registry.register(
            "vllm:umbp_lookup_calls",
            "UMBP prefix lookup attempts that have returned",
            lookup_calls.clone(),
        );
        let lookup_seconds = Family::default();
        registry.register(
            "vllm:umbp_lookup_seconds",
            "UMBP prefix lookup wall time excluding executor queueing",
            lookup_seconds.clone(),
        );
        let lookup_cpu_seconds = Family::default();
        registry.register(
            "vllm:umbp_lookup_cpu_seconds",
            "Calling thread CPU time in UMBP prefix lookups",
            lookup_cpu_seconds.clone(),
        );
        let rpc_calls = Family::default();
        registry.register(
            "vllm:umbp_lookup_rpc_calls",
            "Embedded UMBP prefix lookup RPC attempts per rank",
            rpc_calls.clone(),
        );
        let rpc_seconds = Family::default();
        registry.register(
            "vllm:umbp_lookup_rpc_seconds",
            "Wall time in embedded UMBP prefix lookup RPCs per rank",
            rpc_seconds.clone(),
        );
        Self {
            transfer_submitted_total,
            transfer_completed_total,
            transfer_failed_total,
            transfer_bytes_total,
            lookup_calls,
            lookup_seconds,
            lookup_cpu_seconds,
            rpc_calls,
            rpc_seconds,
        }
    }

    pub(super) fn record(&self, labels: &EngineLabels, stats: &UmbpStats) {
        for (mode, timing) in &stats.lookup_timing {
            let lookup = LookupLabels {
                model_name: labels.model_name.clone(),
                engine: labels.engine,
                mode: mode.clone(),
            };
            self.lookup_calls.get_or_create(&lookup).inc_by(timing.calls);
            self.lookup_seconds.get_or_create(&lookup).inc_by(timing.wall_ns as f64 / 1e9);
            self.lookup_cpu_seconds
                .get_or_create(&lookup)
                .inc_by(timing.cpu_ns as f64 / 1e9);
            for (rank, rpc) in &timing.rpcs {
                let labels = RpcLabels {
                    lookup: lookup.clone(),
                    rank: rank.clone(),
                };
                self.rpc_calls.get_or_create(&labels).inc_by(rpc.calls);
                self.rpc_seconds.get_or_create(&labels).inc_by(rpc.wall_ns as f64 / 1e9);
            }
        }
        for (operation, counts) in &stats.transfers {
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
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use itertools::Itertools as _;

    use crate::{KvConnectorStats, Metrics};

    #[test]
    fn lookup_costs_survive_bare_and_multi_connector_snapshots() {
        let metrics = Metrics::new();
        let handles = metrics.scheduler.resolve_handles("model", 1, Default::default());
        let series = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| line.starts_with("vllm:umbp_"))
                .sorted()
                .join("\n")
        };
        assert!(series().is_empty());
        let lookup = serde_json::json!({"lookup_timing": {"sync": {
            "calls": 1, "wall_ns": 250000000, "cpu_ns": 125000000,
            "rpcs": {"tp0:pcp0:dcp0:pp0": {"calls": 1, "wall_ns": 125000000}}
        }}});
        let bare: KvConnectorStats = serde_json::from_value(lookup.clone()).unwrap();
        handles.kv_connector.record(&bare);
        assert!(series().contains("mode=\"sync\"} 0.25"));
        let multi = serde_json::json!({"UMBPStoreConnector": lookup, "Other": {}});
        let wire = rmp_serde::to_vec_named(&multi).unwrap();
        handles.kv_connector.record(&rmp_serde::from_slice(&wire).unwrap());
        expect![[r#"
            vllm:umbp_lookup_calls_total{model_name="model",engine="1",mode="sync"} 2
            vllm:umbp_lookup_cpu_seconds_total{model_name="model",engine="1",mode="sync"} 0.25
            vllm:umbp_lookup_rpc_calls_total{model_name="model",engine="1",mode="sync",rank="tp0:pcp0:dcp0:pp0"} 2
            vllm:umbp_lookup_rpc_seconds_total{model_name="model",engine="1",mode="sync",rank="tp0:pcp0:dcp0:pp0"} 0.25
            vllm:umbp_lookup_seconds_total{model_name="model",engine="1",mode="sync"} 0.5"#]]
        .assert_eq(&series());
    }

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
}
