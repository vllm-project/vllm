// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! KV connector telemetry carried by `SchedulerStats`: one module per
//! connector, each holding its payload decoder, its Prometheus families and
//! their recording. Like Python, the configured connectors whose Python
//! metrics create their per-engine series at startup get them at startup;
//! the other series appear once their connector first reports.

use std::collections::BTreeMap;
use std::sync::Arc;

use prometheus_client::registry::Registry;
use rmpv::Value as OpaqueValue;
use serde::{Deserialize, Serialize};

use crate::buckets::BucketConfig;
use crate::{EngineLabels, SchedulerSeriesConfig};

mod hf3fs;
mod hisparse;
mod mooncake;
mod mooncake_store;
mod nixl;
mod offloading;
mod simple_cpu_offload;
mod umbp;

use hf3fs::Hf3fsMetrics;
pub use hf3fs::Hf3fsStats;
use hisparse::HiSparseMetrics;
pub use hisparse::HiSparseStats;
use mooncake::MooncakeTransferMetrics;
pub use mooncake::MooncakeTransferStats;
use mooncake_store::MooncakeStoreMetrics;
pub use mooncake_store::{MooncakeRecord, MooncakeStats};
use nixl::NixlMetrics;
pub use nixl::NixlStats;
use offloading::OffloadingMetrics;
pub use offloading::{OffloadingSample, OffloadingStats};
use simple_cpu_offload::SimpleCpuOffloadMetrics;
pub use simple_cpu_offload::{SimpleCpuOffloadData, SimpleCpuOffloadStats};
use umbp::UmbpMetrics;
pub use umbp::{UmbpOperationCounts, UmbpStats};

/// Telemetry emitted by a `MultiConnector` with a flat child payload map.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MultiConnectorStats {
    #[serde(rename = "NixlConnector")]
    pub nixl: Option<NixlStats>,
    #[serde(rename = "NixlPullConnector")]
    pub nixl_pull: Option<NixlStats>,
    #[serde(rename = "NixlPushConnector")]
    pub nixl_push: Option<NixlStats>,
    #[serde(rename = "MooncakeConnector")]
    pub mooncake_transfer: Option<MooncakeTransferStats>,
    #[serde(rename = "MooncakePullConnector")]
    pub mooncake_pull: Option<MooncakeTransferStats>,
    #[serde(rename = "MooncakeStoreConnector")]
    pub mooncake: Option<MooncakeStats>,
    #[serde(rename = "UMBPStoreConnector")]
    pub umbp: Option<UmbpStats>,
    #[serde(rename = "SimpleCPUOffloadConnector")]
    pub simple_cpu_offload: Option<SimpleCpuOffloadStats>,
    #[serde(rename = "OffloadingConnector")]
    pub offloading: Option<OffloadingStats>,
    #[serde(rename = "HiSparseConnector")]
    pub hisparse: Option<HiSparseStats>,
    #[serde(rename = "HF3FSKVConnector")]
    pub hf3fs: Option<Hf3fsStats>,
    /// Child connector payloads without a Rust telemetry implementation.
    #[serde(flatten)]
    pub other: BTreeMap<String, OpaqueValue>,
}

/// Connector-specific scheduler telemetry.
///
/// Variants are tried in order. `Multi` accepts any map, so every
/// connector payload with its own variant must come before it.
///
/// The typed payloads ignore unknown fields: Python adds counters to them
/// over time, and a strict decode would drop every metric of that
/// connector, and of its `MultiConnector` siblings, until Rust caught up.
/// The variants stay distinct through the fields each one requires.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum KvConnectorStats {
    Nixl(NixlStats),
    MooncakeTransfer(MooncakeTransferStats),
    Mooncake(MooncakeStats),
    Umbp(UmbpStats),
    SimpleCpuOffload(SimpleCpuOffloadStats),
    /// After `SimpleCpuOffload`, whose payloads share its envelope.
    Offloading(OffloadingStats),
    HiSparse(HiSparseStats),
    Hf3fs(Hf3fsStats),
    Multi(Box<MultiConnectorStats>),
    Other(BTreeMap<String, OpaqueValue>),
}

/// Prometheus families of every connector with a Rust telemetry
/// implementation.
#[derive(Clone)]
pub(super) struct KvConnectorMetrics {
    mooncake_store: MooncakeStoreMetrics,
    mooncake_transfer: MooncakeTransferMetrics,
    nixl: NixlMetrics,
    umbp: UmbpMetrics,
    simple_cpu_offload: SimpleCpuOffloadMetrics,
    offloading: OffloadingMetrics,
    hisparse: HiSparseMetrics,
    hf3fs: Hf3fsMetrics,
}

/// One engine's KV connector recording. The families stay unresolved, since
/// most connectors' series appear once they first report.
pub struct KvConnectorHandles {
    pub(super) metrics: KvConnectorMetrics,
    pub(super) labels: EngineLabels,
}

impl KvConnectorHandles {
    pub fn record(&self, stats: &KvConnectorStats) {
        self.metrics.record(&self.labels, stats);
    }
}

impl KvConnectorMetrics {
    pub(super) fn register(registry: &mut Registry, buckets: &Arc<BucketConfig>) -> Self {
        Self {
            mooncake_store: MooncakeStoreMetrics::register(registry),
            mooncake_transfer: MooncakeTransferMetrics::register(registry),
            nixl: NixlMetrics::register(registry),
            umbp: UmbpMetrics::register(registry),
            simple_cpu_offload: SimpleCpuOffloadMetrics::register(registry),
            offloading: OffloadingMetrics::register(registry),
            hisparse: HiSparseMetrics::register(registry, buckets),
            hf3fs: Hf3fsMetrics::register(registry),
        }
    }

    /// Create the per-engine series that Python's metrics of the configured
    /// connectors create at startup. Recording an empty payload creates every
    /// series of these connectors at zero.
    pub(super) fn create_series(&self, labels: &EngineLabels, config: SchedulerSeriesConfig<'_>) {
        for connector in config.kv_connectors {
            match connector.as_str() {
                "NixlConnector" | "NixlPullConnector" | "NixlPushConnector" => {
                    self.nixl.record(labels, &NixlStats::default())
                }
                "MooncakeConnector" | "MooncakePullConnector" => {
                    self.mooncake_transfer.record(labels, &MooncakeTransferStats::default())
                }
                "OffloadingConnector" => self.offloading.create_series(labels),
                "HF3FSKVConnector" => self.hf3fs.record(labels, &Hf3fsStats::default()),
                _ => {}
            }
        }
    }

    /// Record one connector payload. A bare connector reports its own flat
    /// payload; MultiConnector reports connector class name -> flat child
    /// payload.
    fn record(&self, labels: &EngineLabels, stats: &KvConnectorStats) {
        match stats {
            KvConnectorStats::Nixl(stats) => self.nixl.record(labels, stats),
            KvConnectorStats::MooncakeTransfer(stats) => {
                self.mooncake_transfer.record(labels, stats)
            }
            KvConnectorStats::Mooncake(stats) => self.mooncake_store.record(labels, stats),
            KvConnectorStats::Umbp(stats) => self.umbp.record(labels, stats),
            KvConnectorStats::SimpleCpuOffload(stats) => {
                self.simple_cpu_offload.record(labels, stats)
            }
            KvConnectorStats::Offloading(stats) => self.offloading.record(labels, stats),
            KvConnectorStats::HiSparse(stats) => self.hisparse.record(labels, stats),
            KvConnectorStats::Hf3fs(stats) => self.hf3fs.record(labels, stats),
            KvConnectorStats::Multi(stats) => self.record_multi(labels, stats),
            KvConnectorStats::Other(_) => {}
        }
    }

    fn record_multi(&self, labels: &EngineLabels, stats: &MultiConnectorStats) {
        for nixl in [&stats.nixl, &stats.nixl_pull, &stats.nixl_push].into_iter().flatten() {
            self.nixl.record(labels, nixl);
        }
        for mooncake_transfer in
            [&stats.mooncake_transfer, &stats.mooncake_pull].into_iter().flatten()
        {
            self.mooncake_transfer.record(labels, mooncake_transfer);
        }
        if let Some(mooncake) = &stats.mooncake {
            self.mooncake_store.record(labels, mooncake);
        }
        if let Some(umbp) = &stats.umbp {
            self.umbp.record(labels, umbp);
        }
        if let Some(simple_cpu_offload) = &stats.simple_cpu_offload {
            self.simple_cpu_offload.record(labels, simple_cpu_offload);
        }
        if let Some(offloading) = &stats.offloading {
            self.offloading.record(labels, offloading);
        }
        if let Some(hisparse) = &stats.hisparse {
            self.hisparse.record(labels, hisparse);
        }
        if let Some(hf3fs) = &stats.hf3fs {
            self.hf3fs.record(labels, hf3fs);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::collections::BTreeMap;

    use expect_test::expect;
    use itertools::Itertools as _;

    use super::{
        KvConnectorStats, MooncakeRecord, MooncakeStats, MooncakeTransferStats,
        MultiConnectorStats, NixlStats,
    };
    use crate::{Metrics, SchedulerSeriesConfig};

    #[test]
    fn mooncake_stats_keep_unknown_operations_and_statuses() {
        let decode = |payload: serde_json::Value| -> KvConnectorStats {
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&payload).unwrap()).unwrap()
        };
        let record = |status: &str| {
            serde_json::json!({
                "duration_seconds": 0.5, "num_keys": 4, "num_bytes": 0, "status": status,
                "num_failed_keys": 1
            })
        };
        let nixl = serde_json::json!({
            "transfer_duration": [0.5], "post_duration": [0.1], "bytes_transferred": [4096],
            "num_descriptors": [2], "num_failed_transfers": [], "num_failed_notifications": [],
            "num_kv_expired_reqs": [], "num_future_counter": [1]
        });
        // Names no Rust code mentions, next to the `load_get` and `ok` of today.
        let store = serde_json::json!({
            "load_get": [record("ok")],
            "future_operation": [record("future_status")],
        });

        let KvConnectorStats::Mooncake(stats) = decode(store.clone()) else {
            panic!("expected Mooncake store stats");
        };
        assert_eq!(
            stats.0.keys().collect::<Vec<_>>(),
            ["future_operation", "load_get"]
        );
        assert_eq!(stats.0["future_operation"][0].status, "future_status");
        assert_matches!(
            decode(serde_json::json!({"NixlConnector": nixl, "MooncakeStoreConnector": store})),
            KvConnectorStats::Multi(stats) if stats.nixl.is_some()
                && stats.mooncake.as_ref().is_some_and(|m| m.0.len() == 2)
        );
    }

    #[test]
    fn kv_connector_stats_ignore_unknown_fields() {
        let decode = |payload: serde_json::Value| -> KvConnectorStats {
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&payload).unwrap()).unwrap()
        };
        let nixl = serde_json::json!({
            "transfer_duration": [0.5], "post_duration": [0.1], "bytes_transferred": [4096],
            "num_descriptors": [2], "num_failed_transfers": [], "num_failed_notifications": [],
            "num_kv_expired_reqs": [], "num_future_counter": [1]
        });
        let mooncake_transfer = serde_json::json!({
            "transfer_duration": [0.5], "bytes_transferred": [4096], "num_descriptors": [2],
            "num_failed_transfers": [1], "num_failed_recvs": [], "num_kv_expired_reqs": [],
            "num_future_counter": [1]
        });

        assert_matches!(
            decode(nixl.clone()),
            KvConnectorStats::Nixl(stats)
                if stats.bytes_transferred == [4096] && stats.prepare_duration.is_empty()
        );
        assert_matches!(
            decode(mooncake_transfer.clone()),
            KvConnectorStats::MooncakeTransfer(stats) if stats.num_failed_transfers == [1]
        );
        let umbp = serde_json::json!({
            "load": {"submitted": 2, "completed": 1, "failed": 1, "num_bytes": 4096,
                     "future_counter": 1},
            "future_operation": {"submitted": 1, "completed": 1, "failed": 0, "num_bytes": 0}
        });
        assert_matches!(
            decode(umbp.clone()),
            KvConnectorStats::Umbp(stats)
                if stats.0["load"].num_bytes == 4096
                    && stats.0.contains_key("future_operation")
        );
        // A newer child payload must not drop its siblings.
        assert_matches!(
            decode(serde_json::json!({
                "NixlConnector": nixl,
                "MooncakeConnector": mooncake_transfer,
                "UMBPStoreConnector": umbp,
            })),
            KvConnectorStats::Multi(stats)
                if stats.nixl.is_some() && stats.mooncake_transfer.is_some()
                    && stats.umbp.is_some()
        );
    }

    fn nixl_stats() -> NixlStats {
        NixlStats {
            prepare_duration: vec![0.0001],
            transfer_duration: vec![0.01, 0.02],
            post_duration: vec![0.001, 0.002],
            bytes_transferred: vec![4096, 8192],
            num_descriptors: vec![2, 4],
            num_failed_transfers: vec![],
            num_failed_notifications: vec![1],
            num_failed_handshakes: vec![1],
            num_kv_expired_reqs: vec![1],
            num_notifications_after_expiry: vec![2],
            num_declined_expired_reads: vec![1, 1],
        }
    }

    fn mooncake_stats() -> MooncakeStats {
        MooncakeStats(BTreeMap::from([(
            "load_get".to_owned(),
            vec![MooncakeRecord {
                duration_seconds: 0.05,
                num_keys: 3,
                num_bytes: 1024,
                status: "ok".to_owned(),
                num_failed_keys: 0,
            }],
        )]))
    }

    /// Without a configured connector, no NIXL or Mooncake series appear
    /// before a connector first reports, and then only the reporting
    /// connector's.
    #[test]
    fn kv_connector_series_appear_on_first_report() {
        let metrics = Metrics::new();
        let handles = metrics.scheduler.resolve_handles("model", 0, Default::default());
        let connector_series = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| {
                    (line.starts_with("vllm:nixl_") || line.starts_with("vllm:mooncake_"))
                        && !line.contains("_bucket{")
                })
                .sorted()
                .join("\n")
        };

        expect![[""]].assert_eq(&connector_series());

        let stats = KvConnectorStats::Nixl(nixl_stats());
        handles.kv_connector.record(&stats);

        expect![[r#"
            vllm:nixl_bytes_transferred_count{model_name="model",engine="0"} 2
            vllm:nixl_bytes_transferred_sum{model_name="model",engine="0"} 12288.0
            vllm:nixl_num_declined_expired_reads_total{model_name="model",engine="0"} 2
            vllm:nixl_num_descriptors_count{model_name="model",engine="0"} 2
            vllm:nixl_num_descriptors_sum{model_name="model",engine="0"} 6.0
            vllm:nixl_num_failed_notifications_total{model_name="model",engine="0"} 1
            vllm:nixl_num_failed_transfers_total{model_name="model",engine="0"} 2
            vllm:nixl_num_kv_expired_reqs_total{model_name="model",engine="0"} 1
            vllm:nixl_num_notifications_after_expiry_total{model_name="model",engine="0"} 2
            vllm:nixl_post_time_seconds_count{model_name="model",engine="0"} 2
            vllm:nixl_post_time_seconds_sum{model_name="model",engine="0"} 0.003
            vllm:nixl_prepare_time_seconds_count{model_name="model",engine="0"} 1
            vllm:nixl_prepare_time_seconds_sum{model_name="model",engine="0"} 0.0001
            vllm:nixl_xfer_time_seconds_count{model_name="model",engine="0"} 2
            vllm:nixl_xfer_time_seconds_sum{model_name="model",engine="0"} 0.03"#]]
        .assert_eq(&connector_series());
    }

    #[test]
    fn multi_connector_umbp_series_appear_only_for_reported_operations() {
        let metrics = Metrics::new();
        let config = SchedulerSeriesConfig {
            kv_connectors: &["UMBPStoreConnector".into(), "NixlConnector".into()],
            ..Default::default()
        };
        let handles = metrics.scheduler.resolve_handles("model", 1, config);
        let umbp_series = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| line.starts_with("vllm:umbp_transfer_"))
                .sorted()
                .join("\n")
        };
        let record = |payload: serde_json::Value| {
            let bytes = rmp_serde::to_vec_named(&payload).unwrap();
            handles.kv_connector.record(&rmp_serde::from_slice(&bytes).unwrap());
        };

        expect![[""]].assert_eq(&umbp_series());
        record(serde_json::json!({"NixlConnector": nixl_stats()}));
        expect![[""]].assert_eq(&umbp_series());

        record(serde_json::json!({
            "NixlConnector": nixl_stats(),
            "UMBPStoreConnector": {
                "load": {"submitted": 2, "completed": 1, "failed": 0, "num_bytes": 4096}
            }
        }));
        expect![[r#"
            vllm:umbp_transfer_bytes_total{model_name="model",engine="1",operation="load"} 4096
            vllm:umbp_transfer_completed_total{model_name="model",engine="1",operation="load"} 1
            vllm:umbp_transfer_failed_total{model_name="model",engine="1",operation="load"} 0
            vllm:umbp_transfer_submitted_total{model_name="model",engine="1",operation="load"} 2"#]]
        .assert_eq(&umbp_series());
    }

    /// The configured connectors' series that Python creates at construction
    /// exist at zero from startup: every NIXL and Mooncake transfer series and
    /// the deprecated `transfer_type` offload series. Series Python creates on
    /// first report (Mooncake store, the other offload families) do not.
    #[test]
    fn configured_kv_connector_series_are_created_at_startup() {
        let metrics = Metrics::new();
        let kv_connectors = [
            "NixlConnector",
            "MooncakeConnector",
            "MooncakeStoreConnector",
            "OffloadingConnector",
        ]
        .map(str::to_owned);
        metrics.scheduler.resolve_handles(
            "model",
            0,
            SchedulerSeriesConfig {
                kv_connectors: &kv_connectors,
                kv_cache_metrics: false,
            },
        );
        let connector_series = metrics
            .render()
            .unwrap()
            .lines()
            .filter(|line| {
                ["vllm:nixl_", "vllm:mooncake_", "vllm:kv_offload_"]
                    .iter()
                    .any(|prefix| line.starts_with(prefix))
                    && !line.contains("_bucket{")
            })
            .sorted()
            .join("\n");

        expect![[r#"
            vllm:kv_offload_size_count{model_name="model",engine="0",transfer_type="CPU_to_GPU"} 0
            vllm:kv_offload_size_count{model_name="model",engine="0",transfer_type="GPU_to_CPU"} 0
            vllm:kv_offload_size_sum{model_name="model",engine="0",transfer_type="CPU_to_GPU"} 0.0
            vllm:kv_offload_size_sum{model_name="model",engine="0",transfer_type="GPU_to_CPU"} 0.0
            vllm:kv_offload_total_bytes_total{model_name="model",engine="0",transfer_type="CPU_to_GPU"} 0.0
            vllm:kv_offload_total_bytes_total{model_name="model",engine="0",transfer_type="GPU_to_CPU"} 0.0
            vllm:kv_offload_total_time_total{model_name="model",engine="0",transfer_type="CPU_to_GPU"} 0.0
            vllm:kv_offload_total_time_total{model_name="model",engine="0",transfer_type="GPU_to_CPU"} 0.0
            vllm:mooncake_bytes_transferred_count{model_name="model",engine="0"} 0
            vllm:mooncake_bytes_transferred_sum{model_name="model",engine="0"} 0.0
            vllm:mooncake_num_descriptors_count{model_name="model",engine="0"} 0
            vllm:mooncake_num_descriptors_sum{model_name="model",engine="0"} 0.0
            vllm:mooncake_num_failed_recvs_total{model_name="model",engine="0"} 0
            vllm:mooncake_num_failed_transfers_total{model_name="model",engine="0"} 0
            vllm:mooncake_num_kv_expired_reqs_total{model_name="model",engine="0"} 0
            vllm:mooncake_xfer_time_seconds_count{model_name="model",engine="0"} 0
            vllm:mooncake_xfer_time_seconds_sum{model_name="model",engine="0"} 0.0
            vllm:nixl_bytes_transferred_count{model_name="model",engine="0"} 0
            vllm:nixl_bytes_transferred_sum{model_name="model",engine="0"} 0.0
            vllm:nixl_num_declined_expired_reads_total{model_name="model",engine="0"} 0
            vllm:nixl_num_descriptors_count{model_name="model",engine="0"} 0
            vllm:nixl_num_descriptors_sum{model_name="model",engine="0"} 0.0
            vllm:nixl_num_failed_notifications_total{model_name="model",engine="0"} 0
            vllm:nixl_num_failed_transfers_total{model_name="model",engine="0"} 0
            vllm:nixl_num_kv_expired_reqs_total{model_name="model",engine="0"} 0
            vllm:nixl_num_notifications_after_expiry_total{model_name="model",engine="0"} 0
            vllm:nixl_post_time_seconds_count{model_name="model",engine="0"} 0
            vllm:nixl_post_time_seconds_sum{model_name="model",engine="0"} 0.0
            vllm:nixl_prepare_time_seconds_count{model_name="model",engine="0"} 0
            vllm:nixl_prepare_time_seconds_sum{model_name="model",engine="0"} 0.0
            vllm:nixl_xfer_time_seconds_count{model_name="model",engine="0"} 0
            vllm:nixl_xfer_time_seconds_sum{model_name="model",engine="0"} 0.0"#]]
        .assert_eq(&connector_series);
    }

    /// `MooncakePullConnector` reports the same payload as `MooncakeConnector`
    /// into the same families: its series exist from startup when it is
    /// configured, and a MultiConnector child payload under its class name is
    /// recorded.
    #[test]
    fn mooncake_pull_connector_feeds_mooncake_transfer_metrics() {
        let metrics = Metrics::new();
        let kv_connectors = ["MooncakePullConnector".to_owned()];
        let handles = metrics.scheduler.resolve_handles(
            "model",
            0,
            SchedulerSeriesConfig {
                kv_connectors: &kv_connectors,
                kv_cache_metrics: false,
            },
        );
        let failed_recvs = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| line.starts_with("vllm:mooncake_num_failed_recvs_total"))
                .join("\n")
        };
        expect![[r#"vllm:mooncake_num_failed_recvs_total{model_name="model",engine="0"} 0"#]]
            .assert_eq(&failed_recvs());

        let payload = serde_json::json!({
            "MooncakePullConnector": {
                "transfer_duration": [0.5], "bytes_transferred": [4096], "num_descriptors": [2],
                "num_failed_transfers": [], "num_failed_recvs": [1, 1], "num_kv_expired_reqs": []
            },
        });
        let stats: KvConnectorStats =
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&payload).unwrap()).unwrap();
        handles.kv_connector.record(&stats);

        expect![[r#"vllm:mooncake_num_failed_recvs_total{model_name="model",engine="0"} 2"#]]
            .assert_eq(&failed_recvs());
    }

    /// Records one MultiConnector payload into Mooncake and NIXL metrics.
    #[test]
    fn kv_connector_stats_are_recorded_into_mooncake_and_nixl_metrics() {
        let metrics = Metrics::new();
        let handles = metrics.scheduler.resolve_handles("model", 0, Default::default());

        let stats = KvConnectorStats::Multi(Box::new(MultiConnectorStats {
            nixl: Some(nixl_stats()),
            mooncake_transfer: Some(MooncakeTransferStats {
                transfer_duration: vec![0.03],
                bytes_transferred: vec![2048],
                num_descriptors: vec![1],
                num_failed_recvs: vec![1],
                ..Default::default()
            }),
            mooncake: Some(mooncake_stats()),
            ..Default::default()
        }));

        handles.kv_connector.record(&stats);

        let rendered = metrics.render().unwrap();
        assert!(rendered.contains(
            "vllm:mooncake_store_operation_total{model_name=\"model\",engine=\"0\",\
             operation=\"load_get\",status=\"ok\"} 1"
        ));
        assert!(rendered.contains(
            "vllm:mooncake_store_operation_keys_total{model_name=\"model\",engine=\"0\",\
             operation=\"load_get\",status=\"ok\"} 3"
        ));
        assert!(rendered.contains(
            "vllm:mooncake_store_operation_bytes_total{model_name=\"model\",engine=\"0\",\
             operation=\"load_get\",status=\"ok\"} 1024"
        ));
        assert!(
            rendered.contains(
                "vllm:nixl_num_kv_expired_reqs_total{model_name=\"model\",engine=\"0\"} 1"
            )
        );
        assert!(
            rendered.contains(
                "vllm:nixl_num_failed_transfers_total{model_name=\"model\",engine=\"0\"} 2"
            )
        );
        assert!(rendered.contains(
            "vllm:nixl_num_notifications_after_expiry_total{model_name=\"model\",engine=\"0\"} 2"
        ));
        assert!(
            rendered
                .contains("vllm:nixl_xfer_time_seconds_count{model_name=\"model\",engine=\"0\"} 2")
        );
        assert!(rendered.contains(
            "vllm:mooncake_xfer_time_seconds_count{model_name=\"model\",engine=\"0\"} 1"
        ));
        assert!(
            rendered.contains(
                "vllm:mooncake_num_failed_recvs_total{model_name=\"model\",engine=\"0\"} 1"
            )
        );
    }
}
