// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};

use crate::{EngineLabels, Histogram, HistogramFamily, U64Counter};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Hf3fsStats {
    pub save_duration: Vec<f64>,
    pub load_duration: Vec<f64>,
    pub num_failed_save: u64,
    pub num_failed_load: u64,
}

const DURATION_BUCKETS: [f64; 13] = [
    0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 5.0,
];

fn duration_histogram() -> Histogram {
    Histogram::new(DURATION_BUCKETS.iter().copied())
}

#[derive(Clone)]
pub(super) struct Hf3fsMetrics {
    save_duration_seconds: HistogramFamily,
    load_duration_seconds: HistogramFamily,
    num_failed_save: Family<EngineLabels, U64Counter>,
    num_failed_load: Family<EngineLabels, U64Counter>,
}

impl Hf3fsMetrics {
    pub(super) fn register(registry: &mut Registry) -> Self {
        let save_duration_seconds =
            Family::new_with_constructor(duration_histogram as fn() -> Histogram);
        registry.register(
            "vllm:hf3fs_save_duration_seconds",
            "Histogram of save duration for HF3FSKVConnector.",
            save_duration_seconds.clone(),
        );

        let load_duration_seconds =
            Family::new_with_constructor(duration_histogram as fn() -> Histogram);
        registry.register(
            "vllm:hf3fs_load_duration_seconds",
            "Histogram of load duration for HF3FSKVConnector.",
            load_duration_seconds.clone(),
        );

        let num_failed_save = Family::default();
        registry.register(
            "vllm:hf3fs_num_failed_save",
            "Number of failed HF3FS KV save.",
            num_failed_save.clone(),
        );

        let num_failed_load = Family::default();
        registry.register(
            "vllm:hf3fs_num_failed_load",
            "Number of failed HF3FS KV load.",
            num_failed_load.clone(),
        );

        Self {
            save_duration_seconds,
            load_duration_seconds,
            num_failed_save,
            num_failed_load,
        }
    }

    pub(super) fn record(&self, labels: &EngineLabels, stats: &Hf3fsStats) {
        let save_duration_seconds = self.save_duration_seconds.get_or_create(labels);
        for value in &stats.save_duration {
            save_duration_seconds.observe(*value);
        }
        let load_duration_seconds = self.load_duration_seconds.get_or_create(labels);
        for value in &stats.load_duration {
            load_duration_seconds.observe(*value);
        }
        self.num_failed_save.get_or_create(labels).inc_by(stats.num_failed_save);
        self.num_failed_load.get_or_create(labels).inc_by(stats.num_failed_load);
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use expect_test::expect;
    use itertools::Itertools as _;

    use crate::{KvConnectorStats, Metrics, SchedulerSeriesConfig};

    #[test]
    fn hf3fs_stats_are_recorded_into_hf3fs_metrics() {
        let metrics = Metrics::new();
        let kv_connectors = ["HF3FSKVConnector".to_owned()];
        let handles = metrics.scheduler.resolve_handles(
            "model",
            0,
            SchedulerSeriesConfig {
                kv_connectors: &kv_connectors,
                ..Default::default()
            },
        );
        let hf3fs_series = || {
            metrics
                .render()
                .unwrap()
                .lines()
                .filter(|line| line.starts_with("vllm:hf3fs_") && !line.contains("_bucket{"))
                .sorted()
                .join("\n")
        };
        let decode = |payload: serde_json::Value| -> KvConnectorStats {
            rmp_serde::from_slice(&rmp_serde::to_vec_named(&payload).unwrap()).unwrap()
        };

        expect![[r#"
            vllm:hf3fs_load_duration_seconds_count{model_name="model",engine="0"} 0
            vllm:hf3fs_load_duration_seconds_sum{model_name="model",engine="0"} 0.0
            vllm:hf3fs_num_failed_load_total{model_name="model",engine="0"} 0
            vllm:hf3fs_num_failed_save_total{model_name="model",engine="0"} 0
            vllm:hf3fs_save_duration_seconds_count{model_name="model",engine="0"} 0
            vllm:hf3fs_save_duration_seconds_sum{model_name="model",engine="0"} 0.0"#]]
        .assert_eq(&hf3fs_series());

        let stats = decode(serde_json::json!({
            "save_duration": [0.25, 0.5], "load_duration": [0.125], "num_failed_save": 1,
            "num_failed_load": 0, "num_transfer_task": 4
        }));
        assert_matches!(stats, KvConnectorStats::Hf3fs(_));
        handles.kv_connector.record(&stats);

        expect![[r#"
            vllm:hf3fs_load_duration_seconds_count{model_name="model",engine="0"} 1
            vllm:hf3fs_load_duration_seconds_sum{model_name="model",engine="0"} 0.125
            vllm:hf3fs_num_failed_load_total{model_name="model",engine="0"} 0
            vllm:hf3fs_num_failed_save_total{model_name="model",engine="0"} 1
            vllm:hf3fs_save_duration_seconds_count{model_name="model",engine="0"} 2
            vllm:hf3fs_save_duration_seconds_sum{model_name="model",engine="0"} 0.75"#]]
        .assert_eq(&hf3fs_series());

        let stats = decode(serde_json::json!({"HF3FSKVConnector": {
            "save_duration": [], "load_duration": [0.25], "num_failed_save": 0,
            "num_failed_load": 2, "num_transfer_task": 1
        }}));
        assert_matches!(&stats, KvConnectorStats::Multi(stats) if stats.hf3fs.is_some());
        handles.kv_connector.record(&stats);

        expect![[r#"
            vllm:hf3fs_load_duration_seconds_count{model_name="model",engine="0"} 2
            vllm:hf3fs_load_duration_seconds_sum{model_name="model",engine="0"} 0.375
            vllm:hf3fs_num_failed_load_total{model_name="model",engine="0"} 2
            vllm:hf3fs_num_failed_save_total{model_name="model",engine="0"} 1
            vllm:hf3fs_save_duration_seconds_count{model_name="model",engine="0"} 2
            vllm:hf3fs_save_duration_seconds_sum{model_name="model",engine="0"} 0.75"#]]
        .assert_eq(&hf3fs_series());
    }
}
