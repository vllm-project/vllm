// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Per-step CUDA graph runtime mode, token and padding metrics.

use std::sync::Arc;

use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::metrics::family::Family;
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};

use crate::buckets::{BucketConfig, BucketFamily, FamilyHistogram};
use crate::{EngineLabels, HistogramMetric, U64Counter};

/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/0017e990a1307a05fdaa2b2e2e9d976c7d5f2bfd/vllm/compilation/cuda_graph.py#L31-L38>
///
/// `num_padded_tokens` is not read.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CudagraphStats {
    /// Tokens the target model ran in the step, before padding.
    pub num_unpadded_tokens: u64,
    /// Padding tokens added to fit a captured size or align DP ranks.
    pub num_paddings: u64,
    pub runtime_mode: CudagraphRuntimeMode,
    /// No prefill rows, apart from one-token prefills that run as decodes.
    pub is_decode: bool,
}

/// The CUDA graph mode a step ran with. Configured modes such as
/// `FULL_AND_PIECEWISE` resolve to one of these per step.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum CudagraphRuntimeMode {
    Full,
    Piecewise,
    #[default]
    None,
    /// A mode this frontend does not know yet; not recorded.
    #[serde(untagged)]
    Other(String),
}

impl CudagraphRuntimeMode {
    const KNOWN: [(Self, &'static str); 3] = [
        (Self::Full, "FULL"),
        (Self::Piecewise, "PIECEWISE"),
        (Self::None, "NONE"),
    ];
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct CudagraphLabels {
    pub model_name: String,
    pub engine: u32,
    pub runtime_mode: &'static str,
    pub batch: &'static str,
}

/// Per-step CUDA graph families.
pub struct CudagraphMetrics {
    pub step_tokens: Family<CudagraphLabels, HistogramMetric, FamilyHistogram>,
    pub padding_tokens: Family<CudagraphLabels, U64Counter>,
}

impl CudagraphMetrics {
    pub(super) fn register(registry: &mut Registry, buckets: &Arc<BucketConfig>) -> Self {
        let step_tokens = Family::new_with_constructor(FamilyHistogram::new(
            BucketFamily::IterationTokens,
            buckets,
        ));
        registry.register(
            "vllm:cudagraph_step_tokens",
            "Histogram of tokens per target-model forward before padding, spec decode tokens included, by CUDA graph runtime mode and batch kind (decode or prefill).",
            step_tokens.clone(),
        );

        let padding_tokens = Family::default();
        registry.register(
            "vllm:cudagraph_padding_tokens",
            "Number of padding tokens added to target-model forwards, to fit CUDA graph sizes or align DP ranks, by runtime mode and batch kind.",
            padding_tokens.clone(),
        );

        Self {
            step_tokens,
            padding_tokens,
        }
    }

    /// Create the series of every runtime mode and batch kind, as Python does
    /// at startup.
    pub(super) fn resolve(&self, labels: &EngineLabels) -> CudagraphHandles {
        let mut series = Vec::with_capacity(2 * CudagraphRuntimeMode::KNOWN.len());
        for (runtime_mode, label) in CudagraphRuntimeMode::KNOWN {
            for (is_decode, batch) in [(true, "decode"), (false, "prefill")] {
                let labels = CudagraphLabels {
                    model_name: labels.model_name.clone(),
                    engine: labels.engine,
                    runtime_mode: label,
                    batch,
                };
                series.push(CudagraphSeries {
                    runtime_mode: runtime_mode.clone(),
                    is_decode,
                    step_tokens: self.step_tokens.get_or_create_owned(&labels),
                    padding_tokens: self.padding_tokens.get_or_create_owned(&labels),
                });
            }
        }
        CudagraphHandles { series }
    }
}

struct CudagraphSeries {
    runtime_mode: CudagraphRuntimeMode,
    is_decode: bool,
    step_tokens: HistogramMetric,
    padding_tokens: U64Counter,
}

pub struct CudagraphHandles {
    series: Vec<CudagraphSeries>,
}

impl CudagraphHandles {
    pub fn record(&self, stats: &CudagraphStats) {
        if let Some(series) = self
            .series
            .iter()
            .find(|s| s.runtime_mode == stats.runtime_mode && s.is_decode == stats.is_decode)
        {
            series.step_tokens.observe(stats.num_unpadded_tokens as f64);
            series.padding_tokens.inc_by(stats.num_paddings);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{CudagraphRuntimeMode, CudagraphStats};
    use crate::{Metrics, SchedulerSeriesConfig};

    #[test]
    fn cudagraph_steps_are_labeled_by_mode_and_batch() {
        let metrics = Metrics::new();
        let handles =
            metrics.scheduler.resolve_handles("model", 0, SchedulerSeriesConfig::default());
        for (num_unpadded_tokens, num_paddings, runtime_mode, is_decode) in [
            (30, 2, "FULL", true),
            (3000, 0, "NONE", false),
            (7, 1, "NEW_MODE", true),
        ] {
            let encoded = rmp_serde::to_vec_named(&json!({
                "num_unpadded_tokens": num_unpadded_tokens,
                "num_padded_tokens": num_unpadded_tokens + num_paddings,
                "num_paddings": num_paddings,
                "runtime_mode": runtime_mode,
                "is_decode": is_decode,
            }))
            .unwrap();
            let stats: CudagraphStats = rmp_serde::from_slice(&encoded).unwrap();
            if runtime_mode == "NEW_MODE" {
                assert_eq!(
                    stats.runtime_mode,
                    CudagraphRuntimeMode::Other(runtime_mode.into())
                );
            }
            handles.cudagraph.record(&stats);
        }

        let rendered = metrics.render().unwrap();
        for line in [
            r#"vllm:cudagraph_step_tokens_count{model_name="model",engine="0",runtime_mode="FULL",batch="decode"} 1"#,
            r#"vllm:cudagraph_step_tokens_sum{model_name="model",engine="0",runtime_mode="NONE",batch="prefill"} 3000.0"#,
            r#"vllm:cudagraph_padding_tokens_total{model_name="model",engine="0",runtime_mode="FULL",batch="decode"} 2"#,
            r#"vllm:cudagraph_step_tokens_count{model_name="model",engine="0",runtime_mode="PIECEWISE",batch="decode"} 0"#,
        ] {
            assert!(rendered.contains(line), "missing {line} in:\n{rendered}");
        }
        assert!(!rendered.contains("NEW_MODE"));
    }
}
