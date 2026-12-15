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
/// <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/compilation/cuda_graph.py#L28-L33>
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CudagraphStats {
    /// Number of real tokens in the captured batch before padding.
    pub num_unpadded_tokens: u64,
    /// Number of padded tokens in the captured batch.
    pub num_padded_tokens: u64,
    /// Number of padding positions added for capture/runtime shape alignment.
    pub num_paddings: u64,
    /// Runtime mode string associated with this CUDA graph sample.
    pub runtime_mode: String,
    /// No prefill rows, apart from one-token prefills that run as decodes.
    pub is_decode: bool,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
pub struct CudagraphLabels {
    pub model_name: String,
    pub engine: u32,
    pub runtime_mode: &'static str,
    pub batch: &'static str,
}

const RUNTIME_MODES: [&str; 3] = ["FULL", "PIECEWISE", "NONE"];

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
            "Histogram of unpadded tokens per engine step, by CUDA graph runtime mode and batch kind (decode or prefill).",
            step_tokens.clone(),
        );

        let padding_tokens = Family::default();
        registry.register(
            "vllm:cudagraph_padding_tokens",
            "Number of padding tokens added to fit engine steps to CUDA graph sizes, by runtime mode and batch kind (decode or prefill).",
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
        let mut series = Vec::with_capacity(2 * RUNTIME_MODES.len());
        for runtime_mode in RUNTIME_MODES {
            for (is_decode, batch) in [(true, "decode"), (false, "prefill")] {
                let labels = CudagraphLabels {
                    model_name: labels.model_name.clone(),
                    engine: labels.engine,
                    runtime_mode,
                    batch,
                };
                series.push(CudagraphSeries {
                    runtime_mode,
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
    runtime_mode: &'static str,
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
    use super::CudagraphStats;
    use crate::{Metrics, SchedulerSeriesConfig};

    #[test]
    fn cudagraph_steps_are_labeled_by_mode_and_batch() {
        let metrics = Metrics::new();
        let handles =
            metrics.scheduler.resolve_handles("model", 0, SchedulerSeriesConfig::default());
        for (num_unpadded_tokens, num_paddings, runtime_mode, is_decode) in
            [(30, 2, "FULL", true), (3000, 0, "NONE", false)]
        {
            handles.cudagraph.record(&CudagraphStats {
                num_unpadded_tokens,
                num_padded_tokens: num_unpadded_tokens + num_paddings,
                num_paddings,
                runtime_mode: runtime_mode.to_string(),
                is_decode,
            });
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
    }
}
