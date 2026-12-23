// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::{fmt, str::FromStr};

use llm_multimodal::PromptReplacement;
use serde::{Deserialize, Serialize};

use super::{MultimodalModelInfo, MultimodalRegistry};
use crate::error::{Result, bail_multimodal, multimodal};

/// Fraction of video tokens removed by the engine, in [0, 1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct VideoPruningRate(f64);

// Construction excludes NaN.
impl Eq for VideoPruningRate {}

impl TryFrom<f64> for VideoPruningRate {
    type Error = &'static str;

    fn try_from(rate: f64) -> std::result::Result<Self, Self::Error> {
        if !(0.0..1.0).contains(&rate) {
            return Err("video pruning rate must be finite and in [0, 1)");
        }
        Ok(Self(rate))
    }
}

impl From<VideoPruningRate> for f64 {
    fn from(rate: VideoPruningRate) -> Self {
        rate.0
    }
}

impl FromStr for VideoPruningRate {
    type Err = &'static str;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        Self::try_from(value.parse::<f64>().map_err(|_| "invalid video pruning rate")?)
    }
}

impl fmt::Display for VideoPruningRate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// The operator-selected engine algorithm; a model must register its matching
/// prompt replacement policy before the Rust frontend can use it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VideoPruningMethod {
    #[default]
    Evs,
    Vidcom2,
}

impl FromStr for VideoPruningMethod {
    type Err = &'static str;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "evs" => Ok(Self::Evs),
            "vidcom2" => Ok(Self::Vidcom2),
            _ => Err("expected evs or vidcom2"),
        }
    }
}

impl fmt::Display for VideoPruningMethod {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Evs => "evs",
            Self::Vidcom2 => "vidcom2",
        })
    }
}

/// Engine options that affect frontend video prompt reservations.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct VideoPruningConfig {
    #[serde(rename = "video_pruning_rate")]
    pub rate: Option<VideoPruningRate>,
    #[serde(rename = "video_pruning_method")]
    pub method: VideoPruningMethod,
}

impl VideoPruningConfig {
    pub(crate) fn active_rate(self) -> Option<VideoPruningRate> {
        self.rate.filter(|rate| rate.0 > 0.0)
    }
}

#[derive(Clone, Copy)]
pub(super) struct VideoPruningPolicy {
    pub replace: fn(&mut PromptReplacement, u32, VideoPruningRate),
    pub embed_all_tokens: bool,
}

#[derive(Clone, Copy)]
pub(super) struct ResolvedVideoPruning {
    pub replace: fn(&mut PromptReplacement, u32, VideoPruningRate),
    pub rate: VideoPruningRate,
}

impl MultimodalModelInfo {
    pub(crate) fn configure_video_pruning(
        &mut self,
        config: VideoPruningConfig,
        registry: &MultimodalRegistry,
    ) -> Result<()> {
        let Some(rate) = config.active_rate() else {
            return Ok(());
        };
        let Some(video) = self.video.as_mut() else {
            bail_multimodal!("--video-pruning-rate requires a supported video processor");
        };
        let policy = registry
            .video_pruning_policy(video.spec.raw.name(), config.method)
            .ok_or_else(|| {
                multimodal!(
                    "the Rust frontend does not support --video-pruning-method {} with a positive \
                 --video-pruning-rate for this video processor; use the Python frontend for \
                 supported combinations",
                    config.method
                )
            })?;
        video.placeholder.embed_all_tokens = policy.embed_all_tokens;
        self.video_pruning = Some(ResolvedVideoPruning {
            replace: policy.replace,
            rate,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use thiserror_ext::AsReport as _;

    use super::*;
    use crate::multimodal::{models::test_helpers::builtin, tests::qwen3_vl_info};

    #[test]
    fn video_pruning_requires_a_registered_processor_method_pair() {
        let mut info = qwen3_vl_info();
        let registry = builtin();
        for method in [VideoPruningMethod::Evs, VideoPruningMethod::Vidcom2] {
            let active = VideoPruningConfig {
                method,
                rate: Some(0.5.try_into().unwrap()),
            };
            let err = info.configure_video_pruning(active, &registry).unwrap_err();
            assert!(err.to_report_string().contains(&format!("--video-pruning-method {method}")));
            let off = VideoPruningConfig {
                rate: Some(0.0.try_into().unwrap()),
                ..active
            };
            info.configure_video_pruning(off, &registry).unwrap();
            assert!(info.video_pruning.is_none());
            assert!(!info.video.as_ref().unwrap().placeholder.embed_all_tokens);
        }
    }
}
