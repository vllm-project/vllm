// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Nemotron EVS prompt reservations; the engine selects the retained embeddings.

use std::{fmt, str::FromStr};

use llm_multimodal::{PromptReplacement, TokenId};
use serde::{Deserialize, Serialize};

use super::MultimodalModelInfo;
use crate::error::{Result, bail_multimodal};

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
            return Err("video_pruning_rate must be finite and in [0, 1)");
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
        Self::try_from(value.parse::<f64>().map_err(|_| "invalid video_pruning_rate")?)
    }
}

impl fmt::Display for VideoPruningRate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl MultimodalModelInfo {
    pub(crate) fn set_video_pruning_rate(&mut self, rate: Option<VideoPruningRate>) -> Result<()> {
        let Some(rate) = rate.filter(|rate| rate.0 > 0.0) else {
            return Ok(());
        };
        let Some(video) = self
            .video
            .as_mut()
            .filter(|video| matches!(video.spec.raw.name(), "nemotron_vl" | "nemotron_vl_tiled"))
        else {
            bail_multimodal!("video_pruning_rate is only supported for Nemotron VL videos");
        };
        self.video_pruning_rate = Some(rate);
        video.placeholder.embed_all_tokens = true;
        Ok(())
    }
}

impl VideoPruningRate {
    pub(super) fn apply(self, replacement: &mut PromptReplacement, embed_token: u32) {
        let is_image = |token: &&TokenId| **token as u32 == embed_token;
        let per_tubelet = replacement
            .tokens
            .iter()
            .skip_while(|id| !is_image(id))
            .take_while(is_image)
            .count();
        let total = replacement.tokens.iter().filter(is_image).count();
        let retained = per_tubelet.max((total as f64 * (1.0 - self.0)) as usize);
        let mut first = true;
        replacement.tokens = replacement
            .tokens
            .iter()
            .flat_map(|&token| {
                let count = if token as u32 != embed_token {
                    1
                } else if first {
                    first = false;
                    retained
                } else {
                    0
                };
                std::iter::repeat_n(token, count)
            })
            .collect();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use llm_multimodal::{Modality, VideoClip, VideoSamplingInfo, VideoSource};
    use vllm_engine_core_client::protocol::dtype::ModelDtype;

    use super::*;
    use crate::backend::ChatBackend as _;
    use crate::multimodal::{
        PreparedMedia, expand::expand_prompt_token_ids, tests::nemotron_omni_info,
    };

    #[tokio::test]
    async fn nemotron_pruning_reserves_engine_embeddings_and_preserves_frame_metadata() {
        let mut summaries = Vec::new();
        for (temporal_patch, frames, rate, expected_counts) in [
            (1, 4, 0.0, vec![242, 242, 242, 242]),
            (1, 4, 0.5, vec![484, 0, 0, 0]),
            (2, 5, 0.5, vec![363, 0, 0]),
            (2, 4, 0.99, vec![242, 0]),
            (2, 1, 0.5, vec![242]),
        ] {
            let mut context = nemotron_omni_info().context;
            context.model_type = Some("NemotronH_Super_Omni_Reasoning_V3".to_owned());
            context.config["model_type"] = "NemotronH_Super_Omni_Reasoning_V3".into();
            context.config["vision_config"]["video_temporal_patch_size"] = temporal_patch.into();
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::to_vec(&context.config).unwrap(),
            )
            .unwrap();
            std::fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
            std::fs::write(
                dir.path().join("tokenizer_config.json"),
                r#"{"chat_template":"{{ messages[0]['content'] }}"}"#,
            )
            .unwrap();
            let model_id = dir.path().to_str().unwrap();
            let files =
                vllm_text::backend::hf::ResolvedModelFiles::new(model_id, None).await.unwrap();
            let backend = crate::HfChatBackend::from_resolved_model_files(
                files,
                model_id.to_owned(),
                crate::LoadModelBackendsOptions {
                    video_pruning_rate: Some(VideoPruningRate::try_from(rate).unwrap()),
                    tool_call_parser: crate::ParserSelection::None,
                    reasoning_parser: crate::ParserSelection::None,
                    ..Default::default()
                },
                context.tokenizer.0,
                &crate::registry::builtin(),
            )
            .unwrap();
            let info = backend.multimodal_model_info().unwrap().clone();
            let clip = Arc::new(
                VideoClip::new_with_sample_fps(
                    (0..frames)
                        .map(|_| {
                            image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
                                80,
                                40,
                                image::Rgb([128, 128, 128]),
                            ))
                        })
                        .collect(),
                    bytes::Bytes::new(),
                    VideoSource::InlineBytes,
                    "video".to_owned(),
                    1.0,
                )
                .with_sampling(Some(VideoSamplingInfo {
                    source_fps: 30.0,
                    frame_indices: (0..frames).map(|index| index * 30).collect(),
                })),
            );
            let support = info.video.as_ref().unwrap();
            let (replacement, item) = info
                .preprocess_video_item(
                    support,
                    Arc::clone(&clip),
                    "content:video".to_owned(),
                    ModelDtype::Float32,
                )
                .await
                .unwrap();
            let prepared = PreparedMedia::from_preprocessed(
                Modality::Video,
                support.placeholder.clone(),
                vec![replacement],
                vec![item],
            );
            let ids =
                prepared.replacements[0].tokens.iter().map(|&id| id as u32).collect::<Vec<_>>();
            let text = info.context.tokenizer().decode(&ids, false).unwrap();
            let counts = text
                .split("<img>")
                .skip(1)
                .map(|frame| frame.split("</img>").next().unwrap().matches("<image>").count())
                .collect::<Vec<_>>();
            assert_eq!(counts, expected_counts);

            // Pruning changes prompt reservations, never encoder inputs.
            let unpruned = {
                let mut original = info.clone();
                original.video_pruning_rate = None;
                original.video.as_mut().unwrap().placeholder.embed_all_tokens = false;
                let (_, item) = original
                    .preprocess_video_item(
                        original.video.as_ref().unwrap(),
                        clip,
                        "content:video".to_owned(),
                        ModelDtype::Float32,
                    )
                    .await
                    .unwrap();
                item
            };
            assert_eq!(prepared.items[0].data, unpruned.data);

            let mut tokens = vec![11, 1030, 12];
            let ranges = expand_prompt_token_ids(&mut tokens, &[prepared]).unwrap();
            assert_eq!(tokens, [vec![11], ids.clone(), vec![12]].concat());
            let position = &ranges[&Modality::Video][0];
            assert_eq!((position.offset, position.length), (1, ids.len()));
            let expected_embeds = if rate > 0.0 {
                ids.len()
            } else {
                expected_counts.iter().sum()
            };
            assert_eq!(position.num_embeds().unwrap(), expected_embeds);
            summaries.push((
                temporal_patch,
                frames,
                rate,
                counts,
                text.replace("<image>", ""),
                position.num_embeds().unwrap(),
            ));
        }
        expect_test::expect![[r#"
            [
                (
                    1,
                    4,
                    0.0,
                    [
                        242,
                        242,
                        242,
                        242,
                    ],
                    "Frame 1 sampled at 0.00 seconds: <img></img>\nFrame 2 sampled at 0.99 seconds: <img></img>\nFrame 3 sampled at 1.98 seconds: <img></img>\nFrame 4 sampled at 2.97 seconds: <img></img>",
                    968,
                ),
                (
                    1,
                    4,
                    0.5,
                    [
                        484,
                        0,
                        0,
                        0,
                    ],
                    "Frame 1 sampled at 0.00 seconds: <img></img>\nFrame 2 sampled at 0.99 seconds: <img></img>\nFrame 3 sampled at 1.98 seconds: <img></img>\nFrame 4 sampled at 2.97 seconds: <img></img>",
                    627,
                ),
                (
                    2,
                    5,
                    0.5,
                    [
                        363,
                        0,
                        0,
                    ],
                    "Frame 1 sampled at 0.00 seconds and frame 2 sampled at 0.99 seconds: <img></img>\nFrame 3 sampled at 1.98 seconds and frame 4 sampled at 2.97 seconds: <img></img>\nFrame 5 sampled at 3.96 seconds: <img></img>",
                    542,
                ),
                (
                    2,
                    4,
                    0.99,
                    [
                        242,
                        0,
                    ],
                    "Frame 1 sampled at 0.00 seconds and frame 2 sampled at 0.99 seconds: <img></img>\nFrame 3 sampled at 1.98 seconds and frame 4 sampled at 2.97 seconds: <img></img>",
                    385,
                ),
                (
                    2,
                    1,
                    0.5,
                    [
                        242,
                    ],
                    "Frame 1 sampled at 0.00 seconds: <img></img>",
                    277,
                ),
            ]
        "#]].assert_debug_eq(&summaries);
    }

    #[test]
    fn pruning_refuses_unsupported_video_models() {
        let mut info = crate::multimodal::tests::qwen3_vl_info();
        assert!(info.set_video_pruning_rate(Some(VideoPruningRate(0.5))).is_err());
        info.set_video_pruning_rate(Some(VideoPruningRate(0.0))).unwrap();
    }
}
