// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Muse Glimmer multimodal model spec (images and videos).
//!
//! Mirrors vLLM `models/muse_glimmer/common/model.py`
//! (`MuseGlimmerMultiModalProcessor`) and HuggingFace `MuseGlimmerProcessor`:
//!
//! - Placeholders emitted by the chat template are `<|patch|>` (image) and
//!   `<|video|>` (video); structural tokens (`<|image_start|>`, `<|image_end|>`,
//!   `<|vid_start|>`, `<|vid_end|>`, `<|vid_frame_separator|>`) are resolved
//!   from the tokenizer vocabulary at runtime.
//! - Image expansion: `[<|image_start|>] + [image_token_id] * n + [<|image_end|>]`,
//!   where `n = (grid_h * grid_w) / merge_size^2`.
//! - Video expansion: `[<|vid_start|>]`, then per temporal group
//!   `"Time: {timestamp:.1f}s"` (plain-encoded with the tokenizer) followed by
//!   `[video_token_id] * tokens_per_group`, groups joined by
//!   `<|vid_frame_separator|>` and closed by `[<|vid_end|>]`, where
//!   `tokens_per_group = (grid_h * grid_w) / (merge_size^2 * video_compression_ratio)`.
//! - Text-only `MuseGlimmerForCausalLM` checkpoints (without `vision_config`)
//!   declare no modalities so they load as text-only models.

use std::collections::HashMap;

use llm_multimodal::registry::{
    ModelMetadata, ModelProcessorSpec, ModelRegistryError, RegistryResult,
};
use llm_multimodal::{
    EncoderFieldLayouts, FieldLayout, FrameSampling, MediaItemInfo, Modality, ModelSpecificValue,
    PreProcessorConfig, PreprocessedEncoderInputs, PromptReplacement, TokenId, VisionPreProcessor,
};
use serde_json::Value;

use self::processor::{MuseGlimmerVisionParams, MuseGlimmerVisionProcessor};
use crate::multimodal::registry::ModelMetadataExt;

mod processor;

const PATCH_TOKEN: &str = "<|patch|>";
const VIDEO_TOKEN: &str = "<|video|>";
const IMAGE_START_TOKEN: &str = "<|image_start|>";
const IMAGE_END_TOKEN: &str = "<|image_end|>";
const VID_START_TOKEN: &str = "<|vid_start|>";
const VID_END_TOKEN: &str = "<|vid_end|>";
const VID_FRAME_SEPARATOR_TOKEN: &str = "<|vid_frame_separator|>";

pub(super) struct MuseGlimmerSpec;

impl MuseGlimmerSpec {
    /// Whether the checkpoint includes a vision encoder, matching Python's
    /// `_muse_glimmer_has_vision`.
    fn vision_enabled(config: &Value) -> bool {
        config.get("vision_config").is_some_and(|vision| !vision.is_null())
    }

    fn unsupported(&self, modality: Modality) -> ModelRegistryError {
        ModelRegistryError::UnsupportedModality {
            spec: self.name(),
            modality,
        }
    }

    fn embed_token_id(
        metadata: &ModelMetadata,
        config_field: &str,
        fallback_token: &str,
    ) -> RegistryResult<TokenId> {
        match metadata.config.get(config_field) {
            None | Some(Value::Null) => metadata.token_id(fallback_token),
            Some(Value::Number(id)) => id
                .as_i64()
                .and_then(|id| TokenId::try_from(id).ok())
                .ok_or_else(|| ModelRegistryError::InvalidConfigField {
                    field: config_field.to_string(),
                    reason: format!("token id {id} does not fit TokenId"),
                }),
            Some(_) => Err(ModelRegistryError::InvalidConfigField {
                field: config_field.to_string(),
                reason: "expected an integer token id".to_string(),
            }),
        }
    }

    fn sample_fps(config: &PreProcessorConfig) -> f64 {
        config
            .get_extra::<f64>("fps")
            .filter(|fps| fps.is_finite() && *fps > 0.0)
            .unwrap_or(processor::DEFAULT_SAMPLING_FPS)
    }

    fn temporal_patch_size(metadata: &ModelMetadata, config: &PreProcessorConfig) -> usize {
        config
            .temporal_patch_size
            .or_else(|| {
                metadata
                    .config
                    .get("vision_config")
                    .and_then(|v| v.get("patch_temporal"))
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
            })
            .filter(|&v| v > 0)
            .unwrap_or(processor::DEFAULT_TEMPORAL_PATCH_SIZE)
    }

    fn merge_size(metadata: &ModelMetadata, config: &PreProcessorConfig) -> usize {
        config
            .merge_size
            .or_else(|| {
                metadata
                    .config
                    .get("vision_config")
                    .and_then(|v| v.get("merge_size"))
                    .and_then(Value::as_u64)
                    .map(|v| v as usize)
            })
            .filter(|&v| v > 0)
            .unwrap_or(processor::DEFAULT_MERGE_SIZE)
    }

    /// Timestamp in seconds for the first frame of a temporal group, using
    /// decoder-reported source sampling when available and falling back to an
    /// evenly spaced grid at the effective sampling fps.
    fn frame_seconds(media: Option<&MediaItemInfo>, frame: usize, sample_fps: f64) -> f64 {
        if let Some(sampling) = media
            .and_then(|item| item.video_sampling.as_ref())
            .filter(|sampling| sampling.source_fps.is_finite() && sampling.source_fps > 0.0)
            && let Some(&index) =
                sampling.frame_indices.get(frame).or_else(|| sampling.frame_indices.last())
        {
            return index as f64 / sampling.source_fps;
        }
        let fallback_fps = media
            .and_then(|item| item.video_sample_fps)
            .filter(|fps| fps.is_finite() && *fps > 0.0)
            .unwrap_or(sample_fps);
        frame as f64 / fallback_fps
    }

    fn grid_rows(
        preprocessed: &PreprocessedEncoderInputs,
        key: &str,
    ) -> RegistryResult<Vec<[usize; 3]>> {
        match preprocessed.model_specific.get(key) {
            Some(ModelSpecificValue::IntTensor { data, shape })
                if shape.len() == 2 && shape[1] == 3 && data.len() == shape[0] * 3 =>
            {
                data.chunks_exact(3)
                    .map(|row| {
                        let t = usize::try_from(row[0]);
                        let h = usize::try_from(row[1]);
                        let w = usize::try_from(row[2]);
                        match (t, h, w) {
                            (Ok(t), Ok(h), Ok(w)) if t > 0 && h > 0 && w > 0 => Ok([t, h, w]),
                            _ => Err(ModelRegistryError::InvalidPreprocessedField {
                                field: key.to_string(),
                            }),
                        }
                    })
                    .collect()
            }
            _ => Err(ModelRegistryError::InvalidPreprocessedField {
                field: key.to_string(),
            }),
        }
    }

    fn image_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let image_start = metadata.token_id(IMAGE_START_TOKEN)?;
        let image_end = metadata.token_id(IMAGE_END_TOKEN)?;
        let image_token = Self::embed_token_id(metadata, "image_token_id", PATCH_TOKEN)?;

        Ok(preprocessed
            .feature_token_counts
            .iter()
            .map(|&count| {
                let mut tokens = Vec::with_capacity(count + 2);
                tokens.push(image_start);
                tokens.extend(std::iter::repeat_n(image_token, count));
                tokens.push(image_end);
                PromptReplacement::sequence(Modality::Image, PATCH_TOKEN, tokens)
            })
            .collect())
    }

    fn video_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        media: &[MediaItemInfo],
        config: &PreProcessorConfig,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let vid_start = metadata.token_id(VID_START_TOKEN)?;
        let vid_end = metadata.token_id(VID_END_TOKEN)?;
        let vid_separator = metadata.token_id(VID_FRAME_SEPARATOR_TOKEN)?;
        let video_token = Self::embed_token_id(metadata, "video_token_id", VIDEO_TOKEN)?;

        let grids = Self::grid_rows(preprocessed, "video_grid_thw")?;
        let merge_size = Self::merge_size(metadata, config);
        let (compression_ratio, _) = processor::resolve_video_compression_ratio(
            self.name(),
            Modality::Video,
            metadata.config,
            config,
        )?;
        let video_merge_length = merge_size * merge_size * compression_ratio;
        let temporal_patch_size = Self::temporal_patch_size(metadata, config);
        let sample_fps = Self::sample_fps(config);

        grids
            .into_iter()
            .enumerate()
            .map(|(item_idx, [num_groups, grid_h, grid_w])| {
                let grid_area = grid_h * grid_w;
                if !grid_area.is_multiple_of(video_merge_length) {
                    return Err(ModelRegistryError::InvalidPreprocessedField {
                        field: "video_grid_thw".to_string(),
                    });
                }
                let tokens_per_group = grid_area / video_merge_length;
                let mut tokens = Vec::with_capacity(num_groups * (tokens_per_group + 8) + 2);
                tokens.push(vid_start);
                for group_idx in 0..num_groups {
                    let seconds = Self::frame_seconds(
                        media.get(item_idx),
                        group_idx * temporal_patch_size,
                        sample_fps,
                    );
                    let timestamp = format!("Time: {seconds:.1}s");
                    tokens.extend(metadata.encode_plain(self.name(), &timestamp)?);
                    tokens.extend(std::iter::repeat_n(video_token, tokens_per_group));
                    tokens.push(if group_idx + 1 < num_groups {
                        vid_separator
                    } else {
                        vid_end
                    });
                }
                Ok(PromptReplacement::sequence(
                    Modality::Video,
                    VIDEO_TOKEN,
                    tokens,
                ))
            })
            .collect()
    }
}

impl ModelProcessorSpec for MuseGlimmerSpec {
    fn name(&self) -> &'static str {
        "muse_glimmer"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata
            .config_model_type()
            .is_some_and(|model_type| model_type == "muse_glimmer")
            || metadata.model_id.to_ascii_lowercase().contains("muse-glimmer")
            || metadata.model_id.to_ascii_lowercase().contains("muse_glimmer")
    }

    fn placeholder_token(&self, metadata: &ModelMetadata) -> RegistryResult<String> {
        self.placeholder_token_for(metadata, Modality::Image)
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        self.placeholder_token_id_for(metadata, Modality::Image)
    }

    fn placeholder_token_for(
        &self,
        _metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<String> {
        match modality {
            Modality::Image => Ok(PATCH_TOKEN.to_string()),
            Modality::Video => Ok(VIDEO_TOKEN.to_string()),
            _ => Err(self.unsupported(modality)),
        }
    }

    fn placeholder_token_id_for(
        &self,
        metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<TokenId> {
        match modality {
            Modality::Image => Self::embed_token_id(metadata, "image_token_id", PATCH_TOKEN),
            Modality::Video => Self::embed_token_id(metadata, "video_token_id", VIDEO_TOKEN),
            _ => Err(self.unsupported(modality)),
        }
    }

    fn modality_limits(
        &self,
        metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        if !Self::vision_enabled(metadata.config) {
            return Ok(HashMap::new());
        }
        Ok(HashMap::from([
            (Modality::Image, usize::MAX),
            (Modality::Video, usize::MAX),
        ]))
    }

    fn vision_processor(
        &self,
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        if !Self::vision_enabled(model_config) {
            return Err(self.unsupported(modality));
        }
        match modality {
            Modality::Image | Modality::Video => {
                let params = MuseGlimmerVisionParams::from_configs(
                    self.name(),
                    modality,
                    model_config,
                    preprocessor_config,
                )?;
                Ok(Box::new(MuseGlimmerVisionProcessor::with_params(params)))
            }
            _ => Err(self.unsupported(modality)),
        }
    }

    fn default_video_sample_fps(&self) -> Option<f64> {
        Some(processor::DEFAULT_SAMPLING_FPS)
    }

    fn default_video_sample_fps_with(&self, config: &PreProcessorConfig) -> Option<f64> {
        Some(Self::sample_fps(config))
    }

    fn video_frame_sampling(&self) -> FrameSampling {
        FrameSampling::TemporalGroups {
            frame_factor: processor::DEFAULT_TEMPORAL_PATCH_SIZE,
            max_frames: processor::DEFAULT_NUM_FRAMES,
        }
    }

    fn video_frame_sampling_with(&self, config: &PreProcessorConfig) -> FrameSampling {
        FrameSampling::TemporalGroups {
            frame_factor: config
                .temporal_patch_size
                .unwrap_or(processor::DEFAULT_TEMPORAL_PATCH_SIZE)
                .max(1),
            max_frames: config
                .get_extra::<usize>("num_frames")
                .filter(|frames| *frames > 0)
                .unwrap_or(processor::DEFAULT_NUM_FRAMES),
        }
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        self.prompt_replacements_for(metadata, preprocessed, Modality::Image)
    }

    fn prompt_replacements_for(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        modality: Modality,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        self.prompt_replacements_with_media(
            metadata,
            preprocessed,
            modality,
            &[],
            &PreProcessorConfig::default(),
        )
    }

    fn prompt_replacements_with_media(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        modality: Modality,
        media: &[MediaItemInfo],
        config: &PreProcessorConfig,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        match modality {
            Modality::Image => self.image_replacements(metadata, preprocessed),
            Modality::Video => self.video_replacements(metadata, preprocessed, media, config),
            _ => Err(self.unsupported(modality)),
        }
    }

    fn encoder_field_layouts_for(&self, modality: Modality) -> EncoderFieldLayouts {
        match modality {
            Modality::Image => EncoderFieldLayouts::new(
                FieldLayout::flat("image_grid_thw"),
                HashMap::from([("image_grid_thw".to_string(), FieldLayout::Batched)]),
            ),
            Modality::Video => EncoderFieldLayouts::new(
                FieldLayout::flat("video_grid_thw"),
                HashMap::from([("video_grid_thw".to_string(), FieldLayout::Batched)]),
            ),
            _ => EncoderFieldLayouts::default(),
        }
    }

    fn keep_on_cpu_keys_for(&self, modality: Modality) -> Vec<String> {
        match modality {
            Modality::Image => vec!["image_grid_thw".to_string()],
            Modality::Video => vec!["video_grid_thw".to_string()],
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use expect_test::expect;
    use llm_multimodal::{VideoClip, VideoSamplingInfo};
    use ndarray::ArrayD;
    use serde_json::json;
    use vllm_engine_core_client::protocol::dtype::ModelDtype;
    use vllm_engine_core_client::protocol::multimodal::{MmField, MmKwargValue};
    use vllm_engine_core_client::protocol::tensor::WireArrayData;
    use vllm_tokenizer::test_utils::TestTokenizer as CrateTestTokenizer;

    use super::*;
    use crate::multimodal::models::test_helpers::{TestTokenizer, builtin, lookup_spec};
    use crate::multimodal::{MultimodalConfigFiles, MultimodalModelInfo};

    const IMG_START: TokenId = 200080;
    const IMG_END: TokenId = 200081;
    const VID_START: TokenId = 200082;
    const VID_END: TokenId = 200083;
    const VID_SEP: TokenId = 200087;
    const VID: TokenId = 200091;
    const PATCH: TokenId = 200092;

    fn glimmer_tokenizer() -> TestTokenizer {
        TestTokenizer::new(&[
            (IMAGE_START_TOKEN, IMG_START as u32),
            (IMAGE_END_TOKEN, IMG_END as u32),
            (VID_START_TOKEN, VID_START as u32),
            (VID_END_TOKEN, VID_END as u32),
            (VID_FRAME_SEPARATOR_TOKEN, VID_SEP as u32),
            (VIDEO_TOKEN, VID as u32),
            (PATCH_TOKEN, PATCH as u32),
        ])
    }

    fn glimmer_15_config() -> Value {
        json!({
            "model_type": "muse_glimmer",
            "image_token_id": PATCH,
            "video_token_id": VID,
            "vision_config": {
                "patch_size": 14,
                "patch_temporal": 2,
                "merge_size": 2,
                "video_compression_ratio": 4,
            }
        })
    }

    fn metadata<'a>(tokenizer: &'a TestTokenizer, config: &'a Value) -> ModelMetadata<'a> {
        ModelMetadata {
            model_id: "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            tokenizer,
            config,
        }
    }

    #[test]
    fn matches_model_type_and_model_id() {
        let tokenizer = glimmer_tokenizer();
        let config = glimmer_15_config();
        let spec = lookup_spec(&metadata(&tokenizer, &config)).unwrap();
        assert_eq!(spec.name(), "muse_glimmer");

        let by_id_config = json!({"model_type": "other"});
        let by_id = ModelMetadata {
            model_id: "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            tokenizer: &tokenizer,
            config: &by_id_config,
        };
        assert_eq!(lookup_spec(&by_id).unwrap().name(), "muse_glimmer");
    }

    #[test]
    fn text_only_checkpoint_declares_no_modalities() {
        let tokenizer = glimmer_tokenizer();
        let config = json!({"model_type": "muse_glimmer"});
        let meta = metadata(&tokenizer, &config);
        assert!(MuseGlimmerSpec.modality_limits(&meta).unwrap().is_empty());
        assert!(matches!(
            MuseGlimmerSpec.vision_processor(
                &config,
                &PreProcessorConfig::default(),
                Modality::Image
            ),
            Err(ModelRegistryError::UnsupportedModality {
                spec: "muse_glimmer",
                modality: Modality::Image,
            })
        ));
    }

    #[test]
    fn image_and_video_replacements_match_glimmer_15_contract() {
        let tokenizer = glimmer_tokenizer();
        let config = glimmer_15_config();
        let meta = metadata(&tokenizer, &config);

        // Image replacement: [<|image_start|>, <|patch|>*4, <|image_end|>]
        let img_preprocessed = PreprocessedEncoderInputs::new(
            ArrayD::zeros(vec![16, 1176]),
            vec![4],
            vec![(112, 112)],
        )
        .with_extra(
            "image_grid_thw",
            ModelSpecificValue::int_2d(vec![1, 4, 4], 1, 3),
        );
        let img_reps = MuseGlimmerSpec
            .prompt_replacements_for(&meta, &img_preprocessed, Modality::Image)
            .unwrap();
        assert_eq!(img_reps.len(), 1);
        assert_eq!(
            img_reps[0].tokens,
            vec![IMG_START, PATCH, PATCH, PATCH, PATCH, IMG_END]
        );

        // Video replacement with 2 temporal groups, 16x24 grid, compression ratio 4:
        // tokens_per_group = (16 * 24) / (2*2 * 4) = 24.
        let vid_preprocessed = PreprocessedEncoderInputs::new(
            ArrayD::zeros(vec![2 * 16 * 24, 1176]),
            vec![48],
            vec![(240, 320)],
        )
        .with_extra(
            "video_grid_thw",
            ModelSpecificValue::int_2d(vec![2, 16, 24], 1, 3),
        );
        let media = [MediaItemInfo {
            video_sampling: Some(VideoSamplingInfo {
                source_fps: 24.0,
                frame_indices: vec![0, 19, 39, 59],
            }),
            video_sample_fps: Some(2.0),
            video_frame_count: Some(4),
        }];
        let video_cfg = PreProcessorConfig::from_value(json!({
            "temporal_patch_size": 2,
            "merge_size": 2,
            "fps": 2.0,
            "video_compression_ratio": 4,
        }))
        .unwrap();
        let vid_reps = MuseGlimmerSpec
            .prompt_replacements_with_media(
                &meta,
                &vid_preprocessed,
                Modality::Video,
                &media,
                &video_cfg,
            )
            .unwrap();
        assert_eq!(vid_reps.len(), 1);
        let tokens = &vid_reps[0].tokens;
        assert_eq!(tokens.first(), Some(&VID_START));
        assert_eq!(tokens.last(), Some(&VID_END));
        assert_eq!(tokens.iter().filter(|&&t| t == VID).count(), 48);
        assert_eq!(tokens.iter().filter(|&&t| t == VID_SEP).count(), 1);

        // Verify timestamp formatting is `Time: X.Xs` (1 decimal place, not 2).
        let ts0 = meta.encode_plain("muse_glimmer", "Time: 0.0s").unwrap();
        let ts1 = meta.encode_plain("muse_glimmer", "Time: 1.6s").unwrap();
        let mut expected = vec![VID_START];
        expected.extend(&ts0);
        expected.extend(std::iter::repeat_n(VID, 24));
        expected.push(VID_SEP);
        expected.extend(&ts1);
        expected.extend(std::iter::repeat_n(VID, 24));
        expected.push(VID_END);
        assert_eq!(tokens, &expected);
    }

    #[test]
    fn layouts_cpu_keys_and_sampling_match_checkpoint_config() {
        let image = MuseGlimmerSpec.encoder_field_layouts_for(Modality::Image);
        assert_eq!(image.encoder_input, FieldLayout::flat("image_grid_thw"));
        assert_eq!(
            image.model_specific.get("image_grid_thw"),
            Some(&FieldLayout::Batched)
        );
        assert_eq!(
            MuseGlimmerSpec.keep_on_cpu_keys_for(Modality::Image),
            vec!["image_grid_thw".to_string()]
        );

        let video = MuseGlimmerSpec.encoder_field_layouts_for(Modality::Video);
        assert_eq!(video.encoder_input, FieldLayout::flat("video_grid_thw"));
        assert_eq!(
            video.model_specific.get("video_grid_thw"),
            Some(&FieldLayout::Batched)
        );
        assert_eq!(
            MuseGlimmerSpec.keep_on_cpu_keys_for(Modality::Video),
            vec!["video_grid_thw".to_string()]
        );

        let glimmer_15_video = PreProcessorConfig::from_value(json!({
            "temporal_patch_size": 2,
            "num_frames": 600,
            "fps": 2.0,
        }))
        .unwrap();
        assert_eq!(
            MuseGlimmerSpec.default_video_sample_fps_with(&glimmer_15_video),
            Some(2.0)
        );
        assert_eq!(
            MuseGlimmerSpec.video_frame_sampling_with(&glimmer_15_video),
            FrameSampling::TemporalGroups {
                frame_factor: 2,
                max_frames: 600,
            }
        );
    }

    #[tokio::test]
    async fn end_to_end_load_and_video_item_build_from_processor_config() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.json");
        let processor_config_path = dir.path().join("processor_config.json");
        std::fs::write(&config_path, glimmer_15_config().to_string()).unwrap();
        std::fs::write(
            &processor_config_path,
            json!({
                "processor_class": "MuseGlimmerProcessor",
                "image_processor": {
                    "patch_size": 14,
                    "temporal_patch_size": 2,
                    "merge_size": 2,
                    "max_image_tokens": 4096,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "rescale_factor": 1.0 / 255.0,
                },
                "video_processor": {
                    "patch_size": 14,
                    "temporal_patch_size": 2,
                    "merge_size": 2,
                    "max_video_frame_tokens": 256,
                    "num_frames": 600,
                    "fps": 2.0,
                    "video_compression_ratio": 4,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "rescale_factor": 1.0 / 255.0,
                }
            })
            .to_string(),
        )
        .unwrap();

        let tokenizer = Arc::new(
            CrateTestTokenizer::new()
                .with_regular_token(IMAGE_START_TOKEN, IMG_START as u32)
                .with_regular_token(IMAGE_END_TOKEN, IMG_END as u32)
                .with_regular_token(VID_START_TOKEN, VID_START as u32)
                .with_regular_token(VID_END_TOKEN, VID_END as u32)
                .with_regular_token(VID_FRAME_SEPARATOR_TOKEN, VID_SEP as u32)
                .with_regular_token(VIDEO_TOKEN, VID as u32)
                .with_regular_token(PATCH_TOKEN, PATCH as u32),
        );

        let info = MultimodalModelInfo::from_paths(
            "meta-models/Muse-Glimmer-1.5-30B-NVFP4".to_string(),
            Some("muse_glimmer".to_string()),
            MultimodalConfigFiles {
                config: Some(&config_path),
                processor_config: Some(&processor_config_path),
                ..Default::default()
            },
            tokenizer,
            HashMap::new(),
            &HashMap::new(),
            &Default::default(),
            &builtin(),
        )
        .unwrap()
        .expect("multimodal MuseGlimmer checkpoint should load");

        assert!(info.image.is_some());
        assert!(info.video.is_some());
        assert!(info.audio.is_none());

        let support = info.video.as_ref().unwrap();
        let frame = image::DynamicImage::from(image::RgbImage::new(320, 240));
        let clip = VideoClip::new_with_sample_fps(
            vec![frame.clone(), frame.clone(), frame.clone(), frame],
            bytes::Bytes::from_static(b"clip"),
            llm_multimodal::VideoSource::InlineBytes,
            "hash".to_string(),
            2.0,
        )
        .with_sampling(Some(VideoSamplingInfo {
            source_fps: 24.0,
            frame_indices: vec![0, 19, 39, 59],
        }));

        let (replacement, item) = info
            .preprocess_video_item(
                support,
                Arc::new(clip),
                "hash".to_string(),
                ModelDtype::BFloat16,
            )
            .await
            .unwrap();

        assert_eq!(replacement.tokens.iter().filter(|&&t| t == VID).count(), 40);
        let ids: Vec<u32> = replacement.tokens.iter().map(|&t| t as u32).collect();
        let decoded = info.context.tokenizer().decode(&ids, false).unwrap();
        expect!["<|vid_start|>Time: 0.0s<|vid_frame_separator|>Time: 1.6s<|vid_end|>"]
            .assert_eq(&decoded.replace(VIDEO_TOKEN, ""));
        assert_eq!(
            item.data.keys().cloned().collect::<Vec<_>>(),
            vec![
                "pixel_values_videos".to_string(),
                "video_grid_thw".to_string()
            ]
        );
        let grid = &item.data["video_grid_thw"];
        assert!(matches!(grid.field, MmField::Batched(ref f) if f.keep_on_cpu));
        if let Some(MmKwargValue::Tensor(tensor)) = &grid.data {
            assert_eq!(tensor.shape, vec![3]);
            let WireArrayData::RawView(bytes) = &tensor.data else {
                panic!("expected inline grid tensor");
            };
            let values: Vec<i64> = bytes
                .chunks_exact(8)
                .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
                .collect();
            expect!["[2, 16, 20]"].assert_eq(&format!("{values:?}"));
        } else {
            panic!("expected video_grid_thw tensor");
        }
    }

    #[tokio::test]
    async fn mixed_image_batch_and_video_expand_prompt_and_is_embed_masks() {
        use std::io::Cursor;

        use image::ImageFormat;
        use llm_multimodal::{ImageFetchConfig, ImageSource, RawMedia};

        use crate::multimodal::RawMediaInput;
        use crate::multimodal::expand::expand_prompt_token_ids;

        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.json");
        let processor_config_path = dir.path().join("processor_config.json");
        std::fs::write(&config_path, glimmer_15_config().to_string()).unwrap();
        std::fs::write(
            &processor_config_path,
            json!({
                "processor_class": "MuseGlimmerProcessor",
                "image_processor": {
                    "patch_size": 14,
                    "temporal_patch_size": 2,
                    "merge_size": 2,
                    "max_image_tokens": 4096,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "rescale_factor": 1.0 / 255.0,
                },
                "video_processor": {
                    "patch_size": 14,
                    "temporal_patch_size": 2,
                    "merge_size": 2,
                    "max_video_frame_tokens": 256,
                    "num_frames": 600,
                    "fps": 2.0,
                    "video_compression_ratio": 4,
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                    "rescale_factor": 1.0 / 255.0,
                }
            })
            .to_string(),
        )
        .unwrap();

        let tokenizer = Arc::new(
            CrateTestTokenizer::new()
                .with_regular_token(IMAGE_START_TOKEN, IMG_START as u32)
                .with_regular_token(IMAGE_END_TOKEN, IMG_END as u32)
                .with_regular_token(VID_START_TOKEN, VID_START as u32)
                .with_regular_token(VID_END_TOKEN, VID_END as u32)
                .with_regular_token(VID_FRAME_SEPARATOR_TOKEN, VID_SEP as u32)
                .with_regular_token(VIDEO_TOKEN, VID as u32)
                .with_regular_token(PATCH_TOKEN, PATCH as u32),
        );

        let info = MultimodalModelInfo::from_paths(
            "meta-models/Muse-Glimmer-1.5-30B-NVFP4".to_string(),
            Some("muse_glimmer".to_string()),
            MultimodalConfigFiles {
                config: Some(&config_path),
                processor_config: Some(&processor_config_path),
                ..Default::default()
            },
            tokenizer,
            HashMap::new(),
            &HashMap::new(),
            &Default::default(),
            &builtin(),
        )
        .unwrap()
        .unwrap();

        let encode_png = |w: u32, h: u32, rgb: [u8; 3]| -> bytes::Bytes {
            let img = image::DynamicImage::from(image::RgbImage::from_pixel(w, h, image::Rgb(rgb)));
            let mut buf = Cursor::new(Vec::new());
            img.write_to(&mut buf, ImageFormat::Png).unwrap();
            bytes::Bytes::from(buf.into_inner())
        };

        let img1_bytes = encode_png(640, 480, [100, 150, 200]);
        let img2_bytes = encode_png(333, 1000, [50, 75, 100]);
        let prepared_images = info
            .prepare_images(
                vec![
                    (
                        RawMediaInput::Fetched(
                            RawMedia {
                                bytes: img1_bytes,
                                source: ImageSource::InlineBytes,
                            },
                            ImageFetchConfig::default(),
                        ),
                        "img-1".to_string(),
                    ),
                    (
                        RawMediaInput::Fetched(
                            RawMedia {
                                bytes: img2_bytes,
                                source: ImageSource::InlineBytes,
                            },
                            ImageFetchConfig::default(),
                        ),
                        "img-2".to_string(),
                    ),
                ],
                ModelDtype::BFloat16,
                Default::default(),
                None,
            )
            .await
            .unwrap();

        assert_eq!(prepared_images.items.len(), 2);
        // 640x480 -> 476x644 -> grid [1, 34, 46] -> 1564 patches, 391 tokens
        // 333x1000 -> 1008x336 -> grid [1, 72, 24] -> 1728 patches, 432 tokens
        for (item, expected_patches, expected_grid) in [
            (&prepared_images.items[0], 1564usize, [1_i64, 34, 46]),
            (&prepared_images.items[1], 1728usize, [1_i64, 72, 24]),
        ] {
            let px = &item.data["pixel_values"];
            assert!(matches!(px.field, MmField::Flat(ref f) if f.dim == 0 && !f.keep_on_cpu));
            let Some(MmKwargValue::Tensor(px_tensor)) = &px.data else {
                panic!("expected pixel_values tensor");
            };
            assert_eq!(px_tensor.shape, vec![expected_patches, 1176]);

            let grid = &item.data["image_grid_thw"];
            assert!(matches!(grid.field, MmField::Batched(ref f) if f.keep_on_cpu));
            let Some(MmKwargValue::Tensor(grid_tensor)) = &grid.data else {
                panic!("expected image_grid_thw tensor");
            };
            assert_eq!(grid_tensor.shape, vec![3]);
            let WireArrayData::RawView(bytes) = &grid_tensor.data else {
                panic!("expected inline grid tensor");
            };
            let vals: Vec<i64> = bytes
                .chunks_exact(8)
                .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(vals, expected_grid);
        }

        // Expand prompt with two images and verify offsets, lengths, and is_embed masks.
        let mut prompt_token_ids = vec![10, PATCH as u32, 20, PATCH as u32, 30];
        let ranges = expand_prompt_token_ids(&mut prompt_token_ids, &[prepared_images]).unwrap();
        let img_ranges = &ranges[&Modality::Image];
        assert_eq!(img_ranges.len(), 2);
        assert_eq!((img_ranges[0].offset, img_ranges[0].length), (1, 393));
        assert_eq!((img_ranges[1].offset, img_ranges[1].length), (395, 434));

        // Verify is_embed marks only `<|patch|>` (false on `<|image_start|>` and `<|image_end|>`).
        for (range, expected_embeds) in [(&img_ranges[0], 391usize), (&img_ranges[1], 432usize)] {
            let mask = range.is_embed.as_ref().expect("is_embed mask");
            let WireArrayData::RawView(bytes) = &mask.data else {
                panic!("expected inline bool mask");
            };
            assert_eq!(bytes[0], 0);
            assert_eq!(bytes[bytes.len() - 1], 0);
            assert_eq!(bytes.iter().filter(|&&b| b != 0).count(), expected_embeds);
        }
    }

    #[test]
    fn glimmer_10_defaults_without_video_compression_ratio() {
        let tokenizer = glimmer_tokenizer();
        let config = json!({
            "model_type": "muse_glimmer",
            "image_token_id": PATCH,
            "video_token_id": VID,
            "vision_config": {
                "patch_size": 14,
                "patch_temporal": 2,
                "merge_size": 2,
            }
        });
        let meta = metadata(&tokenizer, &config);
        // Video v1.0 (compression ratio 1): grid [2, 16, 20] -> tokens_per_group = (16*20)/4 = 80.
        let vid_preprocessed = PreprocessedEncoderInputs::new(
            ArrayD::zeros(vec![2 * 16 * 20, 1176]),
            vec![160],
            vec![(240, 320)],
        )
        .with_extra(
            "video_grid_thw",
            ModelSpecificValue::int_2d(vec![2, 16, 20], 1, 3),
        );
        let reps = MuseGlimmerSpec
            .prompt_replacements_for(&meta, &vid_preprocessed, Modality::Video)
            .unwrap();
        assert_eq!(reps[0].tokens.iter().filter(|&&t| t == VID).count(), 160);
    }
}
