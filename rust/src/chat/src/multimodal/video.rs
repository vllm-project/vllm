// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Video-modality preparation: per-clip preprocessing, config resolution,
//! and per-item feature build.

use std::sync::Arc;

use llm_multimodal::{
<<<<<<< HEAD
    FieldLayout, MediaItemInfo, Modality, ModelSpecificValue, PreprocessedEncoderInputs, VideoClip,
    VideoClipOptions, VideoSamplingInfo,
=======
    FieldLayout, MediaItemInfo, Modality, PreprocessedEncoderInputs, PromptReplacement,
    RgbFrameRef, VideoClip, VideoClipOptions, VideoFetchConfig, VideoSource,
>>>>>>> origin/main
};
use thiserror_ext::AsReport as _;
use tracing::warn;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::{
<<<<<<< HEAD
    MmBatchedField, MmField, MmFieldElem, MmFlatField, MmKwargValue, MmKwargsItem, MmSharedField,
=======
    MmBatchedField, MmField, MmFieldElem, MmFlatField, MmKwargsItem, MmModality, MmSharedField,
>>>>>>> origin/main
    MmSlice, SliceSpec,
};
use vllm_engine_core_client::protocol::tensor::WireTensor;

use super::timing::MM_STAGE_TARGET;
use super::{
    MmCachePins, MultimodalModelInfo, PreparedItem, PreparedMedia, RawMediaInput,
    VisionModalitySupport, tensor,
};
use crate::error::{Result, bail_multimodal, multimodal};

/// Forward-kwargs name of the primary video encoder input.
///
/// Video-capable vLLM models read `pixel_values_videos` alongside
/// `video_grid_thw`, mirroring the HF processor output naming.
pub(super) const VIDEO_PRIMARY_KEY: &str = "pixel_values_videos";

impl MultimodalModelInfo {
    /// Decode and preprocess fetched video inputs, skipping decode and
    /// preprocessing on SHM cache hits.
    ///
    /// Unlike images, each clip runs through the preprocessor independently
    /// (a batch of one), so its tensors are complete per item and need no
    /// cross-item slicing.
    #[tracing::instrument(
        name = "mm_stage",
        target = MM_STAGE_TARGET,
        skip_all,
        fields(stage = "preprocess_video")
    )]
    pub(super) async fn prepare_videos(
        &self,
        sources: Vec<(RawMediaInput<VideoSource, VideoFetchConfig>, String)>,
        model_dtype: ModelDtype,
        mm_cache: Option<&MmCachePins>,
    ) -> Result<PreparedMedia> {
        let support = self
            .video
            .as_ref()
            .ok_or_else(|| self.unsupported_modality(MmModality::Video))?;

<<<<<<< HEAD
        for (clip, uuid) in izip!(&clips, uuids) {
            let preprocessed = self.preprocess_video_clip(support, Arc::clone(clip)).await?;
            // Hand the replacement hook the clip's decoder-side sampling so
            // temporal groups are stamped with the actually-sampled frames'
            // times. A clip whose decoder reported no sampling (`None`)
            // keeps the spec's per-grid synthetic stamps, and a spec without
            // a media-aware hook ignores this entirely.
            let media = [MediaItemInfo {
                video_sampling: clip.sampling.clone(),
            }];
            let mut clip_replacements = support.spec.prompt_replacements_with_media(
                &self.context,
                &preprocessed,
                &media,
                &support.config,
            )?;
            if clip_replacements.len() != 1 {
                bail_multimodal!(
                    "expected exactly one prompt replacement per video clip, got {}",
                    clip_replacements.len()
                );
            }
            replacements.push(clip_replacements.pop().unwrap());
            let grid_t = first_video_grid_t(&preprocessed);
            let mut item =
                build_video_item(support, preprocessed, clip.hash.clone(), uuid, model_dtype)?;
            if let Some(grid_t) = grid_t
                && support.spec.raw.name() == QWEN3_VL_SPEC
            {
                self.attach_qwen3_vl_timestamps(support, clip, grid_t, &mut item)?;
            }
            items.push(item);
=======
        let compute =
            async |misses: Vec<(RawMediaInput<VideoSource, VideoFetchConfig>, String)>| {
                let (inputs, hashes): (Vec<_>, Vec<_>) = misses.into_iter().unzip();
                let clips = futures::future::try_join_all(inputs.into_iter().zip(&hashes).map(
                    |(input, key)| async move {
                        let (raw, cfg) = input
                            .resolve_bytes(Modality::Video, |s| {
                                self.media_connector.fetch_video_bytes(s)
                            })
                            .await?;
                        let clip =
                            self.media_connector.decode_video(raw.bytes, cfg, raw.source).await?;
                        debug_assert!(key.strip_prefix("content:").is_none_or(|h| clip.hash == h));
                        Ok::<_, crate::error::Error>(clip)
                    },
                ))
                .await?;
                let mut computed = Vec::with_capacity(clips.len());
                for (clip, mm_hash) in clips.into_iter().zip(hashes) {
                    computed.push(
                        self.preprocess_video_item(support, clip, mm_hash, model_dtype).await?,
                    );
                }
                Ok(computed.into_iter().unzip())
            };
        self.prepare_media(
            Modality::Video,
            &support.placeholder,
            sources,
            mm_cache,
            compute,
        )
        .await
    }

    /// Preprocess one video clip and build its replacement and engine kwargs.
    pub(super) async fn preprocess_video_item(
        &self,
        support: &VisionModalitySupport,
        clip: Arc<VideoClip>,
        mm_hash: String,
        model_dtype: ModelDtype,
    ) -> Result<(PromptReplacement, PreparedItem)> {
        let preprocessed = self.preprocess_video_clip(support, Arc::clone(&clip)).await?;
        // Hand the replacement hook the clip's decoder-side sampling so
        // temporal groups are stamped with the actually-sampled frames'
        // times. A clip whose decoder reported no sampling (`None`)
        // gets synthetic stamps, from its effective rate where the spec
        // reads it, and a spec without a media-aware hook ignores this
        // entirely.
        let media = [MediaItemInfo {
            video_sampling: clip.sampling.clone(),
            video_sample_fps: Some(clip.sample_fps),
            video_frame_count: Some(
                clip.rgb_video().map_or(clip.frames.len(), |rgb| rgb.frames.len()),
            ),
        }];
        let mut clip_replacements = support.spec.prompt_replacements_with_media(
            &self.context,
            &preprocessed,
            &media,
            &support.config,
        )?;
        if clip_replacements.len() != 1 {
            bail_multimodal!(
                "expected exactly one prompt replacement per video clip, got {}",
                clip_replacements.len()
            );
>>>>>>> origin/main
        }
        let item = build_video_item(support, preprocessed, mm_hash, model_dtype)?;
        Ok((clip_replacements.pop().unwrap(), item))
    }

    /// Add the per-group `timestamps` the Qwen3-VL family declares as
    /// placeholder metadata, so an EC consumer that receives this item as
    /// metadata only can rebuild the same `<t seconds>` prompt.
    fn attach_qwen3_vl_timestamps(
        &self,
        support: &VisionModalitySupport,
        clip: &VideoClip,
        grid_t: usize,
        item: &mut PreparedItem,
    ) -> Result<()> {
        let temporal_patch_size = support
            .config
            .temporal_patch_size
            .or_else(|| {
                self.context.config["vision_config"]["temporal_patch_size"]
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
            })
            .unwrap_or(2)
            .max(1);
        let sample_fps = support
            .config
            .get_extra::<f64>("fps")
            .filter(|fps| fps.is_finite() && *fps > 0.0)
            .unwrap_or(2.0);
        let stamps = qwen3_vl_group_timestamps(
            clip.sampling.as_ref(),
            grid_t,
            temporal_patch_size,
            sample_fps,
        );
        let tensor = WireTensor::from_f32(
            vec![stamps.len()],
            stamps.into_iter().map(|seconds| seconds as f32).collect(),
        )
        .map_err(|error| multimodal!("video timestamps: {error}"))?;
        item.data.insert(
            "timestamps".to_string(),
            MmFieldElem {
                data: Some(MmKwargValue::Tensor(tensor)),
                field: MmField::Batched(MmBatchedField { keep_on_cpu: true }),
            },
        );
        Ok(())
    }

    /// Preprocess one decoded video clip with the model's resolved vision
    /// processor.
    async fn preprocess_video_clip(
        &self,
        support: &VisionModalitySupport,
        clip: Arc<VideoClip>,
    ) -> Result<PreprocessedEncoderInputs> {
        let processor = Arc::clone(&support.processor);
        let needs_frame_indices = support.spec.field_layout_for("frames_indices").is_some();

        tokio::task::spawn_blocking(move || {
            // Request-scoped clip facts travel per call; the checkpoint's
            // config is bound in the processor.
            let clip_options = VideoClipOptions {
                sample_fps: clip.sample_fps,
                max_long_side_pixel: clip.max_long_side_pixel,
            };
            // Prefer the borrowed-RGB fast path, which avoids materializing a
            // `DynamicImage` per sampled frame after media decode.
            if let Some(rgb_video) = clip.rgb_video() {
                match rgb_video.frame_refs() {
                    Ok(frame_refs) => {
                        match processor.preprocess_video_rgb_sampled(
                            &frame_refs,
                            &clip_options,
                            clip.sampling.as_ref(),
                        ) {
                            Ok(preprocessed) => return Ok(preprocessed),
                            Err(error) => warn!(
                                error = %error.as_report(),
                                "RGB video preprocessing fast path failed; falling back to materialized frames"
                            ),
                        }
                    }
                    Err(error) => warn!(
                        error,
                        "RGB video frame refs are invalid; falling back to materialized frames"
                    ),
                }
            }

            let frames = clip.materialized_frames().map_err(|error| multimodal!("{error}"))?;
            if needs_frame_indices {
                let frames = frames.iter().map(|frame| frame.to_rgb8()).collect::<Vec<_>>();
                let frame_refs = frames
                    .iter()
                    .map(|frame| RgbFrameRef {
                        width: frame.width(),
                        height: frame.height(),
                        data: frame.as_raw(),
                    })
                    .collect::<Vec<_>>();
                Ok(processor.preprocess_video_rgb_sampled(
                    &frame_refs,
                    &clip_options,
                    clip.sampling.as_ref(),
                )?)
            } else {
                Ok(processor.preprocess_video(&frames, &clip_options)?)
            }
        })
        .await
        .map_err(|error| multimodal!("video preprocessing task failed: {error}"))?
    }
}

/// Spec name of the Qwen3-VL family (also Qwen3.5 / 3.6) in llm-multimodal.
const QWEN3_VL_SPEC: &str = "qwen3_vl";

/// `t` of a one-clip batch's `video_grid_thw`.
fn first_video_grid_t(preprocessed: &PreprocessedEncoderInputs) -> Option<usize> {
    match preprocessed.model_specific.get("video_grid_thw") {
        Some(ModelSpecificValue::IntTensor { data, shape })
            if shape.last() == Some(&3) && data.len() >= 3 =>
        {
            usize::try_from(data[0]).ok().filter(|t| *t > 0)
        }
        _ => None,
    }
}

/// Seconds of each of `grid_t` temporal groups, the rule llm-multimodal stamps
/// into the Qwen3-VL prompt and vLLM's Python processor uses: a sampled frame's
/// time is its source index over the source rate, a group takes the mean of its
/// first and last frame, and a trailing partial group repeats the last frame.
/// Without decoder sampling the frames are evenly spaced at `sample_fps`.
fn qwen3_vl_group_timestamps(
    sampling: Option<&VideoSamplingInfo>,
    grid_t: usize,
    temporal_patch_size: usize,
    sample_fps: f64,
) -> Vec<f64> {
    let sampling = sampling.filter(|sampling| {
        sampling.source_fps.is_finite()
            && sampling.source_fps > 0.0
            && !sampling.frame_indices.is_empty()
    });
    match sampling {
        Some(sampling) => {
            let indices = &sampling.frame_indices;
            let last = indices[indices.len() - 1];
            let seconds = |index: usize| index as f64 / sampling.source_fps;
            (0..grid_t)
                .map(|group| {
                    let first = group * temporal_patch_size;
                    let end = first + temporal_patch_size - 1;
                    let first = indices.get(first).copied().unwrap_or(last);
                    let end = indices.get(end).copied().unwrap_or(last);
                    (seconds(first) + seconds(end)) / 2.0
                })
                .collect()
        }
        None => (0..grid_t)
            .map(|group| {
                (group as f64 * temporal_patch_size as f64
                    + (temporal_patch_size as f64 - 1.0) / 2.0)
                    / sample_fps
            })
            .collect(),
    }
}

/// Convert one preprocessed video clip into engine kwargs.
///
/// The clip is a batch of one, so no per-item slicing is required: the
/// primary tensor ships as a full-range flat field (the engine re-batches
/// flat fields by concatenating along the declared dim, matching vLLM's
/// `flat_from_sizes` treatment of video patches), and batched metadata
/// tensors drop their singleton batch axis.
fn build_video_item(
    support: &VisionModalitySupport,
    preprocessed: PreprocessedEncoderInputs,
    mm_hash: String,
    model_dtype: ModelDtype,
) -> Result<PreparedItem> {
    let tensors = tensor::collect_tensors(preprocessed, support.spec.primary_key(), model_dtype)?;

    let mut data = MmKwargsItem::new();
    for (key, tensor) in tensors {
        let model_key = support.spec.renamed_metadata.get(&key).cloned();
        let keep_on_cpu = model_key.is_some() || support.spec.keep_on_cpu_keys.contains(&key);
        let (value, field) = match support.spec.field_layout_for(&key) {
            Some(FieldLayout::Batched) => (
                tensor.batched_wire_value_at(0)?,
                MmField::Batched(MmBatchedField { keep_on_cpu }),
            ),
            Some(FieldLayout::Flat { .. }) => {
                let len = tensor
                    .first_dim()
                    .ok_or_else(|| multimodal!("flat video input `{key}` is not a tensor"))?;
                (
                    (&tensor).try_into()?,
                    MmField::Flat(MmFlatField {
                        slices: vec![MmSlice::Slice(SliceSpec {
                            start: Some(0),
                            stop: Some(len as isize),
                            step: None,
                        })],
                        dim: 0,
                        keep_on_cpu,
                    }),
                )
            }
            None => (
                (&tensor).try_into()?,
                MmField::Shared(MmSharedField {
                    batch_size: 1,
                    keep_on_cpu,
                }),
            ),
        };

        data.insert(
            model_key.unwrap_or(key),
            MmFieldElem {
                data: Some(value),
                field,
            },
        );
    }

    Ok(PreparedItem { data, mm_hash })
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::collections::HashMap;
    use std::sync::Arc;

    use llm_multimodal::ModelSpecificValue;
    use ndarray::ArrayD;
    use vllm_engine_core_client::protocol::multimodal::MmKwargValue;

    use super::super::tests::{
        QWEN3_IMAGE_PAD_ID, QWEN3_VIDEO_PAD_ID, qwen3_vl_info, qwen3_vl_tokenizer, test_info,
    };
    use super::super::{MultimodalConfigFiles, MultimodalModelInfo};
    use super::*;
    use crate::error::Error;

    #[test]
    fn qwen3_vl_timestamps_average_each_temporal_group() {
        // Frames 0, 15, 30, 45, 60 of a 30 fps source; the trailing partial
        // group repeats frame 60, as the Python processor pads indices.
        let sampling = VideoSamplingInfo {
            source_fps: 30.0,
            frame_indices: vec![0, 15, 30, 45, 60],
        };
        assert_eq!(
            qwen3_vl_group_timestamps(Some(&sampling), 3, 2, 2.0),
            [0.25, 1.25, 2.0]
        );
        // No decoder sampling: frames evenly spaced at the sampling rate.
        assert_eq!(
            qwen3_vl_group_timestamps(None, 3, 2, 2.0),
            [0.25, 1.25, 2.25]
        );
        let broken = VideoSamplingInfo {
            source_fps: 0.0,
            frame_indices: vec![0, 1],
        };
        assert_eq!(qwen3_vl_group_timestamps(Some(&broken), 1, 2, 4.0), [0.125]);
    }

    #[test]
    fn from_paths_resolves_video_config_from_dedicated_file_or_processor_config() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.json");
        std::fs::write(
            &config_path,
            serde_json::json!({
                "model_type": "qwen3_vl",
                "image_token_id": QWEN3_IMAGE_PAD_ID,
                "video_token_id": QWEN3_VIDEO_PAD_ID,
            })
            .to_string(),
        )
        .unwrap();

        let info_for = |files: MultimodalConfigFiles<'_>| {
            MultimodalModelInfo::from_paths(
                "qwen3-vl-test".to_string(),
                Some("qwen3_vl".to_string()),
                files,
                Arc::new(qwen3_vl_tokenizer()),
                std::collections::HashMap::new(),
                &std::collections::HashMap::new(),
                &Default::default(),
                &crate::multimodal::models::test_helpers::builtin(),
            )
        };

        // Dedicated video preprocessor config file.
        let video_config_path = dir.path().join("video_preprocessor_config.json");
        std::fs::write(&video_config_path, r#"{"size":{"shortest_edge":128}}"#).unwrap();
        let info = info_for(MultimodalConfigFiles {
            config: Some(&config_path),
            video_preprocessor_config: Some(&video_config_path),
            ..Default::default()
        })
        .unwrap()
        .unwrap();
        assert!(info.video.is_some());

        // `video_processor` section of the combined processor config.
        let processor_config_path = dir.path().join("processor_config.json");
        std::fs::write(
            &processor_config_path,
            r#"{"video_processor":{"size":{"shortest_edge":128}}}"#,
        )
        .unwrap();
        let info = info_for(MultimodalConfigFiles {
            config: Some(&config_path),
            processor_config: Some(&processor_config_path),
            ..Default::default()
        })
        .unwrap()
        .unwrap();
        assert!(info.video.is_some());

        // Neither source: video support still resolves on the image config.
        let info = info_for(MultimodalConfigFiles {
            config: Some(&config_path),
            ..Default::default()
        })
        .unwrap()
        .unwrap();
        assert!(info.video.is_some());

        // Malformed dedicated file is a real error, not a silent fallback.
        std::fs::write(&video_config_path, r#"{"size""#).unwrap();
        let error = match info_for(MultimodalConfigFiles {
            config: Some(&config_path),
            video_preprocessor_config: Some(&video_config_path),
            ..Default::default()
        }) {
            Err(error) => error,
            Ok(_) => panic!("malformed video preprocessor config should fail"),
        };
        assert_matches!(
            error,
            Error::Multimodal(message)
                if message.contains(&format!("failed to parse {}", video_config_path.display()))
        );
    }

    #[test]
    fn build_video_item_names_primary_tensor_and_layouts() {
        let info = qwen3_vl_info();
        // One clip flattened to 6 patches with 4 features each.
        let preprocessed = PreprocessedEncoderInputs {
            encoder_input: ArrayD::zeros(vec![6, 4]).into(),
            feature_token_counts: vec![6],
            item_sizes: vec![(32, 32)],
            model_specific: HashMap::from([
                (
                    "video_grid_thw".to_string(),
                    ModelSpecificValue::int_2d(vec![1, 2, 3], 1, 3),
                ),
                (
                    "patches_per_video".to_string(),
                    ModelSpecificValue::int_1d(vec![6]),
                ),
            ]),
        };

        let item = build_video_item(
            info.video.as_ref().unwrap(),
            preprocessed,
            "<hash>".to_string(),
            ModelDtype::Float32,
        )
        .unwrap();

        let primary = &item.data[VIDEO_PRIMARY_KEY];
        assert_matches!(
            &primary.field,
            MmField::Flat(MmFlatField { slices, dim: 0, .. })
                if matches!(
                    slices.as_slice(),
                    [MmSlice::Slice(SliceSpec { start: Some(0), stop: Some(6), step: None })]
                )
        );

        // Batched metadata drops its singleton batch axis per item.
        let grid = &item.data["video_grid_thw"];
        assert_matches!(&grid.field, MmField::Batched(_));
        let MmKwargValue::Tensor(grid_tensor) = grid.data.as_ref().unwrap() else {
            panic!("expected tensor value for video_grid_thw");
        };
        assert_eq!(grid_tensor.shape, vec![3]);

        assert_eq!(item.mm_hash, "<hash>");
    }

    /// Qwen2.5-VL reads the seconds per temporal grid as `second_per_grid_ts`.
    /// Qwen2-VL shares its processor but must not get them: its model would
    /// scale the temporal positions, which Python leaves alone.
    #[test]
    fn seconds_per_grid_reach_qwen2_5_vl_but_not_qwen2_vl() {
        for (model_type, sent) in [("qwen2_5_vl", true), ("qwen2_vl", false)] {
            let config = serde_json::json!({
                "model_type": model_type,
                "image_token_id": QWEN3_IMAGE_PAD_ID,
                "video_token_id": QWEN3_VIDEO_PAD_ID,
            });
            let info = test_info(model_type, config, qwen3_vl_tokenizer());
            let support = info.video.as_ref().unwrap();
            let frames = vec![image::DynamicImage::new_rgb8(56, 56); 4];
            let clip = VideoClipOptions {
                sample_fps: 1.6,
                max_long_side_pixel: None,
            };
            let preprocessed = support.processor.preprocess_video(&frames, &clip).unwrap();
            let item =
                build_video_item(support, preprocessed, "<hash>".into(), ModelDtype::Float32)
                    .unwrap();

            let seconds = item.data.get("second_per_grid_ts");
            assert_eq!(seconds.is_some(), sent, "{model_type}");
            assert_eq!(item.data.contains_key("video_second_per_grid"), !sent);
            if let Some(seconds) = seconds {
                assert_matches!(&seconds.field, MmField::Batched(field) if field.keep_on_cpu);
                let Some(MmKwargValue::Tensor(tensor)) = &seconds.data else {
                    panic!("second_per_grid_ts should be a tensor");
                };
                assert!(tensor.shape.is_empty());
                assert_eq!(
                    tensor.data.as_raw_view().unwrap()[..],
                    1.25_f32.to_ne_bytes()
                );
            }
        }
    }

    /// GLM-5.3-Flash stamps each temporal group with the whole second of its
    /// first sampled frame when the decoder reported the sampling, and falls
    /// back to per-grid synthetic stamps derived from the clip's sampled
    /// rate when it did not.
    #[tokio::test]
    async fn glm_video_timestamps_follow_the_sampled_frames_or_fall_back() {
        use image::{DynamicImage, Rgb, RgbImage};
        use llm_multimodal::{VideoSamplingInfo, VideoSource};

        use super::super::tests::{glm53_flash_info, glm53_flash_video_config};

        let info = glm53_flash_info(glm53_flash_video_config());
        let clip = |sampling: Option<VideoSamplingInfo>| {
            let frames = (0..8)
                .map(|_| DynamicImage::ImageRgb8(RgbImage::from_pixel(80, 40, Rgb([128; 3]))))
                .collect::<Vec<_>>();
            // Use a clip sampled at 1 fps to exercise the fallback timestamp path.
            Arc::new(
                VideoClip::new_with_sample_fps(
                    frames,
                    bytes::Bytes::from_static(b"video"),
                    VideoSource::InlineBytes,
                    "<hash>".to_string(),
                    1.0,
                )
                .with_sampling(sampling),
            )
        };

        // Eight frames the loader picked from a 30 fps source; the temporal
        // groups of two start at frames 0, 17, 35, 53.
        let support = info.video.as_ref().unwrap();
        let (sampled, _) = info
            .preprocess_video_item(
                support,
                clip(Some(VideoSamplingInfo {
                    source_fps: 30.0,
                    frame_indices: vec![0, 8, 17, 26, 35, 44, 53, 62],
                })),
                "content:<hash>".to_string(),
                ModelDtype::Float32,
            )
            .await
            .unwrap();
        let (fallback, _) = info
            .preprocess_video_item(
                support,
                clip(None),
                "content:<hash>".to_string(),
                ModelDtype::Float32,
            )
            .await
            .unwrap();

        let text = |replacement: &PromptReplacement| {
            let ids: Vec<u32> = replacement.tokens.iter().map(|&token| token as u32).collect();
            info.context.tokenizer().decode(&ids, false).unwrap()
        };
        let sampled_text = text(&sampled);
        let fallback_text = text(&fallback);

        // Sampled: group-start frames 0, 17, 35, 53 at 30 fps land in whole
        // seconds 0, 0, 1, 1.
        assert!(sampled_text.contains("1.0 seconds"));
        assert!(!sampled_text.contains("2.0 seconds"));
        // Fallback: the clip's seconds per grid (temporal 2 at fps 1) stamp
        // groups synthetically.
        assert!(fallback_text.contains("2.0 seconds"));

        expect_test::expect!["<|begin_of_image|><|image|><|image|><|image|><|image|><|image|><|image|><|end_of_image|>0.0 seconds<|begin_of_image|><|image|><|image|><|image|><|image|><|image|><|image|><|end_of_image|>0.0 seconds<|begin_of_image|><|image|><|image|><|image|><|image|><|image|><|image|><|end_of_image|>1.0 seconds<|begin_of_image|><|image|><|image|><|image|><|image|><|image|><|image|><|end_of_image|>1.0 seconds"]
        .assert_eq(&sampled_text);
        expect_test::expect!["<|begin_of_image|><|image|><|image|><|image|><|image|><|image|><|image|><|end_of_image|>0.0 seconds<|begin_of_image|><|image|><|image|><|image|><|image|><|image|><|image|><|end_of_image|>2.0 seconds<|begin_of_image|><|image|><|image|><|image|><|image|><|image|><|image|><|end_of_image|>4.0 seconds<|begin_of_image|><|image|><|image|><|image|><|image|><|image|><|image|><|end_of_image|>6.0 seconds"]
        .assert_eq(&fallback_text);
    }

    /// Nemotron's reference layout needs the decoder's source frame indices,
    /// and the engine embeds the whole replacement.
    #[tokio::test]
    async fn nemotron_video_carries_frame_indices_and_embeds_the_whole_replacement() {
        use llm_multimodal::types::{DecodedRgbFrame, DecodedRgbVideo};
        use llm_multimodal::{Modality, VideoSamplingInfo, VideoSource};

        use super::super::expand::expand_prompt_token_ids;
        use super::super::tests::nemotron_omni_info;

        let info = nemotron_omni_info();
        let frame_len = 3 * 80 * 40;
        let video = DecodedRgbVideo::new(
            bytes::Bytes::from(vec![128; frame_len * 4]),
            (0..4)
                .map(|index| DecodedRgbFrame {
                    width: 80,
                    height: 40,
                    offset: index * frame_len,
                    len: frame_len,
                })
                .collect(),
        );
        let mut clip = VideoClip::new_rgb(
            video,
            bytes::Bytes::new(),
            VideoSource::InlineBytes,
            "<hash>".to_string(),
        )
        .with_sampling(Some(VideoSamplingInfo {
            source_fps: 30.0,
            frame_indices: vec![0, 30, 60, 90],
        }));
        clip.sample_fps = 1.0;
        // The same clip as decoded image frames, the decoder's last fallback.
        let image_clip = VideoClip::new_with_sample_fps(
            clip.materialized_frames().unwrap().into_owned(),
            bytes::Bytes::new(),
            VideoSource::InlineBytes,
            "<hash>".to_string(),
            1.0,
        )
        .with_sampling(clip.sampling.clone());
        let support = info.video.as_ref().unwrap();
        let prepare = async |clip| {
            let (replacement, item) = info
                .preprocess_video_item(
                    support,
                    Arc::new(clip),
                    "content:<hash>".to_string(),
                    ModelDtype::Float32,
                )
                .await
                .unwrap();
            PreparedMedia::from_preprocessed(
                Modality::Video,
                support.placeholder.clone(),
                vec![replacement],
                vec![item],
            )
        };
        let from_images = prepare(image_clip).await;
        let prepared = prepare(clip).await;
        assert_eq!(
            from_images.replacements[0].tokens,
            prepared.replacements[0].tokens
        );
        assert_eq!(from_images.items[0].data, prepared.items[0].data);

        let data = &prepared.items[0].data;
        let Some(MmKwargValue::Tensor(indices)) = data["frames_indices"].data.as_ref() else {
            panic!("frames_indices should be a tensor");
        };
        let indices = indices
            .data
            .as_raw_view()
            .unwrap()
            .as_chunks()
            .0
            .iter()
            .copied()
            .map(i64::from_ne_bytes)
            .collect::<Vec<_>>();
        assert_eq!(indices, [0, 30, 60, 90]);

        let Some(MmKwargValue::Tensor(duration)) = data["frame_duration_ms"].data.as_ref() else {
            panic!("frame_duration_ms should be a tensor");
        };
        assert_eq!(
            duration.data.as_raw_view().unwrap()[..],
            33_i64.to_ne_bytes()
        );

        // Two tubelets of two frames, stamped with the frames' source times.
        // An 80x40 frame gets a 22x44 patch grid, or 11x22 tokens.
        let ids: Vec<u32> =
            prepared.replacements[0].tokens.iter().map(|&token| token as u32).collect();
        let text = info.context.tokenizer().decode(&ids, false).unwrap();
        assert_eq!(text.matches("<image>").count(), 2 * 11 * 22);
        expect_test::expect![[r#"
            Frame 1 sampled at 0.00 seconds and frame 2 sampled at 0.99 seconds: <img></img>
            Frame 3 sampled at 1.98 seconds and frame 4 sampled at 2.97 seconds: <img></img>"#]]
        .assert_eq(&text.replace("<image>", ""));

        let mut tokens = vec![11, 1030];
        let ranges = expand_prompt_token_ids(&mut tokens, &[prepared]).unwrap();
        let range = &ranges[&Modality::Video][0];
        assert_eq!((range.offset, range.length), (1, ids.len()));
        let mask = range.is_embed.as_ref().expect("video embedding mask");
        let expected = ids.iter().map(|&id| u8::from(id == 1018)).collect::<Vec<_>>();
        assert_eq!(mask.data.as_raw_view().unwrap(), expected.as_slice());
    }
}
