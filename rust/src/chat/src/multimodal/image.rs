// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Image-modality preparation: batch preprocessing and per-item feature
//! build.

use std::collections::HashMap;
use std::sync::Arc;

use llm_multimodal::registry::ModelRegistryError;
use llm_multimodal::{
    ImageFetchConfig, ImageFrame, ImageSource, MediaConnector, Modality, PreprocessedEncoderInputs,
    PromptReplacement, VisionPreprocessingContext,
};
use vllm_engine_core_client::protocol::dtype::ModelDtype;

use super::timing::MM_STAGE_TARGET;
use super::{
    MmModality, MmProcessorCache, MultimodalModelInfo, PreparedMedia, RawMediaInput,
    VisionModalitySupport,
};
use crate::error::{Error, Result, multimodal};

/// Forward-kwargs name of the primary image encoder input.
pub(super) const IMAGE_PRIMARY_KEY: &str = "pixel_values";

impl MultimodalModelInfo {
    /// Decode and preprocess fetched image inputs as one batch, skipping
    /// decode and preprocessing on SHM cache hits.
    #[tracing::instrument(
        name = "mm_stage",
        target = MM_STAGE_TARGET,
        skip_all,
        fields(stage = "preprocess_image")
    )]
    pub(super) async fn prepare_images(
        &self,
        sources: Vec<(RawMediaInput<ImageSource, ImageFetchConfig>, String)>,
        model_dtype: ModelDtype,
        preprocessing_context: VisionPreprocessingContext,
        mm_cache: Option<&MmProcessorCache>,
    ) -> Result<PreparedMedia> {
        let support = self
            .image
            .as_ref()
            .ok_or_else(|| self.unsupported_modality(MmModality::Image))?;

        self.prepare_media(
            Modality::Image,
            &support.placeholder,
            sources,
            mm_cache,
            async |misses| {
                let (inputs, hashes): (Vec<_>, Vec<_>) = misses.into_iter().unzip();
                let frames = futures::future::try_join_all(
                    inputs
                        .into_iter()
                        .zip(&hashes)
                        .map(|(input, key)| self.decode_image_input(input, key)),
                )
                .await?;
                let preprocessed =
                    self.preprocess_images(support, &frames, preprocessing_context).await?;
                support.spec.build_batch(&self.context, preprocessed, hashes, model_dtype)
            },
        )
        .await
    }

    pub(super) async fn decode_image_input(
        &self,
        input: RawMediaInput<ImageSource, ImageFetchConfig>,
        key: &str,
    ) -> Result<Arc<ImageFrame>> {
        let (raw, cfg) = input
            .resolve_bytes(Modality::Image, |s| {
                self.media_connector.fetch_image_bytes(s)
            })
            .await?;
        let frame = MediaConnector::decode_image(
            raw.bytes,
            cfg.detail,
            cfg.max_long_side_pixel,
            cfg.transparency,
            raw.source,
        )?;
        debug_assert!(key.strip_prefix("content:").is_none_or(|h| frame.hash == h));
        Ok(frame)
    }

    /// Preprocess fetched image frames with the model's resolved vision
    /// processor.
    ///
    /// The processor work is CPU-heavy relative to request wiring, so it runs
    /// in a blocking task and returns owned tensors ready for wire
    /// conversion.
    async fn preprocess_images(
        &self,
        support: &VisionModalitySupport,
        image_frames: &[Arc<ImageFrame>],
        preprocessing_context: VisionPreprocessingContext,
    ) -> Result<PreprocessedEncoderInputs> {
        let processor = Arc::clone(&support.processor);
        let images = image_frames
            .iter()
            .map(|frame| frame.image().cloned())
            .collect::<std::result::Result<Vec<_>, _>>()?;

        // TODO: is it still necessary given that we've already in a dedicated runtime?
        tokio::task::spawn_blocking(move || {
            let images = images.iter().collect::<Vec<_>>();
            Ok(processor.preprocess_with_context(&images, &preprocessing_context)?)
        })
        .await
        .map_err(|error| multimodal!("image preprocessing task failed: {error}"))?
    }

    /// Whether this model's image placeholder layout can be derived from image
    /// header dimensions via `calculate_num_tokens` without decoding pixels.
    ///
    /// Explicit allowlist of specs verified against full pixel preprocessing in
    /// the exhaustive multimodal registry parity test. Excluded specs either
    /// need `model_specific` tensors from full preprocessing (`llama4`,
    /// `step3_vl`), depend on the request token budget (`nemotron_vl`,
    /// `nemotron_vl_tiled`), or expect `(width, height)` in `item_sizes`
    /// (`kimi_k3`). Under `llava`, checkpoints using the Pixtral vision tower
    /// require `model_specific["image_sizes"]` and are rejected cleanly via
    /// `InvalidPreprocessedField` in [`Self::plan_pre_expanded_images`].
    // TODO: use a processor/spec capability flag once llm-multimodal exposes one.
    pub(super) fn supports_lightweight_image_expansion(&self) -> bool {
        let Some(image) = &self.image else {
            return false;
        };
        matches!(
            image.spec.raw.name(),
            "deepseek_v41"
                | "gemma4"
                | "glm53_flash"
                | "hy_v4_vl"
                | "inkling"
                | "inkling2"
                | "kimi_k25"
                | "llava"
                | "llava_next"
                | "minimax_m3"
                | "muse_spark"
                | "phi3_v"
                | "qwen3_omni"
                | "qwen3_vl"
                | "qwen_vl"
        )
    }

    /// Read image headers only (no pixel decoding or tensor allocation),
    /// compute exact placeholder replacements, and return the prepared media
    /// alongside each image's encoded bytes and `content:<blake3>` hash.
    #[tracing::instrument(
        name = "mm_stage",
        target = MM_STAGE_TARGET,
        skip_all,
        fields(stage = "plan_image_placeholders")
    )]
    pub(super) async fn plan_pre_expanded_images(
        &self,
        sources: Vec<(RawMediaInput<ImageSource, ImageFetchConfig>, String)>,
    ) -> Result<(PreparedMedia, Vec<(bytes::Bytes, String)>)> {
        let support = self
            .image
            .as_ref()
            .ok_or_else(|| self.unsupported_modality(MmModality::Image))?;
        if !self.supports_lightweight_image_expansion() {
            return Err(Error::UnsupportedMultimodalContent(
                "lightweight image pre-expansion is not supported for this model",
            ));
        }

        let frames = futures::future::try_join_all(
            sources
                .into_iter()
                .map(|(input, key)| async move { self.decode_image_input(input, &key).await }),
        )
        .await?;

        let mut feature_token_counts = Vec::with_capacity(frames.len());
        let mut item_sizes = Vec::with_capacity(frames.len());
        let mut raw_and_hashes = Vec::with_capacity(frames.len());
        for frame in &frames {
            let size = frame.size();
            let tokens = support.processor.calculate_num_tokens(size.width, size.height)?;
            feature_token_counts.push(tokens);
            item_sizes.push((size.height, size.width));
            raw_and_hashes.push((frame.raw_bytes.clone(), format!("content:{}", frame.hash)));
        }

        let synthetic = PreprocessedEncoderInputs {
            encoder_input: ndarray::ArrayD::<f32>::zeros(vec![0]).into(),
            feature_token_counts,
            item_sizes,
            model_specific: HashMap::new(),
        };
        let replacements: Vec<PromptReplacement> = match support
            .spec
            .prompt_replacements_for(&self.context, &synthetic)
        {
            Ok(replacements) => replacements,
            Err(Error::MultimodalSpec(ModelRegistryError::InvalidPreprocessedField { .. })) => {
                return Err(Error::UnsupportedMultimodalContent(
                    "lightweight image pre-expansion is not supported for this model",
                ));
            }
            Err(error) => return Err(error),
        };
        if replacements.len() != raw_and_hashes.len() {
            return Err(multimodal!(
                "number of image prompt replacements {} does not match number of media items {}",
                replacements.len(),
                raw_and_hashes.len()
            ));
        }

        let prepared = PreparedMedia::from_preprocessed(
            Modality::Image,
            support.placeholder.clone(),
            replacements,
            Vec::new(),
        );
        Ok((prepared, raw_and_hashes))
    }
}
