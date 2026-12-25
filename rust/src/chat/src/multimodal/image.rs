// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Image-modality preparation: batch preprocessing and per-item feature
//! build.

use std::sync::Arc;

use llm_multimodal::{
    EncoderDtype, ImageFetchConfig, ImageFrame, ImageSource, MediaConnector, Modality,
    PreprocessedEncoderInputs, VisionPreprocessingContext,
};
use vllm_engine_core_client::protocol::dtype::ModelDtype;

use super::timing::MM_STAGE_TARGET;
use super::{
    MmCachePins, MmModality, MultimodalModelInfo, PreparedMedia, RawMediaInput,
    VisionModalitySupport,
};
use crate::error::{Result, multimodal};

/// Forward-kwargs name of the primary image encoder input.
pub(super) const IMAGE_PRIMARY_KEY: &str = "pixel_values";

impl MultimodalModelInfo {
    /// Decode and preprocess fetched image inputs, as one batch unless the
    /// model takes each image separately, skipping decode and preprocessing on
    /// SHM cache hits.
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
        mm_cache: Option<&MmCachePins>,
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
                let batch_size = if support.spec.separate_items {
                    1
                } else {
                    frames.len()
                };
                let (mut replacements, mut items) = (Vec::new(), Vec::new());
                for (frames, hashes) in frames.chunks(batch_size).zip(hashes.chunks(batch_size)) {
                    let preprocessed = self
                        .preprocess_images(support, frames, preprocessing_context, model_dtype)
                        .await?;
                    let (batch_replacements, batch_items) = support.spec.build_batch(
                        &self.context,
                        preprocessed,
                        hashes.to_vec(),
                        model_dtype,
                    )?;
                    replacements.extend(batch_replacements);
                    items.extend(batch_items);
                }
                Ok((replacements, items))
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
        model_dtype: ModelDtype,
    ) -> Result<PreprocessedEncoderInputs> {
        let processor = Arc::clone(&support.processor);
        let encoder_dtype = match model_dtype {
            ModelDtype::Float16 => EncoderDtype::Float16,
            ModelDtype::BFloat16 => EncoderDtype::BFloat16,
            ModelDtype::Float32 => EncoderDtype::Float32,
        };
        let image_frames = image_frames.to_vec();

        // TODO: is it still necessary given that we've already in a dedicated runtime?
        tokio::task::spawn_blocking(move || {
            let images = image_frames
                .iter()
                .map(|frame| frame.image())
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let preprocessed = match processor.preprocess_wire(&images, encoder_dtype) {
                Some(result) => result?,
                None => processor.preprocess_with_context(&images, &preprocessing_context)?,
            };
            Ok(preprocessed)
        })
        .await
        .map_err(|error| multimodal!("image preprocessing task failed: {error}"))?
    }
}
