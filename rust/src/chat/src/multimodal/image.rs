// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Image-modality preparation: batch preprocessing and per-item feature
//! build.

use std::sync::Arc;

use llm_multimodal::{
    ImageFrame, MediaConnector, Modality, PreprocessedEncoderInputs, VisionPreprocessingContext,
};
use vllm_engine_core_client::protocol::dtype::ModelDtype;

use super::timing::MM_STAGE_TARGET;
use super::{
    ImageInput, MmModality, MmProcessorCache, MultimodalModelInfo, PreparedMedia,
    VisionModalitySupport,
};
use crate::error::{Result, bail_mm_uuid_reference, multimodal};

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
        sources: Vec<(ImageInput, String)>,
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
        input: ImageInput,
        key: &str,
    ) -> Result<Arc<ImageFrame>> {
        let transparency = self.image_transparency();
        let (raw, detail, max_long_side_pixel) = match input {
            ImageInput::Fetched {
                raw,
                detail,
                max_long_side_pixel,
            } => (raw, detail, max_long_side_pixel),
            ImageInput::Deferred {
                source: Some(source),
                detail,
                max_long_side_pixel,
                ..
            } => (
                self.media_connector.fetch_image_bytes(source).await?,
                detail,
                max_long_side_pixel,
            ),
            ImageInput::Deferred {
                source: None,
                modality_index,
                ..
            } => {
                bail_mm_uuid_reference!(
                    "Cache miss for image at index {modality_index} but data is not provided."
                );
            }
        };
        let frame = MediaConnector::decode_image(
            raw.bytes,
            detail,
            max_long_side_pixel,
            transparency,
            raw.source,
        )?;
        if let Some(expected_hash) = key.strip_prefix("content:") {
            debug_assert_eq!(frame.hash, expected_hash);
        }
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
}
