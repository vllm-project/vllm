// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Image-modality preparation: batch preprocessing and per-item feature
//! build.

use std::sync::Arc;

use llm_multimodal::{ImageFrame, Modality, PreprocessedEncoderInputs, VisionPreprocessingContext};

use super::tensor::TensorEncoding;
use super::timing::MM_STAGE_TARGET;
use super::{
    MmModality, MmProcessorCache, MultimodalModelInfo, PreparedMedia, VisionModalitySupport,
};
use crate::error::{Result, multimodal};

/// Forward-kwargs name of the primary image encoder input.
pub(super) const IMAGE_PRIMARY_KEY: &str = "pixel_values";

impl MultimodalModelInfo {
    /// Preprocess all fetched image frames as one batch and build per-item
    /// features.
    #[tracing::instrument(
        name = "mm_stage",
        target = MM_STAGE_TARGET,
        skip_all,
        fields(stage = "preprocess_image")
    )]
    pub(super) async fn prepare_images(
        &self,
        frames: Vec<Arc<ImageFrame>>,
        uuids: Vec<Option<String>>,
        encoding: TensorEncoding,
        preprocessing_context: VisionPreprocessingContext,
        mm_cache: Option<&MmProcessorCache>,
    ) -> Result<PreparedMedia> {
        let support = self
            .image
            .as_ref()
            .ok_or_else(|| self.unsupported_modality(MmModality::Image))?;

        let sources = super::keyed_sources(frames, uuids, |media| &media.hash);
        self.prepare_media(
            Modality::Image,
            &support.placeholder,
            sources,
            mm_cache,
            async |misses| {
                let (frames, hashes): (Vec<_>, Vec<_>) = misses.into_iter().unzip();
                let preprocessed =
                    self.preprocess_images(support, &frames, preprocessing_context).await?;
                support.spec.build_batch(&self.context, preprocessed, hashes, encoding)
            },
        )
        .await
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

#[cfg(test)]
mod tests {
    use image::{DynamicImage, Rgb, RgbImage};
    use llm_multimodal::{ImageDetail, ImageSource};
    use vllm_engine_core_client::protocol::dtype::{ModelDtype, TensorDtype};
    use vllm_engine_core_client::protocol::multimodal::MmKwargValue;

    use super::super::tests::{glm53_flash_info, qwen3_vl_info};
    use super::*;

    fn solid_frame(pixel: [u8; 3]) -> Arc<ImageFrame> {
        Arc::new(ImageFrame::new(
            DynamicImage::ImageRgb8(RgbImage::from_pixel(28, 28, Rgb(pixel))),
            bytes::Bytes::new(),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            "image".to_string(),
        ))
    }

    #[tokio::test]
    async fn engine_capability_selects_raw_u8_or_float_images() {
        let glm = glm53_flash_info(Default::default());
        glm.validate_mm_device_do_normalize().unwrap();
        let prepared = glm
            .prepare_images(
                vec![solid_frame([255, 128, 7])],
                vec![None],
                TensorEncoding {
                    float_dtype: ModelDtype::Float32,
                    device_do_normalize: true,
                },
                VisionPreprocessingContext::default(),
                None,
            )
            .await
            .unwrap();
        let Some(MmKwargValue::Tensor(primary)) =
            prepared.items[0].data[IMAGE_PRIMARY_KEY].data.as_ref()
        else {
            panic!("GLM image primary input should be a tensor");
        };
        assert_eq!(primary.dtype, TensorDtype::U8);
        assert_eq!(primary.shape, [64, 3 * 2 * 14 * 14]);
        let row = [
            vec![255; 2 * 14 * 14],
            vec![128; 2 * 14 * 14],
            vec![7; 2 * 14 * 14],
        ]
        .concat();
        assert_eq!(
            primary.data.as_raw_view().unwrap().as_ref(),
            row.repeat(64).as_slice()
        );

        let qwen = qwen3_vl_info();
        let prepared = qwen
            .prepare_images(
                vec![solid_frame([255, 128, 7])],
                vec![None],
                TensorEncoding::float(ModelDtype::Float32),
                VisionPreprocessingContext::default(),
                None,
            )
            .await
            .unwrap();
        let Some(MmKwargValue::Tensor(primary)) =
            prepared.items[0].data[IMAGE_PRIMARY_KEY].data.as_ref()
        else {
            panic!("Qwen image primary input should be a tensor");
        };
        assert_eq!(primary.dtype, TensorDtype::F32);
    }
}
