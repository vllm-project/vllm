// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Image-modality preparation: batch preprocessing and per-item feature
//! build.

use std::sync::Arc;

use llm_multimodal::{
    ImageFetchConfig, ImageFrame, ImageSource, MediaConnector, Modality, PreprocessedEncoderInputs,
    VisionPreprocessingContext,
};

use super::tensor::TensorEncoding;
use super::timing::MM_STAGE_TARGET;
use super::{
    MmModality, MmProcessorCache, MultimodalModelInfo, PreparedMedia, RawMediaInput,
    VisionModalitySupport,
};
use crate::error::{Result, multimodal};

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
        encoding: TensorEncoding,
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
                support.spec.build_batch(&self.context, preprocessed, hashes, encoding)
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
        let prepare_one = async |info: &MultimodalModelInfo, encoding: TensorEncoding| {
            let support = info.image.as_ref().unwrap();
            let preprocessed = info
                .preprocess_images(
                    support,
                    &[solid_frame([255, 128, 7])],
                    VisionPreprocessingContext::default(),
                )
                .await
                .unwrap();
            let (_, mut items) = support
                .spec
                .build_batch(
                    &info.context,
                    preprocessed,
                    vec!["content:image".to_string()],
                    encoding,
                )
                .unwrap();
            items.pop().unwrap()
        };

        let glm = glm53_flash_info(Default::default());
        glm.validate_mm_device_do_normalize().unwrap();
        let item = prepare_one(
            &glm,
            TensorEncoding {
                float_dtype: ModelDtype::Float32,
                device_do_normalize: true,
            },
        )
        .await;
        let Some(MmKwargValue::Tensor(primary)) = item.data[IMAGE_PRIMARY_KEY].data.as_ref() else {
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
        let item = prepare_one(&qwen, TensorEncoding::float(ModelDtype::Float32)).await;
        let Some(MmKwargValue::Tensor(primary)) = item.data[IMAGE_PRIMARY_KEY].data.as_ref() else {
            panic!("Qwen image primary input should be a tensor");
        };
        assert_eq!(primary.dtype, TensorDtype::F32);
    }
}
