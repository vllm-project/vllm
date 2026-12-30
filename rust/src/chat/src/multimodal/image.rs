// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Image-modality preparation: batch preprocessing and per-item feature
//! build.

use std::sync::Arc;

use itertools::izip;
use llm_multimodal::registry::ModelRegistryError;
use llm_multimodal::{
    EncoderDtype, ImageFetchConfig, ImageFrame, ImageSource, MediaConnector, MediaContentPart,
    Modality, PreprocessedEncoderInputs, PromptReplacement, VisionPreprocessingContext,
};
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_llm::EncodedImage;

use super::expand::expand_prompt_token_ids;
use super::timing::MM_STAGE_TARGET;
use super::{
    MmCachePins, MmModality, MultimodalModelInfo, PreparedMedia, RawMediaInput,
    VisionModalitySupport,
};
use crate::error::{Error, Result, bail_multimodal, multimodal};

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
                        .map(|(input, key)| self.decode_image_input(input, Some(key))),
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
        key: Option<&str>,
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
        debug_assert!(
            key.and_then(|key| key.strip_prefix("content:")).is_none_or(|h| frame.hash == h)
        );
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
            ImageFrame::decode_all(&image_frames)?;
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

    /// Expand the image placeholders of a prompt whose images a remote worker
    /// preprocesses, reading only each image's header. Returns the encoded
    /// images in prompt order.
    pub(super) async fn expand_encoded_images(
        &self,
        media_parts: Vec<MediaContentPart>,
        prompt_token_ids: &mut Vec<u32>,
    ) -> Result<Vec<EncodedImage>> {
        self.validate_mm_limits(&media_parts)?;
        let uuids = media_parts.iter().map(encoded_image_uuid).collect::<Result<Vec<_>>>()?;
        let support = self
            .image
            .as_ref()
            .ok_or_else(|| self.unsupported_modality(MmModality::Image))?;
        if !support.spec.expands_by_size {
            return Err(unsupported_expansion());
        }

        let mut frames = Vec::with_capacity(media_parts.len());
        for input in self.media_tracker().fetch_images(media_parts).await? {
            frames.push(self.decode_image_input(input, None).await?);
        }
        let prepared = PreparedMedia::from_preprocessed(
            Modality::Image,
            support.placeholder.clone(),
            self.image_replacements_by_size(support, &frames)?,
            Vec::new(),
        );
        let ranges = expand_prompt_token_ids(prompt_token_ids, &[prepared])?
            .remove(&Modality::Image)
            .unwrap_or_default();
        if ranges.len() != frames.len() {
            bail_multimodal!(
                "number of expanded image placeholders {} does not match number of images {}",
                ranges.len(),
                frames.len()
            );
        }
        Ok(izip!(frames, uuids, ranges)
            .map(|(frame, uuid, range)| EncodedImage {
                bytes: frame.raw_bytes.clone(),
                uuid,
                mm_hash: format!("content:{}", frame.hash),
                offset: range.offset,
                length: range.length,
            })
            .collect())
    }

    /// The replacements the spec would make from the images' preprocessed
    /// batch, made from a batch that has their sizes but no tensors.
    fn image_replacements_by_size(
        &self,
        support: &VisionModalitySupport,
        frames: &[Arc<ImageFrame>],
    ) -> Result<Vec<PromptReplacement>> {
        let sizes: Vec<_> =
            frames.iter().map(|frame| (frame.size().width, frame.size().height)).collect();
        let token_counts = sizes
            .iter()
            .map(|&(width, height)| support.processor.calculate_num_tokens(width, height))
            .collect::<std::result::Result<_, _>>()?;
        let batch = PreprocessedEncoderInputs::new(
            ndarray::ArrayD::<f32>::zeros(vec![0]),
            token_counts,
            sizes,
        );
        support
            .spec
            .prompt_replacements_for(&self.context, &batch)
            .map_err(|error| match error {
                // Some checkpoints of the spec need a field only preprocessing
                // fills, such as LLaVA with a Pixtral tower.
                Error::MultimodalSpec(ModelRegistryError::InvalidPreprocessedField { .. }) => {
                    unsupported_expansion()
                }
                error => error,
            })
    }
}

/// The error for an image whose placeholder only preprocessing can expand.
fn unsupported_expansion() -> Error {
    Error::UnsupportedMultimodalContent("images of this model with a remote worker")
}

/// The caller's uuid for an image a remote worker preprocesses, which must need
/// no more than its encoded bytes.
fn encoded_image_uuid(part: &MediaContentPart) -> Result<Option<String>> {
    let (uuid, max_long_side_pixel) = match part {
        MediaContentPart::ImageUrl {
            uuid,
            max_long_side_pixel,
            ..
        }
        | MediaContentPart::ImageBase64 {
            uuid,
            max_long_side_pixel,
            ..
        } => (uuid, *max_long_side_pixel),
        MediaContentPart::ImageData { uuid, .. } => (uuid, None),
        _ => {
            return Err(Error::UnsupportedMultimodalContent(
                "media other than images with a remote worker",
            ));
        }
    };
    if max_long_side_pixel.is_some() {
        return Err(Error::UnsupportedMultimodalContent(
            "max_long_side_pixel with a remote worker",
        ));
    }
    Ok(uuid.clone())
}
