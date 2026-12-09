// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Step3-VL vision model contract (also used by Step5-VL in vLLM).
//!
//! Mirrors vLLM's `transformers_utils/processors/step3_vl.py`: each `<im_patch>`
//! placeholder expands to per-patch spans (`<patch_start>` + 81 embed tokens +
//! `<patch_end>`, with `<patch_newline>` after row-final patches) followed by the
//! global-view span (`<im_start>` + 169 embed tokens + `<im_end>`). The per-image
//! patch counts and newline flags come from each item's patch grid.

use dynamo_multimodal::models::clip::ClipPipeline;
use dynamo_multimodal::models::qwen_vl::Resampler;
use dynamo_multimodal::processor::{
    DecodedMedia, ExpansionPart, Geometry, MediaMetadata, MmFamilyProcessor, ProcessedItem,
    TokenLayout,
};
use dynamo_multimodal::token_layout::layout_by_placeholder_with;
use dynamo_multimodal::{MmError, Result};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use self::processor::{RgbView, newline_mask};
use super::Checkpoint;

mod processor;

const IMAGE_TOKEN: &str = "<im_patch>";
const IMAGE_START_TOKEN: &str = "<im_start>";
const IMAGE_END_TOKEN: &str = "<im_end>";
const PATCH_START_TOKEN: &str = "<patch_start>";
const PATCH_END_TOKEN: &str = "<patch_end>";
const PATCH_NEWLINE_TOKEN: &str = "<patch_newline>";

// Defaults from Step3VLImageProcessor; the processor reads overrides from
// the image processor config and falls back to these values.
const DEFAULT_IMAGE_SIZE: u32 = 728;
const DEFAULT_PATCH_SIZE: u32 = 504;
const DEFAULT_NUM_IMAGE_FEATURE_SIZE: usize = 169;
const DEFAULT_NUM_PATCH_FEATURE_SIZE: usize = 81;

const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// The ids of the six multimodal special tokens.
struct TokenIds {
    image: i32,
    image_start: i32,
    image_end: i32,
    patch_start: i32,
    patch_end: i32,
    patch_newline: i32,
}

/// Step3-VL per-image transform and prompt expansion (also the Step5-VL
/// frontend in vLLM).
pub(crate) struct Step3VLProcessor {
    /// Normalizes the square global view.
    image_view: ClipPipeline,
    /// Normalizes each square patch.
    patch_view: ClipPipeline,
    num_image_feature_size: usize,
    num_patch_feature_size: usize,
    enable_patch: bool,
    tokens: TokenIds,
}

impl Step3VLProcessor {
    /// Ok(None) when config.json's model_type is not this family.
    pub(crate) fn from_checkpoint(ckpt: &Checkpoint<'_>) -> Result<Option<Self>> {
        if !matches!(ckpt.model_type, "step3_vl" | "step5_vl" | "step_robotics") {
            return Ok(None);
        }
        let token = |name: &str| {
            (ckpt.token_id)(name)
                .and_then(|id| i32::try_from(id).ok())
                .ok_or_else(|| MmError::invalid_input(format!("step3_vl: no token id for {name}")))
        };
        let tokens = TokenIds {
            image: token(IMAGE_TOKEN)?,
            image_start: token(IMAGE_START_TOKEN)?,
            image_end: token(IMAGE_END_TOKEN)?,
            patch_start: token(PATCH_START_TOKEN)?,
            patch_end: token(PATCH_END_TOKEN)?,
            patch_newline: token(PATCH_NEWLINE_TOKEN)?,
        };

        let config = ckpt.image_processor;
        let image_size = setting(config, "image_size").unwrap_or(DEFAULT_IMAGE_SIZE);
        let patch_size = config
            .and_then(|config| config.get("patch_size"))
            .map(|size| size.get("height").unwrap_or(size))
            .and_then(|size| u32::deserialize(size).ok())
            .unwrap_or(DEFAULT_PATCH_SIZE);
        let view = |size| {
            let (mean, std) = (CLIP_MEAN.map(|m| m as f32), CLIP_STD.map(|s| s as f32));
            ClipPipeline::new(size, [size, size], mean, std, Resampler::AtenU8)
        };
        Ok(Some(Self {
            image_view: view(image_size)?,
            patch_view: view(patch_size)?,
            num_image_feature_size: setting(config, "num_image_feature_size")
                .unwrap_or(DEFAULT_NUM_IMAGE_FEATURE_SIZE),
            num_patch_feature_size: setting(config, "num_patch_feature_size")
                .unwrap_or(DEFAULT_NUM_PATCH_FEATURE_SIZE),
            enable_patch: setting(config, "enable_patch").unwrap_or(true),
            tokens,
        }))
    }

    /// Mirrors Step3VLProcessor.get_image_repl_feature_ids: patch spans
    /// first, then the global-view span.
    fn expansion(&self, grid: [u32; 3]) -> Vec<ExpansionPart> {
        let t = &self.tokens;
        let mut parts = Vec::new();
        for newline in newline_mask(grid) {
            parts.push(ExpansionPart::Literal(vec![t.patch_start]));
            parts.push(ExpansionPart::Feature {
                id: t.image,
                n: self.num_patch_feature_size,
            });
            parts.push(ExpansionPart::Literal(if newline {
                vec![t.patch_end, t.patch_newline]
            } else {
                vec![t.patch_end]
            }));
        }
        parts.push(ExpansionPart::Literal(vec![t.image_start]));
        parts.push(ExpansionPart::Feature {
            id: t.image,
            n: self.num_image_feature_size,
        });
        parts.push(ExpansionPart::Literal(vec![t.image_end]));
        parts
    }
}

/// `key` of the image processor config; `None` when absent or of another type.
fn setting<T: DeserializeOwned>(config: Option<&Value>, key: &str) -> Option<T> {
    T::deserialize(config?.get(key)?).ok()
}

impl MmFamilyProcessor for Step3VLProcessor {
    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        match *media {
            MediaMetadata::Image { width, height } => Ok(self.calculate_num_tokens(width, height)),
            _ => Err(MmError::unsupported("step3_vl supports only images")),
        }
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let DecodedMedia::Image { rgb, height, width } = media else {
            return Err(MmError::unsupported("step3_vl: expects an RGB image"));
        };
        let image = u32::try_from(*width)
            .ok()
            .zip(u32::try_from(*height).ok())
            .and_then(|(width, height)| RgbView::from_raw(width, height, rgb.as_slice()))
            .ok_or_else(|| {
                MmError::invalid_input("step3_vl: rgb length does not match height * width * 3")
            })?;
        self.preprocess(&image)
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        layout_by_placeholder_with(
            input_ids,
            self.tokens.image,
            items.len(),
            |item| match items[item].geometry {
                Some(Geometry::Grid(grid)) => Ok(self.expansion(grid)),
                _ => Err(MmError::internal("step3_vl: item has no patch grid")),
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use dynamo_multimodal::processor::{Modality, Tensor, TensorData};
    use dynamo_multimodal::token_layout::apply_layout;
    use serde_json::json;

    use super::*;

    const IM_PATCH: i32 = 100;
    const IM_START: i32 = 101;
    const IM_END: i32 = 102;
    const PATCH_START: i32 = 103;
    const PATCH_END: i32 = 104;
    const PATCH_NEWLINE: i32 = 105;

    fn step3_vocab(token: &str) -> Option<u32> {
        [
            ("<im_patch>", IM_PATCH),
            ("<im_start>", IM_START),
            ("<im_end>", IM_END),
            ("<patch_start>", PATCH_START),
            ("<patch_end>", PATCH_END),
            ("<patch_newline>", PATCH_NEWLINE),
        ]
        .into_iter()
        .find(|(name, _)| *name == token)
        .map(|(_, id)| id as u32)
    }

    fn from_checkpoint(
        model_type: &str,
        image_processor: Option<&Value>,
        token_id: &dyn Fn(&str) -> Option<u32>,
    ) -> Result<Option<Step3VLProcessor>> {
        let config = json!({"model_type": model_type});
        Step3VLProcessor::from_checkpoint(&Checkpoint {
            model_type,
            config: &config,
            image_processor,
            video_processor: None,
            token_id,
            token: &|_| None,
        })
    }

    /// The processor over the test vocabulary, with `image_processor` as its
    /// config.
    pub(super) fn processor(image_processor: Value) -> Step3VLProcessor {
        from_checkpoint("step5_vl", Some(&image_processor), &step3_vocab)
            .unwrap()
            .expect("step5_vl resolves")
    }

    /// The layout stub of an item with the `[1, rows, columns]` patch grid: no
    /// tensors, as a cached item carries.
    fn stub(grid: [u32; 3]) -> ProcessedItem {
        let empty = || Tensor {
            shape: vec![0],
            data: TensorData::F32(Vec::new()),
        };
        ProcessedItem {
            modality: Modality::Image,
            feature_token_count: 169 + 81 * (grid[1] * grid[2]) as usize,
            feature: empty(),
            aux: Vec::new(),
            geometry: Some(Geometry::Grid(grid)),
        }
    }

    fn expand(input_ids: &[i32], items: &[ProcessedItem]) -> (Vec<i32>, Vec<(u32, u32)>) {
        let processor = processor(json!({}));
        let layout = processor.layout(input_ids, items).unwrap();
        let counts: Vec<usize> = items.iter().map(|item| item.feature_token_count).collect();
        let expanded = apply_layout(input_ids, &layout, &counts, usize::MAX).unwrap();
        (expanded.input_ids, expanded.offsets)
    }

    #[test]
    fn resolves_step5_vl_step3_vl_and_step_robotics_model_types() {
        for model_type in ["step5_vl", "step3_vl", "step_robotics"] {
            let processor = from_checkpoint(model_type, None, &step3_vocab).unwrap();
            assert!(processor.is_some(), "{model_type}");
        }
    }

    #[test]
    fn does_not_resolve_unrelated_models() {
        let processor = from_checkpoint("step5", None, &step3_vocab).unwrap();
        assert!(processor.is_none());
    }

    #[test]
    fn from_checkpoint_requires_special_tokens_in_vocab() {
        let vocab = |token: &str| (token == "<im_patch>").then_some(IM_PATCH as u32);
        let result = from_checkpoint("step5_vl", None, &vocab);
        assert!(matches!(result, Err(MmError::InvalidInput { .. })));
    }

    #[test]
    fn takes_images_only() {
        let processor = processor(json!({}));
        let capabilities = processor.capabilities();
        assert!(capabilities.supports(Modality::Image));
        assert!(!capabilities.supports(Modality::Video));
        assert!(!capabilities.supports(Modality::Audio));
    }

    #[test]
    fn layout_expands_patches_and_global_view() {
        // Image 0: 2 patches, newline after the first; image 1: 1 patch, no newline.
        let (ids, offsets) = expand(
            &[7, IM_PATCH, IM_PATCH, 9],
            &[stub([1, 2, 1]), stub([1, 1, 1])],
        );

        let mut expected0 = vec![PATCH_START];
        expected0.extend(std::iter::repeat_n(IM_PATCH, 81));
        expected0.push(PATCH_END);
        expected0.push(PATCH_NEWLINE);
        expected0.push(PATCH_START);
        expected0.extend(std::iter::repeat_n(IM_PATCH, 81));
        expected0.push(PATCH_END);
        expected0.push(IM_START);
        expected0.extend(std::iter::repeat_n(IM_PATCH, 169));
        expected0.push(IM_END);

        let mut expected1 = vec![PATCH_START];
        expected1.extend(std::iter::repeat_n(IM_PATCH, 81));
        expected1.push(PATCH_END);
        expected1.push(IM_START);
        expected1.extend(std::iter::repeat_n(IM_PATCH, 169));
        expected1.push(IM_END);

        let mut expected = vec![7];
        expected.extend(&expected0);
        expected.extend(&expected1);
        expected.push(9);
        assert_eq!(ids, expected);
        let end0 = expected0.len() as u32;
        assert_eq!(
            offsets,
            [(1, end0), (end0 + 1, end0 + expected1.len() as u32)]
        );
    }

    #[test]
    fn layout_handles_zero_patches() {
        let (ids, _) = expand(&[IM_PATCH], &[stub([1, 0, 0])]);

        let mut expected = vec![IM_START];
        expected.extend(std::iter::repeat_n(IM_PATCH, 169));
        expected.push(IM_END);
        assert_eq!(ids, expected);
    }

    /// `<im_patch>` is both the prompt marker and the embed token; the other
    /// five special tokens are structural.
    #[test]
    fn layout_marks_only_im_patch_tokens_as_features() {
        let processor = processor(json!({}));
        let input_ids = [97, 32, IM_PATCH, 32, 98];
        let items = [stub([1, 2, 1])];
        let layout = processor.layout(&input_ids, &items).unwrap();
        let expanded = apply_layout(
            &input_ids,
            &layout,
            &[items[0].feature_token_count],
            usize::MAX,
        )
        .unwrap();

        // Two text tokens precede the marker; the span covers both patch spans
        // and the global-view span.
        let (start, end) = expanded.offsets[0];
        assert_eq!(start, 2);
        let span = &expanded.input_ids[start as usize..=end as usize];
        let mut features = vec![false; span.len()];
        for range in &expanded.feature_ranges[0] {
            features[(range.start - start) as usize..(range.end - start) as usize].fill(true);
        }
        let expected: Vec<bool> = span.iter().map(|&token| token == IM_PATCH).collect();
        assert_eq!(features, expected);
    }

    #[test]
    fn metadata_token_count_matches_processed_expansion() {
        let processor = processor(json!({}));
        for (width, height) in [
            (1008, 1008),
            (504, 1008),
            (2000, 300),
            (400, 300),
            (800, 300),
        ] {
            let media = DecodedMedia::Image {
                rgb: vec![120; width * height * 3],
                height,
                width,
            };
            let items = processor.process_items(&[IM_PATCH], &[media]).unwrap();
            let (ids, _) = expand(&[IM_PATCH], &items);
            let metadata = MediaMetadata::Image {
                width: width as u32,
                height: height as u32,
            };
            assert_eq!(
                processor.num_media_tokens(&metadata).unwrap(),
                ids.len(),
                "{width}x{height}"
            );
        }
    }
}
