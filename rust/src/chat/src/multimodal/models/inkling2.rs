// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Inkling2 image support, mirroring `vllm/models/inkling2/processing.py`.
//!
//! The renderer emits one `<|content_image|>` token per image. It is replaced
//! with `<|content_image|>` followed by `rows * cols` copies of the image pad
//! token; only the pad positions receive vision embeddings.

use std::borrow::Cow;

use dynamo_multimodal::processor::{
    DecodedMedia, ExpansionPart, MediaMetadata, MmFamilyProcessor, Modality, ProcessedItem, Tensor,
    TensorData, TokenLayout,
};
use dynamo_multimodal::token_layout::layout_by_placeholder_with;
use dynamo_multimodal::{MmError, Result};

use super::Checkpoint;
use crate::renderer::{INKLING2_LOOP_MODEL_TYPE, INKLING2_MODEL_TYPE};

const IMAGE_PLACEHOLDER: &str = "<|content_image|>";
/// `<|unused_200054|>`: one per decoder image token, overwritten by embeddings.
const IMAGE_PAD_ID: i32 = 200054;

const VISION_GRID_THW_KEY: &str = "vision_grid_thw";

const PATCH_SIZE: usize = 40;
/// Raw value of pixels padding an image to the patch grid.
const PAD_RAW_VALUE: f32 = -1.0;
const CHECKERBOARD_CELL: usize = 8;
const CHECKERBOARD_COLORS: [u16; 2] = [204, 153];

/// Pads each image to a 40-pixel grid and emits one patch per cell.
///
/// Produces `vision_pixels` (`[rows*cols, 40, 40, 3]` raw RGB values,
/// padding pixels at -1; the encoder normalizes them) and `vision_grid_thw`
/// (int64 `[3]`) per image. Images are not resized.
pub(crate) struct Inkling2Processor {
    marker_id: i32,
}

impl Inkling2Processor {
    /// Ok(None) when config.json's model_type is not this family.
    pub(crate) fn from_checkpoint(ckpt: &Checkpoint<'_>) -> Result<Option<Self>> {
        if !matches!(
            ckpt.model_type,
            INKLING2_MODEL_TYPE | INKLING2_LOOP_MODEL_TYPE
        ) {
            return Ok(None);
        }
        let marker_id = (ckpt.token_id)(IMAGE_PLACEHOLDER)
            .and_then(|id| i32::try_from(id).ok())
            .ok_or_else(|| {
                MmError::invalid_input(format!("the tokenizer has no {IMAGE_PLACEHOLDER} token"))
            })?;
        Ok(Some(Self { marker_id }))
    }

    fn grid(width: usize, height: usize) -> (usize, usize) {
        (height.div_ceil(PATCH_SIZE), width.div_ceil(PATCH_SIZE))
    }

    /// One image's patches, row-major over its grid, with the pixels past the
    /// image at `PAD_RAW_VALUE`.
    fn patches(raw: &[u8], height: usize, width: usize) -> Vec<f32> {
        let (rows, cols) = Self::grid(width, height);
        let mut out = Vec::with_capacity(rows * cols * PATCH_SIZE * PATCH_SIZE * 3);
        for row in 0..rows {
            for col in 0..cols {
                for y in row * PATCH_SIZE..(row + 1) * PATCH_SIZE {
                    let x0 = col * PATCH_SIZE;
                    let valid = if y < height {
                        width.saturating_sub(x0).min(PATCH_SIZE)
                    } else {
                        0
                    };
                    if valid > 0 {
                        let start = (y * width + x0) * 3;
                        out.extend(
                            raw[start..start + valid * 3].iter().map(|&value| f32::from(value)),
                        );
                    }
                    out.extend(std::iter::repeat_n(PAD_RAW_VALUE, (PATCH_SIZE - valid) * 3));
                }
            }
        }
        out
    }
}

impl MmFamilyProcessor for Inkling2Processor {
    fn num_media_tokens(&self, media: &MediaMetadata) -> Result<usize> {
        let &MediaMetadata::Image { width, height } = media else {
            return Err(MmError::unsupported("only images are supported"));
        };
        let (rows, cols) = Self::grid(width as usize, height as usize);
        Ok(1 + rows * cols)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem> {
        let (rgb, height, width) = match media {
            DecodedMedia::Image { rgb, height, width } => (Cow::from(rgb), *height, *width),
            DecodedMedia::ImageRgba {
                rgba,
                height,
                width,
            } => (
                Cow::from(composite_on_checkerboard(rgba, *width)),
                *height,
                *width,
            ),
            _ => return Err(MmError::unsupported("only images are supported")),
        };
        let (rows, cols) = Self::grid(width, height);
        let patches = Self::patches(&rgb, height, width);
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count: rows * cols,
            feature: Tensor {
                shape: vec![rows * cols, PATCH_SIZE, PATCH_SIZE, 3],
                data: TensorData::F32(patches),
            },
            aux: vec![(
                VISION_GRID_THW_KEY.to_string(),
                Tensor {
                    shape: vec![3],
                    data: TensorData::I64(vec![1, rows as i64, cols as i64]),
                },
            )],
            geometry: None,
        })
    }

    fn layout(&self, input_ids: &[i32], items: &[ProcessedItem]) -> Result<TokenLayout> {
        layout_by_placeholder_with(input_ids, self.marker_id, items.len(), |item| {
            Ok(vec![
                ExpansionPart::Literal(vec![self.marker_id]),
                ExpansionPart::Feature {
                    id: IMAGE_PAD_ID,
                    n: items[item].feature_token_count,
                },
            ])
        })
    }
}

/// Convert to RGB, compositing images with alpha onto an 8px 204/153
/// checkerboard.
fn composite_on_checkerboard(rgba: &[u8], width: usize) -> Vec<u8> {
    rgba.chunks_exact(4)
        .enumerate()
        .flat_map(|(index, pixel)| {
            let (x, y) = (index % width, index / width);
            let background =
                CHECKERBOARD_COLORS[(x / CHECKERBOARD_CELL + y / CHECKERBOARD_CELL) % 2];
            let alpha = u16::from(pixel[3]);
            pixel[..3].iter().map(move |&value| {
                ((u16::from(value) * alpha + background * (255 - alpha) + 127) / 255) as u8
            })
        })
        .collect()
}

#[cfg(test)]
mod tests;
