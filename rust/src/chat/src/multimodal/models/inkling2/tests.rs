// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use base64::Engine as _;
use dynamo_multimodal::image::decode::DecodeLimits;
use dynamo_multimodal::token_layout::apply_layout;
use expect_test::expect;
use image::{DynamicImage, GrayImage, Luma, Rgb, RgbImage, Rgba, RgbaImage};
use serde_json::json;

use super::*;
use crate::multimodal::models::hy_v4_vl::f32s;

const IMAGE_MARKER_ID: i32 = 200005;
const PAD: i32 = IMAGE_PAD_ID;

fn processor_for(model_type: &str) -> Result<Option<Inkling2Processor>> {
    let config = json!({"model_type": model_type});
    let token_id = |token: &str| (token == IMAGE_PLACEHOLDER).then_some(IMAGE_MARKER_ID as u32);
    Inkling2Processor::from_checkpoint(&Checkpoint {
        model_type,
        config: &config,
        image_processor: None,
        video_processor: None,
        token_id: &token_id,
        token: &|_| None,
    })
}

fn processor() -> Inkling2Processor {
    processor_for(INKLING2_MODEL_TYPE).unwrap().unwrap()
}

fn rgb_media(image: RgbImage) -> DecodedMedia {
    let (width, height) = (image.width() as usize, image.height() as usize);
    DecodedMedia::Image {
        rgb: image.into_raw(),
        height,
        width,
    }
}

fn grid_thw(item: &ProcessedItem) -> (&[usize], &[i64]) {
    let [(key, tensor)] = item.aux.as_slice() else {
        panic!("expected one aux tensor");
    };
    assert_eq!(key, VISION_GRID_THW_KEY);
    let TensorData::I64(values) = &tensor.data else {
        panic!("{VISION_GRID_THW_KEY} is not an int tensor");
    };
    (&tensor.shape, values)
}

/// FNV-1a over little-endian bf16 bits.
fn fnv1a_bf16(values: &[f32]) -> u64 {
    values
        .iter()
        .flat_map(|&value| half::bf16::from_f32(value).to_bits().to_le_bytes())
        .fold(0xcbf29ce484222325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        })
}

/// Patches match `Inkling2ImageProcessor.preprocess` bit-for-bit in bf16
/// (RGBA checkerboard compositing, grid padding, grayscale conversion).
///
/// Reference digest generated with the Python processor on the same images.
#[test]
fn patches_match_python_processor() {
    let rgba = RgbaImage::from_fn(45, 83, |x, y| {
        Rgba([x * 7 + y * 3, x * y, x + 10 * y, x * 11 + y * 13].map(|v| (v % 256) as u8))
    });
    let rgb = RgbImage::from_fn(81, 40, |x, y| {
        Rgb([x * 5, y * 9, (x ^ y) * 3].map(|v| (v % 256) as u8))
    });
    let gray = DynamicImage::from(GrayImage::from_pixel(1, 1, Luma([77]))).to_rgb8();
    let media = [
        DecodedMedia::ImageRgba {
            rgba: rgba.into_raw(),
            height: 83,
            width: 45,
        },
        rgb_media(rgb),
        rgb_media(gray),
    ];

    let items = processor().process_items(&[], &media).unwrap();

    let summary = items
        .iter()
        .map(|item| {
            let (shape, grid) = grid_thw(item);
            (
                item.feature_token_count,
                item.feature.shape.clone(),
                shape.to_vec(),
                grid.to_vec(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        summary,
        [
            (6, vec![6, 40, 40, 3], vec![3], vec![1, 3, 2]),
            (3, vec![3, 40, 40, 3], vec![3], vec![1, 1, 3]),
            (1, vec![1, 40, 40, 3], vec![3], vec![1, 1, 1]),
        ]
    );
    let patches = items
        .iter()
        .flat_map(|item| f32s(&item.feature).iter().copied())
        .collect::<Vec<_>>();
    assert_eq!(fnv1a_bf16(&patches), 0x167dd634e06ac81d);
}

/// The prompt expands like `Inkling2MultiModalProcessor`: marker kept, pad
/// tokens embedded, one `[1, rows, cols]` grid per image.
#[test]
fn expands_prompt_like_python_processor() {
    let processor = processor();
    // 41x2 RGBA PNG.
    let png = base64::engine::general_purpose::STANDARD
        .decode("iVBORw0KGgoAAAANSUhEUgAAACkAAAACCAYAAADFC/UDAAAAF0lEQVR4nGM8wcDAwMDAwDaYMRPDEAAA6bUBvJDJE7sAAAAASUVORK5CYII=")
        .unwrap();
    let image = processor.decode_image(&png, &DecodeLimits::default()).unwrap();
    let media = [
        image,
        processor.decode_image(&png, &DecodeLimits::default()).unwrap(),
    ];
    let tokens = [11, IMAGE_MARKER_ID, 12, IMAGE_MARKER_ID];

    let items = processor.process_items(&tokens, &media).unwrap();
    let layout = processor.layout(&tokens, &items).unwrap();
    let counts = items.iter().map(|item| item.feature_token_count).collect::<Vec<_>>();
    let expanded = apply_layout(&tokens, &layout, &counts, usize::MAX).unwrap();

    assert_eq!(
        expanded.input_ids,
        [11, IMAGE_MARKER_ID, PAD, PAD, 12, IMAGE_MARKER_ID, PAD, PAD]
    );
    let span = processor
        .num_media_tokens(&MediaMetadata::Image {
            width: 41,
            height: 2,
        })
        .unwrap();
    assert_eq!(span, 3);
    let summary = items
        .iter()
        .zip(&expanded.offsets)
        .zip(&expanded.feature_ranges)
        .map(|((item, offsets), features)| {
            let (grid_shape, grid) = grid_thw(item);
            let pixels = &item.feature.shape;
            format!(
                "{offsets:?} embeds={features:?} pixels={pixels:?} grid_thw={grid_shape:?} {grid:?}"
            )
        })
        .collect::<Vec<_>>();
    expect![[r#"
        [
            "(1, 3) embeds=[2..4] pixels=[2, 40, 40, 3] grid_thw=[3] [1, 1, 2]",
            "(5, 7) embeds=[6..8] pixels=[2, 40, 40, 3] grid_thw=[3] [1, 1, 2]",
        ]
    "#]]
    .assert_debug_eq(&summary);
}

/// Only Inkling2 checkpoints resolve, and they need the image marker token.
#[test]
fn resolves_inkling2_checkpoints_only() {
    assert!(processor_for(INKLING2_MODEL_TYPE).unwrap().is_some());
    assert!(processor_for(INKLING2_LOOP_MODEL_TYPE).unwrap().is_some());
    assert!(processor_for("inkling").unwrap().is_none());

    let config = json!({"model_type": INKLING2_MODEL_TYPE});
    let missing = Inkling2Processor::from_checkpoint(&Checkpoint {
        model_type: INKLING2_MODEL_TYPE,
        config: &config,
        image_processor: None,
        video_processor: None,
        token_id: &|_| None,
        token: &|_| None,
    });
    assert!(matches!(missing, Err(MmError::InvalidInput { .. })));
}
