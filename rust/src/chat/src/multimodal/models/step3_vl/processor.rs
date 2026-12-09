// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Step3-VL vision preprocessor.
//!
//! Port of vLLM's `transformers_utils/processors/step3_vl.py` (also the
//! frontend Step5-VL reuses): a 728x728 global view plus a
//! sliding-window grid of 504x504 patches, both CLIP-normalized, with a
//! per-patch `<patch_newline>` mask marking row ends in reading order.
//!
//! Each `<im_patch>` placeholder expands to
//! `<im_start> <im_patch>*169 <im_end>` for the global view plus, per patch,
//! `<patch_start> <im_patch>*81 <patch_end>` and a `<patch_newline>` wherever
//! the mask is set. The integer/truncation semantics of the reference
//! (`int()`, `//`, float ratios) are replicated exactly, including the quirk
//! where the crop-resize decision compares the crop size against the post-pad
//! dimensions rather than the post-preprocess dimensions.

use dynamo_multimodal::image::resize::{Resample, resize_rgb};
use dynamo_multimodal::models::clip::ClipPipeline;
use dynamo_multimodal::processor::{Geometry, Modality, ProcessedItem, Tensor, TensorData};
use dynamo_multimodal::{MmError, Result};
use image::{GenericImageView, ImageBuffer, Rgb, RgbImage};

use super::Step3VLProcessor;

/// Reference `MAX_IMAGE_SIZE`: longer side is downscaled below this.
const MAX_IMAGE_SIZE: u32 = 3024;
/// Hard-coded threshold inside the reference `determine_window_size`.
const WINDOW_LONG_SIDE: u32 = 728;
/// Hard-coded default window inside the reference `determine_window_size`.
const WINDOW_DEFAULT: u32 = 504;

/// The patch grid of an image that gets the global view only.
const NO_PATCHES: [u32; 3] = [1, 0, 0];

/// A decoded image borrowed from its `DecodedMedia`.
pub(super) type RgbView<'a> = ImageBuffer<Rgb<u8>, &'a [u8]>;

/// Long/short side -> sliding window size (0 disables patching).
fn determine_window_size(long: u32, short: u32) -> u32 {
    let ratio = long as f64 / short as f64;
    if long < WINDOW_LONG_SIDE {
        return if ratio > 1.5 { short } else { 0 };
    }
    if ratio > 4.0 {
        short.min(WINDOW_DEFAULT)
    } else {
        WINDOW_DEFAULT
    }
}

/// Extreme-aspect tiny images are square-padded before anything else.
fn get_image_size_for_padding(width: u32, height: u32) -> (u32, u32) {
    let ratio = width as f64 / height as f64;
    if width.min(height) < 32 && !(0.25..=4.0).contains(&ratio) {
        let size = width.max(height);
        (size, size)
    } else {
        (width, height)
    }
}

/// Cap the longer side at `MAX_IMAGE_SIZE` (Python `int()` truncation).
fn get_image_size_for_preprocess(width: u32, height: u32) -> (u32, u32) {
    let max_side = width.max(height);
    if max_side > MAX_IMAGE_SIZE {
        let scale = MAX_IMAGE_SIZE as f64 / max_side as f64;
        (
            (width as f64 * scale) as u32,
            (height as f64 * scale) as u32,
        )
    } else {
        (width, height)
    }
}

/// Round one dimension up to a window multiple; a fractional part above 0.2
/// adds a whole extra window.
fn crop_dim(dim: u32, window_size: u32) -> u32 {
    let ratio = dim as f64 / window_size as f64;
    if ratio < 1.0 {
        return dim;
    }
    let decimal = ratio - (dim / window_size) as f64;
    let n = if decimal > 0.2 {
        ratio as u32 + 1
    } else {
        ratio as u32
    };
    window_size * n
}

fn get_image_size_for_crop(width: u32, height: u32, window_size: u32) -> (u32, u32) {
    (crop_dim(width, window_size), crop_dim(height, window_size))
}

/// Window starts along one axis; the last start is clamped so the window
/// stays inside the extent.
fn window_starts(extent: u32, window_size: u32) -> Vec<u32> {
    let num = if extent <= window_size {
        1
    } else {
        (((extent - window_size) as f64 / window_size as f64) + 1.0).ceil() as u32
    };
    let mut starts: Vec<u32> = (0..num).map(|i| window_size * i).collect();
    if num > 1 && starts[num as usize - 1] + window_size > extent {
        starts[num as usize - 1] = extent - window_size;
    }
    starts
}

/// A sliding-window box as (x, y, width, height).
type Window = (u32, u32, u32, u32);

/// Sliding windows over a (width, height) extent, y-outer x-inner order.
/// Returns (windows, x_num, y_num).
fn slide_window(width: u32, height: u32, window_size: u32) -> (Vec<Window>, u32, u32) {
    let x_start = window_starts(width, window_size);
    let y_start = window_starts(height, window_size);
    let mut windows = Vec::with_capacity(x_start.len() * y_start.len());
    for &y in &y_start {
        for &x in &x_start {
            windows.push((x, y, window_size, window_size));
        }
    }
    (windows, x_start.len() as u32, y_start.len() as u32)
}

/// Reference `ImageOps` square pad: black canvas, paste at top-left.
fn square_pad(img: &impl GenericImageView<Pixel = Rgb<u8>>) -> RgbImage {
    let (w, h) = img.dimensions();
    let size = w.max(h);
    let mut padded = RgbImage::from_pixel(size, size, Rgb([0, 0, 0]));
    image::imageops::overlay(&mut padded, img, 0, 0);
    padded
}

/// Bilinear resize as `fast_image_resize` runs it on u8 pixels: ATen's i16
/// weights, with the vertical pass first.
fn resize(pixels: &[u8], width: u32, height: u32, new_width: u32, new_height: u32) -> RgbImage {
    let (w, h) = (width as usize, height as usize);
    let (new_w, new_h) = (new_width as usize, new_height as usize);
    let tall = resize_rgb(pixels, h, w, new_h, w, Resample::AtenU8Bilinear);
    let resized = resize_rgb(&tall, new_h, w, new_h, new_w, Resample::AtenU8Bilinear);
    RgbImage::from_raw(new_width, new_height, resized).expect("resize_rgb fills the new size")
}

/// Resize `image` to the square `view` crops to and normalize it to planar
/// `[3, size, size]` f32.
fn pixel_values(view: &ClipPipeline, image: &RgbImage) -> Result<Vec<f32>> {
    let [size, _] = view.crop_size();
    let (width, height) = image.dimensions();
    let square = resize(image.as_raw(), width, height, size as u32, size as u32);
    // At its crop size the CLIP pipeline neither resizes nor crops; it only
    // normalizes, in the fused `(byte - 255 * mean) / (255 * std)` arithmetic.
    view.pixel_values(square.as_raw(), size, size)
}

/// Per-patch flags of a `[1, rows, columns]` patch grid in reading order:
/// `true` = a `<patch_newline>` token follows this patch. Every row end but
/// the last patch's gets one.
pub(super) fn newline_mask([_, rows, columns]: [u32; 3]) -> impl Iterator<Item = bool> {
    let patches = rows * columns;
    (0..patches).map(move |patch| (patch + 1) % columns == 0 && patch + 1 < patches)
}

/// One image split into a global view and sliding-window patches.
struct PatchedImage {
    /// Post-preprocess-size image (before the final 728x728 resize).
    global: RgbImage,
    /// Window crops in reading order (before the final 504x504 resize).
    patches: Vec<RgbImage>,
    /// The `[1, rows, columns]` window grid of `patches`.
    grid: [u32; 3],
}

impl Step3VLProcessor {
    /// Reference `ImagePatcher.get_num_patches`, as the `[1, rows, columns]`
    /// grid of patches.
    fn patch_grid(&self, width: u32, height: u32) -> [u32; 3] {
        let (width, height) = get_image_size_for_padding(width, height);
        let (width, height) = get_image_size_for_preprocess(width, height);
        let window_size = determine_window_size(width.max(height), width.min(height));
        if window_size == 0 || !self.enable_patch {
            return NO_PATCHES;
        }
        let (width, height) = get_image_size_for_crop(width, height, window_size);
        let (_, x_num, y_num) = slide_window(width, height, window_size);
        [1, y_num, x_num]
    }

    /// Placeholder tokens one image occupies, structural tokens included.
    pub(super) fn calculate_num_tokens(&self, width: u32, height: u32) -> usize {
        let [_, rows, columns] = self.patch_grid(width, height);
        let num_patches = rows as usize * columns as usize;
        let num_newlines = (rows as usize).saturating_sub(1);
        num_patches * (self.num_patch_feature_size + 2)
            + self.num_image_feature_size
            + 2
            + num_newlines
    }

    /// Reference `ImagePatcher.__call__`: split one decoded image into its
    /// global view and window patches.
    fn patch_one(&self, image: &RgbView<'_>) -> Result<PatchedImage> {
        let (mut width, mut height) = image.dimensions();

        let padded;
        let rgb = match get_image_size_for_padding(width, height) {
            (pw, ph) if (pw, ph) != (width, height) => {
                width = pw;
                height = ph;
                padded = square_pad(image);
                padded.as_raw().as_slice()
            }
            _ => image.as_raw(),
        };

        let (new_width, new_height) = get_image_size_for_preprocess(width, height);
        if new_width == 0 || new_height == 0 {
            return Err(MmError::internal(format!(
                "step3_vl preprocess size collapsed to {new_width}x{new_height} \
                 for input {width}x{height}"
            )));
        }
        let global = resize(rgb, width, height, new_width, new_height);

        let window_size =
            determine_window_size(new_width.max(new_height), new_width.min(new_height));
        if window_size == 0 || !self.enable_patch {
            return Ok(PatchedImage {
                global,
                patches: Vec::new(),
                grid: NO_PATCHES,
            });
        }

        let (crop_width, crop_height) = get_image_size_for_crop(new_width, new_height, window_size);
        // Reference quirk: the resize decision compares against the post-pad
        // dimensions, not the post-preprocess ones.
        let resized;
        let img_for_crop = if (crop_width, crop_height) != (width, height) {
            resized = resize(
                global.as_raw(),
                new_width,
                new_height,
                crop_width,
                crop_height,
            );
            &resized
        } else {
            &global
        };

        let (windows, x_num, y_num) = slide_window(crop_width, crop_height, window_size);
        let patches = windows
            .iter()
            .map(|&(x, y, pw, ph)| image::imageops::crop_imm(img_for_crop, x, y, pw, ph).to_image())
            .collect();

        Ok(PatchedImage {
            global,
            patches,
            grid: [1, y_num, x_num],
        })
    }

    /// The engine inputs of one image: the global view as `pixel_values`, and
    /// the patches with their count and newline flags.
    pub(super) fn preprocess(&self, image: &RgbView<'_>) -> Result<ProcessedItem> {
        let patched = self.patch_one(image)?;
        let global = pixel_values(&self.image_view, &patched.global)?;

        let [patch_size, _] = self.patch_view.crop_size();
        let mut patch_data =
            Vec::with_capacity(patched.patches.len() * 3 * patch_size * patch_size);
        for patch in &patched.patches {
            patch_data.extend(pixel_values(&self.patch_view, patch)?);
        }
        let num_patches = patched.patches.len();
        let newline_mask = newline_mask(patched.grid).map(i64::from).collect();

        let [image_size, _] = self.image_view.crop_size();
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count: self.num_image_feature_size
                + self.num_patch_feature_size * num_patches,
            feature: Tensor {
                shape: vec![3, image_size, image_size],
                data: TensorData::F32(global),
            },
            aux: vec![
                (
                    "num_patches".to_string(),
                    Tensor {
                        shape: Vec::new(),
                        data: TensorData::I64(vec![num_patches as i64]),
                    },
                ),
                (
                    "patch_newline_mask".to_string(),
                    Tensor {
                        shape: vec![num_patches],
                        data: TensorData::I64(newline_mask),
                    },
                ),
                (
                    "patch_pixel_values".to_string(),
                    Tensor {
                        shape: vec![num_patches, 3, patch_size, patch_size],
                        data: TensorData::F32(patch_data),
                    },
                ),
            ],
            geometry: Some(Geometry::Grid(patched.grid)),
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::tests::processor;
    use super::*;
    use crate::multimodal::models::hy_v4_vl::{aux, f32s, i64s};

    fn solid(width: u32, height: u32) -> RgbImage {
        RgbImage::from_pixel(width, height, Rgb([120, 30, 200]))
    }

    fn view(image: &RgbImage) -> RgbView<'_> {
        let (width, height) = image.dimensions();
        RgbView::from_raw(width, height, image.as_raw().as_slice()).unwrap()
    }

    #[test]
    fn determine_window_size_boundaries() {
        // Long side below 728: window only for ratios above 1.5.
        assert_eq!(determine_window_size(700, 400), 400); // 1.75 > 1.5
        assert_eq!(determine_window_size(700, 500), 0); // 1.4 <= 1.5
        assert_eq!(determine_window_size(727, 484), 484); // ratio ~1.502 > 1.5
        assert_eq!(determine_window_size(727, 485), 0); // ratio ~1.499 <= 1.5
        assert_eq!(determine_window_size(727, 400), 400);
        // Long side at/above 728: 504 unless the ratio exceeds 4.
        assert_eq!(determine_window_size(728, 728), 504);
        assert_eq!(determine_window_size(1000, 300), 504); // 3.33 <= 4
        assert_eq!(determine_window_size(800, 150), 150); // 5.33 > 4 -> min(short, 504)
        assert_eq!(determine_window_size(800, 600), 504);
        assert_eq!(determine_window_size(4000, 900), 504); // 4.44 > 4 -> min(900, 504)
    }

    #[test]
    fn crop_size_rounding_uses_02_threshold() {
        // ratio < 1 keeps the dimension.
        assert_eq!(crop_dim(500, 504), 500);
        // Exact multiples are unchanged.
        assert_eq!(crop_dim(1008, 504), 1008);
        // Fractional part <= 0.2 rounds down.
        assert_eq!(crop_dim(554, 504), 504); // 1.099...
        assert_eq!(crop_dim(604, 504), 504); // decimal = 0.1984...
        // Fractional part > 0.2 adds a whole window.
        assert_eq!(crop_dim(605, 504), 1008); // decimal = 0.2004...
        assert_eq!(crop_dim(1500, 504), 1512); // 2.976 -> 3 windows
        assert_eq!(get_image_size_for_crop(605, 554, 504), (1008, 504));
    }

    #[test]
    fn slide_window_counts_and_last_window_clamping() {
        // Extent smaller than the window: a single full-size window at 0.
        let (windows, x_num, y_num) = slide_window(500, 300, 504);
        assert_eq!(windows, vec![(0, 0, 504, 504)]);
        assert_eq!((x_num, y_num), (1, 1));

        // Exact multiple: no clamping needed.
        let (windows, x_num, y_num) = slide_window(1008, 504, 504);
        assert_eq!(windows, vec![(0, 0, 504, 504), (504, 0, 504, 504)]);
        assert_eq!((x_num, y_num), (2, 1));

        // Overhang: the last window is pulled back to end at the extent.
        let (windows, x_num, _y_num) = slide_window(1010, 504, 504);
        assert_eq!(x_num, 3);
        assert_eq!(
            windows,
            vec![(0, 0, 504, 504), (504, 0, 504, 504), (506, 0, 504, 504)]
        );

        // y-outer, x-inner ordering.
        let (windows, _, _) = slide_window(1008, 1008, 504);
        assert_eq!(
            windows,
            vec![
                (0, 0, 504, 504),
                (504, 0, 504, 504),
                (0, 504, 504, 504),
                (504, 504, 504, 504),
            ]
        );
    }

    #[test]
    fn padding_and_preprocess_sizing() {
        // Tiny + extreme aspect -> square pad to the long side.
        assert_eq!(get_image_size_for_padding(20, 100), (100, 100));
        assert_eq!(get_image_size_for_padding(31, 200), (200, 200));
        // Extreme aspect but not tiny -> no pad.
        assert_eq!(get_image_size_for_padding(32, 1000), (32, 1000));
        // Ordinary sizes pass through.
        assert_eq!(get_image_size_for_padding(640, 480), (640, 480));

        // Longer side capped at 3024 with truncating scale.
        assert_eq!(get_image_size_for_preprocess(4000, 2000), (3024, 1512));
        assert_eq!(get_image_size_for_preprocess(3024, 100), (3024, 100));
        assert_eq!(get_image_size_for_preprocess(640, 480), (640, 480));
    }

    #[test]
    fn square_pad_pastes_top_left_on_black() {
        let img = RgbImage::from_pixel(3, 2, Rgb([9, 8, 7]));
        let padded = square_pad(&img);
        assert_eq!(padded.dimensions(), (3, 3));
        assert_eq!(*padded.get_pixel(0, 0), Rgb([9, 8, 7]));
        assert_eq!(*padded.get_pixel(2, 1), Rgb([9, 8, 7]));
        assert_eq!(*padded.get_pixel(0, 2), Rgb([0, 0, 0]));
    }

    #[test]
    fn newline_mask_marks_row_ends_and_unflags_trailing() {
        let processor = processor(json!({}));
        let mask = |width, height| {
            let patched = processor.patch_one(&view(&solid(width, height))).unwrap();
            assert_eq!(patched.patches.len(), newline_mask(patched.grid).count());
            newline_mask(patched.grid).collect::<Vec<_>>()
        };

        // Single column, two rows: the first patch ends a row, the last patch's
        // trailing newline flag is popped.
        assert_eq!(mask(504, 1008), [true, false]);

        // 2x2 grid: only the end of the first row keeps its flag.
        assert_eq!(mask(1008, 1008), [false, true, false, false]);

        // Small image: window size 0, no patches at all.
        assert!(mask(400, 300).is_empty());
    }

    #[test]
    fn calculate_num_tokens_matches_reference_math() {
        let processor = processor(json!({}));

        // No patches: just the global span (169 + 2).
        assert_eq!(processor.calculate_num_tokens(504, 504), 171);
        assert_eq!(processor.calculate_num_tokens(400, 300), 171);

        // 2x2 grid: 4 * (81 + 2) + 1 newline + (169 + 2).
        assert_eq!(processor.calculate_num_tokens(1008, 1008), 504);

        // Single column, two rows: 2 * 83 + 1 newline + 171.
        assert_eq!(processor.calculate_num_tokens(504, 1008), 338);

        // Wide strip: ratio > 4 -> window = short side (300), crop rounds
        // 2000/300 = 6.67 up to 7 windows; trailing newline popped -> 0 rows.
        assert_eq!(processor.calculate_num_tokens(2000, 300), 752);

        // Consistent with the per-image patch grid.
        assert_eq!(processor.patch_grid(1008, 1008), [1, 2, 2]);
    }

    #[test]
    fn enable_patch_false_disables_patching() {
        let processor = processor(json!({"enable_patch": false}));
        assert_eq!(processor.calculate_num_tokens(1008, 1008), 171);
        let patched = processor.patch_one(&view(&solid(1008, 1008))).unwrap();
        assert!(patched.patches.is_empty());
    }

    #[test]
    fn preprocess_emits_engine_contract() {
        let processor = processor(json!({}));
        let large = processor.preprocess(&view(&solid(1008, 1008))).unwrap();
        let small = processor.preprocess(&view(&solid(400, 300))).unwrap();

        // Each global view is [3, 728, 728].
        assert_eq!(large.feature.shape, [3, 728, 728]);
        assert_eq!(small.feature.shape, [3, 728, 728]);
        // Embed positions only: 169 + 81 * num_patches per image.
        assert_eq!(large.feature_token_count, 169 + 81 * 4);
        assert_eq!(small.feature_token_count, 169);

        let patch_pixel_values = aux(&large, "patch_pixel_values");
        assert_eq!(patch_pixel_values.shape, [4, 3, 504, 504]);
        assert_eq!(f32s(patch_pixel_values).len(), 4 * 3 * 504 * 504);

        let num_patches = aux(&large, "num_patches");
        assert!(num_patches.shape.is_empty());
        assert_eq!(i64s(num_patches), [4]);
        assert_eq!(i64s(aux(&small, "num_patches")), [0]);

        let patch_newline_mask = aux(&large, "patch_newline_mask");
        assert_eq!(patch_newline_mask.shape, [4]);
        assert_eq!(i64s(patch_newline_mask), [0, 1, 0, 0]);

        // CLIP-normalized: a solid (120, 30, 200) view lands at the normalized
        // value everywhere (resize preserves the flat field).
        let expected_r = (120.0f32 / 255.0 - 0.481_454_66) / 0.268_629_55;
        assert!((f32s(&large.feature)[0] - expected_r).abs() < 1e-3);
        assert!((f32s(patch_pixel_values)[0] - expected_r).abs() < 1e-3);
    }

    #[test]
    fn preprocess_without_patches_emits_empty_patch_tensor() {
        let processor = processor(json!({}));
        let item = processor.preprocess(&view(&solid(400, 300))).unwrap();

        assert_eq!(item.feature.shape, [3, 728, 728]);
        let patch_pixel_values = aux(&item, "patch_pixel_values");
        assert_eq!(patch_pixel_values.shape, [0, 3, 504, 504]);
        assert!(f32s(patch_pixel_values).is_empty());
        assert!(i64s(aux(&item, "patch_newline_mask")).is_empty());
    }

    #[test]
    fn tiny_extreme_aspect_image_is_square_padded_first() {
        let processor = processor(json!({}));
        // 20x100 pads to 100x100, then ratio 1 -> window size 0.
        let item = processor.preprocess(&view(&solid(20, 100))).unwrap();
        assert_eq!(item.feature.shape, [3, 728, 728]);
        assert_eq!(item.feature_token_count, 169);
        assert_eq!(aux(&item, "patch_pixel_values").shape, [0, 3, 504, 504]);
    }

    #[test]
    fn config_overrides_feature_sizes_and_patch_flag() {
        let processor = processor(json!({
            "image_size": 336,
            "num_image_feature_size": 144,
            "num_patch_feature_size": 64,
            "enable_patch": false
        }));

        assert_eq!(processor.calculate_num_tokens(1008, 1008), 146);
        let item = processor.preprocess(&view(&solid(1008, 1008))).unwrap();
        assert_eq!(item.feature.shape, [3, 336, 336]);
        assert_eq!(item.feature_token_count, 144);
    }
}
