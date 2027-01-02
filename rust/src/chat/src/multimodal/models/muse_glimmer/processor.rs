// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Muse Glimmer image and video preprocessing for the Rust frontend.
//!
//! Mirrors HuggingFace `MuseGlimmerImageProcessor` / `MuseGlimmerVideoProcessor`
//! and vLLM's `models/muse_glimmer/common/model.py`
//! (`MuseGlimmerMultiModalProcessor`):
//!
//! - Images are converted to RGB (compositing alpha over white), dynamically
//!   resized with Pillow-exact LANCZOS via `smart_resize` under
//!   `max_image_tokens` (patch granularity `patch_size * merge_size`), rescaled
//!   and normalized, and patchified into `[grid_h * grid_w, temporal_patch_size *
//!   3 * patch_size * patch_size]` with `(temporal, channel, ph, pw)` inner
//!   layout.
//! - Videos arrive pre-sampled by the media connector at the configured `fps`
//!   and `num_frames`, are padded to a multiple of `temporal_patch_size` by
//!   repeating the last frame, share one resize grid under
//!   `max_video_frame_tokens` (patch granularity
//!   `patch_size * merge_size * sqrt(video_compression_ratio)`), and are
//!   patchified into `[grid_t * grid_h * grid_w, temporal_patch_size * 3 *
//!   patch_size * patch_size]`.

use image::{DynamicImage, GenericImageView, RgbImage};
use llm_multimodal::registry::ModelRegistryError;
use llm_multimodal::{
    Modality, ModelSpecificValue, PreProcessorConfig, PreprocessedEncoderInputs, RgbFrameRef,
    TransformError, VideoClipOptions, VisionPreProcessor,
};
use serde_json::Value;

use super::super::muse_spark::transform::resize_lanczos_pil_rgb;
use crate::multimodal::models::PreProcessorConfigExt;

/// Standard `IMAGENET_STANDARD_MEAN` / `IMAGENET_STANDARD_STD` used by
/// `MuseGlimmerImageProcessor` and `MuseGlimmerVideoProcessor`.
pub const MUSE_GLIMMER_IMAGE_MEAN: [f64; 3] = [0.5; 3];
pub const MUSE_GLIMMER_IMAGE_STD: [f64; 3] = [0.5; 3];

/// Background color used when compositing an alpha channel to RGB, matching
/// vLLM's `ImageMediaIO` `RGBA_BACKGROUND_COLOR` default.
const RGBA_BACKGROUND_COLOR: [u8; 3] = [255, 255, 255];

pub(super) const DEFAULT_PATCH_SIZE: usize = 14;
pub(super) const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 2;
pub(super) const DEFAULT_MERGE_SIZE: usize = 2;
pub(super) const DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;
/// `MuseGlimmerVideoProcessor` class defaults (Muse Glimmer 1.5 checkpoints
/// override these in `processor_config.json` to 256 / 600 / ratio 4).
pub(super) const DEFAULT_MAX_VIDEO_FRAME_TOKENS: usize = 144;
pub(super) const DEFAULT_NUM_FRAMES: usize = 96;
pub(super) const DEFAULT_SAMPLING_FPS: f64 = 2.0;
pub(super) const DEFAULT_VIDEO_COMPRESSION_RATIO: usize = 1;

/// Configuration for Muse Glimmer image and video preprocessing, resolved once
/// at model load from `config.json` (`vision_config`) and
/// `processor_config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerVisionParams {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub video_compression_ratio: usize,
    pub video_pool_factor: usize,
    pub max_image_tokens: usize,
    pub max_video_frame_tokens: usize,
    pub num_frames: usize,
    pub do_resize: bool,
    pub do_rescale: bool,
    pub rescale_factor: f64,
    pub do_normalize: bool,
    pub image_mean: [f64; 3],
    pub image_std: [f64; 3],
}

impl Default for MuseGlimmerVisionParams {
    fn default() -> Self {
        Self {
            patch_size: DEFAULT_PATCH_SIZE,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
            merge_size: DEFAULT_MERGE_SIZE,
            video_compression_ratio: DEFAULT_VIDEO_COMPRESSION_RATIO,
            video_pool_factor: 1,
            max_image_tokens: DEFAULT_MAX_IMAGE_TOKENS,
            max_video_frame_tokens: DEFAULT_MAX_VIDEO_FRAME_TOKENS,
            num_frames: DEFAULT_NUM_FRAMES,
            do_resize: true,
            do_rescale: true,
            rescale_factor: 1.0 / 255.0,
            do_normalize: true,
            image_mean: MUSE_GLIMMER_IMAGE_MEAN,
            image_std: MUSE_GLIMMER_IMAGE_STD,
        }
    }
}

impl MuseGlimmerVisionParams {
    /// Pixel granularity of one post-merge image token.
    pub fn image_token_factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Pixel granularity of one post-merge, post-pool video token.
    pub fn video_token_factor(&self) -> usize {
        self.patch_size * self.merge_size * self.video_pool_factor
    }

    /// Resolve preprocessing parameters from `config.json` and the modality's
    /// preprocessor config section.
    pub fn from_configs(
        spec: &'static str,
        modality: Modality,
        model_config: &Value,
        config: &PreProcessorConfig,
    ) -> Result<Self, ModelRegistryError> {
        let vision = model_config.get("vision_config");
        let mut params = Self::default();

        if let Some(patch_size) = config
            .patch_size
            .as_ref()
            .and_then(|p| p.height)
            .map(|h| h as usize)
            .or_else(|| vision_usize(vision, "patch_size"))
        {
            params.patch_size = patch_size;
        }
        if let Some(temporal) =
            config.temporal_patch_size.or_else(|| vision_usize(vision, "patch_temporal"))
        {
            params.temporal_patch_size = temporal;
        }
        if let Some(merge_size) = config.merge_size.or_else(|| vision_usize(vision, "merge_size")) {
            params.merge_size = merge_size;
        }
        if let Some(max_image_tokens) = config.get_extra::<usize>("max_image_tokens") {
            params.max_image_tokens = max_image_tokens;
        }
        if let Some(max_video_frame_tokens) = config.get_extra::<usize>("max_video_frame_tokens") {
            params.max_video_frame_tokens = max_video_frame_tokens;
        }
        if let Some(num_frames) = config.get_extra::<usize>("num_frames") {
            params.num_frames = num_frames;
        }
        if let Some(do_resize) = config.do_resize {
            params.do_resize = do_resize;
        }
        if let Some(do_rescale) = config.do_rescale {
            params.do_rescale = do_rescale;
        }
        params.rescale_factor = config.get_rescale_factor();
        if let Some(do_normalize) = config.do_normalize {
            params.do_normalize = do_normalize;
        }
        if let Some(mean) = three(config.image_mean.as_deref()) {
            params.image_mean = mean;
        }
        if let Some(std) = three(config.image_std.as_deref()) {
            params.image_std = std;
        }

        let (ratio, pool_factor) =
            resolve_video_compression_ratio(spec, modality, model_config, config)?;
        params.video_compression_ratio = ratio;
        params.video_pool_factor = pool_factor;

        for (field, value) in [
            ("patch_size", params.patch_size),
            ("temporal_patch_size", params.temporal_patch_size),
            ("merge_size", params.merge_size),
            ("max_image_tokens", params.max_image_tokens),
            ("max_video_frame_tokens", params.max_video_frame_tokens),
            ("num_frames", params.num_frames),
        ] {
            if value == 0 {
                return Err(ModelRegistryError::InvalidPreprocessorConfig {
                    spec,
                    modality,
                    reason: format!("{field} must be positive"),
                });
            }
        }
        if params.do_normalize && params.image_std.iter().any(|&s| !s.is_finite() || s == 0.0) {
            return Err(ModelRegistryError::InvalidPreprocessorConfig {
                spec,
                modality,
                reason: "image_std entries must be finite and non-zero".to_string(),
            });
        }

        Ok(params)
    }
}

/// Resolve and validate `(video_compression_ratio, pool_factor)` following
/// `MuseGlimmerProcessingInfo.get_video_compression_ratio`:
/// `vision_config.video_compression_ratio` takes precedence over
/// `video_processor.video_compression_ratio`, defaulting to `1`.
pub(super) fn resolve_video_compression_ratio(
    spec: &'static str,
    modality: Modality,
    model_config: &Value,
    config: &PreProcessorConfig,
) -> Result<(usize, usize), ModelRegistryError> {
    let from_vision = model_config
        .get("vision_config")
        .and_then(|v| v.get("video_compression_ratio"))
        .filter(|v| !v.is_null());
    let from_proc = config.extra.get("video_compression_ratio").filter(|v| !v.is_null());

    let raw = match from_vision.or(from_proc) {
        None => return Ok((DEFAULT_VIDEO_COMPRESSION_RATIO, 1)),
        Some(value) => {
            value.as_i64().ok_or_else(|| ModelRegistryError::InvalidPreprocessorConfig {
                spec,
                modality,
                reason: format!("video_compression_ratio must be an integer, got {value}"),
            })?
        }
    };

    // Python `ratio or 1` treats explicit `None` as 1, while non-positive or
    // non-square integers fail `_validate_video_compression_ratio`.
    if raw < 1 {
        return Err(ModelRegistryError::InvalidPreprocessorConfig {
            spec,
            modality,
            reason: format!(
                "video_compression_ratio must be a positive perfect square (e.g. 1, 4, 16), got {raw}"
            ),
        });
    }
    let ratio = raw as usize;
    let pool_factor = ratio.isqrt();
    if pool_factor * pool_factor != ratio {
        return Err(ModelRegistryError::InvalidPreprocessorConfig {
            spec,
            modality,
            reason: format!(
                "video_compression_ratio must be a positive perfect square (e.g. 1, 4, 16), got {ratio}"
            ),
        });
    }
    Ok((ratio, pool_factor))
}

fn vision_usize(vision: Option<&Value>, key: &str) -> Option<usize> {
    vision?.get(key)?.as_u64().and_then(|v| usize::try_from(v).ok())
}

fn three(values: Option<&[f64]>) -> Option<[f64; 3]> {
    let [a, b, c] = values? else { return None };
    Some([*a, *b, *c])
}

/// Iteration order of a CPython `set` built from up to four `(i64, i64)` pairs,
/// matching `list(set(itertools.product(...)))` tie-breaking in
/// `MuseGlimmerImageProcessor` / `_smart_resize`.
fn cpython_set_order(items: impl IntoIterator<Item = (i64, i64)>) -> Vec<(i64, i64)> {
    const MASK: usize = 7;
    let mut table = [None; MASK + 1];
    for item in items {
        if table.contains(&Some(item)) {
            continue;
        }
        let mut perturb = cpython_pair_hash(item);
        let mut i = perturb as usize & MASK;
        while table[i].is_some() {
            perturb >>= 5;
            i = (i * 5 + 1 + perturb as usize) & MASK;
        }
        table[i] = Some(item);
    }
    table.into_iter().flatten().collect()
}

/// CPython's `hash((a, b))` on 64-bit builds for small non-negative ints.
fn cpython_pair_hash((a, b): (i64, i64)) -> u64 {
    const P1: u64 = 11400714785074694791;
    const P2: u64 = 14029467366897019727;
    const P5: u64 = 2870177450012600261;
    let acc = [a, b].into_iter().fold(P5, |acc, lane| {
        acc.wrapping_add((lane as u64).wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1)
    });
    match acc.wrapping_add(2 ^ (P5 ^ 3527539)) {
        u64::MAX => 1546275796,
        hash => hash,
    }
}

/// Pick the integer token grid closest to the input aspect ratio under
/// `max_tokens`, returning `(target_height, target_width)` in pixels.
///
/// Mirrors `vllm/models/muse_glimmer/common/model.py::_smart_resize` and
/// HuggingFace `image_processing_muse_glimmer.py::smart_resize`.
pub fn smart_resize(
    height: usize,
    width: usize,
    patch_factor: usize,
    max_tokens: usize,
) -> Result<(usize, usize), TransformError> {
    if height == 0 || width == 0 || patch_factor == 0 || max_tokens == 0 {
        return Err(TransformError::ShapeError(format!(
            "invalid smart_resize inputs: {width}x{height}, patch_factor={patch_factor}, max_tokens={max_tokens}"
        )));
    }

    let mut ideal_h = height as f64 / patch_factor as f64;
    let mut ideal_w = width as f64 / patch_factor as f64;
    let ratio = if ideal_h > 0.0 {
        ideal_w / ideal_h
    } else {
        1.0
    };
    if ideal_h * ideal_w > max_tokens as f64 {
        ideal_h = (max_tokens as f64 / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }

    let candidates: Vec<(usize, usize)> = cpython_set_order(
        [ideal_h.floor() as i64, ideal_h.ceil() as i64]
            .into_iter()
            .flat_map(|ph| [(ph, ideal_w.floor() as i64), (ph, ideal_w.ceil() as i64)]),
    )
    .into_iter()
    .filter(|&(ph, pw)| ph >= 1 && pw >= 1 && (ph as usize) * (pw as usize) <= max_tokens)
    .map(|(ph, pw)| (ph as usize, pw as usize))
    .collect();

    let (best_h, best_w) = if candidates.is_empty() {
        (
            1usize.max(ideal_h.round_ties_even() as usize),
            1usize.max(ideal_w.round_ties_even() as usize),
        )
    } else {
        let orig_aspect = height as f64 / width as f64;
        candidates
            .into_iter()
            .min_by(|&(ha, wa), &(hb, wb)| {
                let da = (ha as f64 / wa as f64 - orig_aspect).abs();
                let db = (hb as f64 / wb as f64 - orig_aspect).abs();
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("non-empty candidates")
    };

    Ok((best_h * patch_factor, best_w * patch_factor))
}

/// Convert an image to 3-channel RGB, compositing any alpha channel over white
/// with Pillow's `DIV255(v + 128)` rounding to match vLLM `ImageMediaIO`.
fn to_rgb_composited(image: &DynamicImage) -> RgbImage {
    if !image.color().has_alpha() {
        return image.to_rgb8();
    }
    let rgba = image.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    let [bg_r, bg_g, bg_b] = RGBA_BACKGROUND_COLOR;
    for (px, out_px) in rgba.pixels().zip(out.pixels_mut()) {
        let a = u32::from(px[3]);
        for c in 0..3 {
            let bg = u32::from([bg_r, bg_g, bg_b][c]);
            let v = bg * (255 - a) + u32::from(px[c]) * a + 128;
            out_px[c] = (((v >> 8) + v) >> 8) as u8;
        }
    }
    out
}

/// Precompute the per-channel `u8 -> f32` rescale + normalize lookup table.
fn build_norm_lut(params: &MuseGlimmerVisionParams) -> [[f32; 256]; 3] {
    let mut lut = [[0.0_f32; 256]; 3];
    for (c, channel_lut) in lut.iter_mut().enumerate() {
        let rescale = params.rescale_factor as f32;
        let mean = params.image_mean[c] as f32;
        let std = params.image_std[c] as f32;
        for (p, slot) in channel_lut.iter_mut().enumerate() {
            let mut value = p as f32;
            if params.do_rescale {
                value *= rescale;
            }
            if params.do_normalize {
                value = (value - mean) / std;
            }
            *slot = value;
        }
    }
    lut
}

/// Patchify one temporal group of `temporal_patch_size` RGB frames of identical
/// size `(height, width)` into `[grid_h * grid_w, temporal_patch_size * 3 *
/// patch_size * patch_size]` rows with `(temporal, channel, ph, pw)` inner
/// order, matching `MuseGlimmerImageProcessor.patchify` and
/// `MuseGlimmerVideoProcessor.patchify`.
fn append_group_patches(
    frames: &[&[u8]],
    height: usize,
    width: usize,
    patch_size: usize,
    lut: &[[f32; 256]; 3],
    out: &mut Vec<f32>,
) {
    let grid_h = height / patch_size;
    let grid_w = width / patch_size;
    let temporal = frames.len();
    let patch_dim = temporal * 3 * patch_size * patch_size;
    out.reserve(grid_h * grid_w * patch_dim);

    for gh in 0..grid_h {
        let y0 = gh * patch_size;
        for gw in 0..grid_w {
            let x0 = gw * patch_size;
            for frame in frames {
                for (c, ch_lut) in lut.iter().enumerate() {
                    for ph in 0..patch_size {
                        let row_base = ((y0 + ph) * width + x0) * 3 + c;
                        for pw in 0..patch_size {
                            out.push(ch_lut[frame[row_base + pw * 3] as usize]);
                        }
                    }
                }
            }
        }
    }
}

/// `torch.linspace(0, last, num, dtype=torch.float64).long().tolist()`.
fn linspace_indices(last: usize, num: usize) -> Vec<usize> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![0];
    }
    let step = last as f64 / (num - 1) as f64;
    (0..num)
        .map(|i| {
            if i == num - 1 {
                last
            } else {
                (i as f64 * step) as usize
            }
        })
        .collect()
}

/// Muse Glimmer image and video preprocessor.
///
/// Owns the parameters resolved from the checkpoint's `config.json` and
/// `processor_config.json` at model load.
#[derive(Debug, Clone, Default)]
pub struct MuseGlimmerVisionProcessor {
    params: MuseGlimmerVisionParams,
}

impl MuseGlimmerVisionProcessor {
    pub fn with_params(params: MuseGlimmerVisionParams) -> Self {
        Self { params }
    }

    /// Resolve the target `(height, width)` for an item, honoring `do_resize`.
    fn target_size(
        &self,
        height: usize,
        width: usize,
        token_factor: usize,
        max_tokens: usize,
    ) -> Result<(usize, usize), TransformError> {
        if self.params.do_resize {
            smart_resize(height, width, token_factor, max_tokens)
        } else {
            if height == 0
                || width == 0
                || !height.is_multiple_of(token_factor)
                || !width.is_multiple_of(token_factor)
            {
                return Err(TransformError::ShapeError(format!(
                    "with do_resize=false, MuseGlimmer dimensions {width}x{height} must be \
                     positive multiples of {token_factor}"
                )));
            }
            Ok((height, width))
        }
    }

    fn preprocess_video_refs(
        &self,
        frames: &[RgbFrameRef<'_>],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let params = &self.params;
        if frames.is_empty() {
            return Err(TransformError::EmptyBatch);
        }
        for frame in frames {
            let expected = (frame.width as usize)
                .checked_mul(frame.height as usize)
                .and_then(|px| px.checked_mul(3));
            if expected != Some(frame.data.len()) {
                return Err(TransformError::ShapeError(format!(
                    "invalid RGB frame buffer: {} bytes for {}x{}",
                    frame.data.len(),
                    frame.width,
                    frame.height
                )));
            }
        }

        let t = params.temporal_patch_size;
        let max_aligned = (params.num_frames / t * t).max(t);
        let mut indices: Vec<usize> = if frames.len() > max_aligned {
            linspace_indices(frames.len() - 1, max_aligned)
        } else {
            (0..frames.len()).collect()
        };

        // Pad to a multiple of temporal_patch_size by repeating the last frame,
        // matching `MuseGlimmerMultiModalProcessor._call_hf_processor` and
        // `MuseGlimmerVideoProcessor.patchify`.
        let rem = indices.len() % t;
        if rem != 0 {
            let pad = t - rem;
            let last = *indices.last().expect("non-empty video frames");
            indices.resize(indices.len() + pad, last);
        }

        let first = &frames[indices[0]];
        let (orig_w, orig_h) = (first.width as usize, first.height as usize);
        let (target_h, target_w) = self.target_size(
            orig_h,
            orig_w,
            params.video_token_factor(),
            params.max_video_frame_tokens,
        )?;

        let mut resized_storage: Vec<Option<RgbImage>> = vec![None; frames.len()];
        for &idx in &indices {
            if resized_storage[idx].is_some() {
                continue;
            }
            let frame = &frames[idx];
            if frame.width as usize != target_w || frame.height as usize != target_h {
                resized_storage[idx] = Some(resize_lanczos_pil_rgb(
                    frame.data,
                    frame.width,
                    frame.height,
                    target_w as u32,
                    target_h as u32,
                )?);
            }
        }

        let grid_t = indices.len() / t;
        let grid_h = target_h / params.patch_size;
        let grid_w = target_w / params.patch_size;
        let patch_dim = t * 3 * params.patch_size * params.patch_size;
        let total_patches = grid_t * grid_h * grid_w;
        let lut = build_norm_lut(params);

        let mut pixels = Vec::with_capacity(total_patches * patch_dim);
        let mut group_ptrs: Vec<&[u8]> = Vec::with_capacity(t);
        for group in indices.chunks_exact(t) {
            group_ptrs.clear();
            for &idx in group {
                let raw = resized_storage[idx]
                    .as_ref()
                    .map_or(frames[idx].data, |img| img.as_raw().as_slice());
                group_ptrs.push(raw);
            }
            append_group_patches(
                &group_ptrs,
                target_h,
                target_w,
                params.patch_size,
                &lut,
                &mut pixels,
            );
        }

        let video_merge_length =
            params.merge_size * params.merge_size * params.video_compression_ratio;
        let num_tokens = grid_t * ((grid_h * grid_w) / video_merge_length);

        let encoder_input = ndarray::ArrayD::from_shape_vec(vec![total_patches, patch_dim], pixels)
            .map_err(|error| {
                TransformError::ShapeError(format!(
                    "failed to build MuseGlimmer video pixel buffer [{total_patches}, {patch_dim}]: {error}"
                ))
            })?;

        Ok(PreprocessedEncoderInputs::new(
            encoder_input,
            vec![num_tokens],
            vec![(orig_h as u32, orig_w as u32)],
        )
        .with_extra(
            "video_grid_thw",
            ModelSpecificValue::int_2d(vec![grid_t as i64, grid_h as i64, grid_w as i64], 1, 3),
        ))
    }
}

impl VisionPreProcessor for MuseGlimmerVisionProcessor {
    fn default_mean(&self) -> [f64; 3] {
        MUSE_GLIMMER_IMAGE_MEAN
    }

    fn default_std(&self) -> [f64; 3] {
        MUSE_GLIMMER_IMAGE_STD
    }

    fn preprocess(
        &self,
        images: &[&DynamicImage],
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        if images.is_empty() {
            return Err(TransformError::EmptyBatch);
        }
        let params = &self.params;
        let t = params.temporal_patch_size;
        let patch_dim = t * 3 * params.patch_size * params.patch_size;
        let merge_length = params.merge_size * params.merge_size;
        let lut = build_norm_lut(params);

        let mut pixels = Vec::new();
        let mut grid_thw = Vec::with_capacity(images.len() * 3);
        let mut token_counts = Vec::with_capacity(images.len());
        let mut item_sizes = Vec::with_capacity(images.len());
        let mut total_patches = 0usize;

        for image in images {
            let rgb = to_rgb_composited(image);
            let (orig_w, orig_h) = (rgb.width() as usize, rgb.height() as usize);
            let (target_h, target_w) = self.target_size(
                orig_h,
                orig_w,
                params.image_token_factor(),
                params.max_image_tokens,
            )?;
            let resized = if target_h == orig_h && target_w == orig_w {
                rgb
            } else {
                resize_lanczos_pil_rgb(
                    rgb.as_raw(),
                    orig_w as u32,
                    orig_h as u32,
                    target_w as u32,
                    target_h as u32,
                )?
            };

            let grid_h = target_h / params.patch_size;
            let grid_w = target_w / params.patch_size;
            let repeated = vec![resized.as_raw().as_slice(); t];
            append_group_patches(
                &repeated,
                target_h,
                target_w,
                params.patch_size,
                &lut,
                &mut pixels,
            );

            total_patches += grid_h * grid_w;
            grid_thw.extend([1_i64, grid_h as i64, grid_w as i64]);
            token_counts.push((grid_h * grid_w) / merge_length);
            item_sizes.push(image.dimensions());
        }

        let encoder_input = ndarray::ArrayD::from_shape_vec(vec![total_patches, patch_dim], pixels)
            .map_err(|error| {
                TransformError::ShapeError(format!(
                    "failed to build MuseGlimmer image pixel buffer [{total_patches}, {patch_dim}]: {error}"
                ))
            })?;

        Ok(
            PreprocessedEncoderInputs::new(encoder_input, token_counts, item_sizes).with_extra(
                "image_grid_thw",
                ModelSpecificValue::int_2d(grid_thw, images.len(), 3),
            ),
        )
    }

    fn preprocess_video(
        &self,
        frames: &[DynamicImage],
        _clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        let rgb_frames: Vec<RgbImage> = frames.iter().map(to_rgb_composited).collect();
        let refs: Vec<RgbFrameRef<'_>> = rgb_frames
            .iter()
            .map(|frame| RgbFrameRef {
                width: frame.width(),
                height: frame.height(),
                data: frame.as_raw(),
            })
            .collect();
        self.preprocess_video_refs(&refs)
    }

    fn preprocess_video_rgb(
        &self,
        frames: &[RgbFrameRef<'_>],
        _clip: &VideoClipOptions,
    ) -> Result<PreprocessedEncoderInputs, TransformError> {
        self.preprocess_video_refs(frames)
    }

    fn calculate_num_tokens(&self, width: u32, height: u32) -> Result<usize, TransformError> {
        let params = &self.params;
        let (target_h, target_w) = self.target_size(
            height as usize,
            width as usize,
            params.image_token_factor(),
            params.max_image_tokens,
        )?;
        Ok((target_h / params.image_token_factor()) * (target_w / params.image_token_factor()))
    }

    fn model_name(&self) -> &'static str {
        "muse_glimmer"
    }

    fn get_processed_size(&self) -> Option<(u32, u32)> {
        None
    }
}

#[cfg(test)]
mod tests {
    use image::{Rgb, Rgba, RgbaImage};
    use serde_json::json;

    use super::*;

    fn rgb_image(width: u32, height: u32, color: Rgb<u8>) -> DynamicImage {
        DynamicImage::from(RgbImage::from_pixel(width, height, color))
    }

    fn clip() -> VideoClipOptions {
        VideoClipOptions::sampled_at(2.0)
    }

    #[test]
    fn smart_resize_matches_reference_image_and_video_grids() {
        // Image (factor = 14 * 2 = 28, max_tokens = 4096)
        assert_eq!(smart_resize(480, 640, 28, 4096).unwrap(), (476, 644));
        assert_eq!(smart_resize(1000, 333, 28, 4096).unwrap(), (1008, 336));
        assert_eq!(smart_resize(224, 224, 28, 4096).unwrap(), (224, 224));
        // Tiny image clamps up to 1 token patch on each side.
        assert_eq!(smart_resize(10, 10, 28, 4096).unwrap(), (28, 28));
        // Oversized image scales down to fit within max_tokens.
        let (h, w) = smart_resize(4000, 3000, 28, 4096).unwrap();
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h / 28) * (w / 28) <= 4096);

        // Video v1.5 (factor = 14 * 2 * 2 = 56, max_tokens = 256)
        assert_eq!(smart_resize(240, 320, 56, 256).unwrap(), (224, 280));
        assert_eq!(smart_resize(1080, 1920, 56, 256).unwrap(), (672, 1176));
        // Extreme aspect ratio where floor/ceil candidates exceed max_tokens or hit 0.
        assert_eq!(smart_resize(56, 5600, 56, 16).unwrap(), (56, 2240));
        // Tie-breaking & midpoints matching Python's `set(itertools.product(...))`.
        assert_eq!(smart_resize(384, 512, 28, 4096).unwrap(), (392, 532));
        assert_eq!(smart_resize(4000, 3000, 28, 4096).unwrap(), (2044, 1540));
        assert_eq!(smart_resize(70, 70, 28, 4096).unwrap(), (84, 84));
        assert_eq!(smart_resize(42, 42, 28, 4096).unwrap(), (28, 28));
    }

    #[test]
    fn image_patchify_matches_temporal_channel_layout_and_batch_grids() {
        // Use a tiny synthetic patch_size=2, merge_size=2, temporal=2 to verify
        // exact `(temporal, channel, ph, pw)` flattening and batching.
        let params = MuseGlimmerVisionParams {
            patch_size: 2,
            temporal_patch_size: 2,
            merge_size: 2,
            max_image_tokens: 64,
            do_resize: false,
            do_rescale: false,
            do_normalize: false,
            ..Default::default()
        };
        let processor = MuseGlimmerVisionProcessor::with_params(params);

        // 4x4 image -> grid_h=2, grid_w=2 -> 4 patches, 1 merged token.
        let mut img1 = RgbImage::new(4, 4);
        for y in 0..4 {
            for x in 0..4 {
                img1.put_pixel(x, y, Rgb([(y * 4 + x) as u8, 100 + (y * 4 + x) as u8, 200]));
            }
        }
        // 4x8 image -> grid_h=2, grid_w=4 -> 8 patches, 2 merged tokens.
        let img2 = RgbImage::from_pixel(8, 4, Rgb([10, 20, 30]));
        let d1 = DynamicImage::from(img1);
        let d2 = DynamicImage::from(img2);

        let out = processor.preprocess(&[&d1, &d2]).unwrap();
        assert_eq!(out.feature_token_counts, vec![1, 2]);
        assert_eq!(out.encoder_input.shape(), &[12, 24]);
        assert!(matches!(
            out.model_specific.get("image_grid_thw"),
            Some(ModelSpecificValue::IntTensor { data, shape })
                if data == &[1, 2, 2, 1, 2, 4] && shape == &[2, 3]
        ));

        // Patch (gh=0, gw=1) is row 1: pixels (x=2..4, y=0..2), repeated for t=0 and t=1.
        // R: [2, 3, 6, 7], G: [102, 103, 106, 107], B: [200, 200, 200, 200].
        let flat = out.encoder_input.as_f32();
        let row1: Vec<f32> = (0..24).map(|c| flat[[1, c]]).collect();
        let expected_half = vec![
            2.0, 3.0, 6.0, 7.0, 102.0, 103.0, 106.0, 107.0, 200.0, 200.0, 200.0, 200.0,
        ];
        assert_eq!(&row1[..12], expected_half.as_slice());
        assert_eq!(&row1[12..24], expected_half.as_slice());
    }

    #[test]
    fn video_pads_odd_frames_and_applies_compression_ratio() {
        // Muse Glimmer 1.5 config: video_compression_ratio=4 (pool_factor=2).
        let model_config = json!({
            "model_type": "muse_glimmer",
            "vision_config": {
                "patch_size": 14,
                "patch_temporal": 2,
                "merge_size": 2,
                "video_compression_ratio": 4,
            }
        });
        let video_cfg = PreProcessorConfig::from_value(json!({
            "patch_size": 14,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "max_video_frame_tokens": 256,
            "num_frames": 600,
            "fps": 2.0,
            "video_compression_ratio": 4,
        }))
        .unwrap();
        let params = MuseGlimmerVisionParams::from_configs(
            "muse_glimmer",
            Modality::Video,
            &model_config,
            &video_cfg,
        )
        .unwrap();
        let processor = MuseGlimmerVisionProcessor::with_params(params);

        // 3 frames (odd) of 320x240 -> padded to 4 frames (grid_t=2), resized to 224x280
        // -> grid_h = 224/14 = 16, grid_w = 280/14 = 20
        // -> tokens_per_group = (16 * 20) / (2*2 * 4) = 20, total_tokens = 40.
        let frames = vec![
            rgb_image(320, 240, Rgb([0, 0, 0])),
            rgb_image(320, 240, Rgb([128, 128, 128])),
            rgb_image(320, 240, Rgb([255, 255, 255])),
        ];
        let out = processor.preprocess_video(&frames, &clip()).unwrap();
        assert_eq!(out.encoder_input.shape(), &[2 * 16 * 20, 2 * 3 * 14 * 14]);
        assert_eq!(out.feature_token_counts, vec![40]);
        assert!(matches!(
            out.model_specific.get("video_grid_thw"),
            Some(ModelSpecificValue::IntTensor { data, shape })
                if data == &[2, 16, 20] && shape == &[1, 3]
        ));

        // Second temporal group repeats frame 2 (all 255 -> normalized +1.0) in both slots.
        let flat = out.encoder_input.as_f32();
        let group1_first_row = 16 * 20;
        assert!((flat[[group1_first_row, 0]] - 1.0).abs() < 1e-5);
        assert!((flat[[group1_first_row, 3 * 14 * 14]] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn video_compression_ratio_validation_rejects_non_squares() {
        let model_config = json!({
            "vision_config": { "video_compression_ratio": 3 }
        });
        let err = MuseGlimmerVisionParams::from_configs(
            "muse_glimmer",
            Modality::Video,
            &model_config,
            &PreProcessorConfig::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            ModelRegistryError::InvalidPreprocessorConfig {
                spec: "muse_glimmer",
                modality: Modality::Video,
                ..
            }
        ));
    }

    #[test]
    fn transparent_image_composites_over_white() {
        let img = DynamicImage::from(RgbaImage::from_pixel(28, 28, Rgba([0, 0, 0, 0])));
        let processor = MuseGlimmerVisionProcessor::default();
        let out = processor.preprocess(&[&img]).unwrap();
        // Transparent black over white -> RGB (255, 255, 255) -> normalized +1.0.
        let flat = out.encoder_input.as_f32();
        assert!((flat[[0, 0]] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn do_resize_false_rejects_unaligned_dimensions() {
        let params = MuseGlimmerVisionParams {
            do_resize: false,
            ..Default::default()
        };
        let processor = MuseGlimmerVisionProcessor::with_params(params);
        let img = rgb_image(30, 30, Rgb([128, 128, 128]));
        assert!(processor.preprocess(&[&img]).is_err());
    }
}
