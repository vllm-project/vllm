// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! HY4-VL vision preprocessors (image + video).
//!
//! Port of vLLM's `transformers_utils/processors/hy_v4.py`:
//!
//! - [`HyV4VLImageProcessor`] mirrors `HYV4VLImageProcessor._preprocess`:
//!   `smart_resize` to a `patch_size * merge_size` multiple within the
//!   512^2..2048^2 pixel budget, a torchvision-exact bicubic resize, and
//!   `patchify` into row-major (h, w), channel-first 768-vectors.
//! - [`HyV4VLVideoProcessor`] mirrors `HYV4VLVideoProcessor._preprocess`:
//!   frames arrive pre-sampled by the host (`HyV4VLProcessor::frame_indices`);
//!   each clip is resized once per the `adaptive_resize` token budget,
//!   patchified per frame, and stamped with one timestamp per merged frame
//!   (the default branch of `HYV4VLProcessor.__call__`,
//!   `sum(indices[i:i+tau])/tau/fps`).
//!
//! Pixels are emitted NORMALIZED (rescale by 1/255, then CLIP mean/std) as
//! f32: the Rust frontend always launches the engine with
//! `VLLM_USE_RUST_FRONTEND=1`, which forces `mm_device_do_normalize=False`, so
//! the model builds `IdentityInputNorm` and pixels would otherwise pass
//! through unnormalized. Both lanes use the CLIP stats (OPENAI_CLIP_MEAN /
//! OPENAI_CLIP_STD): in the Python serving path the on-device
//! `FusedMMInputNorm` is built from the image processor config and applies to
//! `pixel_values` and `pixel_values_videos` alike
//! (`models/hy_v4/common/vision.py`, `vl_model.py`), and the video
//! processor's own 0.5/0.5 class defaults are never exercised in serving
//! (`do_normalize` is forced off, `config/multimodal.py`). A checkpoint's
//! `image_mean`/`image_std`/`rescale_factor` still override the defaults,
//! read from the preprocessor config.
//!
//! Resampling note: the reference image processor is torchvision-backed and
//! its resize is `torch.nn.functional.interpolate(mode="bicubic",
//! antialias=True)` on a `uint8` tensor, so this port uses
//! [`Resample::AtenU8`], which mirrors that resampler bit-exactly, rather
//! than the Pillow-exact bicubic variant.

use dynamo_multimodal::image::resize::{Resample, resize_rgb};
use dynamo_multimodal::models::qwen_vl;
use dynamo_multimodal::processor::{Geometry, Modality, ProcessedItem, Tensor, TensorData};
use dynamo_multimodal::{MmError, Result};
use serde::de::DeserializeOwned;
use serde_json::Value;

const DEFAULT_PATCH_SIZE: usize = 16;
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 1;
const DEFAULT_SPATIAL_PATCH_SIZE: usize = 1;
/// Reference image processor `size = {"shortest_edge": 512 * 512, ...}`.
const DEFAULT_IMAGE_MIN_PIXELS: usize = 512 * 512;
/// Reference image processor `size = {..., "longest_edge": 2048 * 2048}`.
const DEFAULT_IMAGE_MAX_PIXELS: usize = 2048 * 2048;
/// Reference video processor `size = {"shortest_edge": 4096, ...}` (unused by
/// `adaptive_resize`; kept for the image-style `size` override path).
const DEFAULT_VIDEO_MIN_PIXELS: usize = 4096;
/// Reference video processor `size = {..., "longest_edge": 33554432}`.
const DEFAULT_VIDEO_MAX_PIXELS: usize = 33_554_432;
/// Reference video processor `fps = 2` (`sample_frames`); `frame_indices`
/// samples the source at this rate.
const DEFAULT_SAMPLING_FPS: f64 = 2.0;
/// Reference video processor `max_frames = 100`.
const DEFAULT_MAX_FRAMES: u64 = 100;
/// Reference video processor `timestamp_token_per_frame = 4`.
const DEFAULT_TIMESTAMP_TOKEN_PER_FRAME: usize = 4;
/// Reference video processor `timestamp_token_reserve = 2000`.
const DEFAULT_TIMESTAMP_TOKEN_RESERVE: usize = 2000;
/// Reference video processor `video_max_image_size = 1024`.
const DEFAULT_VIDEO_MAX_IMAGE_SIZE: usize = 1024;
/// `OPENAI_CLIP_MEAN`.
const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
/// `OPENAI_CLIP_STD`.
const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Vision preprocessing knobs, resolved from the checkpoint's preprocessor
/// config at construction. One struct serves both processors; the video-only
/// knobs are read only by [`HyV4VLVideoProcessor`].
///
/// `use_image_newline_token` (+1 learned newline column) and
/// `cat_extra_token` belong to the model's `vision_config` in the reference
/// (`vision_token_grid`), so [`Self::resolve`] reads them from the model
/// config; the reference defaults apply when `vision_config` is absent.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct HyV4VisionParams {
    pub(super) patch_size: usize,
    pub(super) merge_size: usize,
    pub(super) temporal_patch_size: usize,
    pub(super) spatial_patch_size: usize,
    pub(super) min_pixels: usize,
    pub(super) max_pixels: usize,
    pub(super) sample_fps: f64,
    pub(super) max_frames: u64,
    pub(super) timestamp_token_per_frame: usize,
    pub(super) timestamp_token_reserve: usize,
    pub(super) video_max_image_size: usize,
    pub(super) use_image_newline_token: bool,
    pub(super) cat_extra_token: usize,
    pub(super) image_mean: [f64; 3],
    pub(super) image_std: [f64; 3],
    pub(super) rescale_factor: f64,
}

impl HyV4VisionParams {
    /// Defaults of the reference `HYV4VLImageProcessor`.
    pub(super) fn image() -> Self {
        Self {
            patch_size: DEFAULT_PATCH_SIZE,
            merge_size: DEFAULT_MERGE_SIZE,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
            spatial_patch_size: DEFAULT_SPATIAL_PATCH_SIZE,
            min_pixels: DEFAULT_IMAGE_MIN_PIXELS,
            max_pixels: DEFAULT_IMAGE_MAX_PIXELS,
            sample_fps: DEFAULT_SAMPLING_FPS,
            max_frames: DEFAULT_MAX_FRAMES,
            timestamp_token_per_frame: DEFAULT_TIMESTAMP_TOKEN_PER_FRAME,
            timestamp_token_reserve: DEFAULT_TIMESTAMP_TOKEN_RESERVE,
            video_max_image_size: DEFAULT_VIDEO_MAX_IMAGE_SIZE,
            use_image_newline_token: true,
            cat_extra_token: 0,
            image_mean: CLIP_MEAN,
            image_std: CLIP_STD,
            rescale_factor: 1.0 / 255.0,
        }
    }

    /// Defaults of the reference `HYV4VLVideoProcessor`, except the
    /// normalization stats: the reference class carries 0.5/0.5, but serving
    /// never exercises them (see the module docs), so the video lane shares
    /// the image lane's CLIP stats.
    pub(super) fn video() -> Self {
        Self {
            min_pixels: DEFAULT_VIDEO_MIN_PIXELS,
            max_pixels: DEFAULT_VIDEO_MAX_PIXELS,
            ..Self::image()
        }
    }

    /// The preprocessing knobs for one modality: the preprocessor config's
    /// values over the reference defaults, then the token knobs and the
    /// geometry check against the model config's `vision_config`, which the
    /// reference reads there (`vision_token_grid`,
    /// `HYV4VLProcessor.__init__`).
    pub(super) fn resolve(
        mut self,
        config: Option<&Value>,
        vision: Option<&Value>,
    ) -> Result<Self> {
        override_with(&mut self.patch_size, config, "patch_size")?;
        override_with(&mut self.merge_size, config, "merge_size")?;
        override_with(&mut self.temporal_patch_size, config, "temporal_patch_size")?;
        override_with(&mut self.spatial_patch_size, config, "spatial_patch_size")?;
        // The reference reads the pixel budgets from its `size` dict
        // (`shortest_edge`/`longest_edge`); the flat `min_pixels`/`max_pixels`
        // kwargs override them (`_standardize_kwargs`).
        let size = config.and_then(|config| config.get("size"));
        override_with(&mut self.min_pixels, size, "shortest_edge")?;
        override_with(&mut self.max_pixels, size, "longest_edge")?;
        override_with(&mut self.min_pixels, config, "min_pixels")?;
        override_with(&mut self.max_pixels, config, "max_pixels")?;
        override_with(&mut self.sample_fps, config, "fps")?;
        if !(self.sample_fps.is_finite() && self.sample_fps > 0.0) {
            self.sample_fps = DEFAULT_SAMPLING_FPS;
        }
        override_with(&mut self.max_frames, config, "max_frames")?;
        override_with(
            &mut self.timestamp_token_per_frame,
            config,
            "timestamp_token_per_frame",
        )?;
        override_with(
            &mut self.timestamp_token_reserve,
            config,
            "timestamp_token_reserve",
        )?;
        override_with(
            &mut self.video_max_image_size,
            config,
            "video_max_image_size",
        )?;
        override_with(&mut self.image_mean, config, "image_mean")?;
        override_with(&mut self.image_std, config, "image_std")?;
        override_with(&mut self.rescale_factor, config, "rescale_factor")?;

        // Mirrors `HYV4VLProcessor.__init__`: the preprocessor config's patch
        // geometry must agree with `vision_config`, or the checkpoint is
        // inconsistent and serving would fail later at request time.
        for (field, actual) in [
            ("patch_size", self.patch_size),
            ("spatial_merge_size", self.merge_size),
            ("spatial_patch_size", self.spatial_patch_size),
            ("temporal_patch_size", self.temporal_patch_size),
        ] {
            if actual == 0 {
                return Err(MmError::invalid_input(format!(
                    "hy_v4_vl: preprocessor config {field} must be positive"
                )));
            }
            if let Some(expected) =
                vision.and_then(|vision| vision.get(field)).and_then(Value::as_u64)
                && expected as usize != actual
            {
                return Err(MmError::invalid_input(format!(
                    "hy_v4_vl: preprocessor config {field} {actual} disagrees with \
                     vision_config's {expected}"
                )));
            }
        }

        // `vision_token_grid` reads these from `vision_config`
        // (`HYV4VLVisionConfig` defaults: true / 0).
        override_with(
            &mut self.use_image_newline_token,
            vision,
            "use_image_newline_token",
        )?;
        override_with(&mut self.cat_extra_token, vision, "cat_extra_token")?;
        Ok(self)
    }

    /// The per-channel map from a pixel byte to its normalized f32, with
    /// rescale and normalize fused by scaling the mean and std into byte units
    /// — the arithmetic of the reference processors' `rescale_and_normalize`,
    /// so a byte maps to the same `f32` everywhere.
    fn norm_table(&self) -> [[f32; 256]; 3] {
        let into_bytes = (1.0 / self.rescale_factor) as f32;
        std::array::from_fn(|channel| {
            let offset = self.image_mean[channel] as f32 * into_bytes;
            let divisor = self.image_std[channel] as f32 * into_bytes;
            std::array::from_fn(|value| (value as f32 - offset) / divisor)
        })
    }
}

/// Set `target` to `config[key]` when the key is present.
fn override_with<T: DeserializeOwned>(
    target: &mut T,
    config: Option<&Value>,
    key: &str,
) -> Result<()> {
    if let Some(value) = config.and_then(|config| config.get(key))
        && !value.is_null()
    {
        *target = T::deserialize(value).map_err(|error| {
            MmError::invalid_input_with_source(
                format!("hy_v4_vl: invalid config field {key}"),
                error,
            )
        })?;
    }
    Ok(())
}

/// Mirrors `smart_resize` in `transformers_utils/processors/hy_v4.py`: round
/// both dimensions to a `factor` multiple (Python `round`, half to even),
/// then clamp the area into the `min_pixels`..`max_pixels` budget, rejecting
/// an aspect ratio over 200 and a result that still overflows `max_pixels`.
/// Returns `(height, width)`, the reference's order.
fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    let (h, w) = qwen_vl::smart_resize(height, width, factor, min_pixels, max_pixels)?;
    if h * w > max_pixels {
        return Err(MmError::invalid_input(
            "hy_v4_vl: image aspect ratio and patch rounding exceed max_pixels",
        ));
    }
    Ok((h, w))
}

/// Mirrors `adaptive_resize` in `transformers_utils/processors/hy_v4.py`: a
/// per-frame token estimate (`h*w/factor^2 + max(h,w)/factor`) against the
/// whole-clip budget (`max_pixels/factor^2` minus the timestamp-token reserve
/// and the per-frame timestamp tokens, floored at 1), then a
/// `video_max_image_size` cap; dimensions truncate (`int()`) to `factor`
/// multiples with a one-factor floor. Returns `(height, width)`.
fn adaptive_resize(
    (height, width): (usize, usize),
    num_frames: usize,
    params: &HyV4VisionParams,
) -> Result<(usize, usize)> {
    let factor = params.patch_size * params.merge_size;
    if height == 0 || width == 0 || num_frames == 0 || params.max_pixels == 0 {
        return Err(MmError::invalid_input(
            "hy_v4_vl: video dimensions, frame count and pixel budget must be positive",
        ));
    }
    let factor_sq = factor * factor;
    let (h, w) = (height, width);
    let frame_tokens = h * w / factor_sq + h.max(w) / factor;
    // Python `max(1, a - b - c)` on ints; the saturating subtraction only
    // differs below 1, where the floor lands anyway.
    let budget = (params.max_pixels / factor_sq)
        .saturating_sub(params.timestamp_token_reserve)
        .saturating_sub(params.timestamp_token_per_frame * num_frames)
        .max(1);
    let scale = if frame_tokens * num_frames > budget {
        (budget as f64 / (frame_tokens * num_frames) as f64).sqrt()
    } else if h * w > params.video_max_image_size * params.video_max_image_size {
        params.video_max_image_size as f64 / ((h * w) as f64).sqrt()
    } else {
        1.0
    };
    let truncate_to_factor =
        |dim: usize| ((dim as f64 * scale) as usize / factor * factor).max(factor);
    Ok((truncate_to_factor(h), truncate_to_factor(w)))
}

/// Mirrors `patchify` in `transformers_utils/processors/hy_v4.py`: patches in
/// row-major (h, w) order, channel-first within each `patch_size` square —
/// row `ph * (w/p) + pw` holds `frame[c][ph*p + y][pw*p + x]` at
/// `c*p*p + y*p + x`. Bytes map to normalized f32 through `table` (see the
/// module docs: the frontend normalizes, the engine's norm is an identity).
fn append_patchified(
    rgb: &[u8],
    (h, w): (usize, usize),
    patch_size: usize,
    table: &[[f32; 256]; 3],
    out: &mut Vec<f32>,
) {
    out.reserve(h * w * 3);
    for py in 0..h / patch_size {
        for px in 0..w / patch_size {
            for (c, table) in table.iter().enumerate() {
                for y in 0..patch_size {
                    let row = (py * patch_size + y) * w + px * patch_size;
                    for x in 0..patch_size {
                        out.push(table[rgb[(row + x) * 3 + c] as usize]);
                    }
                }
            }
        }
    }
}

/// Mirrors `vision_token_grid` + `vision_token_count` in
/// `transformers_utils/processors/hy_v4.py`: `frames = ceil(t /
/// temporal_patch_size)` for video (1 for an image), `rows = grid_h / merge`,
/// `cols = grid_w / merge + use_image_newline_token`, and
/// `frames * (rows * cols + 2 * bool(cat_extra_token))` tokens — the
/// structural start/end and timestamp tokens are not counted. Video merges
/// `spatial_merge_size * spatial_patch_size`.
fn vision_token_count(
    params: &HyV4VisionParams,
    t: usize,
    grid_h: usize,
    grid_w: usize,
    is_video: bool,
) -> Result<usize> {
    if t == 0 || grid_h == 0 || grid_w == 0 {
        return Err(MmError::invalid_input(
            "hy_v4_vl: vision grid dimensions must be positive",
        ));
    }
    let mut merge = params.merge_size;
    let frames = if is_video {
        merge *= params.spatial_patch_size;
        if t == 1 && params.spatial_patch_size != 1 {
            return Err(MmError::invalid_input(
                "hy_v4_vl: single-frame spatial video compression is unsupported",
            ));
        }
        t.div_ceil(params.temporal_patch_size)
    } else {
        1
    };
    if !grid_h.is_multiple_of(merge) || !grid_w.is_multiple_of(merge) {
        return Err(MmError::invalid_input(format!(
            "hy_v4_vl: vision grid {grid_h}x{grid_w} must be divisible by its spatial merge factor {merge}"
        )));
    }
    let rows = grid_h / merge;
    let cols = grid_w / merge + usize::from(params.use_image_newline_token);
    // The reference adds `2 * int(bool(cat_extra_token))`: two structural
    // tokens whenever the extra token is configured, regardless of its count.
    Ok(frames * (rows * cols + 2 * usize::from(params.cat_extra_token > 0)))
}

fn grid_tensor(name: &str, grid: [usize; 3]) -> (String, Tensor) {
    let data = TensorData::I64(grid.map(|dim| dim as i64).to_vec());
    (
        name.to_string(),
        Tensor {
            shape: vec![3],
            data,
        },
    )
}

fn check_rgb_len(rgb: &[u8], frames: usize, height: usize, width: usize) -> Result<()> {
    let len = (height.checked_mul(width)).and_then(|pixels| pixels.checked_mul(3 * frames));
    if len != Some(rgb.len()) {
        return Err(MmError::invalid_input(format!(
            "hy_v4_vl: {} RGB bytes do not hold {frames} frame(s) of {width}x{height}",
            rgb.len()
        )));
    }
    Ok(())
}

/// HY4-VL image preprocessor; mirrors `HYV4VLImageProcessor._preprocess` in
/// `transformers_utils/processors/hy_v4.py`.
///
/// Per image: `smart_resize` within the pixel budgets, torchvision-exact
/// bicubic resize, then `patchify` into a flat `(n_patches, 3 * patch^2)`
/// normalized f32 tensor. Emits `image_grid_thw` rows `[1, H/patch, W/patch]`
/// and the per-image embed-token count of [`vision_token_count`].
#[derive(Debug, Clone)]
pub(super) struct HyV4VLImageProcessor {
    pub(super) params: HyV4VisionParams,
    norm: [[f32; 256]; 3],
}

impl Default for HyV4VLImageProcessor {
    fn default() -> Self {
        Self::with_params(HyV4VisionParams::image())
    }
}

impl HyV4VLImageProcessor {
    pub(super) fn with_params(params: HyV4VisionParams) -> Self {
        let norm = params.norm_table();
        Self { params, norm }
    }

    /// The embed-token count of a `width` x `height` image.
    pub(super) fn num_tokens(&self, width: usize, height: usize) -> Result<usize> {
        let params = &self.params;
        let factor = params.patch_size * params.merge_size;
        let (h, w) = smart_resize(height, width, factor, params.min_pixels, params.max_pixels)?;
        vision_token_count(
            params,
            1,
            h / params.patch_size,
            w / params.patch_size,
            false,
        )
    }

    pub(super) fn process(&self, rgb: &[u8], height: usize, width: usize) -> Result<ProcessedItem> {
        check_rgb_len(rgb, 1, height, width)?;
        let params = &self.params;
        let factor = params.patch_size * params.merge_size;
        let (h, w) = smart_resize(height, width, factor, params.min_pixels, params.max_pixels)?;
        let resized = resize_rgb(rgb, height, width, h, w, Resample::AtenU8);
        let mut pixels = Vec::new();
        append_patchified(&resized, (h, w), params.patch_size, &self.norm, &mut pixels);

        let (grid_h, grid_w) = (h / params.patch_size, w / params.patch_size);
        Ok(ProcessedItem {
            modality: Modality::Image,
            feature_token_count: vision_token_count(params, 1, grid_h, grid_w, false)?,
            feature: Tensor {
                shape: vec![grid_h * grid_w, 3 * params.patch_size * params.patch_size],
                data: TensorData::F32(pixels),
            },
            aux: vec![grid_tensor("image_grid_thw", [1, grid_h, grid_w])],
            geometry: Some(Geometry::Grid([1, grid_h as u32, grid_w as u32])),
        })
    }
}

/// HY4-VL video preprocessor; mirrors `HYV4VLVideoProcessor._preprocess` in
/// `transformers_utils/processors/hy_v4.py`.
///
/// Frames arrive pre-sampled by the host, so here a clip only gets the
/// `max_frames` bound check, one `adaptive_resize` grid shared by all frames
/// (like the reference's single `(h, w)` per video), per-frame `patchify`,
/// and per-merged-frame timestamps. Emits `video_grid_thw`
/// `[t, H/patch, W/patch]`, `video_timestamps` (one f32 per merged frame),
/// and the clip's embed-token count of [`vision_token_count`].
#[derive(Debug, Clone)]
pub(super) struct HyV4VLVideoProcessor {
    pub(super) params: HyV4VisionParams,
    norm: [[f32; 256]; 3],
}

impl Default for HyV4VLVideoProcessor {
    fn default() -> Self {
        Self::with_params(HyV4VisionParams::video())
    }
}

impl HyV4VLVideoProcessor {
    pub(super) fn with_params(params: HyV4VisionParams) -> Self {
        let norm = params.norm_table();
        Self { params, norm }
    }

    /// Mirrors the default timestamp branch of `HYV4VLProcessor.__call__`
    /// (`transformers_utils/processors/hy_v4.py`): frame indices padded with
    /// their last entry to a `temporal_patch_size` multiple, then
    /// `offset + sum(indices[i:i+tau]) / tau / fps` per merged frame. The
    /// frames arrive pre-sampled at the video config's `fps`, so the
    /// reference's container-frame indices become the uniform `0..t` and the
    /// offset 0 — the same uniform-grid synthesis Qwen3-VL's frontend uses.
    /// Values at the default 2 fps are multiples of `1 / (2*tau)` and exactly
    /// representable in the emitted f32.
    fn merged_frame_timestamps(&self, t: usize, sample_fps: f64) -> Vec<f32> {
        let tau = self.params.temporal_patch_size;
        let groups = t.div_ceil(tau);
        (0..groups)
            .map(|group| {
                let sum: usize =
                    (group * tau..group * tau + tau).map(|index| index.min(t - 1)).sum();
                (sum as f64 / tau as f64 / sample_fps) as f32
            })
            .collect()
    }

    /// Shared clip pipeline over RGB frames, mirroring
    /// `HYV4VLVideoProcessor._preprocess` for one video.
    pub(super) fn process(
        &self,
        rgb: &[u8],
        (height, width): (usize, usize),
        frame_indices: &[u64],
        source_fps: f64,
    ) -> Result<ProcessedItem> {
        let params = &self.params;
        let frame_len = height.saturating_mul(width).saturating_mul(3);
        let t = rgb.len().checked_div(frame_len).unwrap_or(0);
        if t == 0 {
            return Err(MmError::invalid_input(
                "hy_v4_vl: video must contain at least one frame",
            ));
        }
        if t as u64 > params.max_frames {
            return Err(MmError::invalid_input(format!(
                "hy_v4_vl: video has {t} frames, exceeding max_frames {}; sample frames before encoding",
                params.max_frames
            )));
        }
        check_rgb_len(rgb, t, height, width)?;

        let (h, w) = adaptive_resize((height, width), t, params)?;
        if t * h * w > params.max_pixels {
            return Err(MmError::invalid_input(format!(
                "hy_v4_vl: processed video of {t} {w}x{h} frames exceeds its total max_pixels budget {}",
                params.max_pixels
            )));
        }
        let mut pixels = Vec::new();
        for frame in rgb.chunks_exact(height * width * 3) {
            let resized = resize_rgb(frame, height, width, h, w, Resample::AtenU8);
            append_patchified(&resized, (h, w), params.patch_size, &self.norm, &mut pixels);
        }

        let (grid_h, grid_w) = (h / params.patch_size, w / params.patch_size);
        let stamps = self.merged_frame_timestamps(t, params.sample_fps);
        let sampled = sampled_frame_seconds(frame_indices, source_fps, params.temporal_patch_size);
        // The sampled stamps override only the VALUES of the groups they
        // cover; the other groups keep the synthesized fallback.
        let timestamps = (stamps.iter().enumerate())
            .map(|(group, &stamp)| {
                let seconds = sampled.as_ref().and_then(|seconds| seconds.get(group));
                seconds.copied().unwrap_or(f64::from(stamp))
            })
            .collect();
        Ok(ProcessedItem {
            modality: Modality::Video,
            feature_token_count: vision_token_count(params, t, grid_h, grid_w, true)?,
            feature: Tensor {
                shape: vec![
                    t * grid_h * grid_w,
                    3 * params.patch_size * params.patch_size,
                ],
                data: TensorData::F32(pixels),
            },
            aux: vec![
                grid_tensor("video_grid_thw", [t, grid_h, grid_w]),
                (
                    "video_timestamps".to_string(),
                    Tensor {
                        shape: vec![stamps.len()],
                        data: TensorData::F32(stamps),
                    },
                ),
            ],
            geometry: Some(Geometry::TimedGrid {
                grid: [t as u32, grid_h as u32, grid_w as u32],
                timestamps,
            }),
        })
    }
}

/// The exact stamp of each merged group of a clip whose decoder reported
/// its sampling, mirroring the non-interval timestamp branch of
/// `HYV4VLProcessor.__call__` (`transformers_utils/processors/hy_v4.py`):
/// the picked frame indices padded by repeating the last index to a
/// `temporal_patch_size` multiple (`indices += [indices[-1]] *
/// (-len(indices) % tau)`), then `sum(indices[i:i+tau]) / tau /
/// source_fps` per group. The reference's offset is 0 and its interval
/// branch is unreachable here — the Rust frontend rejects
/// `mm_processor_kwargs`. `None` when the sampling is unusable (no
/// indices or a non-positive/non-finite source fps); the caller then
/// keeps the processor-synthesized stamps. These values change only the
/// prompt's stamp text: the `video_timestamps` kwarg always carries the
/// synthesized stamps.
fn sampled_frame_seconds(frame_indices: &[u64], source_fps: f64, tau: usize) -> Option<Vec<f64>> {
    if !(source_fps.is_finite() && source_fps > 0.0) {
        return None;
    }
    let &last = frame_indices.last()?;
    Some(
        frame_indices
            .chunks(tau)
            .map(|group| {
                let sum = group.iter().sum::<u64>() + last * (tau - group.len()) as u64;
                sum as f64 / tau as f64 / source_fps
            })
            .collect(),
    )
}

#[cfg(test)]
pub(super) mod tests {
    use serde_json::json;

    use super::*;

    pub(crate) fn f32s(tensor: &Tensor) -> &[f32] {
        match &tensor.data {
            TensorData::F32(data) => data,
            _ => panic!("expected an f32 tensor"),
        }
    }

    pub(crate) fn i64s(tensor: &Tensor) -> &[i64] {
        match &tensor.data {
            TensorData::I64(data) => data,
            _ => panic!("expected an i64 tensor"),
        }
    }

    pub(crate) fn aux<'a>(item: &'a ProcessedItem, key: &str) -> &'a Tensor {
        let (_, tensor) = item.aux.iter().find(|(name, _)| name == key).expect(key);
        tensor
    }

    pub(crate) fn solid(width: usize, height: usize, color: [u8; 3]) -> Vec<u8> {
        color.repeat(width * height)
    }

    /// Build a processor from a preprocessor config the way
    /// `from_checkpoint` does (minus the `vision_config` reconciliation).
    fn image_processor_from(config: Value) -> HyV4VLImageProcessor {
        HyV4VLImageProcessor::with_params(
            HyV4VisionParams::image().resolve(Some(&config), None).unwrap(),
        )
    }

    fn video_processor_from(config: Value) -> HyV4VLVideoProcessor {
        HyV4VLVideoProcessor::with_params(
            HyV4VisionParams::video().resolve(Some(&config), None).unwrap(),
        )
    }

    /// A clip of `frames` solid frames sampled at every source frame of a
    /// 2 fps source.
    fn process_clip(
        processor: &HyV4VLVideoProcessor,
        frames: usize,
        (width, height): (usize, usize),
        color: [u8; 3],
    ) -> Result<ProcessedItem> {
        let rgb = solid(width, height, color).repeat(frames);
        let indices: Vec<u64> = (0..frames as u64).collect();
        processor.process(&rgb, (height, width), &indices, 2.0)
    }

    #[test]
    fn smart_resize_rounds_to_factor_and_keeps_in_budget_sizes() {
        // Already a 32-multiple inside the budget: unchanged.
        assert_eq!(
            smart_resize(512, 512, 32, 512 * 512, 2048 * 2048).unwrap(),
            (512, 512)
        );
        // round(31.25) = 31, round(15.625) = 16.
        assert_eq!(
            smart_resize(1000, 500, 32, 512 * 512, 2048 * 2048).unwrap(),
            (992, 512)
        );
        // Python round() is half-to-even: round(2.5) = 2, round(1.5) = 2.
        assert_eq!(
            smart_resize(80, 48, 32, 4096, 2048 * 2048).unwrap(),
            (64, 64)
        );
    }

    #[test]
    fn smart_resize_clamps_to_min_and_max_pixel_budgets() {
        // 80x48 rounds to 64x64 (4096 px), below min_pixels: scaled up by
        // sqrt(262144/3840) and ceiled to 32-multiples.
        assert_eq!(
            smart_resize(80, 48, 32, 512 * 512, 2048 * 2048).unwrap(),
            (672, 416)
        );
        // 4096x2048 exceeds max_pixels: scaled down by sqrt(2) and floored to
        // 32-multiples.
        assert_eq!(
            smart_resize(4096, 2048, 32, 512 * 512, 2048 * 2048).unwrap(),
            (2880, 1440)
        );
        // Aspect 200 exactly is accepted; the 1px side rounds to 0 and the
        // min-pixels upscale rebuilds both sides.
        assert_eq!(
            smart_resize(200, 1, 32, 512 * 512, 2048 * 2048).unwrap(),
            (7264, 64)
        );
    }

    #[test]
    fn smart_resize_rejects_extreme_aspect_and_bad_inputs() {
        assert!(smart_resize(1, 201, 32, 512 * 512, 2048 * 2048).is_err());
        assert!(smart_resize(201, 1, 32, 512 * 512, 2048 * 2048).is_err());
        assert!(smart_resize(0, 512, 32, 512 * 512, 2048 * 2048).is_err());
        assert!(smart_resize(512, 512, 32, 2048 * 2048, 512 * 512).is_err());
        // The short side clamps back up to one factor, past max_pixels.
        assert!(smart_resize(32, 6400, 32, 4096, 100_000).is_err());
    }

    #[test]
    fn adaptive_resize_budget_cases() {
        let video = HyV4VisionParams::video();
        // Within budget and under video_max_image_size: unchanged.
        // frame_tokens = 256 + 16 = 272, budget = 32768 - 2000 - 40 = 30728.
        assert_eq!(adaptive_resize((512, 512), 10, &video).unwrap(), (512, 512));
        // Over budget: frame_tokens = 1024 + 32 = 1056, budget = 30368,
        // scale = sqrt(30368/105600) ~ 0.5363 -> int(549.13)//32*32 = 544.
        assert_eq!(
            adaptive_resize((1024, 1024), 100, &video).unwrap(),
            (544, 544)
        );
        // Within the token budget but over video_max_image_size: capped by
        // scale = 1024/sqrt(1024*2048) -> int truncations 724 and 1448.
        assert_eq!(
            adaptive_resize((1024, 2048), 4, &video).unwrap(),
            (704, 1440)
        );
        // Sub-factor dimensions floor to one factor.
        assert_eq!(adaptive_resize((16, 16), 4, &video).unwrap(), (32, 32));
        assert!(adaptive_resize((512, 512), 0, &video).is_err());
    }

    #[test]
    fn num_tokens_matches_the_documented_formula() {
        let processor = HyV4VLImageProcessor::default();
        // 512x512 -> rows 512/32 = 16, cols 512/32 + 1 = 17 -> 272.
        assert_eq!(processor.num_tokens(512, 512).unwrap(), 272);
        // smart_resize(500, 1000) -> (512, 992): 16 * (31 + 1) = 512.
        assert_eq!(processor.num_tokens(1000, 500).unwrap(), 512);
        // smart_resize(2048, 4096) -> (1440, 2880): 45 * (90 + 1) = 4095.
        assert_eq!(processor.num_tokens(4096, 2048).unwrap(), 4095);
        // Extreme aspect is refused, not silently clamped to a count.
        assert!(processor.num_tokens(201, 1).is_err());
    }

    #[test]
    fn num_tokens_honors_newline_and_cat_extra_knobs() {
        let processor = HyV4VLImageProcessor::with_params(HyV4VisionParams {
            use_image_newline_token: false,
            ..HyV4VisionParams::image()
        });
        assert_eq!(processor.num_tokens(512, 512).unwrap(), 256);

        // The reference adds 2 * bool(cat_extra_token) structural tokens.
        let processor = HyV4VLImageProcessor::with_params(HyV4VisionParams {
            cat_extra_token: 1,
            ..HyV4VisionParams::image()
        });
        assert_eq!(processor.num_tokens(512, 512).unwrap(), 274);
    }

    /// The normalized value a patch byte carries: the processor's fused
    /// rescale (1/255) + CLIP normalize in byte units.
    pub(crate) fn normalized(byte: u8, channel: usize) -> f32 {
        let mean = CLIP_MEAN[channel] as f32;
        let std = CLIP_STD[channel] as f32;
        (f32::from(byte) - mean * 255.0) / (std * 255.0)
    }

    #[test]
    fn process_image_emits_normalized_patch_rows_and_grid() {
        let processor = HyV4VLImageProcessor::default();
        let out = processor.process(&solid(512, 512, [120, 30, 200]), 512, 512).unwrap();

        // 512x512 stays 512x512: 32x32 patches of 3*16*16 = 768 values.
        assert_eq!(out.feature.shape, [1024, 768]);
        assert_eq!(out.feature_token_count, 272);
        let grid = aux(&out, "image_grid_thw");
        assert_eq!(grid.shape, [3]);
        assert_eq!(i64s(grid), [1, 32, 32]);
        assert_eq!(out.aux.len(), 1);

        // Solid (120, 30, 200): every patch row is channel-first constants —
        // 256 R values, then 256 G, then 256 B, each normalized (rescale
        // 1/255 + CLIP stats) in the processor.
        let row = &f32s(&out.feature)[..768];
        assert!(row[..256].iter().all(|&v| v == normalized(120, 0)));
        assert!(row[256..512].iter().all(|&v| v == normalized(30, 1)));
        assert!(row[512..].iter().all(|&v| v == normalized(200, 2)));
    }

    #[test]
    fn process_normalizes_with_the_configured_mean_and_std() {
        let processor = image_processor_from(json!({
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.25, 0.25, 0.25],
        }));
        let out = processor.process(&solid(512, 512, [120, 30, 200]), 512, 512).unwrap();

        // Fused in byte units: (120 - 0.5 * 255) / (0.25 * 255).
        let expected = (120.0_f32 - 0.5 * 255.0) / (0.25 * 255.0);
        let row = &f32s(&out.feature)[..768];
        assert!(row[..256].iter().all(|&v| v == expected));
        assert!(row[256..512].iter().all(|&v| v == (30.0_f32 - 0.5 * 255.0) / (0.25 * 255.0)));
    }

    #[test]
    fn process_image_lays_patches_out_row_major_channel_first() {
        // One white pixel at (x=17, y=33) on black: patch (py=2, px=1) of the
        // 32x32 grid, local (y=1, x=1). No resize: 512x512 is in budget.
        let mut img = solid(512, 512, [0, 0, 0]);
        img[(33 * 512 + 17) * 3..][..3].copy_from_slice(&[255, 255, 255]);
        let processor = HyV4VLImageProcessor::default();
        let out = processor.process(&img, 512, 512).unwrap();

        assert_eq!(out.feature.shape, [1024, 768]);
        let flat = f32s(&out.feature);
        let white = [normalized(255, 0), normalized(255, 1), normalized(255, 2)];
        let black = [normalized(0, 0), normalized(0, 1), normalized(0, 2)];
        let row = (2 * 32 + 1) * 768;
        assert_eq!(flat[row + 17], white[0]); // R at c=0, y=1, x=1
        assert_eq!(flat[row + 256 + 17], white[1]); // G
        assert_eq!(flat[row + 512 + 17], white[2]); // B
        assert_eq!(flat.iter().filter(|&&v| white.contains(&v)).count(), 3);
        assert!(flat.iter().all(|&v| black.contains(&v) || white.contains(&v)));
    }

    #[test]
    fn image_config_overrides_pixel_budgets() {
        let processor = image_processor_from(json!({
            "min_pixels": 4096,
            "max_pixels": 131072,
        }));

        // 512x512 exceeds 131072: scale sqrt(2) -> floor(11.31)*32 = 352.
        assert_eq!(processor.num_tokens(512, 512).unwrap(), 11 * 12);
        let out = processor.process(&solid(512, 512, [120, 30, 200]), 512, 512).unwrap();
        assert_eq!(out.feature.shape, [22 * 22, 768]);
        assert_eq!(i64s(aux(&out, "image_grid_thw")), [1, 22, 22]);

        // The `size` dict sets the budgets when the flat keys are absent.
        let processor = image_processor_from(json!({
            "size": {"shortest_edge": 4096, "longest_edge": 131072},
        }));
        assert_eq!(processor.num_tokens(512, 512).unwrap(), 11 * 12);
    }

    #[test]
    fn process_video_emits_frames_grid_timestamps_and_normalized_patches() {
        let processor = HyV4VLVideoProcessor::default();
        let out = process_clip(&processor, 4, (512, 512), [10, 20, 30]).unwrap();

        // 4 frames of 512x512 (adaptive_resize keeps the size): 4*32*32 rows.
        assert_eq!(out.feature.shape, [4096, 768]);
        assert_eq!(out.feature_token_count, 4 * 16 * 17);
        let grid = aux(&out, "video_grid_thw");
        assert_eq!(grid.shape, [3]);
        assert_eq!(i64s(grid), [4, 32, 32]);
        let timestamps = aux(&out, "video_timestamps");
        assert_eq!(timestamps.shape, [4]);
        assert_eq!(f32s(timestamps), [0.0, 0.5, 1.0, 1.5]);

        let row = &f32s(&out.feature)[..768];
        assert!(row[..256].iter().all(|&v| v == normalized(10, 0)));
        assert!(row[256..512].iter().all(|&v| v == normalized(20, 1)));
        assert!(row[512..].iter().all(|&v| v == normalized(30, 2)));
    }

    #[test]
    fn video_timestamps_merge_frames_by_temporal_patch_size() {
        let processor = video_processor_from(json!({"temporal_patch_size": 2}));
        let out = process_clip(&processor, 5, (512, 512), [0, 0, 0]).unwrap();

        // 5 frames, tau 2: indices padded to [0,1,2,3,4,4]; merged groups
        // (0,1), (2,3), (4,4) stamp at sum/2/2s.
        let timestamps = aux(&out, "video_timestamps");
        assert_eq!(timestamps.shape, [3]);
        assert_eq!(f32s(timestamps), [0.25, 1.25, 2.0]);
        // Token count uses the merged frame count; the grid keeps raw t.
        assert_eq!(out.feature_token_count, 3 * 16 * 17);
        assert_eq!(i64s(aux(&out, "video_grid_thw")), [5, 32, 32]);
    }

    #[test]
    fn video_config_overrides_frames_and_size_budgets() {
        let processor = video_processor_from(json!({
            "max_frames": 4,
            "timestamp_token_per_frame": 6,
            "timestamp_token_reserve": 1000,
            "video_max_image_size": 512,
        }));
        assert_eq!(processor.params.max_frames, 4);
        assert_eq!(processor.params.timestamp_token_per_frame, 6);
        assert_eq!(processor.params.timestamp_token_reserve, 1000);
        assert_eq!(processor.params.video_max_image_size, 512);

        // A clip longer than max_frames is refused (sampling is upstream).
        assert!(process_clip(&processor, 5, (512, 512), [0, 0, 0]).is_err());

        // 600x600 exceeds the 512 video_max_image_size: scale 512/600 ->
        // int(512.0)//32*32 = 512; the configured budget leaves room.
        let out = process_clip(&processor, 4, (600, 600), [5, 6, 7]).unwrap();
        assert_eq!(out.feature.shape, [4 * 32 * 32, 768]);
        assert_eq!(i64s(aux(&out, "video_grid_thw")), [4, 32, 32]);
    }

    #[test]
    fn video_rejects_empty_clips_and_short_buffers() {
        let processor = HyV4VLVideoProcessor::default();
        assert!(processor.process(&[], (512, 512), &[], 2.0).is_err());
        let rgb = solid(512, 512, [0, 0, 0]).repeat(2);
        assert!(processor.process(&rgb[1..], (512, 512), &[0, 1], 2.0).is_err());
    }

    #[test]
    fn resolve_rejects_zero_geometry_and_mistyped_fields() {
        for config in [
            json!({"patch_size": 0}),
            json!({"temporal_patch_size": 0}),
            json!({"max_frames": "many"}),
            json!({"image_mean": [0.5, 0.5]}),
        ] {
            assert!(
                HyV4VisionParams::video().resolve(Some(&config), None).is_err(),
                "{config}"
            );
        }
    }
}
