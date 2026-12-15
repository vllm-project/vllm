// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The engine kwargs one processed media item becomes: each family's kwarg
//! names, field layouts, `keep_on_cpu` flags and wire dtypes, as the model's
//! `_get_mm_fields_config` declares them, plus the count kwargs it reads.

use std::sync::Arc;

use dynamo_multimodal::models::glm5_next::{Glm5NextVideoBudget, Glm5NextVideoFit};
use dynamo_multimodal::models::muse_spark::MuseSparkAudioSpec;
use dynamo_multimodal::processor::{Geometry, Modality, ProcessedItem, Tensor, TensorData};
use dynamo_multimodal::registry::ProcessorSpec;
use dynamo_multimodal::video::VideoOptions;
use dynamo_multimodal::video::sample::{RequestFps, plan_frames};
use half::{bf16, f16};
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmField, MmFieldElem, MmFlatField, MmKwargValue, MmKwargsItem, MmSharedField,
    MmSlice, SliceSpec,
};
use vllm_engine_core_client::protocol::tensor::WireTensor;

use super::video::{self, FrameSampler};
use crate::error::{Error, Result, multimodal};

/// The items one `process_items` call returned for one modality, and the
/// dtype its float kwargs take.
pub(crate) struct Batch {
    pub items: Vec<ProcessedItem>,
    pub dtype: ModelDtype,
}

/// The engine kwargs of `batch.items[index]`, which take the item's float
/// data.
pub(crate) type ItemKwargs = Arc<dyn Fn(&mut Batch, usize) -> Result<MmKwargsItem> + Send + Sync>;

/// How this frontend serves a family dmm resolves.
pub(super) struct DmmRow {
    pub kwargs: ItemKwargs,
    /// The template placeholder token id of each modality it takes (image,
    /// video, audio).
    pub placeholders: [Option<i32>; 3],
    /// The layout reads image `k` as the id `-k`, where vLLM writes the image
    /// placeholder id.
    pub tags_images: bool,
    /// The sample rate the processor takes audio at.
    pub audio_rate: Option<u32>,
    /// The processor takes an image's alpha channel, so transparent pixels
    /// are not composited over white.
    pub keeps_alpha: bool,
    /// How the family picks a video's frames, when this frontend serves its
    /// video.
    pub video_frames: Option<FrameSampler>,
}

/// The image placeholder vLLM's Inkling renderer writes; the checkpoint config
/// leaves `image_token_id` unset.
const INKLING_IMAGE_TOKEN_ID: i32 = 200_054;

/// The rate a request without `fps` samples Qwen3-VL video at: the reference
/// video processor's default.
const QWEN3_VL_VIDEO_FPS: f64 = 2.0;

/// The row of a family dmm serves; `None` for a family this frontend does not
/// serve. `sampling_rate` is the checkpoint's audio feature extractor rate.
pub(super) fn dmm_family(spec: &mut ProcessorSpec, sampling_rate: Option<u32>) -> Option<DmmRow> {
    let ids = spec.model_facts().ok()?.token_ids;
    let image_only = [Some(ids.image), None, None];
    let mut video_frames = None;
    let (kwargs, placeholders): (ItemKwargs, _) = match spec {
        ProcessorSpec::QwenVl(spec) => {
            let video = spec.video.as_ref().map(|video| video.video_token_id);
            if video.is_some() {
                video_frames = Some(Arc::new(|total, fps, _, requested: &VideoOptions| {
                    let requested = video::fps_only(requested)?;
                    video::even_rounded(total, fps, requested.unwrap_or(QWEN3_VL_VIDEO_FPS))
                }) as FrameSampler);
            }
            (Arc::new(grid_thw), [Some(ids.image), video, None])
        }
        ProcessorSpec::Glm5NextImage(glm) => {
            // vLLM's GLM video reference is the transformers processor.
            if let Some(video) = &mut glm.planner.video {
                video.fit = Glm5NextVideoFit::Pad;
                video.budget = Glm5NextVideoBudget::PerVideo;
            }
            let rule = spec.frame_rule().ok().flatten();
            if let Some(rule) = rule {
                video_frames = Some(Arc::new(
                    move |total, fps, duration, requested: &VideoOptions| {
                        video::fps_only(requested)?;
                        let rule = rule.limit(requested, RequestFps::Replace)?;
                        plan_frames(&rule, total, fps, Some(duration))
                    },
                ) as FrameSampler);
            }
            (
                Arc::new(grid_thw),
                [Some(ids.image), rule.and(ids.video), None],
            )
        }
        ProcessorSpec::KimiK25(_) => (Arc::new(|b, i| moonvit(b, i, "grid_thws")), image_only),
        ProcessorSpec::KimiK3(_) => (Arc::new(|b, i| moonvit(b, i, "image_grid_thw")), image_only),
        ProcessorSpec::DeepseekV41(spec) => {
            let ratio = i64::from(spec.geometry.vision_downsample_ratio);
            (Arc::new(move |b, i| deepseek_v41(b, i, ratio)), image_only)
        }
        ProcessorSpec::Gemma4(_) => (Arc::new(gemma4), image_only),
        ProcessorSpec::Llama4(spec) => (Arc::new(llama4), [Some(spec.image_id), None, None]),
        ProcessorSpec::Llava(_) => (Arc::new(llava), image_only),
        ProcessorSpec::LlavaNext(_) => (Arc::new(llava_next), image_only),
        ProcessorSpec::Phi3V(_) => (Arc::new(phi3_v), image_only),
        ProcessorSpec::Step3Vl(_) => (Arc::new(step3_vl), image_only),
        ProcessorSpec::MuseSpark(_) => (Arc::new(muse_spark), image_only),
        ProcessorSpec::Inkling(spec) => {
            spec.image_token_id = INKLING_IMAGE_TOKEN_ID;
            (
                Arc::new(inkling),
                [Some(INKLING_IMAGE_TOKEN_ID), None, None],
            )
        }
        ProcessorSpec::MuseSparkOmni(spec) => {
            if let Some(video) = spec.video.clone() {
                video_frames = Some(Arc::new(move |total, fps, _, requested: &VideoOptions| {
                    let mut video = video.clone();
                    // vLLM's Muse Spark processor keeps its default rate for fps <= 0.
                    if let Some(rate) = video::fps_only(requested)?.filter(|&rate| rate > 0.0) {
                        video.sampling_fps = Some(rate);
                    }
                    video.frame_indices(total, fps)
                }) as FrameSampler);
            }
            (
                Arc::new(muse_spark),
                [
                    Some(ids.image),
                    ids.video,
                    spec.audio.as_ref().map(|audio| audio.audio_token_id),
                ],
            )
        }
        _ => return None,
    };
    Some(DmmRow {
        kwargs,
        placeholders,
        tags_images: matches!(spec, ProcessorSpec::Phi3V(_)),
        audio_rate: matches!(spec, ProcessorSpec::MuseSparkOmni(_))
            .then(|| sampling_rate.unwrap_or(MuseSparkAudioSpec::SAMPLE_RATE)),
        keeps_alpha: matches!(spec, ProcessorSpec::KimiK3(_)),
        video_frames,
    })
}

/// Qwen-VL and GLM images and video: flat patches sized by their grid.
fn grid_thw(batch: &mut Batch, index: usize) -> Result<MmKwargsItem> {
    let item = &mut batch.items[index];
    let (grid, patches, pixels) = match item.modality {
        Modality::Video => ("video_grid_thw", "patches_per_video", "pixel_values_videos"),
        _ => ("image_grid_thw", "patches_per_image", "pixel_values"),
    };
    Ok(Kwargs::default()
        .batched(grid, true, int(aux(item, grid)?)?)
        .batched(patches, false, scalar(rows(&item.feature)))
        .flat(pixels, false, float(&mut item.feature, batch.dtype)?)
        .0)
}

/// Kimi images: MoonViT patches and their grid, `grid` in dmm's naming.
fn moonvit(batch: &mut Batch, index: usize, grid: &str) -> Result<MmKwargsItem> {
    let item = &mut batch.items[index];
    Ok(Kwargs::default()
        .batched("grid_thws", true, int(aux(item, grid)?)?)
        .batched("patches_per_image", false, scalar(rows(&item.feature)))
        .flat(
            "pixel_values",
            false,
            float(&mut item.feature, batch.dtype)?,
        )
        .0)
}

/// DeepSeek-V4.1 images: patches, the ViT and LLM grids, and the role of each
/// span position (start, image, row end, end).
fn deepseek_v41(batch: &mut Batch, index: usize, ratio: i64) -> Result<MmKwargsItem> {
    let item = &mut batch.items[index];
    let (vit_h, vit_w) = (
        int_scalar(aux(item, "n_vit_h")?)?,
        int_scalar(aux(item, "n_vit_w")?)?,
    );
    let (llm_h, llm_w) = ((vit_h + ratio - 1) / ratio, (vit_w + ratio - 1) / ratio);
    let mut types = vec![0];
    for _ in 0..llm_h {
        types.extend(std::iter::repeat_n(1, llm_w as usize));
        types.push(2);
    }
    types.push(3);
    let types_len = types.len();
    Ok(Kwargs::default()
        .batched("llm_grid", true, ints(vec![llm_h, llm_w])?)
        .flat("patches", false, float(&mut item.feature, batch.dtype)?)
        .batched("patches_per_image", false, scalar(rows(&item.feature)))
        .flat("types", true, ints(types)?)
        .batched("types_per_image", false, scalar(types_len))
        .batched("vit_grid", true, ints(vec![vit_h, vit_w])?)
        .0)
}

fn gemma4(batch: &mut Batch, index: usize) -> Result<MmKwargsItem> {
    let item = &mut batch.items[index];
    Ok(Kwargs::default()
        .batched(
            "pixel_position_ids",
            false,
            unbatch(int(aux(item, "image_position_ids")?)?),
        )
        .batched(
            "pixel_values",
            false,
            unbatch(float(&mut item.feature, batch.dtype)?),
        )
        .0)
}

/// Llama 4 images: flat tiles and the tile grid, rows by columns.
fn llama4(batch: &mut Batch, index: usize) -> Result<MmKwargsItem> {
    let item = &mut batch.items[index];
    let Some(Geometry::Grid([_, rows_, cols])) = item.geometry else {
        return Err(multimodal!("llama4 item has no tile grid"));
    };
    Ok(Kwargs::default()
        .batched(
            "aspect_ratios",
            false,
            ints(vec![rows_.into(), cols.into()])?,
        )
        .batched("patches_per_image", false, scalar(rows(&item.feature)))
        .flat(
            "pixel_values",
            false,
            float(&mut item.feature, batch.dtype)?,
        )
        .0)
}

fn llava(batch: &mut Batch, index: usize) -> Result<MmKwargsItem> {
    let item = &mut batch.items[index];
    Ok(Kwargs::default()
        .batched(
            "pixel_values",
            false,
            unbatch(float(&mut item.feature, batch.dtype)?),
        )
        .0)
}

/// LLaVA-NeXT images: the HF processor pads each image's tiles to the
/// batch's most (`do_pad`), and the model drops the padding by `image_sizes`.
fn llava_next(batch: &mut Batch, index: usize) -> Result<MmKwargsItem> {
    let tiles = batch.items.iter().map(|item| rows(&item.feature)).max().unwrap_or(0);
    let item = &mut batch.items[index];
    Ok(Kwargs::default()
        .batched(
            "image_sizes",
            false,
            unbatch(int(aux(item, "image_sizes")?)?),
        )
        .batched(
            "pixel_values",
            false,
            pad_rows(float(&mut item.feature, batch.dtype)?, tiles),
        )
        .0)
}

/// Phi-3-Vision images: `num_img_tokens` lists every image of the batch.
fn phi3_v(batch: &mut Batch, index: usize) -> Result<MmKwargsItem> {
    let counts = (batch.items.iter())
        .map(|item| MmKwargValue::Int(item.feature_token_count as i64))
        .collect();
    let batch_size = batch.items.len();
    let item = &mut batch.items[index];
    Ok(Kwargs::default()
        .batched(
            "image_sizes",
            false,
            unbatch(int(aux(item, "image_sizes")?)?),
        )
        .shared(
            "num_img_tokens",
            false,
            batch_size,
            MmKwargValue::List(counts),
        )
        .batched(
            "pixel_values",
            false,
            float(&mut item.feature, batch.dtype)?,
        )
        .0)
}

/// Inkling images: flat patches and the patch count of each image.
fn inkling(batch: &mut Batch, index: usize) -> Result<MmKwargsItem> {
    let item = &mut batch.items[index];
    Ok(Kwargs::default()
        .batched("num_patches", true, scalar(rows(&item.feature)))
        .flat(
            "pixel_values",
            false,
            float(&mut item.feature, batch.dtype)?,
        )
        .0)
}

/// Muse Spark: each item's pixels or samples flattened, with their counts.
fn muse_spark(batch: &mut Batch, index: usize) -> Result<MmKwargsItem> {
    let item = &mut batch.items[index];
    let numel = item.feature.shape.iter().product::<usize>();
    let mut flat = float(&mut item.feature, batch.dtype)?;
    flat.shape = vec![numel];
    let kwargs = match item.modality {
        Modality::Audio => Kwargs::default()
            .batched("audio_sample_counts", true, scalar(numel))
            .batched("audio_token_counts", true, scalar(item.feature_token_count))
            .flat("input_features", false, flat),
        Modality::Video => {
            let [frames, _, height, width] = item.feature.shape[..] else {
                return Err(multimodal!("muse_spark video is not TCHW"));
            };
            Kwargs::default()
                .batched("video_frame_counts", true, scalar(frames))
                .batched("video_patch_counts", true, scalar(item.feature_token_count))
                .batched(
                    "video_target_hw",
                    true,
                    ints(vec![height as i64, width as i64])?,
                )
                .flat("videos", false, flat)
        }
        _ => {
            let [_, height, width] = item.feature.shape[..] else {
                return Err(multimodal!("muse_spark image is not CHW"));
            };
            Kwargs::default()
                .batched("image_patch_counts", true, scalar(item.feature_token_count))
                .batched("image_pixel_counts", true, scalar(numel))
                .batched(
                    "image_target_hw",
                    true,
                    ints(vec![height as i64, width as i64])?,
                )
                .flat("images", false, flat)
        }
    };
    Ok(kwargs.0)
}

/// Step3-VL images: the global view, then each crop with its newline flag.
pub(super) fn step3_vl(batch: &mut Batch, index: usize) -> Result<MmKwargsItem> {
    let item = &mut batch.items[index];
    let TensorData::I64(newlines) = &aux(item, "patch_newline_mask")?.data else {
        return Err(multimodal!("expected an int64 tensor"));
    };
    let newlines = newlines.iter().map(|&newline| newline as u32).collect::<Vec<_>>();
    let newlines =
        WireTensor::from_u32(vec![newlines.len()], newlines).map_err(Error::Multimodal)?;
    Ok(Kwargs::default()
        .batched(
            "num_patches",
            false,
            unbatch(int(aux(item, "num_patches")?)?),
        )
        .flat("patch_newline_mask", false, newlines)
        .flat(
            "patch_pixel_values",
            false,
            float(aux(item, "patch_pixel_values")?, batch.dtype)?,
        )
        .batched(
            "pixel_values",
            false,
            unbatch(float(&mut item.feature, batch.dtype)?),
        )
        .0)
}

/// HY4-VL images and video: flat patches, their grid and row count, and a
/// video's timestamps, one per merged frame.
pub(super) fn hy_v4_vl(batch: &mut Batch, index: usize) -> Result<MmKwargsItem> {
    let item = &mut batch.items[index];
    let patches = scalar(rows(&item.feature));
    let kwargs = match item.modality {
        Modality::Video => {
            let timestamps = aux(item, "video_timestamps")?;
            let count = rows(timestamps);
            let timestamps = float(timestamps, ModelDtype::Float32)?;
            Kwargs::default()
                .flat(
                    "pixel_values_videos",
                    false,
                    float(&mut item.feature, batch.dtype)?,
                )
                .batched("video_grid_thw", true, int(aux(item, "video_grid_thw")?)?)
                .batched("video_patch_counts", true, patches)
                .batched("video_timestamp_counts", true, scalar(count))
                .flat("video_timestamps", true, timestamps)
        }
        _ => Kwargs::default()
            .batched("image_grid_thw", true, int(aux(item, "image_grid_thw")?)?)
            .batched("image_patch_counts", true, patches)
            .flat(
                "pixel_values",
                false,
                float(&mut item.feature, batch.dtype)?,
            ),
    };
    Ok(kwargs.0)
}

/// Inkling-2 images: flat 40-pixel patches and their grid.
pub(super) fn inkling2(batch: &mut Batch, index: usize) -> Result<MmKwargsItem> {
    let item = &mut batch.items[index];
    Ok(Kwargs::default()
        .batched("vision_grid_thw", true, int(aux(item, "vision_grid_thw")?)?)
        .flat(
            "vision_pixels",
            false,
            float(&mut item.feature, batch.dtype)?,
        )
        .0)
}

#[derive(Default)]
pub(crate) struct Kwargs(pub MmKwargsItem);

impl Kwargs {
    fn insert(mut self, key: &str, value: MmKwargValue, field: MmField) -> Self {
        let elem = MmFieldElem {
            data: Some(value),
            field,
        };
        self.0.insert(key.to_owned(), elem);
        self
    }

    /// One value per item, batched along a new first axis.
    pub fn batched(self, key: &str, keep_on_cpu: bool, tensor: WireTensor) -> Self {
        let field = MmField::Batched(MmBatchedField { keep_on_cpu });
        self.insert(key, MmKwargValue::Tensor(tensor), field)
    }

    /// A tensor the engine concatenates with other items' along axis 0.
    pub fn flat(self, key: &str, keep_on_cpu: bool, tensor: WireTensor) -> Self {
        let field = MmField::Flat(MmFlatField {
            slices: vec![MmSlice::Slice(SliceSpec {
                start: Some(0),
                stop: tensor.shape.first().map(|&len| len as isize),
                step: None,
            })],
            dim: 0,
            keep_on_cpu,
        });
        self.insert(key, MmKwargValue::Tensor(tensor), field)
    }

    /// A value every item of a batch of `batch_size` shares.
    pub fn shared(
        self,
        key: &str,
        keep_on_cpu: bool,
        batch_size: usize,
        value: MmKwargValue,
    ) -> Self {
        let field = MmField::Shared(MmSharedField {
            batch_size,
            keep_on_cpu,
        });
        self.insert(key, value, field)
    }
}

pub(crate) fn aux<'a>(item: &'a mut ProcessedItem, name: &str) -> Result<&'a mut Tensor> {
    (item.aux.iter_mut().find(|(key, _)| key == name).map(|(_, tensor)| tensor))
        .ok_or_else(|| multimodal!("processed item has no `{name}` tensor"))
}

/// A float tensor in the wire dtype `dtype`. Its data moves out; its shape
/// stays for kwargs that read the whole batch.
pub(crate) fn float(tensor: &mut Tensor, dtype: ModelDtype) -> Result<WireTensor> {
    let shape = tensor.shape.clone();
    let values = match (
        std::mem::replace(&mut tensor.data, TensorData::F32(Vec::new())),
        dtype,
    ) {
        (TensorData::Bf16(bits), ModelDtype::BFloat16) => {
            let values = bits.into_iter().map(bf16::from_bits).collect();
            return WireTensor::from_bf16(shape, values).map_err(Error::Multimodal);
        }
        (TensorData::Bf16(bits), _) => {
            (bits.into_iter()).map(|bits| bf16::from_bits(bits).to_f32()).collect()
        }
        (TensorData::F32(values), _) => values,
        _ => return Err(multimodal!("expected a float tensor")),
    };
    match dtype {
        ModelDtype::Float32 => WireTensor::from_f32(shape, values),
        ModelDtype::Float16 => {
            WireTensor::from_f16(shape, values.into_iter().map(f16::from_f32).collect())
        }
        ModelDtype::BFloat16 => {
            WireTensor::from_bf16(shape, values.into_iter().map(bf16::from_f32).collect())
        }
    }
    .map_err(Error::Multimodal)
}

pub(crate) fn int(tensor: &Tensor) -> Result<WireTensor> {
    let TensorData::I64(values) = &tensor.data else {
        return Err(multimodal!("expected an int64 tensor"));
    };
    WireTensor::from_i64(tensor.shape.clone(), values.clone()).map_err(Error::Multimodal)
}

fn int_scalar(tensor: &Tensor) -> Result<i64> {
    match &tensor.data {
        TensorData::I64(values) if values.len() == 1 => Ok(values[0]),
        _ => Err(multimodal!("expected an int64 scalar")),
    }
}

pub(crate) fn ints(values: Vec<i64>) -> Result<WireTensor> {
    WireTensor::from_i64(vec![values.len()], values).map_err(Error::Multimodal)
}

pub(crate) fn scalar(value: usize) -> WireTensor {
    WireTensor::from_i64(Vec::new(), vec![value as i64]).expect("one element")
}

pub(crate) fn rows(tensor: &Tensor) -> usize {
    tensor.shape.first().copied().unwrap_or(1)
}

/// Drop a leading axis of length 1: a batch of one item.
pub(crate) fn unbatch(mut tensor: WireTensor) -> WireTensor {
    if tensor.shape.first() == Some(&1) {
        tensor.shape.remove(0);
    }
    tensor
}

/// Zero-pad the first axis to `len`.
fn pad_rows(tensor: WireTensor, len: usize) -> WireTensor {
    let Some(&rows) = tensor.shape.first() else {
        return tensor;
    };
    if rows >= len {
        return tensor;
    }
    let bytes = tensor.data.as_raw_view().expect("an inline tensor");
    let mut padded = bytes.to_vec();
    padded.resize(bytes.len() / rows * len, 0);
    let mut shape = tensor.shape.clone();
    shape[0] = len;
    WireTensor::from_raw(tensor.dtype, shape, padded)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn video_item(rows: usize, aux: Vec<(&str, TensorData)>) -> ProcessedItem {
        ProcessedItem {
            modality: Modality::Video,
            feature_token_count: rows,
            feature: Tensor {
                shape: vec![rows, 4],
                data: TensorData::F32(vec![0.0; rows * 4]),
            },
            aux: (aux.into_iter())
                .map(|(name, data)| {
                    let shape = vec![match &data {
                        TensorData::F32(values) => values.len(),
                        TensorData::I64(values) => values.len(),
                        _ => unreachable!(),
                    }];
                    (name.to_owned(), Tensor { shape, data })
                })
                .collect(),
            geometry: None,
        }
    }

    /// Each kwarg's field, `keep_on_cpu` flag, dtype and shape.
    fn layouts(kwargs: ItemKwargs, item: ProcessedItem) -> Vec<String> {
        let mut batch = Batch {
            items: vec![item],
            dtype: ModelDtype::Float32,
        };
        let item = kwargs(&mut batch, 0).unwrap();
        (item.iter())
            .map(|(key, elem)| {
                let (field, keep_on_cpu) = match &elem.field {
                    MmField::Batched(field) => ("batched", field.keep_on_cpu),
                    MmField::Flat(field) => ("flat", field.keep_on_cpu),
                    MmField::Shared(field) => ("shared", field.keep_on_cpu),
                };
                let Some(MmKwargValue::Tensor(tensor)) = &elem.data else {
                    unreachable!()
                };
                let (dtype, shape) = (tensor.dtype.as_str(), &tensor.shape);
                format!("{key}: {field} keep_on_cpu={keep_on_cpu} {dtype} {shape:?}")
            })
            .collect()
    }

    #[test]
    fn qwen3_vl_video_names_primary_tensor_and_layouts() {
        let item = video_item(6, vec![("video_grid_thw", TensorData::I64(vec![1, 2, 3]))]);
        expect_test::expect![[r#"
            [
                "patches_per_video: batched keep_on_cpu=false int64 []",
                "pixel_values_videos: flat keep_on_cpu=false float32 [6, 4]",
                "video_grid_thw: batched keep_on_cpu=true int64 [3]",
            ]
        "#]]
        .assert_debug_eq(&layouts(Arc::new(grid_thw), item));
    }

    #[test]
    fn hy_v4_vl_video_ships_timestamps_flat_and_counts_on_cpu() {
        let item = video_item(
            8,
            vec![
                ("video_grid_thw", TensorData::I64(vec![2, 2, 2])),
                ("video_timestamps", TensorData::F32(vec![0.0, 0.5])),
            ],
        );
        expect_test::expect![[r#"
            [
                "pixel_values_videos: flat keep_on_cpu=false float32 [8, 4]",
                "video_grid_thw: batched keep_on_cpu=true int64 [3]",
                "video_patch_counts: batched keep_on_cpu=true int64 []",
                "video_timestamp_counts: batched keep_on_cpu=true int64 []",
                "video_timestamps: flat keep_on_cpu=true float32 [2]",
            ]
        "#]]
        .assert_debug_eq(&layouts(Arc::new(hy_v4_vl), item));
    }

    #[test]
    fn float_converts_to_the_model_dtype_and_keeps_the_shape() {
        let mut tensor = Tensor {
            shape: vec![2],
            data: TensorData::F32(vec![1.0, -2.5]),
        };
        let wire = float(&mut tensor, ModelDtype::Float16).unwrap();
        let bytes = wire.data.as_raw_view().unwrap().to_vec();
        expect_test::expect![[r#"
            (
                "float16",
                [
                    2,
                ],
                [
                    0,
                    60,
                    0,
                    193,
                ],
            )
        "#]]
        .assert_debug_eq(&(wire.dtype.as_str(), wire.shape, bytes));
        assert_eq!(tensor.shape, [2]);
    }
}
