// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The engine kwargs one processed media item becomes: each family's kwarg
//! names, field layouts, `keep_on_cpu` flags and wire dtypes, as the model's
//! `_get_mm_fields_config` declares them, plus the count kwargs it reads.

use std::sync::Arc;

use dynamo_multimodal::engine_fields::{FieldLayout, FieldNames, rename};
use dynamo_multimodal::models::muse_spark::MuseSparkAudioSpec;
use dynamo_multimodal::processor::{
    MmFamilyProcessor, Modality, ProcessedItem, Tensor, TensorData,
};
use dynamo_multimodal::registry::{Marker, ProcessorSpec};
use dynamo_multimodal::video::VideoOptions;
use dynamo_multimodal::video::sample::{RequestFps, plan_frames};
use half::{bf16, f16};
use serde_json::{Value, json};
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmField, MmFieldElem, MmFlatField, MmKwargValue, MmKwargsItem, MmSlice,
    SliceSpec,
};
use vllm_engine_core_client::protocol::tensor::WireTensor;

use super::video::{self, FrameSampler};
use crate::error::{Error, Result, bail_multimodal, multimodal};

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
    /// The placeholder token id of each modality it takes (image, video,
    /// audio). The chat template writes it between the ids of the modality's
    /// registry entry `around`.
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

/// The rate a request without `fps` samples Qwen3-VL video at: the reference
/// video processor's default.
const QWEN3_VL_VIDEO_FPS: f64 = 2.0;

/// Runtime values that a spec patch row may read.
pub(super) struct SpecContext {
    /// The context length the engine serves, when known.
    pub max_model_len: Option<u32>,
}

/// vLLM's knobs beyond the checkpoint for a checkpoint of `model_type`, as a
/// JSON merge patch on its dmm spec.
pub(super) fn dmm_spec_patch(model_type: &str, ctx: &SpecContext) -> Value {
    match model_type {
        // vLLM applies the EXIF orientation of every image (vllm/multimodal/media/image.py).
        "deepseek_v4" | "deepseek_v41" | "kimi_k25" | "kimi_k3" | "kimi_k31" | "muse_spark"
        | "qwen2_vl" | "qwen2_5_vl" | "qwen3_vl" | "qwen3_vl_moe" | "qwen3_5" | "qwen3_5_moe"
        | "qwen3_omni_moe" | "qwen4_exp" | "qwen4_moe" => json!({"exif_transpose": true}),
        // vLLM's GLM video reference is the transformers processor.
        "glm5_next" => json!({"video": {"fit": "pad", "budget": "per_video"}}),
        // The image placeholder vLLM's Inkling renderer writes; the checkpoint config
        // leaves `image_token_id` unset.
        "inkling_mm_model" => json!({"image_token_id": 200_054, "exif_transpose": true}),
        // vLLM's Step3-VL window rule: `long < 728` (the remote code has `long <= 728`).
        "step3_vl" | "step3p7" | "step5_vl" | "step_robotics" => json!({"sizing": "vllm"}),
        // vLLM runs the Nano Omni processor for Super VL: strict request budget, vLLM video rules.
        "nemotron_h_omni" => with_context_length(
            json!({
                "exif_transpose": true,
                "request_budget": "strict",
                "video": {
                    "pruned_tokens": "first_group",
                    "missing_fps": "refuse",
                    "prompt": "inline_replacement",
                },
            }),
            ctx,
        ),
        // vLLM budgets Nano Omni images by the served max_model_len
        // (vllm/model_executor/models/nano_nemotron_vl.py).
        "NemotronH_Nano_Omni_Reasoning_V3" => {
            with_context_length(json!({"exif_transpose": true}), ctx)
        }
        _ => Value::Null,
    }
}

/// `patch` with the served context length, when known. A null would delete the
/// spec's required `max_model_len`.
fn with_context_length(mut patch: Value, ctx: &SpecContext) -> Value {
    if let Some(len) = ctx.max_model_len {
        patch["max_model_len"] = len.into();
    }
    patch
}

/// The engine fields vLLM reads for a checkpoint of `model_type`, when it
/// reads fewer than dmm makes; an empty map keeps every field.
pub(super) fn dmm_field_names(model_type: &str) -> FieldNames {
    let kept: &[&str] = match model_type {
        // vLLM's Inkling 2 reads no `vision_original_thw` (vllm/models/inkling2/processing.py).
        "inkling2" | "inkling2_loop" => &["vision_grid_thw", "vision_pixels"],
        // vLLM's HY4-VL reads no patch or timestamp counts
        // (vllm/models/hy_v4/common/mm_preprocess.py).
        "hy_v4_vl" | "hy_v4_flash_vl" | "hy_v4_flash" => &[
            "image_grid_thw",
            "pixel_values",
            "pixel_values_videos",
            "video_grid_thw",
            "video_timestamps",
        ],
        _ => &[],
    };
    (kept.iter()).map(|name| (name.to_string(), vec![name.to_string()])).collect()
}

/// The row of a family dmm serves; `None` for a family this frontend does not
/// serve. `sampling_rate` is the checkpoint's audio feature extractor rate.
pub(super) fn dmm_family(spec: &ProcessorSpec, sampling_rate: Option<u32>) -> Option<DmmRow> {
    let ids = spec.model_facts().ok()?.token_ids;
    // The id the chat template writes per item, which can differ from the
    // feature id `ids.image`.
    let marker = |modality| match spec.entry(modality).ok()?.marker {
        Marker::Id(id) | Marker::Ordinal(id) => Some(id),
        _ => None,
    };
    let mut video_frames = None;
    let placeholders = match spec {
        ProcessorSpec::QwenVl(spec) => {
            let video = spec.video.as_ref().map(|video| video.video_token_id);
            if video.is_some() {
                video_frames = Some(Arc::new(|total, fps, _, requested: &VideoOptions| {
                    let requested = video::fps_only(requested)?;
                    video::even_rounded(total, fps, requested.unwrap_or(QWEN3_VL_VIDEO_FPS))
                }) as FrameSampler);
            }
            [Some(ids.image), video, None]
        }
        ProcessorSpec::Glm5NextImage(_) | ProcessorSpec::HyV4Vl(_) => {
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
            [Some(ids.image), rule.and(ids.video), None]
        }
        ProcessorSpec::KimiK25(_)
        | ProcessorSpec::KimiK3(_)
        | ProcessorSpec::DeepseekV41(_)
        | ProcessorSpec::Gemma4(_)
        | ProcessorSpec::Llava(_)
        | ProcessorSpec::LlavaNext(_)
        | ProcessorSpec::Phi3V(_)
        | ProcessorSpec::Step3Vl(_)
        | ProcessorSpec::NemotronVl(_)
        | ProcessorSpec::MuseSpark(_)
        | ProcessorSpec::Inkling(_)
        | ProcessorSpec::Inkling2(_)
        | ProcessorSpec::Llama4(_) => [marker(Modality::Image), None, None],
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
            [
                Some(ids.image),
                ids.video,
                spec.audio.as_ref().map(|audio| audio.audio_token_id),
            ]
        }
        _ => return None,
    };
    Some(DmmRow {
        placeholders,
        tags_images: matches!(spec, ProcessorSpec::Phi3V(_)),
        audio_rate: matches!(spec, ProcessorSpec::MuseSparkOmni(_))
            .then(|| sampling_rate.unwrap_or(MuseSparkAudioSpec::SAMPLE_RATE)),
        keeps_alpha: matches!(spec, ProcessorSpec::KimiK3(_) | ProcessorSpec::Inkling2(_)),
        video_frames,
    })
}

/// The kwargs of dmm's engine fields of `batch.items[index]`, under `names`.
pub(super) fn engine_fields(
    processor: Arc<dyn MmFamilyProcessor>,
    names: FieldNames,
) -> ItemKwargs {
    Arc::new(move |batch, index| {
        let item = &mut batch.items[index];
        let feature = Tensor {
            shape: item.feature.shape.clone(),
            data: TensorData::F32(Vec::new()),
        };
        let item = ProcessedItem {
            modality: item.modality,
            feature_token_count: item.feature_token_count,
            feature: std::mem::replace(&mut item.feature, feature),
            aux: std::mem::take(&mut item.aux),
            geometry: item.geometry.take(),
        };
        let mut kwargs = Kwargs::default();
        for mut field in rename(processor.engine_fields(item)?, &names)? {
            if field.layout == FieldLayout::List {
                let batched = MmField::Batched(MmBatchedField {
                    keep_on_cpu: field.keep_on_cpu,
                });
                kwargs = kwargs.insert(&field.name, plain_ints(&field.value)?, batched);
                continue;
            }
            let value = match field.value.data {
                TensorData::I64(_) => int(&field.value)?,
                _ => float(&mut field.value, batch.dtype)?,
            };
            kwargs = match field.layout {
                FieldLayout::Batched => kwargs.batched(&field.name, field.keep_on_cpu, value),
                FieldLayout::Flat => kwargs.flat(&field.name, field.keep_on_cpu, value),
                _ => bail_multimodal!("engine field `{}` has no vLLM field layout", field.name),
            };
        }
        Ok(kwargs.0)
    })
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

/// An int tensor as plain ints: a scalar is an int, a vector a list of ints.
fn plain_ints(tensor: &Tensor) -> Result<MmKwargValue> {
    match (&tensor.shape[..], &tensor.data) {
        ([], TensorData::I64(values)) if values.len() == 1 => Ok(MmKwargValue::Int(values[0])),
        ([_], TensorData::I64(values)) => Ok(MmKwargValue::List(
            values.iter().copied().map(MmKwargValue::Int).collect(),
        )),
        _ => Err(multimodal!("a list field is an int64 scalar or vector")),
    }
}

#[cfg(test)]
mod tests {
    use dynamo_multimodal::models::nemotron_vl::{NemotronVlProcessor, NemotronVlSpec};

    use super::*;

    /// A Nemotron VL image spec at a 16384-token context.
    fn nemotron_spec() -> NemotronVlSpec {
        serde_json::from_value(json!({
            "image_token_id": 18,
            "image_start_token_id": 19,
            "image_end_token_id": 20,
            "patch_size": 16,
            "downsample_factor": 2,
            "min_num_patches": 1024,
            "max_num_patches": 13312,
            "max_model_len": 16384,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "request_budget": "strict",
        }))
        .unwrap()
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
                let value = match elem.data.as_ref().unwrap() {
                    MmKwargValue::Tensor(tensor) => {
                        format!("{} {:?}", tensor.dtype.as_str(), tensor.shape)
                    }
                    value => format!("{value:?}"),
                };
                format!("{key}: {field} keep_on_cpu={keep_on_cpu} {value}")
            })
            .collect()
    }

    #[test]
    fn list_fields_ship_plain_ints() {
        let processor = Arc::new(NemotronVlProcessor::new(nemotron_spec()).unwrap());
        let item = ProcessedItem {
            modality: Modality::Image,
            feature_token_count: 256,
            feature: Tensor {
                shape: vec![4, 768],
                data: TensorData::F32(vec![0.0; 4 * 768]),
            },
            aux: vec![(
                "imgs_sizes".to_owned(),
                Tensor {
                    shape: vec![2],
                    data: TensorData::I64(vec![480, 640]),
                },
            )],
            geometry: None,
        };
        expect_test::expect![[r#"
            [
                "imgs_sizes: batched keep_on_cpu=true List([Int(480), Int(640)])",
                "num_tokens_per_image: batched keep_on_cpu=true Int(256)",
                "pixel_values_flat: flat keep_on_cpu=false float32 [4, 768]",
            ]
        "#]]
        .assert_debug_eq(&layouts(engine_fields(processor, FieldNames::new()), item));
    }

    #[test]
    fn nemotron_specs_take_the_served_context_length() {
        let served = |model_type, max_model_len| {
            let patch = dmm_spec_patch(model_type, &SpecContext { max_model_len });
            let patch = patch.as_object().cloned().unwrap_or_default();
            match ProcessorSpec::NemotronVl(nemotron_spec()).merge_patch(&patch).unwrap() {
                ProcessorSpec::NemotronVl(spec) => spec.max_model_len,
                _ => unreachable!("the patch keeps the processor"),
            }
        };
        for model_type in ["nemotron_h_omni", "NemotronH_Nano_Omni_Reasoning_V3"] {
            assert_eq!(served(model_type, Some(1024)), 1024);
            assert_eq!(served(model_type, None), 16384);
        }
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
