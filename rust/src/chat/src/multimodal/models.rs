// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Multimodal families this repository implements behind dmm's
//! `MmFamilyProcessor`, for checkpoints dmm does not serve, and vLLM's own
//! per-model serving defaults.
//!
//! A family lives in `models/<family>.rs` as a processor type with
//! `from_checkpoint` and joins the registry through a [`LocalFamily`] row in
//! [`register_builtin`]. Once dmm serves a family, delete its module and row.

use std::sync::Arc;

use dynamo_multimodal::processor::MmFamilyProcessor;
use serde_json::Value;
use vllm_engine_core_client::protocol::multimodal::MmKwargsItem;

use super::kwargs::{self, Batch};
use super::video::{self, FrameSampler};
use super::{MmModality, MultimodalRegistry};
use crate::error::Result;

mod hy_v4_vl;
mod inkling2;
mod step3_vl;

/// The checkpoint files a local family resolves its processor from, with
/// `--mm-processor-kwargs` merged into the processor configs.
pub(crate) struct Checkpoint<'a> {
    pub model_type: &'a str,
    /// `config.json`.
    pub config: &'a Value,
    /// `processor_config.json` `image_processor`, else `preprocessor_config.json`.
    pub image_processor: Option<&'a Value>,
    /// `processor_config.json` `video_processor`, else
    /// `video_preprocessor_config.json`, else the image processor config.
    pub video_processor: Option<&'a Value>,
    /// Tokenizer vocabulary lookup, added tokens included.
    pub token_id: &'a dyn Fn(&str) -> Option<u32>,
    /// The token of an id, added tokens included.
    pub token: &'a dyn Fn(u32) -> Option<String>,
}

/// A local family's processor, or `Ok(None)` for a checkpoint of another family.
type Build = fn(&Checkpoint<'_>) -> dynamo_multimodal::Result<Option<LocalProcessor>>;

/// One family implemented here.
#[derive(Clone, Copy)]
pub struct LocalFamily {
    pub(crate) build: Build,
    /// The engine kwargs of one processed item, named as the model reads them.
    pub(crate) kwargs: fn(&mut Batch, usize) -> Result<MmKwargsItem>,
}

/// A local family's processor for one checkpoint.
pub(crate) struct LocalProcessor {
    pub processor: Arc<dyn MmFamilyProcessor>,
    /// The token the chat template writes for each media item, per modality
    /// (image, video, audio).
    pub placeholders: [Option<String>; 3],
    /// How the family picks a video's frames, when it takes video.
    pub video_frames: Option<FrameSampler>,
}

impl LocalProcessor {
    /// A family that takes images only, each written as `placeholder`.
    fn image(processor: impl MmFamilyProcessor + 'static, placeholder: &str) -> Self {
        Self {
            processor: Arc::new(processor),
            placeholders: [Some(placeholder.to_owned()), None, None],
            video_frames: None,
        }
    }
}

/// Register the local families and default item limits.
pub(crate) fn register_builtin(registry: &mut MultimodalRegistry) {
    registry.register_local(LocalFamily {
        build: |ckpt| {
            let processor = step3_vl::Step3VLProcessor::from_checkpoint(ckpt)?;
            Ok(processor.map(|processor| LocalProcessor::image(processor, "<im_patch>")))
        },
        kwargs: kwargs::step3_vl,
    });
    registry.register_local(LocalFamily {
        build: |ckpt| {
            let processor = inkling2::Inkling2Processor::from_checkpoint(ckpt)?;
            Ok(processor.map(|processor| LocalProcessor::image(processor, "<|content_image|>")))
        },
        kwargs: kwargs::inkling2,
    });
    registry.register_local(LocalFamily {
        build: |ckpt| {
            let Some(processor) = hy_v4_vl::HyV4VLProcessor::from_checkpoint(ckpt)? else {
                return Ok(None);
            };
            let processor = Arc::new(processor);
            let sampler = Arc::clone(&processor);
            Ok(Some(LocalProcessor {
                placeholders: processor.markers(ckpt.token),
                video_frames: Some(Arc::new(move |total, fps, _, requested| {
                    sampler.frame_indices(total, fps, video::fps_only(requested)?)
                })),
                processor,
            }))
        },
        kwargs: kwargs::hy_v4_vl,
    });
    // The video limit of Python's `Qwen3VLProcessingInfo`, for the model types
    // it serves.
    for model_type in [
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
        "qwen4_moe",
    ] {
        registry.set_default_item_limit(model_type, MmModality::Video, 32);
    }
}
