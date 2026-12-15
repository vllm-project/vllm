// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use vllm_engine_core_client::protocol::multimodal::MmFeatures;

/// Detail level passed by OpenAI style APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ImageDetail {
    #[default]
    Auto,
    Low,
    High,
}

/// One media item of a request, as `/generate` takes it on the wire.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MediaContentPart {
    Text {
        text: String,
    },
    ImageUrl {
        /// The URL or `data:` URL, shared with the request that carries it.
        url: Arc<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<ImageDetail>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
        /// MiniMax-M3 extension: cap the image's long side before preprocessing.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_long_side_pixel: Option<u32>,
    },
    /// An image carried as base64 text with its media type (a base64 source
    /// of the Messages API).
    ImageBase64 {
        media_type: String,
        data: Arc<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<ImageDetail>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_long_side_pixel: Option<u32>,
    },
    ImageData {
        data: Vec<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<ImageDetail>,
    },
    ImageEmbeds {
        payload: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    AudioUrl {
        /// The URL or `data:` URL, shared with the request that carries it.
        url: Arc<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    /// Audio carried as base64 text with its media type (a chat `input_audio`
    /// part).
    AudioBase64 {
        media_type: String,
        data: Arc<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    AudioData {
        data: Vec<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    VideoUrl {
        /// The URL or `data:` URL, shared with the request that carries it.
        url: Arc<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
        /// MiniMax-M3 extension: frames per second to sample at.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fps: Option<f64>,
        /// vLLM `media_io_kwargs.video.num_frames`: the frames to sample.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        num_frames: Option<u64>,
        /// MiniMax-M3 extension: cap each sampled frame's long side.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_long_side_pixel: Option<u32>,
    },
    VideoData {
        data: Vec<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
}

/// Media supplied by a frontend handler for an already-tokenized prompt.
#[derive(Debug, Default)]
pub struct MultimodalInput {
    /// Preprocessed features, whose placeholders are already expanded in the
    /// prompt; validated against storage, batching, model, and prompt
    /// constraints.
    pub preprocessed: MmFeatures,
    /// Raw media to fetch and preprocess. Their placeholders are expanded only
    /// in the prompt tokens after the last preprocessed range, which are left
    /// as they are.
    pub raw: Vec<MediaContentPart>,
}

impl MultimodalInput {
    pub fn is_empty(&self) -> bool {
        self.preprocessed.is_empty() && self.raw.is_empty()
    }
}

impl From<Vec<MediaContentPart>> for MultimodalInput {
    fn from(raw: Vec<MediaContentPart>) -> Self {
        Self {
            raw,
            ..Default::default()
        }
    }
}

impl From<MmFeatures> for MultimodalInput {
    fn from(preprocessed: MmFeatures) -> Self {
        Self {
            preprocessed,
            ..Default::default()
        }
    }
}
