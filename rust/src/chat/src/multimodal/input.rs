// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use llm_multimodal::MediaContentPart;
use serde_json::{Map, Value};
use vllm_engine_core_client::protocol::multimodal::MmFeatures;

<<<<<<< HEAD
/// Media preparation stage supplied by a frontend handler.
#[derive(Debug)]
pub enum MultimodalInput {
    /// Raw media to fetch and preprocess, expanding prompt placeholders as needed.
    Raw(Vec<MediaContentPart>),
    /// Preprocessed features to validate against storage, batching, model, and prompt constraints.
    Preprocessed(MmFeatures),
    /// Features already placed in the prompt plus raw items still sitting at
    /// their single placeholder marker. Raw items expand in place; feature
    /// offsets after them shift by the growth.
    Mixed {
        raw: Vec<PlacedMedia>,
        features: MmFeatures,
    },
    /// Features already expanded in the prompt, plus raw items whose
    /// placeholders sit only after the last feature range. This is `/generate`
    /// with both `features` and `content_parts`.
    Appended {
        features: MmFeatures,
        raw: Vec<MediaContentPart>,
    },
}

/// One raw media item whose placeholder marker is at `marker_offset`.
#[derive(Debug, Clone)]
pub struct PlacedMedia {
    pub part: MediaContentPart,
    pub marker_offset: usize,
=======
/// One raw media item whose prompt tokens the caller has already expanded at
/// `[offset, offset + length)`. Which of them receive an embedding is the
/// worker's to derive.
#[derive(Debug)]
pub struct RawMediaAtPlaceholder {
    pub part: MediaContentPart,
    pub offset: usize,
    pub length: usize,
    /// The `content:` key the caller expects the worker to derive from the
    /// media bytes, checked against that key rather than trusted. Rejected
    /// when `part` carries a uuid, which replaces the content key.
    pub expected_mm_hash: Option<String>,
}

/// Raw media to fetch and preprocess. One prompt's items are all of one kind:
/// expanding markers shifts the positions that placeholders declare.
#[derive(Debug)]
pub enum RawMedia {
    /// Media whose markers the worker expands, only in the prompt tokens after
    /// the last preprocessed range, which are left as they are.
    Unexpanded(Vec<MediaContentPart>),
    /// Media whose placeholders are already expanded in the prompt. The worker
    /// preprocesses the media without re-expanding `token_ids` and validates
    /// each item's span, tokens, and optional content hash. The items may
    /// sit anywhere relative to the preprocessed ranges (e.g. partial
    /// encoder-cache misses).
    AtPlaceholders(Vec<RawMediaAtPlaceholder>),
}

impl RawMedia {
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Unexpanded(parts) => parts.is_empty(),
            Self::AtPlaceholders(items) => items.is_empty(),
        }
    }
}

impl Default for RawMedia {
    fn default() -> Self {
        Self::Unexpanded(Vec::new())
    }
}

/// Media supplied by a frontend handler for an already-tokenized prompt.
#[derive(Debug, Default)]
pub struct MultimodalInput {
    /// Preprocessed features, whose placeholders are already expanded in the
    /// prompt; validated against storage, batching, model, and prompt
    /// constraints.
    pub preprocessed: MmFeatures,
    /// Raw media to preprocess, which may accompany `preprocessed`.
    pub raw: RawMedia,
>>>>>>> origin/main
}

impl MultimodalInput {
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Raw(parts) => parts.is_empty(),
            Self::Preprocessed(features) => features.is_empty(),
            Self::Mixed { raw, features } => raw.is_empty() && features.is_empty(),
            Self::Appended { raw, features } => raw.is_empty() && features.is_empty(),
        }
    }
}

impl From<Vec<MediaContentPart>> for MultimodalInput {
    fn from(raw: Vec<MediaContentPart>) -> Self {
<<<<<<< HEAD
        Self::Raw(raw)
=======
        Self {
            raw: RawMedia::Unexpanded(raw),
            ..Default::default()
        }
>>>>>>> origin/main
    }
}

impl From<MmFeatures> for MultimodalInput {
    fn from(features: MmFeatures) -> Self {
        Self::Preprocessed(features)
    }
}

/// Per-request preprocessing options, as in the Python frontend.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MediaOptions {
    /// Overrides merged into the image and video preprocessor configs.
    pub processor_kwargs: Map<String, Value>,
    /// `media_io_kwargs.video.num_frames`: the loader's frame budget, where `0`
    /// keeps every frame as vLLM reads `-1`. The sampling rate travels on each
    /// video part instead.
    pub video_num_frames: Option<usize>,
}

impl MediaOptions {
    pub fn is_empty(&self) -> bool {
        self.processor_kwargs.is_empty() && self.video_num_frames.is_none()
    }
}
