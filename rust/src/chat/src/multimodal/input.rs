// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use llm_multimodal::MediaContentPart;
use vllm_engine_core_client::protocol::multimodal::MmFeatures;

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
    pub media_io_kwargs: super::MediaIoKwargs,
}

impl MultimodalInput {
    pub fn is_empty(&self) -> bool {
        self.preprocessed.is_empty() && self.raw.is_empty()
    }
}

impl From<Vec<MediaContentPart>> for MultimodalInput {
    fn from(raw: Vec<MediaContentPart>) -> Self {
        Self {
            raw: RawMedia::Unexpanded(raw),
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
