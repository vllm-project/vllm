// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use llm_multimodal::MediaContentPart;
use vllm_engine_core_client::protocol::multimodal::{MmFeatures, PlaceholderRange};

/// One raw media item whose prompt tokens the caller has already expanded at
/// `placeholder`.
#[derive(Debug)]
pub struct RawMediaAtPlaceholder {
    pub part: MediaContentPart,
    pub placeholder: PlaceholderRange,
    /// The `content:` key the caller expects the worker to derive from the
    /// media bytes, checked against that key rather than trusted. Rejected
    /// when `part` carries a uuid, which replaces the content key.
    pub expected_mm_hash: Option<String>,
}

/// Media supplied by a frontend handler for an already-tokenized prompt.
#[derive(Debug, Default)]
pub struct MultimodalInput {
    /// Preprocessed features, whose placeholders are already expanded in the
    /// prompt; validated against storage, batching, model, and prompt
    /// constraints.
    pub preprocessed: MmFeatures,
    /// Raw media whose placeholders are already expanded in the prompt. The
    /// worker preprocesses the media without re-expanding `token_ids` and
    /// validates each item's span, mask, tokens, and optional content hash.
    /// May be mixed with `preprocessed` (e.g. partial encoder-cache misses),
    /// but not with unexpanded `raw`.
    pub raw_at_placeholders: Vec<RawMediaAtPlaceholder>,
    /// Raw media to fetch and preprocess. Their placeholders are expanded only
    /// in the prompt tokens after the last preprocessed range, which are left
    /// as they are.
    pub raw: Vec<MediaContentPart>,
}

impl MultimodalInput {
    pub fn is_empty(&self) -> bool {
        self.preprocessed.is_empty() && self.raw_at_placeholders.is_empty() && self.raw.is_empty()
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
