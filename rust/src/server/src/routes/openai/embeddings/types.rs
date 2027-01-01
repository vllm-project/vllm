// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use vllm_text::TruncationSide;

use crate::routes::openai::completions::CompletionPrompt;
use crate::routes::openai::utils::types::Usage;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum EncodingFormat {
    #[default]
    Float,
    Base64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Endianness {
    #[default]
    Native,
    Big,
    Little,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Padding {
    MaxLength,
    DoNotPad,
}

/// OpenAI-compatible embeddings request.
///
/// Mirrors Python vLLM's `EmbeddingCompletionRequest`.
///
/// TODO: support Python's chat-input variants (`messages`).
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct EmbeddingRequest {
    /// ID of the model to use. An omitted or empty value selects the default.
    pub model: Option<String>,
    /// One text/token-ID prompt or a batch of homogeneous prompts.
    pub input: CompletionPrompt,
    /// Response encoding. `float` returns JSON numbers; `base64` returns the
    /// requested float32 byte representation.
    #[serde(default)]
    pub encoding_format: EncodingFormat,
    /// Reduce the dimensions of embeddings for models that support
    /// Matryoshka representation. `None` lets engine-core resolve the model
    /// default.
    pub dimensions: Option<u32>,
    /// Whether to apply activation to pooler outputs. `None` uses the pooler's
    /// model-aware default.
    pub use_activation: Option<bool>,
    /// Whether tokenization adds special tokens such as BOS. `None` adds them.
    pub add_special_tokens: Option<bool>,
    /// Number of prompt tokens to retain. `-1` uses the available input
    /// budget; `None` leaves the prompt untruncated.
    pub truncate_prompt_tokens: Option<i64>,
    /// Side from which excess prompt tokens are discarded.
    pub truncation_side: Option<TruncationSide>,
    /// Whether to pad the prompt. Only `do_not_pad`, the default, is
    /// implemented.
    pub padding: Option<Padding>,
    /// Removed from the API in favor of `use_activation`, and rejected whenever
    /// the key is present, even as `null`.
    #[serde(default, deserialize_with = "deserialize_present")]
    pub normalize: Option<Value>,
    /// Request ID used throughout inference and returned in the response.
    pub request_id: Option<String>,
    /// Scheduling priority; lower values are handled earlier.
    pub priority: Option<i32>,
    /// Random salt used to isolate prefix-cache entries across users.
    pub cache_salt: Option<String>,
    /// Numeric type used for encoded output. The Rust endpoint currently
    /// accepts only `float32`.
    pub embed_dtype: Option<String>,
    /// Byte order used for base64-encoded output.
    #[serde(default)]
    pub endianness: Endianness,
}

/// Deserialize a present key as `Some`, including an explicit `null`.
fn deserialize_present<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Value>, D::Error> {
    Value::deserialize(deserializer).map(Some)
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct EmbeddingResponseData {
    pub object: &'static str,
    pub index: usize,
    pub embedding: EmbeddingData,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub(super) enum EmbeddingData {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct EmbeddingResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub data: Vec<EmbeddingResponseData>,
    pub usage: Usage,
}
