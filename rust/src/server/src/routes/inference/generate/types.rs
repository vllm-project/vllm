// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

use llm_multimodal::MediaContentPart;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::DefaultOnNull;
use vllm_engine_core_client::protocol::output::{AuxObject, StopReason};
use vllm_engine_core_client::protocol::request::ReasoningParserKwargs;
use vllm_llm::WeightVersionSpan;
use vllm_text::SamplingParams;

use super::features::MultiModalFeatures;
use crate::routes::openai::chat_completions::types::{ChatCompletionMessage, ChatMessageDelta};
use crate::routes::openai::utils::metrics::{
    SpeculativeDecodingMetrics, StreamingSpeculativeDecodingMetrics,
};
use crate::routes::openai::utils::types::{
    ChatLogProbs, StreamOptions, StringOrArray, Tool, ToolChoice, ToolChoiceValue, Usage,
    default_true,
};

/// Sampling parameters for the token-in/token-out generate API.
///
/// Wraps [`SamplingParams`] to additionally capture `n`, which the shared
/// northbound type intentionally omits (parallel sampling is handled by
/// higher layers).
///
/// It also captures Python sampling fields that the route does not support
/// yet, so validation can reject their non-default values instead of
/// dropping them.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GenerateSamplingParams {
    /// Number of output sequences to generate.
    pub n: Option<u32>,
    /// Stop strings, matched against the decoded output text. The output's
    /// token IDs end with the token that completes the match.
    pub stop: Option<StringOrArray>,
    /// Whether the stop string belongs to the output text. With token IDs
    /// only, it decides whether a terminal stop token's text is matched
    /// against `stop`, as in Python.
    pub include_stop_str_in_output: Option<bool>,
    /// Whether to decode the output, which `stop` requires. Only token IDs are
    /// returned either way.
    pub detokenize: Option<bool>,
    /// Whether special tokens are left out of the text matched against
    /// `stop`.
    pub skip_special_tokens: Option<bool>,
    /// Decode token IDs to replay instead of sampling, gated by
    /// `--enable-trace-replay` in Python. Not supported.
    pub trace_decode_token_ids: Option<Vec<u32>>,
    /// The supported sampling parameters, lowered to the engine.
    #[serde(flatten)]
    pub inner: SamplingParams,
}

/// vLLM-compatible request type for the token-in/token-out generate API.
#[serde_with::skip_serializing_none]
#[serde_with::serde_as]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GenerateRequest {
    pub request_id: Option<String>,
    pub model: Option<String>,
    pub token_ids: Vec<u32>,
    pub sampling_params: GenerateSamplingParams,
    #[serde(default)]
    #[serde_as(as = "DefaultOnNull")]
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub cache_salt: Option<String>,
    #[serde(default)]
    pub priority: i32,
    pub kv_transfer_params: Option<HashMap<String, Value>>,
    pub ec_transfer_params: Option<HashMap<String, Value>>,
    /// Raw multimodal input; server resolves media and expands its
    /// placeholders. With `features`, these placeholders must follow the last
    /// `features` range, which is left as is.
    pub content_parts: Option<Vec<MediaContentPart>>,
    /// Multimodal items already preprocessed by render, aligned with the
    /// expanded placeholders in `token_ids`.
    pub features: Option<MultiModalFeatures>,
    pub return_token_ids: Option<bool>,
    pub output_mode: Option<GenerateOutputMode>,
    /// Whether reasoning has ended before the first generated token, as
    /// resolved by `/render`. `true` applies structured outputs from the first
    /// token; `None` lets the engine check the prompt with its reasoning parser.
    pub reasoning_ended: Option<bool>,
    /// Set by `/render` so the engine-side reasoning parser agrees with the
    /// frontend on flags such as `enable_thinking`.
    pub reasoning_parser_kwargs: Option<ReasoningParserKwargs>,
    /// Parsing context for `output_mode="derender"`, typically produced by
    /// `/v1/chat/completions/render`.
    pub parse_context: Option<ParseContext>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

fn default_parse_context_tool_choice() -> Option<ToolChoice> {
    Some(ToolChoice::Value(ToolChoiceValue::None))
}

fn default_parse_context_parallel_tool_calls() -> Option<bool> {
    Some(true)
}

/// Request-scoped chat output parsing context for `POST /inference/v1/generate`
/// when `output_mode="derender"`, mirroring Python's `ParseContext`.
///
/// Unknown fields are preserved during deserialization so callers at `tokens`
/// or `text` levels do not fail if `/render` emits additional keys; validation
/// rejects unexpected keys only when `output_mode="derender"`.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ParseContext {
    pub tools: Option<Vec<Tool>>,
    #[serde(default = "default_parse_context_tool_choice")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default = "default_parse_context_parallel_tool_calls")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default = "default_true")]
    pub include_reasoning: bool,
    pub return_tokens_as_token_ids: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(default)]
    pub history_tool_call_cnt: u64,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

impl Default for ParseContext {
    fn default() -> Self {
        Self {
            tools: None,
            tool_choice: default_parse_context_tool_choice(),
            parallel_tool_calls: default_parse_context_parallel_tool_calls(),
            include_reasoning: true,
            return_tokens_as_token_ids: None,
            chat_template_kwargs: None,
            history_tool_call_cnt: 0,
            other: Map::new(),
        }
    }
}

/// Response level of the generate API, mirroring Python's `OutputMode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GenerateOutputMode {
    /// Token IDs only. The default when absent.
    #[default]
    Tokens,
    /// Token IDs plus detokenized text and logprobs with decoded token
    /// strings.
    Text,
    /// Token IDs plus parsed chat message (`reasoning`, `content`, `tool_calls`)
    /// and chat-shaped logprobs.
    Derender,
}

impl GenerateOutputMode {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Tokens => "tokens",
            Self::Text => "text",
            Self::Derender => "derender",
        }
    }
}

/// Output logprobs of one choice, shaped by the response level.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub(super) enum GenerateChoiceLogProbs {
    /// `tokens`: integer token IDs, as Python's `GenerateLogProbs`.
    Tokens(GenerateLogProbs),
    /// `text` / `derender`: decoded token strings with `bytes`, as Python's
    /// `ChatCompletionLogProbs`.
    Text(ChatLogProbs),
}

/// Mirrors the Python vLLM `GenerateResponseChoice` class.
///
/// Do not skip serializing `None` fields here: non-streaming response types
/// should serialize `None` as explicit `null`.
#[derive(Debug, Clone, Serialize)]
pub(super) struct GenerateResponseChoice {
    pub index: u32,
    /// The detokenized output, at the `text` level only. Excludes a matched
    /// stop string unless `include_stop_str_in_output` is set, while
    /// `token_ids` keeps every generated token.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// The parsed assistant message, at the `derender` level only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<ChatCompletionMessage>,
    pub logprobs: Option<GenerateChoiceLogProbs>,
    pub finish_reason: Option<String>,
    pub stop_reason: Option<StopReason>,
    pub token_ids: Option<Vec<u32>>,
    /// Base64 `.npy` routed-expert rows `[num_tokens - 1, num_layers, top_k]`,
    /// set on the terminal response, as Python `numpy2base64` encodes them.
    pub routed_experts: Option<String>,
    pub sampling_mask: Option<Vec<Vec<u32>>>,
    pub weight_versions: Option<Vec<WeightVersionSpan>>,
    /// Listing of the auxiliary outputs in the object store, set when the
    /// engine writes them there.
    pub aux_objects: Option<Vec<AuxObject>>,
}

/// Mirrors the Python vLLM `GenerateResponseStreamChoice` class.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize)]
pub(super) struct GenerateResponseStreamChoice {
    pub index: u32,
    /// The text delta since the previous chunk, at the `text` level only.
    pub text: Option<String>,
    /// The parsed assistant message delta, at the `derender` level only.
    pub delta: Option<ChatMessageDelta>,
    pub logprobs: Option<GenerateChoiceLogProbs>,
    pub finish_reason: Option<String>,
    pub stop_reason: Option<StopReason>,
    /// Generated token IDs for this chunk (`null` when hidden by
    /// `include_reasoning=false`).
    #[serialize_always]
    pub token_ids: Option<Vec<u32>>,
    /// Base64 `.npy` routed-expert rows `[num_tokens - 1, num_layers, top_k]`,
    /// set on the terminal response, as Python `numpy2base64` encodes them.
    pub routed_experts: Option<String>,
    pub sampling_mask: Option<Vec<Vec<u32>>>,
    /// Set on the final chunk only; covers the whole output.
    pub weight_versions: Option<Vec<WeightVersionSpan>>,
    /// Listing of the auxiliary outputs in the object store, set on the final
    /// chunk when the engine writes them there.
    pub aux_objects: Option<Vec<AuxObject>>,
}

/// Mirrors the Python vLLM `GenerateStreamResponse` class.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize)]
pub(super) struct GenerateStreamResponse {
    pub request_id: String,
    /// Python serializes it on every chunk.
    pub output_mode: GenerateOutputMode,
    pub choices: Vec<GenerateResponseStreamChoice>,
    pub usage: Option<Usage>,
    pub prompt_token_ids: Option<Vec<u32>>,
    pub mm_placeholders: Option<MultiModalPlaceholders>,
    pub mm_hashes: Option<MultiModalHashes>,
    pub metrics: Option<PerRequestMetrics<StreamingSpeculativeDecodingMetrics>>,
}

/// Mirrors the Python vLLM `GenerateResponse` class.
#[derive(Debug, Clone, Serialize)]
pub(super) struct GenerateResponse {
    pub request_id: String,
    pub model: String,
    pub created: u64,
    /// Always present, as in Python, which reports token counts and cached
    /// prompt tokens here for disaggregated serving.
    pub usage: Usage,
    pub output_mode: GenerateOutputMode,
    pub choices: Vec<GenerateResponseChoice>,
    pub prompt_logprobs: Option<Vec<Option<HashMap<u32, GenerateLogprob>>>>,
    /// Base64 `.npy` float32 array, as Python `numpy2base64` encodes it.
    pub prompt_token_id_logprobs: Option<String>,
    pub prompt_token_ids: Option<Vec<u32>>,
    pub mm_placeholders: Option<MultiModalPlaceholders>,
    pub mm_hashes: Option<MultiModalHashes>,
    pub kv_transfer_params: Option<Value>,
    pub ec_transfer_params: Option<Value>,
    pub metrics: Option<PerRequestMetrics<SpeculativeDecodingMetrics>>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct PerRequestMetrics<T> {
    pub speculative_decoding: T,
}

pub(super) type MultiModalPlaceholders = HashMap<String, Vec<PlaceholderRangeInfo>>;

/// Per-modality processor cache keys, parallel to [`MultiModalPlaceholders`].
pub(super) type MultiModalHashes = HashMap<String, Vec<String>>;

/// The multimodal prompt layout a response echoes back, so a caller can send
/// the items again as `features` without `kwargs_data`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct MmResponseInfo {
    pub mm_placeholders: MultiModalPlaceholders,
    pub mm_hashes: MultiModalHashes,
}

/// Mirrors the Python vLLM `PlaceholderRangeInfo` class.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaceholderRangeInfo {
    pub offset: usize,
    pub length: usize,
    /// Which placeholder positions receive embeddings, for models with sparse
    /// masks such as Qwen-VL; omitted means all.
    pub is_embed: Option<Vec<bool>>,
}

/// Mirrors the Python vLLM `GenerateLogProbs` class: output logprobs for one
/// choice, carrying integer token ids rather than the OpenAI string token.
#[derive(Debug, Clone, Serialize)]
pub(super) struct GenerateLogProbs {
    pub content: Option<Vec<GenerateLogProbsContent>>,
}

/// Mirrors the Python vLLM `GenerateLogProbsContent` class: the sampled token
/// at one position plus its top-k candidates, in the engine's order: the
/// sampled token first, then the remaining candidates in rank order.
#[derive(Debug, Clone, Serialize)]
pub(super) struct GenerateLogProbsContent {
    pub token_id: u32,
    pub logprob: f64,
    pub rank: Option<u32>,
    pub top_logprobs: Vec<GenerateLogProb>,
}

/// Mirrors the Python vLLM `GenerateLogProb` class: one candidate token.
#[derive(Debug, Clone, Serialize)]
pub(super) struct GenerateLogProb {
    pub token_id: u32,
    pub logprob: f64,
    pub rank: Option<u32>,
}

/// Mirrors the Python vLLM `Logprob` class used in prompt-logprobs payloads.
#[derive(Debug, Clone, Serialize)]
pub(super) struct GenerateLogprob {
    pub logprob: f64,
    pub rank: Option<u32>,
    pub decoded_token: Option<String>,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::GenerateRequest;

    /// Python declares `stream` as `bool | None`, so an explicit `null` means
    /// a non-streaming request.
    #[test]
    fn null_stream_means_non_streaming() {
        let request: GenerateRequest = serde_json::from_value(json!({
            "token_ids": [11, 22],
            "sampling_params": {},
            "stream": null,
        }))
        .expect("`stream: null` is accepted");
        assert!(!request.stream);
    }

    #[test]
    fn parse_context_defaults_and_extra_fields_deserialize() {
        let request: GenerateRequest = serde_json::from_value(json!({
            "token_ids": [11, 22],
            "sampling_params": {},
            "output_mode": "derender",
            "parse_context": {
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
                "future_field": "kept_in_other"
            }
        }))
        .expect("parse request");
        let ctx = request.parse_context.expect("parse_context");
        assert!(ctx.include_reasoning);
        assert_eq!(ctx.parallel_tool_calls, Some(true));
        assert_eq!(ctx.history_tool_call_cnt, 0);
        assert!(matches!(
            ctx.tool_choice,
            Some(super::ToolChoice::Value(super::ToolChoiceValue::None))
        ));
        assert_eq!(ctx.other.get("future_field"), Some(&json!("kept_in_other")));

        // Negative history_tool_call_cnt must be rejected at deserialization.
        let invalid = serde_json::from_value::<GenerateRequest>(json!({
            "token_ids": [11, 22],
            "sampling_params": {},
            "parse_context": {"history_tool_call_cnt": -1}
        }));
        assert!(invalid.is_err());
    }
}
