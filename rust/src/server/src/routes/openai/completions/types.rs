// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;

use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use serde_with::DefaultOnNull;
use vllm_engine_core_client::protocol::sampling::RepetitionDetectionParams;
use vllm_llm::WeightVersionSpan;
use vllm_text::{Prompt, TruncationSide};

use crate::routes::openai::utils::metrics::{PerRequestMetrics, StreamPerRequestMetrics};
use crate::routes::openai::utils::types::{
    LogProbs, PromptLogprobs, StreamOptions, StreamResponseEnvelope, StringOrArray, Usage,
    VllmXargs, default_true, deserialize_request_top_k,
};

/// The `prompt` of a completions request: one prompt, or a batch of prompts
/// that each get `n` choices.
///
/// Like Python and OpenAI, a batch holds either texts or token-ID lists, not
/// a mix of both. An empty array is a single empty token-ID prompt, so there
/// is always at least one prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum CompletionPrompt {
    Single(Prompt),
    Texts(Vec<String>),
    TokenIds(Vec<Vec<u32>>),
}

impl CompletionPrompt {
    /// The prompts to generate completions for, in choice order.
    pub fn into_prompts(self) -> Vec<Prompt> {
        match self {
            Self::Single(prompt) => vec![prompt],
            Self::Texts(texts) => texts.into_iter().map(Prompt::Text).collect(),
            Self::TokenIds(token_ids) => token_ids.into_iter().map(Prompt::TokenIds).collect(),
        }
    }
}

// Read one element at a time. Deriving untagged deserialization for both
// CompletionPrompt and Prompt would buffer a flat ID list twice.
enum PromptValue {
    Text(String),
    TokenId(u32),
    TokenIds(Vec<u32>),
    Texts(Vec<String>),
    TokenIdLists(Vec<Vec<u32>>),
    Invalid,
}

impl<'de> Deserialize<'de> for PromptValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct PromptVisitor;

        impl<'de> Visitor<'de> for PromptVisitor {
            type Value = PromptValue;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a prompt or a prompt element")
            }

            fn visit_str<E>(self, text: &str) -> Result<PromptValue, E> {
                Ok(PromptValue::Text(text.to_owned()))
            }

            fn visit_string<E>(self, text: String) -> Result<PromptValue, E> {
                Ok(PromptValue::Text(text))
            }

            fn visit_u64<E>(self, id: u64) -> Result<PromptValue, E> {
                Ok(u32::try_from(id).map_or(PromptValue::Invalid, PromptValue::TokenId))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<PromptValue, A::Error> {
                use PromptValue::{Invalid, Text, Texts, TokenId, TokenIdLists, TokenIds};

                let mut prompt = match seq.next_element()? {
                    None => return Ok(TokenIds(Vec::new())),
                    Some(TokenId(id)) => TokenIds(vec![id]),
                    Some(Text(text)) => Texts(vec![text]),
                    Some(TokenIds(ids)) => TokenIdLists(vec![ids]),
                    _ => Invalid,
                };
                while let Some(item) = seq.next_element()? {
                    match (&mut prompt, item) {
                        (TokenIds(ids), TokenId(id)) => ids.push(id),
                        (Texts(texts), Text(text)) => texts.push(text),
                        (TokenIdLists(batch), TokenIds(ids)) => batch.push(ids),
                        _ => prompt = Invalid,
                    }
                }
                Ok(prompt)
            }

            // Finish reading the field even on a type mismatch so JSON syntax
            // errors take precedence and type errors stay at body.prompt.
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<PromptValue, A::Error> {
                while map.next_entry::<String, PromptValue>()?.is_some() {}
                Ok(PromptValue::Invalid)
            }

            fn visit_bool<E>(self, _: bool) -> Result<PromptValue, E> {
                Ok(PromptValue::Invalid)
            }

            fn visit_unit<E>(self) -> Result<PromptValue, E> {
                Ok(PromptValue::Invalid)
            }

            fn visit_i64<E>(self, _: i64) -> Result<PromptValue, E> {
                Ok(PromptValue::Invalid)
            }

            fn visit_f64<E>(self, _: f64) -> Result<PromptValue, E> {
                Ok(PromptValue::Invalid)
            }
        }

        deserializer.deserialize_any(PromptVisitor)
    }
}

impl<'de> Deserialize<'de> for CompletionPrompt {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match PromptValue::deserialize(deserializer)? {
            PromptValue::Text(text) => Ok(Self::Single(Prompt::Text(text))),
            PromptValue::TokenIds(ids) => Ok(Self::Single(Prompt::TokenIds(ids))),
            PromptValue::Texts(texts) => Ok(Self::Texts(texts)),
            PromptValue::TokenIdLists(batch) => Ok(Self::TokenIds(batch)),
            PromptValue::TokenId(_) | PromptValue::Invalid => Err(de::Error::custom(
                "data did not match any variant of untagged enum CompletionPrompt",
            )),
        }
    }
}

/// vLLM-compatible request type for the Completions API.
///
/// Mirrors the Python vLLM `CompletionRequest` class. The local copy keeps the
/// request type route-owned so we can accept token-id prompts via
/// [`vllm_text::Prompt`] and add vLLM-only fields directly instead of layering
/// wrapper deserializers on top.
#[serde_with::skip_serializing_none]
#[serde_with::serde_as]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CompletionRequest {
    // -------- Standard OpenAI API Parameters --------
    /// ID of the model to use
    pub model: Option<String>,

    /// The prompt(s) to generate completions for.
    ///
    /// `None` (missing or null) is rejected when the request is lowered.
    pub prompt: Option<CompletionPrompt>,

    /// Echo back the prompt in addition to the completion
    #[serde(default)]
    #[serde_as(as = "DefaultOnNull")]
    pub echo: bool,

    /// Number between -2.0 and 2.0. Positive values penalize new tokens based
    /// on their existing frequency in the text so far
    pub frequency_penalty: Option<f32>,

    /// Modify the likelihood of specified tokens appearing in the completion
    pub logit_bias: Option<HashMap<String, f32>>,

    /// Include the log probabilities on the logprobs most likely tokens
    pub logprobs: Option<i32>,

    /// The maximum number of tokens to generate (defaults to 16 when absent or
    /// null during lowering, matching the Python vLLM / OpenAI API convention)
    pub max_tokens: Option<u32>,

    /// How many completions to generate for each prompt
    pub n: Option<u32>,

    /// Number between -2.0 and 2.0. Positive values penalize new tokens based
    /// on whether they appear in the text so far
    pub presence_penalty: Option<f32>,

    /// If specified, our system will make a best effort to sample
    /// deterministically
    pub seed: Option<i64>,

    /// Up to 4 sequences where the API will stop generating further tokens
    pub stop: Option<StringOrArray>,

    /// Whether to stream back partial progress
    #[serde(default)]
    #[serde_as(as = "DefaultOnNull")]
    pub stream: bool,

    /// The suffix that comes after a completion of inserted text
    pub suffix: Option<String>,

    /// Prompt embeddings to generate from. Not supported yet.
    pub prompt_embeds: Option<Value>,

    /// What sampling temperature to use, between 0 and 2
    pub temperature: Option<f32>,

    /// An alternative to sampling with temperature (nucleus sampling)
    pub top_p: Option<f32>,

    /// A unique identifier representing your end-user
    pub user: Option<String>,

    // -------- vLLM Sampling Parameters --------
    /// Whether to apply the engine's configured watermark to this request.
    /// `None` requests it like `true`.
    pub watermarking: Option<bool>,

    /// Options for streaming response
    pub stream_options: Option<StreamOptions>,

    /// Use beam search instead of sampling
    #[serde(default)]
    pub use_beam_search: bool,

    /// Top-k sampling parameter
    #[serde(default, deserialize_with = "deserialize_request_top_k")]
    pub top_k: Option<u32>,

    /// Min-p nucleus sampling parameter
    pub min_p: Option<f32>,

    /// Repetition penalty for reducing repetitive text
    pub repetition_penalty: Option<f32>,

    /// Parameters for detecting repetitive N-gram patterns in output tokens
    pub repetition_detection: Option<RepetitionDetectionParams>,

    /// Number of tokens to batch into each streamed chunk. Raises the server's
    /// `--stream-interval` for this request. Values below the server setting
    /// are clamped up to it. The first and last chunks are always sent
    /// immediately. Ignored for non-streaming requests.
    pub stream_interval: Option<NonZeroU32>,

    /// Length penalty for beam search
    pub length_penalty: Option<f64>,

    /// Specific token IDs to use as stop conditions
    pub stop_token_ids: Option<Vec<u32>>,

    /// Include stop string in output
    #[serde(default)]
    pub include_stop_str_in_output: bool,

    /// Ignore end-of-sequence tokens during generation
    #[serde(default)]
    pub ignore_eos: bool,

    /// Minimum number of tokens to generate
    pub min_tokens: Option<u32>,

    /// Skip special tokens during detokenization; unset takes the model's
    /// generation-config default
    pub skip_special_tokens: Option<bool>,

    /// Add spaces between special tokens during detokenization. Accepted as a
    /// no-op: the detokenizers of the served tokenizers already emit adjacent
    /// added tokens without a separator, which is what `false` asks for.
    #[serde(default = "default_true")]
    pub spaces_between_special_tokens: bool,

    /// Truncate prompt tokens to this length
    pub truncate_prompt_tokens: Option<i64>,

    /// Which side to truncate from when truncate_prompt_tokens is active
    pub truncation_side: Option<TruncationSide>,

    /// Restrict output to these token IDs only
    pub allowed_token_ids: Option<Vec<u32>>,

    /// List of bad words to avoid during generation
    pub bad_words: Option<Vec<String>>,

    /// Number of prompt logprobs to return
    pub prompt_logprobs: Option<i32>,

    /// Specific vocab token IDs to return logprobs for at each generated
    /// position, in addition to the sampled token. Takes precedence over
    /// the top-k selected by `logprobs`. Requires `logprobs` to be set.
    pub logprob_token_ids: Option<Vec<u32>>,

    // -------- Extra vLLM Parameters --------
    /// Whether to add special tokens (e.g. BOS) to the prompt
    #[serde(default = "default_true")]
    pub add_special_tokens: bool,

    /// Format specification for structured output (JSON mode, JSON schema,
    /// etc.)
    pub response_format: Option<Value>,

    /// Additional kwargs for structured outputs
    pub structured_outputs: Option<Value>,

    /// Token budget for reasoning/thinking. Accepts a non-negative integer, or
    /// `-1` for unlimited (mirroring the Python frontend, which normalizes `-1`
    /// to "no budget").
    pub thinking_token_budget: Option<i64>,

    /// Request scheduling priority (lower means earlier; default 0)
    pub priority: Option<i32>,

    /// External request ID used for response correlation.
    pub request_id: Option<String>,

    /// Stable session identity shared by related requests.
    pub session_id: Option<String>,

    /// Tokens represented as strings of the form 'token_id:{token_id}' in
    /// logprobs
    pub return_tokens_as_token_ids: Option<bool>,

    /// Include token IDs alongside generated text
    pub return_token_ids: Option<bool>,

    /// Include the weight-version spans that sampled each choice's output
    /// tokens.
    pub return_weight_versions: Option<bool>,

    /// Skip the first N prompt tokens from the returned routed-expert rows.
    pub routed_experts_prompt_start: Option<u32>,

    /// Salt for prefix cache isolation in multi-user environments
    pub cache_salt: Option<String>,

    /// KV transfer parameters for disaggregated serving
    pub kv_transfer_params: Option<HashMap<String, Value>>,

    /// Encoder cache transfer parameters for disaggregated serving
    pub ec_transfer_params: Option<HashMap<String, Value>>,

    /// Additional request parameters with string or numeric values for custom
    /// extensions
    pub vllm_xargs: Option<VllmXargs>,

    /// Additional fields
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

/// Mirrors the Python vLLM `CompletionResponse` class.
///
/// Do not skip serializing `None` fields here: non-streaming response types
/// should serialize `None` as explicit `null`.
#[derive(Debug, Clone, Serialize)]
pub(super) struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    /// Always `None`: the Rust frontend does not implement service tiers.
    pub service_tier: Option<String>,
    pub usage: Option<Usage>,
    pub metrics: Option<PerRequestMetrics>,
    pub system_fingerprint: Option<String>,
    pub kv_transfer_params: Option<Value>,
    pub ec_transfer_params: Option<Value>,
}

/// Mirrors the Python vLLM `CompletionResponseChoice` class.
#[derive(Debug, Clone, Serialize)]
pub(super) struct CompletionChoice {
    pub index: u32,
    pub text: String,
    pub logprobs: Option<LogProbs>,
    pub finish_reason: Option<String>,
    pub stop_reason: Option<Value>,
    pub prompt_logprobs: Option<PromptLogprobs>,
    pub token_ids: Option<Vec<u32>>,
    pub prompt_token_ids: Option<Vec<u32>>,
    /// The request's routed-expert rows as a base64 NumPy `.npy`, when
    /// `--enable-return-routed-experts` is set.
    pub routed_experts: Option<String>,
    /// Contiguous weight-version spans over output-token indexes.
    pub weight_versions: Option<Vec<WeightVersionSpan>>,
}

/// Mirrors the Python vLLM `CompletionStreamResponse` class.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize)]
pub(super) struct CompletionStreamResponse {
    #[serde(flatten)]
    pub envelope: Arc<StreamResponseEnvelope>,
    pub choices: Vec<CompletionStreamChoice>,
    pub usage: Option<Usage>,
    pub metrics: Option<StreamPerRequestMetrics>,
    /// Set only on the last chunk.
    pub system_fingerprint: Option<String>,
    /// Set only on the chunk carrying the finish reason.
    pub kv_transfer_params: Option<Value>,
}

impl CompletionStreamResponse {
    /// Create a stream response with the standard envelope fields pre-filled.
    pub fn new(envelope: &Arc<StreamResponseEnvelope>) -> Self {
        Self {
            envelope: Arc::clone(envelope),
            choices: Vec::new(),
            usage: None,
            metrics: None,
            system_fingerprint: None,
            kv_transfer_params: None,
        }
    }
}

/// Mirrors the Python vLLM `CompletionResponseStreamChoice` class.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Serialize)]
pub(super) struct CompletionStreamChoice {
    pub index: u32,
    pub text: String,
    pub logprobs: Option<LogProbs>,
    /// Sent as `null` until the choice finishes, as Python and OpenAI do.
    #[serialize_always]
    pub finish_reason: Option<String>,
    pub stop_reason: Option<Value>,
    pub token_ids: Option<Vec<u32>>,
    pub prompt_token_ids: Option<Vec<u32>>,
    /// Set on the final chunk only; covers the whole output.
    pub weight_versions: Option<Vec<WeightVersionSpan>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub(super) enum CompletionSseChunk {
    /// Ordinary OpenAI completions delta/final chunk.
    Chunk(CompletionStreamResponse),
    /// Final usage chunk emitted before `[DONE]` when `include_usage=true`.
    Usage(CompletionStreamResponse),
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use vllm_text::Prompt;

    use super::CompletionRequest;
    use crate::utils::Json;

    #[test]
    fn prompt_accepts_one_prompt_or_a_batch_of_one_kind() {
        let prompts = |prompt: Value| {
            serde_json::from_value::<CompletionRequest>(json!({ "prompt": prompt }))
                .map(|request| request.prompt.unwrap().into_prompts())
        };
        assert_eq!(prompts(json!("a")).unwrap(), [Prompt::Text("a".into())]);
        assert_eq!(
            prompts(json!([1, 2])).unwrap(),
            [Prompt::TokenIds(vec![1, 2])]
        );
        assert_eq!(prompts(json!([])).unwrap(), [Prompt::TokenIds(vec![])]);
        assert_eq!(
            prompts(json!(["a", "b"])).unwrap(),
            [Prompt::Text("a".into()), Prompt::Text("b".into())]
        );
        assert_eq!(
            prompts(json!([[1], [2, 3]])).unwrap(),
            [Prompt::TokenIds(vec![1]), Prompt::TokenIds(vec![2, 3])]
        );
        assert_eq!(
            prompts(json!([[], [0, u32::MAX]])).unwrap(),
            [
                Prompt::TokenIds(vec![]),
                Prompt::TokenIds(vec![0, u32::MAX])
            ]
        );
        // Like Python, a batch does not mix texts and token IDs.
        prompts(json!(["a", [1]])).unwrap_err();
    }

    #[test]
    fn invalid_prompt_keeps_the_field_error_and_json_syntax_takes_precedence() {
        let error = |prompt: &str| {
            let body = format!(r#"{{"prompt":{prompt}}}"#);
            let Err(error) = Json::<CompletionRequest>::from_bytes(body.as_bytes()) else {
                panic!("accepted invalid prompt {prompt}");
            };
            error.to_error_response().error
        };
        for prompt in [
            "1",
            "[1,-1]",
            "[1,4294967296]",
            "[1,2.0]",
            "[1,null]",
            "[true]",
            "[{}]",
            r#"[1,"2"]"#,
            "[[1],2]",
            "[[1],[-1]]",
            "[[[1]]]",
        ] {
            assert_eq!(
                error(prompt).param.as_deref(),
                Some("body.prompt"),
                "{prompt}"
            );
        }
        let syntax = error("[1,-1,]");
        assert_eq!(syntax.param, None);
        assert!(syntax.message.contains("trailing comma"), "{syntax:?}");
    }

    /// Python declares these fields `bool | None`, so an explicit `null` means
    /// the same as omitting the field.
    #[test]
    fn nullable_booleans_treat_null_as_omitted() {
        let base = json!({"prompt": "hi"});
        let omitted: CompletionRequest = serde_json::from_value(base.clone()).unwrap();
        for field in ["echo", "stream", "watermarking"] {
            let mut body = base.clone();
            body[field] = Value::Null;
            let request: CompletionRequest = serde_json::from_value(body)
                .unwrap_or_else(|error| panic!("`{field}: null` rejected: {error}"));
            assert_eq!(
                serde_json::to_value(&request).unwrap(),
                serde_json::to_value(&omitted).unwrap(),
                "`{field}: null`"
            );
        }
    }
}
