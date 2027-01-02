// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::num::NonZeroU32;

use enum_as_inner::EnumAsInner;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use vllm_engine_core_client::protocol::kv_hints::KvHintsEnvelope;
use vllm_engine_core_client::protocol::lora::LoraRequest;
use vllm_engine_core_client::protocol::request::ReasoningParserKwargs;
use vllm_engine_core_client::protocol::sampling::RepetitionDetectionParams;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;
use vllm_llm::{MmInputs, PromptEmbeds};

use crate::error::{Error, Result};
use crate::output::TextDecodeOptions;
use crate::truncation::PromptTruncation;

/// Normalize vLLM's signed `top_k` domain into [`SamplingParams::top_k`].
///
/// vLLM uses both `-1` and `0` to disable top-k sampling. The text sampling
/// model represents that state as `None` and preserves positive limits as
/// `Some(k)`. Values below `-1` and values above `u32::MAX` are rejected.
///
/// Callers that need to distinguish an omitted value from an explicit disable
/// should preserve that request-level distinction around this normalization.
pub fn normalize_top_k(value: i64) -> std::result::Result<Option<u32>, String> {
    match value {
        -1 | 0 => Ok(None),
        value if value > 0 => u32::try_from(value).map(Some).map_err(|error| error.to_string()),
        value => Err(format!(
            "top_k must be -1, 0, or a positive integer, got {value}"
        )),
    }
}

/// One raw text-generation prompt.
///
/// Already-tokenized IDs and embeddings bypass prompt tokenization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, EnumAsInner)]
#[serde(untagged)]
pub enum Prompt {
    /// Untokenized prompt text that still needs tokenizer work before
    /// generation.
    Text(String),
    /// Pre-tokenized prompt IDs that should be forwarded southbound without
    /// re-encoding.
    TokenIds(Vec<u32>),
    /// In-process embedding prompt; not part of the HTTP JSON schema.
    #[serde(skip)]
    Embeddings(PromptEmbeds),
}

impl Default for Prompt {
    fn default() -> Self {
        Self::Text(String::new()) // placeholder
    }
}

/// User-facing sampling parameters accepted by `vllm-text`.
///
/// This intentionally keeps only the subset that the current Rust text layer
/// supports as northbound request semantics. Engine-core-specific normalized
/// fields are derived later during lowering.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/sampling_params.py#L155-L291>
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingParams {
    /// Controls randomness. Lower values are more deterministic; zero means
    /// greedy sampling. `None` means no explicit user override.
    pub temperature: Option<f32>,
    /// Whether to apply the engine's configured watermark to this request.
    /// `None` applies it, as in Python's `SamplingParams`.
    pub watermarking: Option<bool>,
    /// Cumulative probability threshold for nucleus sampling.
    pub top_p: Option<f32>,
    /// Maximum number of top tokens to consider. `Some(0)` means all tokens.
    pub top_k: Option<u32>,
    /// Random seed used by the sampler when present.
    pub seed: Option<i64>,
    /// Maximum number of tokens to generate. `None` means no explicit user
    /// override.
    pub max_tokens: Option<u32>,
    /// Minimum number of tokens to generate before EOS or stop-token handling.
    pub min_tokens: Option<u32>,
    /// Maximum number of reasoning ("thinking") tokens to emit before the
    /// reasoning section is force-closed. `None` or the user-facing `-1`
    /// "unlimited" sentinel both disable the budget. The raw value is carried
    /// here; `-1` is normalized to `None` (and other negatives rejected) during
    /// lowering (see `lower_sampling_params`).
    pub thinking_token_budget: Option<i64>,
    /// Number of log probabilities to return per generated token.
    ///
    /// `None` disables sample logprobs. `-1` requests the full vocabulary.
    pub logprobs: Option<i32>,
    /// Number of log probabilities to return per prompt token.
    ///
    /// `None` disables prompt logprobs. `-1` requests the full vocabulary.
    pub prompt_logprobs: Option<i32>,
    /// Candidate token IDs per scored causal prompt row, where row `i` scores
    /// its IDs as predictions of prompt token `prompt_logprob_start + i + 1`.
    pub prompt_logprob_token_ids: Option<Vec<Vec<i32>>>,
    /// First causal prompt row to score; `None` scores from the first row.
    pub prompt_logprob_start: Option<u32>,
    /// Minimum probability threshold for token sampling. `None` means no
    /// explicit user override.
    pub min_p: Option<f32>,
    /// Frequency penalty applied by the sampler. `None` means no explicit user
    /// override.
    pub frequency_penalty: Option<f32>,
    /// Presence penalty applied by the sampler. `None` means no explicit user
    /// override.
    pub presence_penalty: Option<f32>,
    /// Repetition penalty applied by the sampler. `None` means no explicit user
    /// override.
    pub repetition_penalty: Option<f32>,
    /// Parameters for detecting repetitive N-gram patterns. `None` means no
    /// explicit user override.
    pub repetition_detection: Option<RepetitionDetectionParams>,
    /// Explicit stop token IDs provided by the caller. `None` means no explicit
    /// user override.
    pub stop_token_ids: Option<Vec<u32>>,
    /// If true, do not stop on the model's primary EOS token.
    pub ignore_eos: bool,
    /// Modify the likelihood of specified tokens appearing in the completion.
    /// Keys are token IDs.
    pub logit_bias: Option<HashMap<u32, f32>>,
    /// Restrict output to these token IDs only.
    pub allowed_token_ids: Option<Vec<u32>>,
    /// Words to avoid during generation (tokenized to IDs during lowering).
    pub bad_words: Option<Vec<String>>,
    /// Pre-tokenized sequences to prohibit, in addition to `bad_words`.
    pub bad_words_token_ids: Option<Vec<Vec<u32>>>,
    /// Specific token IDs for which log probabilities should be returned at
    /// each position.
    ///
    /// When set, the engine returns logprobs for exactly these tokens in
    /// addition to the sampled/scored token. Mutually exclusive with
    /// `logprobs` in practice.
    pub logprob_token_ids: Option<Vec<u32>>,
    /// Parameters for configuring structured outputs (guided decoding).
    pub structured_outputs: Option<StructuredOutputsParams>,
    /// If true, bypass reads from the prefix cache for this request (the prompt
    /// will not reuse cached KV blocks from earlier requests, though newly
    /// computed blocks may still populate the cache). `None` defers to
    /// engine-core defaults.
    pub skip_reading_prefix_cache: Option<bool>,
    /// Number of prompt tokens to skip from returned routed-expert data.
    /// `None` returns routing for the whole prompt.
    pub routed_experts_prompt_start: Option<u32>,
    /// Additional request parameters for custom extensions.
    ///
    /// Python's `SamplingParams` names this `extra_args`, which clients of the
    /// token generate API send.
    #[serde(alias = "extra_args")]
    pub vllm_xargs: Option<HashMap<String, Value>>,
    /// Number of newly generated tokens to batch into each streamed output.
    /// Raises the interval above the frontend-level `--stream-interval`;
    /// values below it are clamped up to it. The first and final outputs are
    /// always emitted immediately.
    pub stream_interval: Option<NonZeroU32>,
}

#[allow(clippy::derivable_impls)] // more explicit
impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: None,
            watermarking: None,
            top_p: None,
            top_k: None,
            seed: None,
            max_tokens: None,
            min_tokens: None,
            thinking_token_budget: None,
            logprobs: None,
            prompt_logprobs: None,
            prompt_logprob_token_ids: None,
            prompt_logprob_start: None,
            min_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            repetition_penalty: None,
            repetition_detection: None,
            stop_token_ids: None,
            ignore_eos: false,
            logit_bias: None,
            allowed_token_ids: None,
            bad_words: None,
            bad_words_token_ids: None,
            logprob_token_ids: None,
            structured_outputs: None,
            skip_reading_prefix_cache: None,
            routed_experts_prompt_start: None,
            vllm_xargs: None,
            stream_interval: None,
        }
    }
}

impl SamplingParams {
    /// vLLM's neutral sampling defaults, set explicitly: temperature 1, no
    /// top-k, top-p or min-p truncation, and no penalties, so the sampler sees
    /// the model's own distribution.
    ///
    /// Unlike [`Self::default`], whose unset fields inherit the model's
    /// generation config during lowering, these lower the same under any
    /// generation config, as with `--generation-config vllm`.
    pub fn neutral() -> Self {
        Self {
            temperature: Some(1.0),
            top_p: Some(1.0),
            top_k: Some(0),
            min_p: Some(0.0),
            frequency_penalty: Some(0.0),
            presence_penalty: Some(0.0),
            repetition_penalty: Some(1.0),
            ..Self::default()
        }
    }

    /// Validate explicit sampling-parameter invariants that do not depend on
    /// model defaults, vocabulary size, or prompt length.
    ///
    /// Lowering still runs the full check after applying model defaults and
    /// engine limits; upper layers such as `vllm-chat` may call this early to
    /// short-circuit before expensive work like template rendering or outbound
    /// media fetches.
    pub fn validate(&self) -> Result<()> {
        crate::lower::sampling::validate_explicit_sampling_params(self)?;
        if let (Some(min_tokens), Some(max_tokens)) = (self.min_tokens, self.max_tokens)
            && min_tokens > max_tokens
        {
            return Err(Error::MinTokensExceedsMaxTokens {
                min_tokens,
                max_tokens,
            });
        }
        crate::lower::normalize_thinking_token_budget(self.thinking_token_budget)?;
        crate::lower::validate_repetition_detection(self.repetition_detection.as_ref())?;
        crate::lower::logprobs::validate_explicit_logprobs(
            self.logprobs,
            self.prompt_logprobs,
            self.logprob_token_ids.as_deref(),
            self.prompt_logprob_token_ids.as_deref(),
            self.prompt_logprob_start,
        )?;
        Ok(())
    }
}

/// One raw text-generation request ready to be tokenized or sent directly to
/// the engine.
#[derive(Debug, Clone, PartialEq)]
pub struct TextRequest {
    /// Stable caller-supplied request ID.
    pub request_id: String,
    /// Prompt text, token IDs, or precomputed embeddings.
    pub prompt: Prompt,
    /// Multimodal inputs prepared by a higher-level frontend. Raw text
    /// requests keep this empty; multimodal chat uses it with pre-tokenized
    /// prompt IDs.
    pub mm_inputs: Option<MmInputs>,
    /// User-facing sampling parameters accepted by `vllm-text`.
    pub sampling_params: SamplingParams,
    /// Incremental detokenization options for the response path.
    pub decode_options: TextDecodeOptions,
    /// Whether to emit intermediate northbound deltas before the terminal
    /// result.
    ///
    /// If `false`, callers only observe the terminal accumulated output. If
    /// `true`, callers may receive zero or more incremental decoded updates
    /// before the final terminal event.
    pub intermediate: bool,
    /// Request scheduling priority (lower means earlier handling; default 0).
    pub priority: i32,
    /// Salt for prefix cache isolation in multi-user environments.
    pub cache_salt: Option<String>,
    /// Prompt-truncation policy resolved by the caller.
    pub prompt_truncation: Option<PromptTruncation>,
    /// Whether to add special tokens (e.g. BOS) during prompt tokenization.
    pub add_special_tokens: bool,
    /// Override data parallel rank.
    pub data_parallel_rank: Option<u32>,
    /// Stable session identity shared by related requests.
    pub session_id: Option<String>,
    /// Optional orchestrator-originated KV hints.
    pub kv_hints: Option<KvHintsEnvelope>,
    /// Reasoning-parser kwargs forwarded to engine-side structured output
    /// logic. The engine consults them only when it owns grammar activation;
    /// see [`Self::reasoning_ended`].
    pub reasoning_parser_kwargs: ReasoningParserKwargs,
    /// Optional engine reasoning-gate override selected by a higher-level frontend.
    ///
    /// `Some(true)` means the structured output grammar covers reasoning from
    /// the first generated token, so the engine masks and advances immediately
    /// instead of waiting for its reasoning parser. Unset for final-output-only
    /// grammars and for requests without a grammar.
    pub reasoning_ended: Option<bool>,
    /// LoRA adapter selected for this request.
    pub lora_request: Option<LoraRequest>,
    /// Wall-clock unix timestamp (seconds) when this request arrived at the
    /// frontend, stamped before render/tokenize to match Python's
    /// renderer-entry arrival_time. When unset, it is stamped before
    /// tokenization.
    pub arrival_time: Option<f64>,
}

impl TextRequest {
    /// Return one minimal valid request fixture for tests.
    pub fn for_test() -> Self {
        Self {
            request_id: "test-request".to_string(),
            prompt: Prompt::Text("test".to_string()),
            mm_inputs: None,
            sampling_params: SamplingParams::default(),
            decode_options: TextDecodeOptions::default(),
            intermediate: true,
            priority: 0,
            cache_salt: None,
            prompt_truncation: None,
            add_special_tokens: false,
            data_parallel_rank: None,
            session_id: None,
            kv_hints: None,
            reasoning_parser_kwargs: Default::default(),
            reasoning_ended: None,
            lora_request: None,
            arrival_time: None,
        }
    }

    /// Validate the minimum invariants before tokenization or request lowering.
    ///
    /// Keep prompt-independent checks shared with `vllm_chat::ChatRequest::validate`
    /// so chat requests short-circuit before rendering and outbound media fetches.
    pub fn validate(&self) -> Result<()> {
        if matches!(&self.prompt, Prompt::TokenIds(ids) if ids.is_empty()) {
            return Err(Error::EmptyPromptTokenIds {
                request_id: self.request_id.clone(),
            });
        }
        if matches!(self.prompt, Prompt::Embeddings(_)) {
            if self.prompt_truncation.is_some() {
                return Err(invalid_prompt_embeds(
                    "truncate_prompt_tokens is not supported",
                ));
            }
            if self.mm_inputs.is_some() {
                return Err(invalid_prompt_embeds("multimodal inputs are not supported"));
            }
            if self.sampling_params.prompt_logprobs.is_some()
                || self.sampling_params.prompt_logprob_token_ids.is_some()
                || self.sampling_params.prompt_logprob_start.is_some()
            {
                return Err(invalid_prompt_embeds("prompt logprobs are not supported"));
            }
        }
        self.sampling_params.validate()?;
        self.decode_options.validate(&self.request_id)?;
        if let Some(salt) = self.cache_salt.as_deref() {
            validate_cache_salt(salt)?;
        }
        if self.mm_inputs.is_some() && self.prompt_truncation.is_some() {
            return Err(Error::TruncateUnsupportedWithMultimodal);
        }
        Ok(())
    }
}

pub(crate) fn invalid_prompt_embeds(message: &str) -> Error {
    vllm_engine_core_client::Error::InvalidPromptEmbeds {
        message: message.to_string(),
    }
    .into()
}

/// Validate a prefix-cache salt before handing it to downstream cache
/// backends, which may use `@`, `/`, `\`, or `\0` as key separators or
/// terminators. Mirrors Python's `validate_cache_salt`, which counts length in
/// code points.
pub fn validate_cache_salt(salt: &str) -> Result<()> {
    const MAX_LEN: usize = 128;
    const FORBIDDEN: [char; 4] = ['@', '/', '\\', '\0'];

    if salt.is_empty() || salt.chars().count() > MAX_LEN || salt.contains(FORBIDDEN) {
        return Err(Error::InvalidCacheSalt);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use vllm_engine_core_client::protocol::tensor::WireTensor;

    #[test]
    fn prompt_embeds_reject_id_only_options() {
        let embeds =
            PromptEmbeds::pure(WireTensor::from_f32(vec![1, 2], vec![0.; 2]).unwrap()).unwrap();
        let cases: [fn(&mut TextRequest); 5] = [
            |r| r.sampling_params.prompt_logprobs = Some(1),
            |r| r.sampling_params.prompt_logprob_token_ids = Some(vec![vec![1]]),
            |r| r.sampling_params.prompt_logprob_start = Some(1),
            |r| r.mm_inputs = Some(MmInputs::Features(vec![])),
            |r| {
                r.prompt_truncation = Some(PromptTruncation {
                    limit: crate::PromptTruncationLimit::Fixed(1),
                    side: crate::TruncationSide::Left,
                });
            },
        ];
        for set_option in cases {
            let mut request = TextRequest {
                prompt: Prompt::Embeddings(embeds.clone()),
                ..TextRequest::for_test()
            };
            set_option(&mut request);
            assert!(matches!(
                request.validate(),
                Err(Error::EngineCore(
                    vllm_engine_core_client::Error::InvalidPromptEmbeds { .. }
                ))
            ));
        }
    }

    #[test]
    fn validate_rejects_unsafe_cache_salt() {
        let max_len = "é".repeat(128);
        for (salt, valid) in [
            ("tenant-a", true),
            (max_len.as_str(), true),
            ("", false),
            (&"a".repeat(129), false),
            ("tenant@a", false),
            ("tenant/a", false),
            ("tenant\\a", false),
            ("tenant\0a", false),
        ] {
            let request = TextRequest {
                cache_salt: Some(salt.to_string()),
                ..TextRequest::for_test()
            };
            let result = request.validate();
            assert_eq!(result.is_ok(), valid, "{salt:?}");
            if let Err(err) = result {
                assert!(err.kind().is_invalid_request());
            }
        }
    }

    #[test]
    fn validate_rejects_empty_stop_string_at_shared_chokepoint() {
        let mut request = TextRequest::for_test();
        request.request_id = "req-empty-stop".to_string();
        request.decode_options.stop_strings = Some(vec!["valid".to_string(), String::new()]);

        let err = request.validate().expect_err("empty stop strings should be rejected");

        assert!(err.kind().is_invalid_request());
        assert!(err.to_string().contains("stop strings cannot be empty"));
        assert!(err.to_string().contains("req-empty-stop"));
    }

    #[test]
    fn validate_enforces_stop_string_limit_at_shared_chokepoint() {
        let mut request = TextRequest::for_test();
        request.decode_options.stop_strings =
            Some(["one", "two", "three", "four"].into_iter().map(str::to_string).collect());
        request.validate().expect("four stop strings should be accepted");

        request.decode_options.stop_strings = Some(
            ["one", "two", "three", "four", "five"]
                .into_iter()
                .map(str::to_string)
                .collect(),
        );
        let err = request.validate().expect_err("five stop strings should be rejected");
        assert_eq!(err.kind(), crate::ErrorKind::invalid_param("stop"));
        assert!(err.to_string().contains("Too many stop strings: 5"));
    }

    #[test]
    fn sampling_params_serialization_omits_unset_fields() {
        let params = SamplingParams {
            max_tokens: Some(64),
            ..Default::default()
        };

        let value = serde_json::to_value(&params).unwrap();
        let obj = value.as_object().unwrap();
        assert!(
            obj.values().all(|v| !v.is_null()),
            "unexpected null in {value}"
        );
        assert_eq!(obj["max_tokens"], 64);

        let back: SamplingParams = serde_json::from_value(value).unwrap();
        assert_eq!(back, params);
    }
}
