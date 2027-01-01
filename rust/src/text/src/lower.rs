// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashSet};

pub(crate) mod logprobs;
pub(crate) mod sampling;
pub(crate) mod token_ids;

use logprobs::{lower_prompt_logprob_token_ids, validate_logprobs, validate_prompt_logprob_start};
use sampling::{SamplingParamsError, validate_resolved_sampling_params};
use token_ids::{
    TokenIdsError, max_num_bad_words, validate_prompt_token_ids, validate_vocab_range,
};
use vllm_engine_core_client::protocol::sampling::{
    EngineCoreSamplingParams, RepetitionDetectionParams,
};
use vllm_engine_core_client::protocol::structured_outputs::{
    EngineCoreStructuredOutputsParams, StructuredOutputBackend,
};
use vllm_llm::{GenerateRequest, StopStrings};
use vllm_tokenizer::Tokenizer;

use crate::backend::{DefaultMaxTokens, SamplingHints, SamplingLimits};
use crate::error::{Error, Result};
use crate::request::{SamplingParams, TextRequest};

/// One text request after it has been lowered into the raw generate boundary.
#[derive(Debug)]
pub struct PreparedTextRequest {
    /// The high-level request fields still needed for response-side metadata
    /// and decoding options.
    pub text_request: TextRequest,
    /// The southbound request ready to be sent to `vllm-llm`.
    pub generate_request: GenerateRequest,
}

/// Sampling values sent to the engine, after request values, model defaults,
/// and vLLM defaults are resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: u32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl PreparedTextRequest {
    /// Return the resolved sampling values of the generate request.
    pub fn effective_sampling(&self) -> EffectiveSampling {
        let params = &self.generate_request.sampling_params;
        EffectiveSampling {
            temperature: params.temperature,
            top_p: params.top_p,
            max_tokens: params.max_tokens,
            presence_penalty: params.presence_penalty,
            frequency_penalty: params.frequency_penalty,
        }
    }
}

/// Convert a high-level [`TextRequest`] into one lower-level
/// [`GenerateRequest`] ready for the `llm` crate.
pub fn lower_text_request(
    mut request: TextRequest,
    prompt_token_ids: Vec<u32>,
    sampling_hints: SamplingHints,
    sampling_limits: SamplingLimits,
    structured_outputs_backend: StructuredOutputBackend,
    tokenizer: &dyn Tokenizer,
) -> Result<PreparedTextRequest> {
    let prompt_len = prompt_token_ids.len() as u32;
    validate_prompt_token_ids(
        &prompt_token_ids,
        request.mm_inputs.is_some(),
        &sampling_limits,
    )?;
    let skip_special_tokens = &mut request.decode_options.skip_special_tokens;
    *skip_special_tokens = skip_special_tokens.or(sampling_hints.default_skip_special_tokens);

    if request.sampling_params.trace_decode_token_ids.is_some() {
        request.decode_options.stop_strings = None;
        request.decode_options.min_tokens = 0;
    }
    let generate_request = GenerateRequest {
        request_id: request.request_id.clone(),
        prompt_token_ids,
        // Align with Python's response path: decoded output state does not retain
        // `mm_inputs`; move them to the engine request to avoid cloning large
        // multimodal tensor payloads.
        mm_inputs: request.mm_inputs.take(),
        sampling_params: lower_sampling_params(
            SamplingParams {
                // Move large inputs that only lowering reads.
                trace_decode_token_ids: request.sampling_params.trace_decode_token_ids.take(),
                prompt_logprob_token_ids: request.sampling_params.prompt_logprob_token_ids.take(),
                ..request.sampling_params.clone()
            },
            sampling_hints,
            sampling_limits,
            structured_outputs_backend,
            prompt_len,
            tokenizer,
        )?,
        cache_salt: request.cache_salt.clone(),
        priority: request.priority,
        data_parallel_rank: request.data_parallel_rank,
        session_id: request.session_id.clone(),
        kv_hints: request.kv_hints.clone(),
        reasoning_parser_kwargs: Some(request.reasoning_parser_kwargs.clone()),
        reasoning_ended: request.reasoning_ended,
        lora_request: request.lora_request.clone(),
        arrival_time: request.arrival_time,
        trace_headers: None,
        stop_strings: request
            .decode_options
            .stop_strings
            .clone()
            .filter(|strings| !strings.is_empty())
            .map(|strings| StopStrings {
                strings,
                skip_special_tokens: request.decode_options.skip_special_tokens,
            }),
    };

    Ok(PreparedTextRequest {
        text_request: request,
        generate_request,
    })
}

/// Convert [`SamplingParams`] into [`EngineCoreSamplingParams`], enriching
/// omitted user values with tokenizer/model-derived hints when available.
pub fn lower_sampling_params(
    sampling_params: SamplingParams,
    SamplingHints {
        primary_eos_token_id,
        extra_eos_token_ids,
        default_temperature,
        default_top_p,
        default_top_k,
        default_min_p,
        default_repetition_penalty,
        default_presence_penalty,
        default_frequency_penalty,
        default_max_tokens,
        // A decode option, resolved by `lower_text_request`.
        default_skip_special_tokens: _,
    }: SamplingHints,
    sampling_limits: SamplingLimits,
    structured_outputs_backend: StructuredOutputBackend,
    prompt_len: u32,
    tokenizer: &dyn Tokenizer,
) -> Result<EngineCoreSamplingParams> {
    sampling::validate_trace_replay(&sampling_params)?;
    let SamplingParams {
        trace_decode_token_ids,
        temperature,
        watermarking,
        top_p,
        top_k,
        seed,
        max_tokens,
        min_tokens,
        thinking_token_budget,
        logprobs,
        prompt_logprobs,
        prompt_logprob_token_ids,
        prompt_logprob_start,
        min_p,
        frequency_penalty,
        presence_penalty,
        repetition_penalty,
        repetition_detection,
        stop_token_ids,
        ignore_eos,
        logit_bias,
        allowed_token_ids,
        bad_words,
        bad_words_token_ids,
        logprob_token_ids,
        structured_outputs,
        skip_reading_prefix_cache,
        routed_experts_prompt_start,
        vllm_xargs,
        stream_interval,
    } = sampling_params;

    validate_logprobs(
        logprobs,
        prompt_logprobs,
        logprob_token_ids.as_deref(),
        prompt_logprob_token_ids.as_deref(),
        prompt_logprob_start,
        sampling_limits,
    )?;
    validate_prompt_logprob_start(prompt_logprob_start, prompt_len)?;
    validate_repetition_detection(repetition_detection.as_ref())?;
    // Python validates against the (multimodal-expanded) prompt length.
    let routed_experts_prompt_start = routed_experts_prompt_start.unwrap_or(0);
    if routed_experts_prompt_start > prompt_len {
        return Err(SamplingParamsError::RoutedExpertsPromptStartOutOfRange {
            value: routed_experts_prompt_start,
            prompt_len,
        }
        .into());
    }
    // Validate the final constraint against the backend that will compile it:
    // chat may have replaced the user's constraint with a parser-built output
    // grammar.
    let structured_outputs = structured_outputs
        .map(|params| EngineCoreStructuredOutputsParams::new(params, structured_outputs_backend))
        .transpose()?;

    // Mirrors the model-generation-config inheritance used by vLLM's OpenAI chat
    // path: https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/entrypoints/openai/chat_completion/protocol.py#L424-L450
    // If neither the caller nor the model provides a value, fall back to 1.0 — the
    // default used by the Python vLLM OpenAI-compatible API (via
    // `_DEFAULT_SAMPLING_PARAMS`).
    let temperature = temperature.or(default_temperature).unwrap_or(1.0);
    let top_p = top_p.or(default_top_p).unwrap_or(1.0);
    let top_k = top_k.or(default_top_k).unwrap_or(0);
    let min_p = min_p.or(default_min_p).unwrap_or(0.0);
    let repetition_penalty = repetition_penalty.or(default_repetition_penalty).unwrap_or(1.0);
    let presence_penalty = presence_penalty.or(default_presence_penalty).unwrap_or(0.0);
    let frequency_penalty = frequency_penalty.or(default_frequency_penalty).unwrap_or(0.0);
    let max_tokens = resolve_max_tokens(
        max_tokens,
        default_max_tokens,
        sampling_limits.max_model_len,
        prompt_len,
    )?;
    let min_tokens = min_tokens.unwrap_or(0);
    if min_tokens > max_tokens {
        return Err(Error::MinTokensExceedsMaxTokens {
            min_tokens,
            max_tokens,
        });
    }
    let thinking_token_budget = normalize_thinking_token_budget(thinking_token_budget)?;

    let mut stop_token_ids = stop_token_ids.unwrap_or_default();
    let mut all_stop_token_ids = BTreeSet::from_iter(stop_token_ids.iter().copied());
    if let Some(primary_eos_token_id) = primary_eos_token_id {
        all_stop_token_ids.insert(primary_eos_token_id);
    }
    all_stop_token_ids.extend(extra_eos_token_ids.iter().copied());

    if !ignore_eos {
        merge_unique_token_ids(&mut stop_token_ids, extra_eos_token_ids.iter().copied());
    }

    let mut bad_words_token_ids = bad_words_token_ids.unwrap_or_default();
    let raw_bad_words_count = bad_words_token_ids.len();
    if let Some(tokenized) = tokenize_bad_words(bad_words.as_deref(), tokenizer)? {
        bad_words_token_ids.extend(tokenized);
    }

    let mut params = EngineCoreSamplingParams {
        trace_decode_token_ids,
        temperature,
        watermarking: watermarking.unwrap_or(true),
        top_p,
        top_k,
        seed,
        max_tokens,
        min_tokens,
        thinking_token_budget,
        logprobs,
        prompt_logprobs,
        prompt_logprob_token_ids: lower_prompt_logprob_token_ids(
            prompt_logprob_token_ids,
            prompt_logprob_start,
            prompt_len,
            sampling_limits.model_vocab_size,
        )?,
        prompt_logprob_start,
        min_p,
        frequency_penalty,
        presence_penalty,
        repetition_penalty,
        repetition_detection: repetition_detection.filter(|p| !p.is_disabled()),
        stop_token_ids,
        eos_token_id: (!ignore_eos).then_some(primary_eos_token_id).flatten(),
        all_stop_token_ids,
        // Like Python's `SamplingParams.from_optional`, clamp biases to
        // [-100, 100] instead of passing extreme values to the sampler.
        logit_bias: logit_bias.map(|logit_bias| {
            logit_bias
                .into_iter()
                .map(|(token_id, bias)| (token_id, bias.clamp(-100.0, 100.0)))
                .collect()
        }),
        allowed_token_ids,
        bad_words_token_ids: (!bad_words_token_ids.is_empty()).then_some(bad_words_token_ids),
        // TODO: Validate structured-output schemas and regexes before submitting requests to engine-core.
        structured_outputs,
        logprob_token_ids,
        skip_reading_prefix_cache,
        extra_args: vllm_xargs,
        routed_experts_prompt_start,
        stream_interval,
    };
    validate_resolved_sampling_params(&params)?;
    validate_vocab_range(&params, &sampling_limits, raw_bad_words_count)?;
    // Validate the entire trace before truncation. Model defaults, including
    // extra EOS tokens, must not terminate replay early.
    if let Some(trace) = &mut params.trace_decode_token_ids {
        trace.truncate((sampling_limits.max_model_len - prompt_len) as usize);
        params.max_tokens = params.max_tokens.min(trace.len() as u32);
        params.min_tokens = 0;
        params.eos_token_id = None;
        params.stop_token_ids.clear();
        params.all_stop_token_ids.clear();
        params.watermarking = false;
    }
    Ok(params)
}

/// Normalize the user-facing `thinking_token_budget` into the engine value.
///
/// Mirrors Python's `validate_thinking_token_budget`
/// (<https://github.com/vllm-project/vllm/blob/ecf9d83520eb217401b47d8a5451a27c5231b8c2/vllm/sampling_params.py#L35-L55>):
/// `None` and the `-1` "unlimited" sentinel both map to `None`; any other
/// negative value is rejected; non-negative values pass through unchanged. Like
/// Python's `int`, no upper bound is imposed.
pub(crate) fn normalize_thinking_token_budget(value: Option<i64>) -> Result<Option<u64>> {
    match value {
        None | Some(-1) => Ok(None),
        Some(budget) if budget >= 0 => Ok(Some(budget as u64)),
        Some(_) => Err(Error::InvalidThinkingTokenBudget),
    }
}

pub(crate) fn validate_repetition_detection(
    params: Option<&RepetitionDetectionParams>,
) -> Result<()> {
    let Some(params) = params else {
        return Ok(());
    };

    if params.min_pattern_size > params.max_pattern_size {
        return Err(Error::InvalidRepetitionDetection {
            message: format!(
                "`min_pattern_size` must be less than or equal to \
                 `max_pattern_size`, got min_pattern_size={}, \
                 max_pattern_size={}",
                params.min_pattern_size, params.max_pattern_size
            ),
        });
    }
    if params.max_pattern_size > 0 && params.min_count < 2 {
        return Err(Error::InvalidRepetitionDetection {
            message: format!(
                "`min_count` must be at least 2, got min_count={}",
                params.min_count
            ),
        });
    }

    Ok(())
}

/// Convert bad-word strings into token-ID sequences, following the Python vLLM
/// logic in `SamplingParams.update_from_tokenizer()`.
///
/// Each word is encoded both with and without a leading space so that the ban
/// applies regardless of whether the word appears at the beginning or in the
/// middle of generated text (this accounts for tokenizers that use an
/// `add_prefix_space` convention).
///
/// Reference: <https://github.com/vllm-project/vllm/blob/c722f3a5368a9eed2b90c1a14b8eaf17acba3e93/vllm/sampling_params.py#L805-L848>
fn tokenize_bad_words(
    bad_words: Option<&[String]>,
    tokenizer: &dyn Tokenizer,
) -> Result<Option<Vec<Vec<u32>>>> {
    let bad_words = bad_words.unwrap_or_default();
    // Python rejects an empty word when it validates the request, before any
    // word is tokenized.
    if bad_words.iter().any(String::is_empty) {
        return Err(TokenIdsError::EmptyBadWord.into());
    }
    let max_num_bad_words = max_num_bad_words();
    let mut seen = HashSet::new();
    let mut all_token_ids = Vec::new();

    // Like Python, duplicate words are dropped before tokenization.
    for bad_word in bad_words.iter().filter(|word| seen.insert(word.as_str())) {
        // Like Python, both encodings drop the word's leading whitespace.
        let bad_word = bad_word.trim_start();

        // Without a leading space we always keep the encoding.
        // With a leading space we only keep it when the prefix-space variant produces a
        // distinct first token but the same sequence length — this mirrors the Python
        // dedup condition that avoids redundant entries.
        let without_space = tokenizer.encode(bad_word, false)?;
        let with_space = tokenizer.encode(&format!(" {bad_word}"), false)?;

        // Only the unprefixed encoding is required; an empty prefixed one is
        // skipped.
        let Some(&first) = without_space.first() else {
            return Err(TokenIdsError::EmptyBadWordTokenization.into());
        };
        let keep_with_space = !with_space.is_empty()
            && with_space[0] != first
            && with_space.len() == without_space.len();
        for token_ids in std::iter::once(without_space).chain(keep_with_space.then_some(with_space))
        {
            all_token_ids.push(token_ids);
            // Like Python, stop tokenizing as soon as the cap is exceeded.
            if all_token_ids.len() > max_num_bad_words {
                return Err(TokenIdsError::TooManyTokenizedBadWords {
                    count: all_token_ids.len(),
                    max: max_num_bad_words,
                }
                .into());
            }
        }
    }

    Ok((!all_token_ids.is_empty()).then_some(all_token_ids))
}

/// Resolve the effective `max_tokens` for generation, mirroring vLLM Python's
/// `get_max_tokens()` in `vllm/entrypoints/utils.py`.
///
/// Takes the minimum of the requested (or default) value and
/// `max_model_len - prompt_len`; a cap in [`DefaultMaxTokens`] also bounds
/// the requested value.
pub fn resolve_max_tokens(
    user_max_tokens: Option<u32>,
    default_max_tokens: Option<DefaultMaxTokens>,
    max_model_len: u32,
    prompt_len: u32,
) -> Result<u32> {
    if user_max_tokens == Some(0) {
        return Err(SamplingParamsError::InvalidMaxTokens.into());
    }
    match prompt_len.cmp(&max_model_len) {
        Ordering::Greater => {
            return Err(Error::PromptTooLong {
                max_model_len,
                prompt_len,
            });
        }
        // Python accepts this prompt and then rejects the resulting
        // `max_tokens=0`.
        Ordering::Equal => return Err(Error::PromptFillsContext { max_model_len }),
        Ordering::Less => {}
    }
    let model_max_tokens = max_model_len - prompt_len;

    let request_max_tokens = match default_max_tokens {
        None => user_max_tokens,
        Some(DefaultMaxTokens::Fallback(fallback)) => Some(user_max_tokens.unwrap_or(fallback)),
        Some(DefaultMaxTokens::Cap(cap)) => Some(user_max_tokens.map_or(cap, |n| n.min(cap))),
        Some(DefaultMaxTokens::FallbackAndCap { fallback, cap }) => {
            Some(user_max_tokens.unwrap_or(fallback).min(cap))
        }
    };
    let resolved = request_max_tokens.map_or(model_max_tokens, |n| n.min(model_max_tokens));
    if resolved == 0 {
        return Err(SamplingParamsError::InvalidMaxTokens.into());
    }
    Ok(resolved)
}

fn merge_unique_token_ids(
    stop_token_ids: &mut Vec<u32>,
    extra_token_ids: impl Iterator<Item = u32>,
) {
    // Keep user-provided ordering stable while still folding in backend-derived EOS
    // aliases.
    for token_id in extra_token_ids {
        if !stop_token_ids.contains(&token_id) {
            stop_token_ids.push(token_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::collections::{BTreeSet, HashMap};
    use std::num::NonZeroU32;

    use thiserror_ext::AsReport as _;
    use vllm_engine_core_client::protocol::kv_hints::{KvHintAction, KvHintsEnvelope};
    use vllm_engine_core_client::protocol::multimodal::{
        MmFeatureSpec, MmModality, PlaceholderRange,
    };
    use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;
    use vllm_engine_core_client::protocol::tensor::WireNdArray;
    use vllm_llm::MmInputs;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::*;
    use crate::backend::hf::{HfTextBackend, ResolvedModelFiles};
    use crate::backend::{GenerationConfigMode, SamplingHints, TextBackend as _};
    use crate::error::{LogprobsError, SamplingParamsError, TokenIdsError};
    use crate::request::{Prompt, TextRequest};

    fn stub_tokenizer() -> TestTokenizer {
        TestTokenizer::new()
    }

    fn sample_request() -> TextRequest {
        TextRequest {
            prompt: Prompt::TokenIds(vec![1, 2, 3]),
            request_id: "text-1".to_string(),
            ..TextRequest::for_test()
        }
    }

    fn sample_sampling_hints() -> SamplingHints {
        SamplingHints {
            primary_eos_token_id: Some(99),
            extra_eos_token_ids: BTreeSet::from([77]),
            default_temperature: None,
            default_top_p: None,
            default_top_k: None,
            default_min_p: None,
            default_repetition_penalty: None,
            default_presence_penalty: None,
            default_frequency_penalty: None,
            default_max_tokens: None,
            default_skip_special_tokens: None,
        }
    }

    fn sample_sampling_limits() -> SamplingLimits {
        SamplingLimits {
            max_model_len: 1_000_000,
            max_logprobs: SamplingLimits::DEFAULT_MAX_LOGPROBS,
            model_vocab_size: 1000,
            tokenizer_vocab_size: 2000,
        }
    }

    fn lower_sampling_params_with_limits(
        sampling_params: SamplingParams,
        sampling_limits: SamplingLimits,
    ) -> Result<EngineCoreSamplingParams> {
        lower_sampling_params(
            sampling_params,
            SamplingHints {
                primary_eos_token_id: None,
                extra_eos_token_ids: BTreeSet::new(),
                default_temperature: None,
                default_top_p: None,
                default_top_k: None,
                default_min_p: None,
                default_repetition_penalty: None,
                default_presence_penalty: None,
                default_frequency_penalty: None,
                default_max_tokens: None,
                default_skip_special_tokens: None,
            },
            sampling_limits,
            StructuredOutputBackend::Xgrammar,
            3,
            &stub_tokenizer(),
        )
    }

    #[test]
    fn trace_replay_limits_generation_without_disabling_logprobs() {
        for (max_tokens, expected) in [(None, 3), (Some(2), 2)] {
            let params = lower_sampling_params_with_limits(
                SamplingParams {
                    trace_decode_token_ids: Some(vec![7, 8, 9]),
                    max_tokens,
                    logprobs: Some(3),
                    ..Default::default()
                },
                sample_sampling_limits(),
            )
            .unwrap();
            assert_eq!(params.max_tokens, expected);
            assert_eq!(params.logprobs, Some(3));
        }
    }

    #[test]
    fn trace_replay_rejects_incompatible_parameters() {
        use serde_json::json;

        for (parameter, value) in [
            ("prompt_logprobs", json!(0)),
            ("prompt_logprob_token_ids", json!([[7]])),
            ("structured_outputs", json!({"regex": "a+"})),
            (
                "repetition_detection",
                json!({"min_pattern_size": 2, "max_pattern_size": 4, "min_count": 2}),
            ),
            ("thinking_token_budget", json!(1)),
            ("bad_words", json!(["bad"])),
            ("bad_words_token_ids", json!([[7]])),
        ] {
            let params = serde_json::from_value(json!({
                "trace_decode_token_ids": [7],
                (parameter): value,
            }))
            .unwrap();
            let error =
                lower_sampling_params_with_limits(params, sample_sampling_limits()).unwrap_err();
            let Error::SamplingParams(error) = error else {
                panic!("unexpected error for {parameter}: {error}");
            };
            assert_eq!(
                error,
                SamplingParamsError::IncompatibleWithTrace { parameter }
            );
        }
    }

    #[test]
    fn trace_replay_validates_the_full_trace_before_truncation() {
        let limits = SamplingLimits {
            max_model_len: 4,
            ..sample_sampling_limits()
        };
        for trace in [vec![], vec![7, 1000]] {
            let error = lower_sampling_params_with_limits(
                SamplingParams {
                    trace_decode_token_ids: Some(trace),
                    ..Default::default()
                },
                limits,
            )
            .unwrap_err();
            assert_eq!(
                error.kind(),
                crate::ErrorKind::invalid_param("trace_decode_token_ids")
            );
        }
    }

    #[test]
    fn lower_sampling_params_validates_routed_experts_prompt_start() {
        let lower = |start: Option<u32>| {
            lower_sampling_params_with_limits(
                SamplingParams {
                    routed_experts_prompt_start: start,
                    ..Default::default()
                },
                sample_sampling_limits(),
            )
            .map(|params| params.routed_experts_prompt_start)
        };
        // The prompt has 3 tokens; like Python, accept [0, prompt_len].
        assert_eq!(lower(None).unwrap(), 0);
        assert_eq!(lower(Some(3)).unwrap(), 3);
        let error = lower(Some(4)).unwrap_err();
        assert!(error.kind().is_invalid_request());
        assert!(error.to_string().contains("routed_experts_prompt_start"));
    }

    #[test]
    fn lower_sampling_params_normalizes_thinking_token_budget() {
        let lower = |budget: Option<i64>| {
            lower_sampling_params_with_limits(
                SamplingParams {
                    thinking_token_budget: budget,
                    ..SamplingParams::default()
                },
                sample_sampling_limits(),
            )
        };

        // Non-negative budgets (including 0) pass through unchanged.
        assert_eq!(lower(Some(256)).unwrap().thinking_token_budget, Some(256));
        assert_eq!(lower(Some(0)).unwrap().thinking_token_budget, Some(0));
        // `None` and the `-1` "unlimited" sentinel both disable the budget.
        assert_eq!(lower(None).unwrap().thinking_token_budget, None);
        assert_eq!(lower(Some(-1)).unwrap().thinking_token_budget, None);
        // No upper bound is imposed, matching Python's `int`.
        assert_eq!(
            lower(Some(i64::from(u32::MAX) + 1)).unwrap().thinking_token_budget,
            Some(u64::from(u32::MAX) + 1)
        );
        // Other negatives are rejected.
        assert_matches!(lower(Some(-2)), Err(Error::InvalidThinkingTokenBudget));
    }

    #[test]
    fn lower_sampling_params_clamps_logit_bias() {
        let params = lower_sampling_params_with_limits(
            SamplingParams {
                logit_bias: Some(HashMap::from([(5, 250.0), (6, -300.0), (7, 1.5)])),
                ..SamplingParams::default()
            },
            sample_sampling_limits(),
        )
        .expect("lower logit_bias");

        assert_eq!(
            params.logit_bias,
            Some(HashMap::from([(5, 100.0), (6, -100.0), (7, 1.5)]))
        );
    }

    #[test]
    fn lower_sampling_params_rejects_min_tokens_above_resolved_max_tokens() {
        let error = lower_sampling_params_with_limits(
            SamplingParams {
                max_tokens: Some(4),
                min_tokens: Some(5),
                ..SamplingParams::default()
            },
            sample_sampling_limits(),
        )
        .unwrap_err();

        assert_matches!(
            error,
            Error::MinTokensExceedsMaxTokens {
                min_tokens: 5,
                max_tokens: 4,
            }
        );
    }

    #[test]
    fn lower_sampling_params_preserves_zero_min_tokens() {
        let params = lower_sampling_params_with_limits(
            SamplingParams {
                min_tokens: Some(0),
                ..SamplingParams::default()
            },
            sample_sampling_limits(),
        )
        .expect("lower zero min_tokens");

        assert_eq!(params.min_tokens, 0);
    }

    #[test]
    fn lower_sampling_params_validates_against_configured_backend() {
        let lower = |backend| {
            lower_sampling_params(
                SamplingParams {
                    structured_outputs: Some(StructuredOutputsParams::json(serde_json::json!({
                        "type": "integer",
                        "multipleOf": 2,
                    }))),
                    ..Default::default()
                },
                SamplingHints::default(),
                sample_sampling_limits(),
                backend,
                3,
                &stub_tokenizer(),
            )
        };

        let error = lower(StructuredOutputBackend::Xgrammar).unwrap_err();
        assert!(error.kind().is_invalid_request());
        assert!(error.to_report_string().contains("not supported by xgrammar"));

        let params = lower(StructuredOutputBackend::Guidance).unwrap();
        assert_eq!(
            params.structured_outputs.unwrap().backend,
            StructuredOutputBackend::Guidance
        );
    }

    #[test]
    fn lower_sampling_params_validates_repetition_detection() {
        let lower = |repetition_detection| {
            lower_sampling_params_with_limits(
                SamplingParams {
                    repetition_detection,
                    ..SamplingParams::default()
                },
                sample_sampling_limits(),
            )
        };

        let enabled = RepetitionDetectionParams {
            max_pattern_size: 4,
            min_pattern_size: 2,
            min_count: 2,
        };
        assert_eq!(
            lower(Some(enabled.clone())).unwrap().repetition_detection,
            Some(enabled)
        );

        let disabled = RepetitionDetectionParams {
            max_pattern_size: 0,
            min_pattern_size: 0,
            min_count: 0,
        };
        assert_eq!(lower(Some(disabled)).unwrap().repetition_detection, None);

        let error = lower(Some(RepetitionDetectionParams {
            max_pattern_size: 1,
            min_pattern_size: 2,
            min_count: 2,
        }))
        .unwrap_err();
        let Error::InvalidRepetitionDetection { message } = error else {
            panic!("expected repetition_detection validation error");
        };
        assert!(message.contains("min_pattern_size=2"));
        assert!(message.contains("max_pattern_size=1"));

        let error = lower(Some(RepetitionDetectionParams {
            max_pattern_size: 1,
            min_pattern_size: 1,
            min_count: 1,
        }))
        .unwrap_err();
        let Error::InvalidRepetitionDetection { message } = error else {
            panic!("expected repetition_detection validation error");
        };
        assert!(message.contains("min_count=1"));
    }

    #[test]
    fn lower_sampling_params_rejects_invalid_sampling_ranges() {
        let cases = [
            (
                "temperature",
                SamplingParams {
                    temperature: Some(5.0),
                    ..SamplingParams::default()
                },
            ),
            (
                "top_p",
                SamplingParams {
                    top_p: Some(0.0),
                    ..SamplingParams::default()
                },
            ),
            (
                "min_p",
                SamplingParams {
                    min_p: Some(2.0),
                    ..SamplingParams::default()
                },
            ),
            (
                "repetition_penalty",
                SamplingParams {
                    repetition_penalty: Some(0.0),
                    ..SamplingParams::default()
                },
            ),
            (
                "frequency_penalty",
                SamplingParams {
                    frequency_penalty: Some(100.0),
                    ..SamplingParams::default()
                },
            ),
            (
                "presence_penalty",
                SamplingParams {
                    presence_penalty: Some(100.0),
                    ..SamplingParams::default()
                },
            ),
        ];

        for (expected_parameter, sampling_params) in cases {
            let error =
                lower_sampling_params_with_limits(sampling_params, sample_sampling_limits())
                    .unwrap_err();

            assert_matches!(
                error,
                Error::SamplingParams(SamplingParamsError::OutOfRange {
                    parameter,
                    ..
                }) if parameter == expected_parameter,
                "{expected_parameter} should be rejected"
            );
        }
    }

    #[test]
    fn lower_sampling_params_rejects_non_finite_sampling_values() {
        for (expected_parameter, sampling_params) in [
            (
                "temperature",
                SamplingParams {
                    temperature: Some(f32::INFINITY),
                    ..SamplingParams::default()
                },
            ),
            (
                "repetition_penalty",
                SamplingParams {
                    repetition_penalty: Some(f32::NAN),
                    ..SamplingParams::default()
                },
            ),
        ] {
            let error =
                lower_sampling_params_with_limits(sampling_params, sample_sampling_limits())
                    .unwrap_err();

            assert_matches!(
                error,
                Error::SamplingParams(SamplingParamsError::NotFinite {
                    parameter,
                    ..
                }) if parameter == expected_parameter,
                "{expected_parameter} should reject non-finite values"
            );
        }
    }

    #[test]
    fn lower_sampling_params_accepts_python_compatible_repetition_penalty_above_two() {
        let params = lower_sampling_params_with_limits(
            SamplingParams {
                repetition_penalty: Some(2.5),
                ..SamplingParams::default()
            },
            sample_sampling_limits(),
        )
        .unwrap();

        assert_eq!(params.repetition_penalty, 2.5);
    }

    #[test]
    fn lower_text_request_applies_python_style_eos_hints() {
        let prepared = lower_text_request(
            sample_request(),
            vec![1, 2, 3],
            sample_sampling_hints(),
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            &stub_tokenizer(),
        )
        .unwrap();

        let params = prepared.generate_request.sampling_params;
        expect_test::expect![[r#"
            EngineCoreSamplingParams {
                temperature: 1.0,
                watermarking: true,
                top_p: 1.0,
                top_k: 0,
                seed: None,
                max_tokens: 999997,
                min_tokens: 0,
                thinking_token_budget: None,
                logprobs: None,
                prompt_logprobs: None,
                prompt_logprob_token_ids: None,
                prompt_logprob_start: None,
                min_p: 0.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                repetition_penalty: 1.0,
                repetition_detection: None,
                stop_token_ids: [
                    77,
                ],
                eos_token_id: Some(
                    99,
                ),
                all_stop_token_ids: {
                    77,
                    99,
                },
                logit_bias: None,
                allowed_token_ids: None,
                bad_words_token_ids: None,
                structured_outputs: None,
                logprob_token_ids: None,
                skip_reading_prefix_cache: None,
                extra_args: None,
                routed_experts_prompt_start: 0,
                trace_decode_token_ids: None,
                stream_interval: None,
            }
        "#]]
        .assert_debug_eq(&params);
    }

    #[test]
    fn lower_text_request_respects_ignore_eos_for_stop_token_ids() {
        let mut request = sample_request();
        request.sampling_params.ignore_eos = true;

        let prepared = lower_text_request(
            request,
            vec![1, 2, 3],
            sample_sampling_hints(),
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            &stub_tokenizer(),
        )
        .unwrap();

        let params = prepared.generate_request.sampling_params;
        expect_test::expect![[r#"
            EngineCoreSamplingParams {
                temperature: 1.0,
                watermarking: true,
                top_p: 1.0,
                top_k: 0,
                seed: None,
                max_tokens: 999997,
                min_tokens: 0,
                thinking_token_budget: None,
                logprobs: None,
                prompt_logprobs: None,
                prompt_logprob_token_ids: None,
                prompt_logprob_start: None,
                min_p: 0.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                repetition_penalty: 1.0,
                repetition_detection: None,
                stop_token_ids: [],
                eos_token_id: None,
                all_stop_token_ids: {
                    77,
                    99,
                },
                logit_bias: None,
                allowed_token_ids: None,
                bad_words_token_ids: None,
                structured_outputs: None,
                logprob_token_ids: None,
                skip_reading_prefix_cache: None,
                extra_args: None,
                routed_experts_prompt_start: 0,
                trace_decode_token_ids: None,
                stream_interval: None,
            }
        "#]]
        .assert_debug_eq(&params);
    }

    #[test]
    fn lower_text_request_moves_multimodal_features_to_generate_request() {
        let features = vec![MmFeatureSpec {
            data: None,
            modality: MmModality::Image,
            identifier: "image-1".to_string(),
            mm_position: PlaceholderRange {
                offset: 2,
                length: 4,
                is_embed: None,
            },
            mm_hash: Some("hash-1".to_string()),
            is_metadata_only: false,
        }];
        let mut request = sample_request();
        request.mm_inputs = Some(MmInputs::Features(features.clone()));

        let prepared = lower_text_request(
            request,
            vec![1, 2, 3],
            sample_sampling_hints(),
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            &stub_tokenizer(),
        )
        .unwrap();

        assert_eq!(
            prepared.generate_request.mm_inputs,
            Some(MmInputs::Features(features))
        );
        assert_eq!(prepared.text_request.mm_inputs, None);
    }

    #[test]
    fn lower_text_request_bounds_prompt_token_ids_by_model_vocab() {
        fn lower(
            prompt_token_ids: Vec<u32>,
            model_vocab_size: usize,
            tokenizer_vocab_size: usize,
            has_multimodal_inputs: bool,
        ) -> Result<PreparedTextRequest> {
            let mut request = sample_request();
            if has_multimodal_inputs {
                request.mm_inputs = Some(MmInputs::Features(vec![MmFeatureSpec {
                    data: None,
                    modality: MmModality::Image,
                    identifier: "image-1".to_string(),
                    mm_position: PlaceholderRange {
                        offset: 0,
                        length: 1,
                        is_embed: None,
                    },
                    mm_hash: Some("hash-1".to_string()),
                    is_metadata_only: false,
                }]));
            }
            lower_text_request(
                request,
                prompt_token_ids,
                sample_sampling_hints(),
                SamplingLimits {
                    model_vocab_size,
                    tokenizer_vocab_size,
                    ..sample_sampling_limits()
                },
                StructuredOutputBackend::Xgrammar,
                &stub_tokenizer(),
            )
        }

        lower(vec![1500], 2000, 1000, false).expect("ids the model embeds are accepted");

        // A text-only prompt embeds every id, so tokenizer-only ids past the
        // model vocab are rejected.
        let error = lower(vec![999, 1000, 1999], 1000, 2000, false).unwrap_err();
        assert_matches!(
            error,
            Error::TokenIds(TokenIdsError::OutOfVocab {
                parameter: "prompt",
                token_ids,
                vocab_size: 1000,
            }) if token_ids == vec![1000, 1999]
        );

        // Multimodal placeholders are replaced before the embedding lookup, so
        // the tokenizer vocab extends the range.
        lower(vec![1500], 1000, 2000, true).expect("tokenizer vocab extends prompt token range");
        let error = lower(vec![2000], 1000, 2000, true).unwrap_err();
        assert_matches!(
            error,
            Error::TokenIds(TokenIdsError::OutOfVocab {
                parameter: "prompt",
                token_ids,
                vocab_size: 2000,
            }) if token_ids == vec![2000]
        );
    }

    #[tokio::test]
    async fn lower_text_request_uses_real_qwen_generation_defaults() {
        let model_id = "Qwen/Qwen3-0.6B";
        let files =
            ResolvedModelFiles::new(model_id, None).await.expect("resolve qwen model files");
        let backend = HfTextBackend::from_resolved_model_files(
            files,
            model_id.to_string(),
            GenerationConfigMode::Auto,
            &Default::default(),
        )
        .expect("load qwen tokenizer and generation config");
        let hints = backend.sampling_hints().expect("collect sampling hints");

        expect_test::expect![[r#"
            SamplingHints {
                primary_eos_token_id: Some(
                    151645,
                ),
                extra_eos_token_ids: {
                    151643,
                },
                default_temperature: Some(
                    0.6,
                ),
                default_top_p: Some(
                    0.95,
                ),
                default_top_k: Some(
                    20,
                ),
                default_min_p: None,
                default_repetition_penalty: None,
                default_presence_penalty: None,
                default_frequency_penalty: None,
                default_max_tokens: None,
                default_skip_special_tokens: None,
            }
        "#]]
        .assert_debug_eq(&hints);

        let prepared = lower_text_request(
            sample_request(),
            vec![1, 2, 3],
            hints,
            SamplingLimits {
                max_model_len: 40960,
                max_logprobs: SamplingLimits::DEFAULT_MAX_LOGPROBS,
                model_vocab_size: backend.model_vocab_size(),
                tokenizer_vocab_size: backend.tokenizer_vocab_size(),
            },
            StructuredOutputBackend::Xgrammar,
            &stub_tokenizer(),
        )
        .expect("lower request");
        let params = prepared.generate_request.sampling_params;

        expect_test::expect![[r#"
            EngineCoreSamplingParams {
                temperature: 0.6,
                watermarking: true,
                top_p: 0.95,
                top_k: 20,
                seed: None,
                max_tokens: 40957,
                min_tokens: 0,
                thinking_token_budget: None,
                logprobs: None,
                prompt_logprobs: None,
                prompt_logprob_token_ids: None,
                prompt_logprob_start: None,
                min_p: 0.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                repetition_penalty: 1.0,
                repetition_detection: None,
                stop_token_ids: [
                    151643,
                ],
                eos_token_id: Some(
                    151645,
                ),
                all_stop_token_ids: {
                    151643,
                    151645,
                },
                logit_bias: None,
                allowed_token_ids: None,
                bad_words_token_ids: None,
                structured_outputs: None,
                logprob_token_ids: None,
                skip_reading_prefix_cache: None,
                extra_args: None,
                routed_experts_prompt_start: 0,
                trace_decode_token_ids: None,
                stream_interval: None,
            }
        "#]]
        .assert_debug_eq(&params);
    }

    #[test]
    fn lower_sampling_params_preserves_explicit_stop_token_ids_in_all_stop_set() {
        let sampling_params = SamplingParams {
            stop_token_ids: Some(vec![11, 77]),
            ..SamplingParams::default()
        };

        let params = lower_sampling_params(
            sampling_params,
            SamplingHints {
                primary_eos_token_id: Some(99),
                extra_eos_token_ids: BTreeSet::from([77, 88]),
                default_temperature: None,
                default_top_p: None,
                default_top_k: None,
                default_min_p: None,
                default_repetition_penalty: None,
                default_presence_penalty: None,
                default_frequency_penalty: None,
                default_max_tokens: None,
                default_skip_special_tokens: None,
            },
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            3,
            &stub_tokenizer(),
        )
        .unwrap();

        expect_test::expect![[r#"
            EngineCoreSamplingParams {
                temperature: 1.0,
                watermarking: true,
                top_p: 1.0,
                top_k: 0,
                seed: None,
                max_tokens: 999997,
                min_tokens: 0,
                thinking_token_budget: None,
                logprobs: None,
                prompt_logprobs: None,
                prompt_logprob_token_ids: None,
                prompt_logprob_start: None,
                min_p: 0.0,
                frequency_penalty: 0.0,
                presence_penalty: 0.0,
                repetition_penalty: 1.0,
                repetition_detection: None,
                stop_token_ids: [
                    11,
                    77,
                    88,
                ],
                eos_token_id: Some(
                    99,
                ),
                all_stop_token_ids: {
                    11,
                    77,
                    88,
                    99,
                },
                logit_bias: None,
                allowed_token_ids: None,
                bad_words_token_ids: None,
                structured_outputs: None,
                logprob_token_ids: None,
                skip_reading_prefix_cache: None,
                extra_args: None,
                routed_experts_prompt_start: 0,
                trace_decode_token_ids: None,
                stream_interval: None,
            }
        "#]]
        .assert_debug_eq(&params);
    }

    #[test]
    fn lower_sampling_params_prefers_user_values_over_generation_defaults() {
        let sampling_params = SamplingParams {
            temperature: Some(0.2),
            top_p: Some(0.3),
            top_k: Some(4),
            max_tokens: Some(32),
            min_tokens: Some(2),
            presence_penalty: Some(0.25),
            frequency_penalty: Some(0.75),
            ..Default::default()
        };

        let params = lower_sampling_params(
            sampling_params,
            SamplingHints {
                primary_eos_token_id: None,
                extra_eos_token_ids: BTreeSet::new(),
                default_temperature: Some(0.8),
                default_top_p: Some(0.9),
                default_top_k: Some(12),
                default_min_p: Some(0.1),
                default_repetition_penalty: Some(1.2),
                default_presence_penalty: Some(1.5),
                default_frequency_penalty: Some(0.5),
                default_max_tokens: Some(DefaultMaxTokens::Fallback(128)),
                default_skip_special_tokens: None,
            },
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            3,
            &stub_tokenizer(),
        )
        .unwrap();

        expect_test::expect![[r#"
            EngineCoreSamplingParams {
                temperature: 0.2,
                watermarking: true,
                top_p: 0.3,
                top_k: 4,
                seed: None,
                max_tokens: 32,
                min_tokens: 2,
                thinking_token_budget: None,
                logprobs: None,
                prompt_logprobs: None,
                prompt_logprob_token_ids: None,
                prompt_logprob_start: None,
                min_p: 0.1,
                frequency_penalty: 0.75,
                presence_penalty: 0.25,
                repetition_penalty: 1.2,
                repetition_detection: None,
                stop_token_ids: [],
                eos_token_id: None,
                all_stop_token_ids: {},
                logit_bias: None,
                allowed_token_ids: None,
                bad_words_token_ids: None,
                structured_outputs: None,
                logprob_token_ids: None,
                skip_reading_prefix_cache: None,
                extra_args: None,
                routed_experts_prompt_start: 0,
                trace_decode_token_ids: None,
                stream_interval: None,
            }
        "#]]
        .assert_debug_eq(&params);
    }

    #[test]
    fn lower_sampling_params_passes_logprobs_fields_through() {
        let sampling_params = SamplingParams {
            logprobs: Some(3),
            prompt_logprobs: Some(-1),
            ..Default::default()
        };

        let params = lower_sampling_params(
            sampling_params,
            SamplingHints {
                primary_eos_token_id: None,
                extra_eos_token_ids: BTreeSet::new(),
                default_temperature: None,
                default_top_p: None,
                default_top_k: None,
                default_min_p: None,
                default_repetition_penalty: None,
                default_presence_penalty: None,
                default_frequency_penalty: None,
                default_max_tokens: None,
                default_skip_special_tokens: None,
            },
            SamplingLimits {
                max_logprobs: -1,
                ..sample_sampling_limits()
            },
            StructuredOutputBackend::Xgrammar,
            3,
            &stub_tokenizer(),
        )
        .unwrap();

        assert_eq!(params.logprobs, Some(3));
        assert_eq!(params.prompt_logprobs, Some(-1));
    }

    #[test]
    fn lower_sampling_params_rejects_full_vocab_logprobs_over_default_cap() {
        let error = lower_sampling_params_with_limits(
            SamplingParams {
                logprobs: Some(-1),
                ..Default::default()
            },
            sample_sampling_limits(),
        )
        .unwrap_err();

        assert_matches!(
            error,
            Error::Logprobs(LogprobsError::TooManyCount {
                parameter: "logprobs",
                requested: 1000,
                max_allowed: 20,
            })
        );
    }

    #[test]
    fn lower_sampling_params_expands_full_vocab_logprobs_from_model_vocab() {
        let params = lower_sampling_params_with_limits(
            SamplingParams {
                logprobs: Some(-1),
                ..Default::default()
            },
            SamplingLimits {
                max_logprobs: 1500,
                ..sample_sampling_limits()
            },
        )
        .unwrap();

        assert_eq!(params.logprobs, Some(-1));
    }

    #[test]
    fn lower_sampling_params_rejects_invalid_logprob_token_ids() {
        let error = lower_sampling_params_with_limits(
            SamplingParams {
                logprobs: Some(1),
                logprob_token_ids: Some(vec![1000]),
                ..Default::default()
            },
            sample_sampling_limits(),
        )
        .unwrap_err();

        assert_matches!(
            error,
            Error::TokenIds(TokenIdsError::OutOfVocab {
                parameter: "logprob_token_ids",
                token_ids,
                vocab_size: 1000,
            }) if token_ids == vec![1000]
        );
    }

    #[test]
    fn lower_sampling_params_validates_prompt_logprob_token_ids() {
        let lower = |ids: Option<Vec<Vec<i32>>>, start: Option<u32>| {
            lower_sampling_params_with_limits(
                SamplingParams {
                    prompt_logprob_token_ids: ids,
                    prompt_logprob_start: start,
                    ..Default::default()
                },
                sample_sampling_limits(),
            )
        };
        let rejects = |ids, start| match lower(ids, start) {
            Err(error) => error.to_string(),
            Ok(_) => panic!("expected rejection"),
        };

        let params = lower(Some(vec![vec![1, 2], vec![3]]), None).unwrap();
        assert_eq!(
            params.prompt_logprob_token_ids,
            Some(WireNdArray::from_i32(vec![2, 2], vec![1, 2, 3, -1]).unwrap())
        );
        assert_eq!(
            lower(Some(vec![vec![5]]), Some(1)).unwrap().prompt_logprob_start,
            Some(1)
        );
        let top_k_with_start = lower_sampling_params_with_limits(
            SamplingParams {
                prompt_logprobs: Some(1),
                prompt_logprob_start: Some(1),
                ..Default::default()
            },
            sample_sampling_limits(),
        )
        .unwrap();
        assert_eq!(top_k_with_start.prompt_logprob_start, Some(1));
        expect_test::expect![[r#"
            [
                "prompt_logprob_token_ids must be a non-empty integer array of shape [num_rows, num_ids].",
                "requested prompt_logprob_token_ids of 21, which is greater than max allowed: 20",
                "prompt_logprob_token_ids contain out-of-vocab token ids (-1 pads a row). Vocabulary size: 1000",
                "prompt_logprob_token_ids contain out-of-vocab token ids (-1 pads a row). Vocabulary size: 1000",
                "prompt_logprob_token_ids has 1 rows, but the prompt has 2 scored rows (prompt_len - 1 - prompt_logprob_start).",
                "prompt_logprob_start requires prompt_logprobs or prompt_logprob_token_ids.",
                "prompt_logprob_start must be less than prompt_len - 1 (2) so at least one prompt row is scored.",
            ]
        "#]].assert_debug_eq(&[
            rejects(Some(vec![vec![]]), None),
            rejects(Some(vec![(0..21).collect(), vec![0]]), None),
            rejects(Some(vec![vec![1000], vec![0]]), None),
            rejects(Some(vec![vec![-2], vec![0]]), None),
            rejects(Some(vec![vec![1]]), None),
            rejects(None, Some(0)),
            rejects(Some(vec![vec![1]]), Some(2)),
        ]);
    }

    #[test]
    fn lower_sampling_params_rejects_out_of_vocab_stop_token_ids() {
        let error = lower_sampling_params_with_limits(
            SamplingParams {
                stop_token_ids: Some(vec![999, 1000]),
                ..Default::default()
            },
            sample_sampling_limits(),
        )
        .unwrap_err();

        assert_matches!(
            error,
            Error::TokenIds(TokenIdsError::OutOfVocab {
                parameter: "stop_token_ids",
                token_ids,
                vocab_size: 1000,
            }) if token_ids == vec![1000]
        );
    }

    #[test]
    fn lower_sampling_params_bounds_allowed_token_ids_by_model_vocab() {
        // Tokenizer larger than the model (input-only placeholder tokens): IDs
        // past the model vocabulary are rejected.
        let error = lower_sampling_params_with_limits(
            SamplingParams {
                allowed_token_ids: Some(vec![999, 1000, 1999]),
                ..Default::default()
            },
            sample_sampling_limits(),
        )
        .unwrap_err();

        assert_matches!(
            error,
            Error::TokenIds(TokenIdsError::OutOfVocab {
                parameter: "allowed_token_ids",
                token_ids,
                vocab_size: 1000,
            }) if token_ids == vec![1000, 1999]
        );

        // Model larger than the tokenizer (padded embedding rows, e.g. Qwen3):
        // IDs within the model vocabulary are accepted.
        let params = lower_sampling_params_with_limits(
            SamplingParams {
                allowed_token_ids: Some(vec![1500, 1999]),
                ..Default::default()
            },
            SamplingLimits {
                model_vocab_size: 2000,
                tokenizer_vocab_size: 1000,
                ..sample_sampling_limits()
            },
        )
        .unwrap();
        assert_eq!(params.allowed_token_ids, Some(vec![1500, 1999]));
    }

    #[test]
    fn lower_sampling_params_rejects_empty_allowed_token_ids() {
        let error = lower_sampling_params_with_limits(
            SamplingParams {
                allowed_token_ids: Some(vec![]),
                ..Default::default()
            },
            sample_sampling_limits(),
        )
        .unwrap_err();

        assert_matches!(error, Error::TokenIds(TokenIdsError::EmptyAllowedTokenIds));
    }

    #[test]
    fn lower_sampling_params_rejects_out_of_vocab_bad_words() {
        let tokenizer = TestTokenizer::new().with_regular_token("blocked", 2000);
        for (sampling_params, expected_param) in [
            (
                SamplingParams {
                    bad_words: Some(vec!["blocked".to_string()]),
                    ..Default::default()
                },
                "bad_words",
            ),
            (
                SamplingParams {
                    bad_words_token_ids: Some(vec![vec![1999, 2000]]),
                    ..Default::default()
                },
                "bad_words_token_ids",
            ),
        ] {
            let error = lower_sampling_params(
                sampling_params,
                SamplingHints::default(),
                sample_sampling_limits(),
                StructuredOutputBackend::Xgrammar,
                3,
                &tokenizer,
            )
            .unwrap_err();

            assert_matches!(
                &error,
                Error::TokenIds(TokenIdsError::OutOfVocab {
                    parameter,
                    token_ids,
                    vocab_size: 2000,
                }) if *parameter == expected_param && token_ids == &[2000]
            );
            assert_eq!(
                error.kind(),
                crate::ErrorKind::invalid_param(expected_param)
            );
        }
    }

    #[test]
    fn lower_sampling_params_preserves_raw_bad_words_alongside_strings() {
        let tokenizer = TestTokenizer::new()
            .with_regular_token("blocked", 300)
            .with_regular_token(" blocked", 301);
        for raw in [None, Some(vec![]), Some(vec![vec![7, 11]])] {
            let params = lower_sampling_params(
                SamplingParams {
                    bad_words: Some(vec!["blocked".to_string()]),
                    bad_words_token_ids: raw.clone(),
                    ..Default::default()
                },
                SamplingHints::default(),
                sample_sampling_limits(),
                StructuredOutputBackend::Xgrammar,
                3,
                &tokenizer,
            )
            .unwrap();
            let expected = if raw.as_ref().is_some_and(|ids| !ids.is_empty()) {
                vec![vec![7, 11], vec![300], vec![301]]
            } else {
                vec![vec![300], vec![301]]
            };
            assert_eq!(params.bad_words_token_ids, Some(expected));
        }
        let error = lower_sampling_params_with_limits(
            SamplingParams {
                bad_words_token_ids: Some(vec![vec![]]),
                ..Default::default()
            },
            sample_sampling_limits(),
        )
        .unwrap_err();
        assert_matches!(error, Error::TokenIds(TokenIdsError::EmptyBadWordSequence));
        assert_eq!(
            error.kind(),
            crate::ErrorKind::invalid_param("bad_words_token_ids")
        );

        // Pre-tokenized bad-word OOV and limit errors report
        // `bad_words_token_ids`, while a combined limit failure stays unset.
        let oov = lower_sampling_params_with_limits(
            SamplingParams {
                bad_words_token_ids: Some(vec![vec![99_999]]),
                ..Default::default()
            },
            sample_sampling_limits(),
        )
        .unwrap_err();
        assert_eq!(
            oov.kind(),
            crate::ErrorKind::invalid_param("bad_words_token_ids")
        );

        let too_many_raw = lower_sampling_params_with_limits(
            SamplingParams {
                bad_words_token_ids: Some(vec![vec![7]; 129]),
                ..Default::default()
            },
            sample_sampling_limits(),
        )
        .unwrap_err();
        assert_eq!(
            too_many_raw.kind(),
            crate::ErrorKind::invalid_param("bad_words_token_ids")
        );

        let combined_too_many = lower_sampling_params(
            SamplingParams {
                bad_words: Some(vec!["blocked".to_string()]),
                bad_words_token_ids: Some(vec![vec![7]; 128]),
                ..Default::default()
            },
            SamplingHints::default(),
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            3,
            &tokenizer,
        )
        .unwrap_err();
        assert_matches!(
            combined_too_many,
            Error::TokenIds(TokenIdsError::TooManyBadWords {
                parameter: None,
                ..
            })
        );
        assert_eq!(
            combined_too_many.kind(),
            crate::ErrorKind::invalid_request()
        );
    }

    #[test]
    fn lower_sampling_params_tokenizes_bad_words_like_python() {
        let tokenizer = TestTokenizer::new()
            .with_regular_token("blocked", 300)
            .with_regular_token(" blocked", 301);
        let lower = |bad_words: Vec<String>| {
            lower_sampling_params(
                SamplingParams {
                    bad_words: Some(bad_words),
                    ..Default::default()
                },
                SamplingHints::default(),
                sample_sampling_limits(),
                StructuredOutputBackend::Xgrammar,
                3,
                &tokenizer,
            )
            .map(|params| params.bad_words_token_ids)
            .map_err(|error| error.to_string())
        };

        let words =
            |words: &[&str]| -> Vec<String> { words.iter().map(|word| word.to_string()).collect() };
        // The trailing whitespace-only word would fail tokenization, so the
        // cap error shows that tokenizing stopped at the 129th word.
        let distinct_words: Vec<String> =
            (0..129).map(|i| format!("w{i}")).chain(["  ".to_string()]).collect();

        let cases = [
            // Leading whitespace is dropped before both encodings.
            (words(&[" blocked"]), Ok(Some(vec![vec![300], vec![301]]))),
            (
                words(&["blocked", ""]),
                Err("bad_words cannot contain an empty string."),
            ),
            (
                words(&["blocked", "  "]),
                Err("bad_words entries must tokenize to at least one token."),
            ),
            // Duplicates count once against the cap.
            (
                words(&["blocked"; 200]),
                Ok(Some(vec![vec![300], vec![301]])),
            ),
            (
                distinct_words,
                Err("Too many bad words after tokenization: 129. The max number is 128."),
            ),
        ];
        for (i, (bad_words, expected)) in cases.into_iter().enumerate() {
            assert_eq!(
                lower(bad_words),
                expected.map_err(str::to_string),
                "case {i}"
            );
        }
    }

    #[test]
    fn lower_sampling_params_enforces_bad_words_limits() {
        let tokenizer = TestTokenizer::new()
            .with_regular_token("blocked", 300)
            .with_regular_token(" blocked", 301);
        let lower = |bad_words: Option<Vec<String>>, bad_words_token_ids: Vec<Vec<u32>>| {
            lower_sampling_params(
                SamplingParams {
                    bad_words,
                    bad_words_token_ids: Some(bad_words_token_ids),
                    ..Default::default()
                },
                SamplingHints::default(),
                sample_sampling_limits(),
                StructuredOutputBackend::Xgrammar,
                3,
                &tokenizer,
            )
        };

        lower(None, vec![vec![7; 8]; 128]).unwrap();
        for (bad_words, raw, expected) in [
            (
                None,
                vec![vec![7]; 129],
                "Too many bad words: 129. The max number is 128.",
            ),
            (
                Some(vec!["blocked".to_string()]),
                vec![vec![7]; 127],
                "Too many bad words: 129. The max number is 128.",
            ),
            (
                None,
                vec![vec![7; 1025]],
                "Too many total bad word tokens: 1025. The max is 1024.",
            ),
        ] {
            assert_eq!(lower(bad_words, raw).unwrap_err().to_string(), expected);
        }
    }

    #[test]
    fn lower_sampling_params_rejects_out_of_vocab_logit_bias() {
        let error = lower_sampling_params_with_limits(
            SamplingParams {
                logit_bias: Some(HashMap::from([(1000, 1.0)])),
                ..Default::default()
            },
            sample_sampling_limits(),
        )
        .unwrap_err();

        assert_matches!(
            error,
            Error::TokenIds(TokenIdsError::OutOfVocab {
                parameter: "logit_bias",
                token_ids,
                vocab_size: 1000,
            }) if token_ids == vec![1000]
        );
    }

    #[test]
    fn lower_sampling_params_uses_generation_defaults_when_user_omits_values() {
        let params = lower_sampling_params(
            SamplingParams::default(),
            SamplingHints {
                primary_eos_token_id: None,
                extra_eos_token_ids: BTreeSet::new(),
                default_temperature: Some(0.8),
                default_top_p: Some(0.9),
                default_top_k: Some(12),
                default_min_p: Some(0.1),
                default_repetition_penalty: Some(1.2),
                default_presence_penalty: Some(1.5),
                default_frequency_penalty: Some(0.5),
                default_max_tokens: Some(DefaultMaxTokens::Fallback(128)),
                default_skip_special_tokens: None,
            },
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            3,
            &stub_tokenizer(),
        )
        .unwrap();

        expect_test::expect![[r#"
            EngineCoreSamplingParams {
                temperature: 0.8,
                watermarking: true,
                top_p: 0.9,
                top_k: 12,
                seed: None,
                max_tokens: 128,
                min_tokens: 0,
                thinking_token_budget: None,
                logprobs: None,
                prompt_logprobs: None,
                prompt_logprob_token_ids: None,
                prompt_logprob_start: None,
                min_p: 0.1,
                frequency_penalty: 0.5,
                presence_penalty: 1.5,
                repetition_penalty: 1.2,
                repetition_detection: None,
                stop_token_ids: [],
                eos_token_id: None,
                all_stop_token_ids: {},
                logit_bias: None,
                allowed_token_ids: None,
                bad_words_token_ids: None,
                structured_outputs: None,
                logprob_token_ids: None,
                skip_reading_prefix_cache: None,
                extra_args: None,
                routed_experts_prompt_start: 0,
                trace_decode_token_ids: None,
                stream_interval: None,
            }
        "#]]
        .assert_debug_eq(&params);
    }

    #[test]
    fn neutral_sampling_params_ignore_generation_defaults() {
        let lower = |sampling_params: SamplingParams, sampling_hints| {
            lower_sampling_params(
                SamplingParams {
                    max_tokens: Some(1),
                    ..sampling_params
                },
                sampling_hints,
                sample_sampling_limits(),
                StructuredOutputBackend::Xgrammar,
                3,
                &stub_tokenizer(),
            )
            .unwrap()
        };
        // Every hint is listed, so a new generation default fails to compile
        // here until `SamplingParams::neutral` decides on it.
        let generation_defaults = SamplingHints {
            primary_eos_token_id: None,
            extra_eos_token_ids: BTreeSet::new(),
            default_temperature: Some(0.8),
            default_top_p: Some(0.9),
            default_top_k: Some(12),
            default_min_p: Some(0.1),
            default_repetition_penalty: Some(1.2),
            default_presence_penalty: Some(1.5),
            default_frequency_penalty: Some(0.5),
            default_max_tokens: Some(DefaultMaxTokens::Fallback(128)),
            default_skip_special_tokens: Some(false),
        };

        assert_eq!(
            lower(SamplingParams::neutral(), generation_defaults),
            lower(SamplingParams::default(), SamplingHints::default()),
        );
    }

    #[test]
    fn resolve_max_tokens_applies_the_server_cap_to_client_values() {
        use DefaultMaxTokens::{Cap, Fallback};
        // A client asking for more than the cap is clamped, like Python's
        // `override_max_tokens`; a model fallback does not clamp it.
        assert_eq!(
            resolve_max_tokens(Some(80), Some(Cap(30)), 200, 100).unwrap(),
            30
        );
        assert_eq!(
            resolve_max_tokens(Some(80), Some(Fallback(30)), 200, 100).unwrap(),
            80
        );
        // Unset requests take the cap.
        assert_eq!(
            resolve_max_tokens(None, Some(Cap(30)), 200, 100).unwrap(),
            30
        );
        // The context window still wins when it is tighter than the cap.
        assert_eq!(
            resolve_max_tokens(None, Some(Cap(500)), 200, 100).unwrap(),
            100
        );
        // Smaller client values pass through.
        assert_eq!(
            resolve_max_tokens(Some(10), Some(Cap(30)), 200, 100).unwrap(),
            10
        );
    }

    #[test]
    fn resolve_max_tokens_applies_a_default_below_the_cap() {
        let hint = DefaultMaxTokens::FallbackAndCap {
            fallback: 8,
            cap: 64,
        };
        for (user, expected) in [(None, 8), (Some(32), 32), (Some(80), 64)] {
            let result = resolve_max_tokens(user, Some(hint), 200, 100);
            assert_eq!(result.unwrap(), expected);
        }
    }

    #[test]
    fn resolve_max_tokens_caps_by_model_len() {
        let result = resolve_max_tokens(Some(150), None, 200, 100);
        assert_eq!(result.unwrap(), 100);
    }

    /// Shared lowering only clamps, even a budget above the whole context
    /// window: `/inference/v1/generate` accepts it like Python, while chat and
    /// completions reject it in their HTTP handlers.
    #[test]
    fn resolve_max_tokens_caps_budget_above_model_len() {
        let result = resolve_max_tokens(Some(1000), None, 200, 100);
        assert_eq!(result.unwrap(), 100);
    }

    #[test]
    fn lower_text_request_preserves_non_streaming_request_metadata() {
        let mut request = sample_request();
        request.intermediate = false;

        let prepared = lower_text_request(
            request,
            vec![1, 2, 3],
            sample_sampling_hints(),
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            &stub_tokenizer(),
        )
        .unwrap();

        assert!(!prepared.text_request.intermediate);
        assert_eq!(prepared.generate_request.request_id, "text-1");
    }

    #[test]
    fn lower_text_request_carries_stream_interval_in_sampling_params() {
        let mut request = sample_request();
        request.sampling_params.stream_interval = NonZeroU32::new(4);

        let prepared = lower_text_request(
            request,
            vec![1, 2, 3],
            sample_sampling_hints(),
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            &stub_tokenizer(),
        )
        .unwrap();

        assert_eq!(
            prepared.generate_request.sampling_params.stream_interval,
            NonZeroU32::new(4)
        );
    }

    #[test]
    fn lower_text_request_passes_kv_hints_through() {
        let hints = KvHintsEnvelope {
            protocol_version: "0.1".to_string(),
            message_id: "msg-1".to_string(),
            actions: vec![KvHintAction {
                action_id: "action-1".to_string(),
                action_type: "example.action".to_string(),
                action_version: "1.0".to_string(),
                payload: Default::default(),
            }],
        };
        let request = TextRequest {
            kv_hints: Some(hints.clone()),
            ..sample_request()
        };

        let prepared = lower_text_request(
            request,
            vec![1, 2, 3],
            sample_sampling_hints(),
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            &stub_tokenizer(),
        )
        .unwrap();

        assert_eq!(prepared.generate_request.kv_hints, Some(hints));
    }

    #[test]
    fn lower_text_request_passes_arrival_time_through() {
        let request = TextRequest {
            arrival_time: Some(42.5),
            ..sample_request()
        };

        let prepared = lower_text_request(
            request,
            vec![1, 2, 3],
            sample_sampling_hints(),
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            &stub_tokenizer(),
        )
        .unwrap();

        assert_eq!(prepared.generate_request.arrival_time, Some(42.5));
    }

    #[test]
    fn lower_text_request_leaves_arrival_time_unset_when_absent() {
        let request = TextRequest {
            arrival_time: None,
            ..sample_request()
        };

        let prepared = lower_text_request(
            request,
            vec![1, 2, 3],
            sample_sampling_hints(),
            sample_sampling_limits(),
            StructuredOutputBackend::Xgrammar,
            &stub_tokenizer(),
        )
        .unwrap();

        assert_eq!(prepared.generate_request.arrival_time, None);
    }

    #[test]
    fn resolve_max_tokens_user_smaller_than_model_limit() {
        let result = resolve_max_tokens(Some(50), None, 200, 100);
        assert_eq!(result.unwrap(), 50);
    }

    #[test]
    fn resolve_max_tokens_uses_default_when_user_omits() {
        let result = resolve_max_tokens(None, Some(DefaultMaxTokens::Fallback(64)), 200, 100);
        assert_eq!(result.unwrap(), 64);
    }

    #[test]
    fn resolve_max_tokens_default_capped_by_model_len() {
        let result = resolve_max_tokens(None, Some(DefaultMaxTokens::Fallback(256)), 200, 100);
        assert_eq!(result.unwrap(), 100);
    }

    #[test]
    fn resolve_max_tokens_uses_model_limit_when_user_omits() {
        let result = resolve_max_tokens(None, None, 200, 100);
        assert_eq!(result.unwrap(), 100);
    }

    #[test]
    fn resolve_max_tokens_prompt_too_long() {
        let result = resolve_max_tokens(Some(10), None, 100, 100);
        assert_matches!(
            result,
            Err(Error::PromptFillsContext { max_model_len: 100 })
        );
    }

    #[test]
    fn resolve_max_tokens_rejects_zero() {
        for (user, default) in [
            (Some(0), None),
            (None, Some(DefaultMaxTokens::Fallback(0))),
            (Some(10), Some(DefaultMaxTokens::Cap(0))),
        ] {
            let error = resolve_max_tokens(user, default, 200, 100).unwrap_err();
            assert_matches!(
                error,
                Error::SamplingParams(SamplingParamsError::InvalidMaxTokens)
            );
            assert_eq!(error.kind(), crate::ErrorKind::invalid_param("max_tokens"));
        }
    }

    #[test]
    fn resolve_max_tokens_prompt_exceeds_model_len() {
        let result = resolve_max_tokens(Some(10), None, 100, 200);
        assert_matches!(
            result,
            Err(Error::PromptTooLong {
                max_model_len: 100,
                prompt_len: 200,
            })
        );
    }
}
