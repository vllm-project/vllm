// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::num::NonZeroU32;

use thiserror_ext::AsReport as _;
use vllm_chat::ChatRequestProcessor;
use vllm_text::{
    BeamSearchParams, Prompt, SamplingParams, TextDecodeOptions, TextRequest, TextRequestProcessor,
};

use super::types::CompletionRequest;
use crate::error::{ApiError, bail_invalid_request, invalid_request, text_request_error};
use crate::lora::LoraModelResolution;
use crate::render::RenderContext;
use crate::routes::openai::completions::validate;
use crate::routes::openai::utils::logprobs::TopLogprobSource;
use crate::routes::openai::utils::structured_outputs::convert_from_response_format_value;
use crate::routes::openai::utils::types::VllmXargs;
use crate::routes::openai::utils::{
    resolve_beam_search, resolve_generation_prompt_truncation, resolve_n,
};
use crate::utils::{
    ResolvedRequestContext, convert_logit_bias, merge_ec_transfer_params, merge_kv_transfer_params,
    resolve_session_id,
};

/// Default `max_tokens` when omitted or null, matching Python vLLM / OpenAI.
const DEFAULT_COMPLETION_MAX_TOKENS: u32 = 16;

/// Lowered completion request plus the public response metadata carried by
/// every SSE chunk.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PreparedRequest {
    /// Stable OpenAI-style request ID, reused as the external text request ID
    /// of a single prompt.
    pub request_id: String,
    /// Public model ID echoed back to the client.
    pub response_model: String,
    /// Number of choices to generate for each prompt.
    pub n: NonZeroU32,
    /// Public response rendering options for route-layer helpers.
    pub options: ResponseOptions,
    /// Set when the request uses beam search.
    pub beam_search: Option<BeamSearchParams>,
    /// The request's prompts, in choice order; never empty.
    pub prompts: Vec<PreparedPrompt>,
}

/// One prompt of a completion request.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PreparedPrompt {
    /// Lowered text request for the shared `vllm-text` facade.
    pub text_request: TextRequest,
    /// Prompt text that should be echoed back northbound when `echo=true`.
    pub echo: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct ResponseOptions {
    pub top_logprob_source: TopLogprobSource,
    /// Whether the caller asked for the final streamed usage chunk.
    pub include_usage: bool,
    /// Whether every streamed chunk should carry cumulative usage.
    pub include_continuous_usage: bool,
    /// Whether the caller requested prompt-only echo via `max_tokens=0`.
    pub prompt_only: bool,
    /// Whether the caller requested output logprobs on completion choices.
    pub requested_logprobs: Option<i32>,
    /// Whether the caller requested choice-level prompt logprobs.
    pub include_prompt_logprobs: bool,
    /// Whether to include token IDs alongside generated text.
    pub return_token_ids: bool,
    /// The request's `return_tokens_as_token_ids`; `None` falls back to the
    /// server's `--return-tokens-as-token-ids`.
    pub return_tokens_as_token_ids: Option<bool>,
    /// Whether to return the weight-version spans on each finished choice.
    pub return_weight_versions: bool,
}

/// Validate and lower one OpenAI completions request into the internal
/// text-generation format.
///
/// `lora_resolution.model_names` must be non-empty; the first entry is used as
/// the base `model` field in responses when no LoRA adapter is selected.
pub(super) fn prepare_completion_request(
    request: CompletionRequest,
    lora_resolution: &LoraModelResolution,
    ctx: ResolvedRequestContext,
    processors: &impl RenderContext,
) -> Result<PreparedRequest, ApiError> {
    lora_resolution.model_names.check(request.model.as_deref())?;
    validate::validate_request(&request)?;
    // Python's message; `prompt_embeds` itself is rejected above. An empty text
    // prompt is left to tokenization, which may still yield a BOS token.
    let Some(prompt) = request.prompt else {
        bail_invalid_request!(
            param = "prompt",
            "Either prompt or prompt_embeds must be provided and non-empty."
        );
    };
    let n = resolve_n(request.n)?;
    let top_logprob_source = TopLogprobSource::for_request(
        request.use_beam_search,
        request.allowed_token_ids.as_deref(),
    );
    let beam_search = resolve_beam_search(request.use_beam_search, n, request.length_penalty);

    let prompt_truncation = resolve_generation_prompt_truncation(
        request.truncate_prompt_tokens,
        request.truncation_side,
    )
    .map_err(|error| text_request_error("invalid prompt truncation", error))?;

    let request_id = ctx.request_id.clone();
    let response_model = lora_resolution.response_model();

    let logprobs = request.logprobs;
    let prompt_only = request.echo && request.max_tokens == Some(0);
    let prompt_logprobs = request.prompt_logprobs.or(if request.echo { logprobs } else { None });
    let include_usage = (request.stream_options.as_ref())
        .and_then(|options| options.include_usage)
        .unwrap_or(false);
    let include_continuous_usage = include_usage
        && request
            .stream_options
            .as_ref()
            .and_then(|options| options.continuous_usage_stats)
            .unwrap_or(false);
    let include_prompt_logprobs = prompt_logprobs.is_some();
    let max_tokens = if prompt_only {
        Some(1)
    } else {
        Some(request.max_tokens.unwrap_or(DEFAULT_COMPLETION_MAX_TOKENS))
    };
    let logprob_token_ids = request.logprob_token_ids.filter(|ids| !ids.is_empty());
    let logprobs = if logprob_token_ids.is_some() {
        None
    } else {
        logprobs
    };

    let structured_outputs =
        convert_from_response_format_value(&request.response_format, &request.structured_outputs)?;
    let session_id = resolve_session_id(
        &ctx,
        request.session_id.as_deref(),
        request.vllm_xargs.as_ref().map(VllmXargs::as_map),
    );

    let echo = request.echo;
    let return_token_ids = request.return_token_ids.unwrap_or(false);
    let text_request = TextRequest {
        request_id: request_id.clone(),
        // Set per prompt below.
        prompt: Prompt::default(),
        mm_inputs: None,
        sampling_params: SamplingParams {
            temperature: request.temperature,
            watermarking: request.watermarking,
            top_p: request.top_p,
            top_k: request.top_k,
            seed: request.seed,
            max_tokens,
            min_tokens: request.min_tokens,
            thinking_token_budget: request.thinking_token_budget,
            logprobs,
            prompt_logprobs,
            prompt_logprob_token_ids: None,
            prompt_logprob_start: None,
            min_p: request.min_p,
            frequency_penalty: request.frequency_penalty,
            presence_penalty: request.presence_penalty,
            repetition_penalty: request.repetition_penalty,
            repetition_detection: request.repetition_detection,
            stop_token_ids: request.stop_token_ids,
            ignore_eos: request.ignore_eos,
            logit_bias: convert_logit_bias(request.logit_bias)?,
            allowed_token_ids: request.allowed_token_ids,
            bad_words: request.bad_words,
            bad_words_token_ids: None,
            logprob_token_ids,
            structured_outputs,
            skip_reading_prefix_cache: None,
            routed_experts_prompt_start: request.routed_experts_prompt_start,
            vllm_xargs: merge_kv_transfer_params(
                merge_ec_transfer_params(
                    request.vllm_xargs.map(VllmXargs::into_inner),
                    request.ec_transfer_params.as_ref(),
                ),
                request.kv_transfer_params.as_ref(),
            ),
            stream_interval: request.stream_interval,
        },
        decode_options: TextDecodeOptions {
            skip_special_tokens: request.skip_special_tokens,
            include_stop_str_in_output: request.include_stop_str_in_output,
            stop_strings: request.stop.map(|stop| stop.into_vec()),
            min_tokens: request.min_tokens.unwrap_or(0),
            detokenize: true,
        },
        intermediate: request.stream,
        prompt_truncation,
        priority: ctx.priority.or(request.priority).unwrap_or(0),
        cache_salt: request.cache_salt,
        add_special_tokens: request.add_special_tokens,
        data_parallel_rank: ctx.data_parallel_rank,
        session_id,
        kv_hints: None,
        reasoning_parser_kwargs: Default::default(),
        reasoning_ended: None,
        lora_request: lora_resolution.lora_request.clone(),
        arrival_time: None,
    };
    if beam_search.is_some() {
        // Validate the shared parameters before rendering or cloning them for each prompt.
        vllm_text::validate_beam_search_request(
            &text_request.sampling_params,
            &text_request.decode_options,
        )
        .map_err(|error| text_request_error("invalid beam search request", error))?;
    }
    let mut prompts = prompt.into_prompts();
    if let Some(suffix) = &request.suffix {
        if echo {
            bail_invalid_request!(param = "suffix", "Echo is unsupported with suffix.");
        }
        // Truncation could cut off the fill-in-the-middle markers.
        if text_request.prompt_truncation.is_some() {
            bail_invalid_request!(
                param = "suffix",
                "suffix is not supported with truncate_prompt_tokens"
            );
        }
        prompts = render_completion_suffix(prompts, suffix, processors.chat_processor())?;
    }
    // Like Python, each prompt of a batch is its own engine request, with the
    // prompt index appended to the request ID.
    let batched = prompts.len() > 1;
    let prompts = itertools::repeat_n(text_request, prompts.len())
        .zip(prompts)
        .enumerate()
        .map(|(index, (text_request, prompt))| {
            let mut text_request = TextRequest {
                prompt,
                ..text_request
            };
            if batched {
                text_request.request_id = format!("{request_id}-{index}");
            }
            let echo = completion_echo_text(
                &mut text_request,
                echo,
                return_token_ids,
                processors.text_processor(),
            )?;
            Ok(PreparedPrompt { text_request, echo })
        })
        .collect::<Result<_, ApiError>>()?;

    Ok(PreparedRequest {
        request_id,
        response_model,
        n,
        beam_search,
        options: ResponseOptions {
            top_logprob_source,
            include_usage,
            include_continuous_usage,
            prompt_only,
            requested_logprobs: request.logprobs,
            include_prompt_logprobs,
            return_token_ids,
            return_tokens_as_token_ids: request.return_tokens_as_token_ids,
            return_weight_versions: request.return_weight_versions.unwrap_or(false),
        },
        prompts,
    })
}

/// Render each text prompt with the completion `suffix` into the model's
/// fill-in-the-middle prompt, like Python's `OnlineRenderer`.
fn render_completion_suffix(
    prompts: Vec<Prompt>,
    suffix: &str,
    chat_processor: &ChatRequestProcessor,
) -> Result<Vec<Prompt>, ApiError> {
    prompts
        .into_iter()
        .map(|prompt| {
            let Prompt::Text(prompt) = prompt else {
                bail_invalid_request!(
                    param = "suffix",
                    "suffix requires text prompt input for FIM completion rendering"
                );
            };
            let rendered =
                chat_processor.render_completion_suffix(&prompt, suffix).ok_or_else(|| {
                    invalid_request!(
                        param = "suffix",
                        "suffix is only supported for models with FIM completion rendering"
                    )
                })?;
            Ok(Prompt::Text(rendered))
        })
        .collect()
}

/// Return the prompt text to echo.
fn completion_echo_text(
    request: &mut TextRequest,
    echo: bool,
    return_token_ids: bool,
    processor: &TextRequestProcessor,
) -> Result<Option<String>, ApiError> {
    if !echo {
        return Ok(None);
    }

    // With `return_token_ids` the prompt goes back as `prompt_token_ids` and is
    // left out of `text`, whether the caller sent text or token IDs.
    if return_token_ids {
        return Ok(Some(String::new()));
    }

    match &request.prompt {
        Prompt::Text(prompt) => return Ok(Some(prompt.clone())),
        Prompt::TokenIds(_) => {}
    }
    // Truncation decides which prompt tokens the engine receives, so apply it
    // now and echo the text of the tokens that remain, like Python's renderer.
    let token_ids = processor
        .tokenize_in_place(request)
        .map_err(|error| text_request_error("failed to prepare the echoed prompt", error))?;
    processor.tokenizer().decode(token_ids, false).map(Some).map_err(|error| {
        ApiError::invalid_request(
            format!(
                "Failed to decode token-ID prompt for echo: {}",
                error.to_report_string()
            ),
            Some("prompt"),
        )
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::sync::Arc;

    use axum::http::HeaderMap;
    use serde_json::json;
    use vllm_chat::{
        ChatBackend, ChatRenderer, ChatRequest, ChatRequestProcessor, DynChatOutputProcessor,
        DynChatRenderer, NewChatOutputProcessorOptions, RenderedPrompt,
    };
    use vllm_llm::MmInputFormat;
    use vllm_text::tokenizer::DynTokenizer;
    use vllm_text::{
        Prompt, PromptTruncation, PromptTruncationLimit, TextBackend, TextRequest,
        TextRequestProcessor, TruncationSide,
    };
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::prepare_completion_request;
    use crate::lora::LoraModelResolution;
    use crate::model_names::ServedModelNames;
    use crate::render::RenderState;
    use crate::routes::openai::completions::types::{CompletionPrompt, CompletionRequest};
    use crate::utils::{ResolvedRequestContext, resolve_request_context};

    impl super::PreparedRequest {
        /// The lowered text request of a single-prompt request.
        fn text_request(&self) -> &TextRequest {
            &self.single_prompt().text_request
        }

        /// The echoed text of a single-prompt request.
        fn echo(&self) -> Option<String> {
            self.single_prompt().echo.clone()
        }

        fn single_prompt(&self) -> &super::PreparedPrompt {
            let [prompt] = self.prompts.as_slice() else {
                panic!("expected a single prompt, got {}", self.prompts.len());
            };
            prompt
        }
    }

    fn request_context(headers: &HeaderMap, request_id: Option<&str>) -> ResolvedRequestContext {
        resolve_request_context(headers, "cmpl-", request_id).expect("valid headers")
    }

    fn served(names: &[&str]) -> LoraModelResolution {
        LoraModelResolution {
            model_names: ServedModelNames::new(names.iter().map(|s| s.to_string()).collect()),
            lora_request: None,
        }
    }

    #[derive(Debug)]
    struct TestTextBackend;

    impl TextBackend for TestTextBackend {
        fn tokenizer(&self) -> DynTokenizer {
            Arc::new(TestTokenizer::new())
        }

        fn model_id(&self) -> &str {
            "Qwen/Qwen1.5-0.5B-Chat"
        }
    }

    /// Completions use the chat backend only for its renderer's
    /// fill-in-the-middle format, which this backend does not have.
    impl ChatBackend for TestTextBackend {
        fn chat_renderer(&self) -> DynChatRenderer {
            Arc::new(Self)
        }

        fn new_chat_output_processor(
            &self,
            _request: &mut ChatRequest,
            _options: NewChatOutputProcessorOptions,
        ) -> vllm_chat::Result<DynChatOutputProcessor> {
            unreachable!("completions do not parse chat output")
        }
    }

    impl ChatRenderer for TestTextBackend {
        fn render(&self, _request: &ChatRequest) -> vllm_chat::Result<RenderedPrompt> {
            unreachable!("completions do not render chat requests")
        }
    }

    fn test_processors() -> RenderState {
        RenderState {
            model: "Qwen/Qwen1.5-0.5B-Chat".to_string(),
            served_model_names: ServedModelNames::new(vec!["Qwen/Qwen1.5-0.5B-Chat".to_string()]),
            max_model_len: Some(64),
            text: TextRequestProcessor::new(Arc::new(TestTextBackend), 64),
            chat: ChatRequestProcessor::new(
                Arc::new(TestTextBackend),
                MmInputFormat::for_test(),
                None,
            ),
            lora_modules: Vec::new(),
        }
    }

    fn base_request_json() -> serde_json::Value {
        json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": true
        })
    }

    #[test]
    fn completion_http_request_deserializes_text_prompt() {
        let request: CompletionRequest =
            serde_json::from_value(base_request_json()).expect("parse request");

        assert_eq!(
            request.prompt,
            Some(CompletionPrompt::Single(Prompt::Text("hello".to_string())))
        );
        assert_eq!(request.model.as_deref(), Some("Qwen/Qwen1.5-0.5B-Chat"));
    }

    #[test]
    fn completion_http_request_defaults_missing_or_null_model() {
        for model in [None, Some(serde_json::Value::Null)] {
            let mut value = base_request_json();
            let object = value.as_object_mut().expect("request object");
            match model {
                Some(model) => {
                    object.insert("model".to_string(), model);
                }
                None => {
                    object.remove("model");
                }
            }

            let request: CompletionRequest =
                serde_json::from_value(value).expect("parse request without model");
            assert!(request.model.is_none());
        }

        let mut value = base_request_json();
        value
            .as_object_mut()
            .expect("request object")
            .insert("model".to_string(), json!(""));
        let request: CompletionRequest = serde_json::from_value(value).expect("parse empty model");
        assert_eq!(request.model.as_deref(), Some(""));
    }

    #[test]
    fn completion_http_request_deserializes_token_id_prompt() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": [11, 22, 33],
            "stream": true,
            "ignore_eos": true,
            "max_tokens": 7
        }))
        .expect("parse request");

        assert_eq!(
            request.prompt,
            Some(CompletionPrompt::Single(Prompt::TokenIds(vec![11, 22, 33])))
        );
        assert_eq!(request.max_tokens, Some(7));
        assert!(request.ignore_eos);
    }

    #[test]
    fn prepare_completion_request_normalizes_top_k_sentinels() {
        for (top_k, expected) in [
            (serde_json::Value::Null, None),
            (json!(-1), Some(0)),
            (json!(0), Some(0)),
            (json!(20), Some(20)),
        ] {
            let mut value = base_request_json();
            value
                .as_object_mut()
                .expect("request object")
                .insert("top_k".to_string(), top_k);
            let request: CompletionRequest = serde_json::from_value(value).expect("parse top_k");
            let prepared = prepare_completion_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
                &test_processors(),
            )
            .expect("prepare top_k");

            assert_eq!(prepared.text_request().sampling_params.top_k, expected);
        }
    }

    #[test]
    fn prepare_completion_request_uses_left_when_side_is_omitted() {
        let mut value = base_request_json();
        value
            .as_object_mut()
            .expect("request object")
            .insert("truncate_prompt_tokens".to_string(), json!(-1));
        let request = serde_json::from_value(value).expect("parse truncation");
        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare truncation");

        assert_eq!(
            prepared.text_request().prompt_truncation,
            Some(PromptTruncation {
                limit: PromptTruncationLimit::InputBudget,
                side: TruncationSide::Left,
            })
        );
    }

    #[test]
    fn prepare_completion_request_defaults_absent_or_null_max_tokens() {
        for value in [
            base_request_json(),
            json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "prompt": "hello",
                "stream": true,
                "max_tokens": null
            }),
        ] {
            let request: CompletionRequest = serde_json::from_value(value).expect("parse request");
            assert_eq!(request.max_tokens, None);
            let prepared = prepare_completion_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
                &test_processors(),
            )
            .expect("prepare request");
            assert_eq!(prepared.text_request().sampling_params.max_tokens, Some(16));
        }
    }

    #[test]
    fn prepare_completion_request_maps_sampling_fields() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": [11, 22, 33],
            "stream": true,
            "stream_options": {"include_usage": true},
            "max_tokens": 7,
            "logprobs": 2,
            "top_p": 0.9,
            "top_k": 42,
            "min_p": 0.1,
            "frequency_penalty": 0.2,
            "presence_penalty": 0.3,
            "repetition_penalty": 1.1,
            "bad_words": ["hello"],
            "ignore_eos": true,
            "skip_special_tokens": false,
            "stream_interval": 4
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");

        assert!(prepared.options.include_usage);
        assert_eq!(
            prepared.text_request().prompt,
            Prompt::TokenIds(vec![11, 22, 33])
        );
        assert_eq!(prepared.text_request().sampling_params.max_tokens, Some(7));
        assert_eq!(prepared.text_request().sampling_params.logprobs, Some(2));
        assert_eq!(prepared.text_request().sampling_params.top_p, Some(0.9));
        assert_eq!(prepared.text_request().sampling_params.top_k, Some(42));
        assert_eq!(prepared.text_request().sampling_params.min_p, Some(0.1));
        assert_eq!(
            prepared.text_request().sampling_params.frequency_penalty,
            Some(0.2)
        );
        assert_eq!(
            prepared.text_request().sampling_params.presence_penalty,
            Some(0.3)
        );
        assert_eq!(
            prepared.text_request().sampling_params.repetition_penalty,
            Some(1.1)
        );
        assert_eq!(
            prepared.text_request().sampling_params.bad_words,
            Some(vec!["hello".to_string()])
        );
        assert!(prepared.text_request().sampling_params.ignore_eos);
        assert_eq!(
            prepared.text_request().decode_options.skip_special_tokens,
            Some(false)
        );
        assert_eq!(
            prepared.text_request().sampling_params.stream_interval,
            NonZeroU32::new(4)
        );
    }

    #[test]
    fn beam_search_rejects_oversized_allowlist_before_rendering_batched_prompts() {
        let request = serde_json::from_value(json!({
            "prompt": ["first", "second"],
            "suffix": "tail",
            "use_beam_search": true,
            "allowed_token_ids": vec![7; vllm_text::SamplingLimits::MAX_LOGPROB_TOKEN_IDS + 1],
        }))
        .unwrap();
        let error = prepare_completion_request(
            request,
            &served(&["test-model"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .unwrap_err();
        // This backend cannot render a suffix. The allowlist error must win.
        assert!(
            matches!(
                error,
                crate::error::ApiError::InvalidRequest {
                    param: Some("logprob_token_ids"),
                    ..
                }
            ),
            "{error:?}"
        );
    }

    #[test]
    fn prepare_completion_request_passes_through_thinking_token_budget() {
        let prepare = |budget: serde_json::Value| {
            let request: CompletionRequest = serde_json::from_value(json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "prompt": "hello",
                "thinking_token_budget": budget,
            }))
            .expect("parse request");
            prepare_completion_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
                &test_processors(),
            )
            .expect("prepare")
            .text_request()
            .sampling_params
            .thinking_token_budget
        };

        // The convert layer forwards the raw value verbatim (including the `-1`
        // "unlimited" sentinel); normalization/validation happens during
        // lowering (see `vllm_text::lower`).
        assert_eq!(prepare(json!(64)), Some(64));
        assert_eq!(prepare(json!(-1)), Some(-1));
        assert_eq!(prepare(json!(null)), None);
    }

    #[test]
    fn prepare_completion_request_maps_stream_usage_and_token_format_options() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": true,
            "stream_options": {
                "include_usage": true,
                "continuous_usage_stats": true
            },
            "return_tokens_as_token_ids": true
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");

        assert!(prepared.options.include_usage);
        assert!(prepared.options.include_continuous_usage);
        assert_eq!(prepared.options.return_tokens_as_token_ids, Some(true));
    }

    #[test]
    fn prepare_completion_request_gates_continuous_usage_on_include_usage() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": true,
            "stream_options": {
                "continuous_usage_stats": true
            }
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");

        assert!(!prepared.options.include_usage);
        assert!(!prepared.options.include_continuous_usage);
    }

    #[test]
    fn prepare_completion_request_accepts_text_echo() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": true,
            "echo": true,
            "max_tokens": 7
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");

        assert_eq!(prepared.echo(), Some("hello".to_string()));
        assert_eq!(prepared.text_request().sampling_params.max_tokens, Some(7));
        assert!(!prepared.options.prompt_only);
    }

    #[test]
    fn prepare_completion_request_lowers_prompt_only_echo_as_one_internal_token() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": false,
            "echo": true,
            "max_tokens": 0
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");

        assert!(prepared.options.prompt_only);
        assert_eq!(prepared.echo(), Some("hello".to_string()));
        assert_eq!(prepared.text_request().sampling_params.max_tokens, Some(1));
    }

    #[test]
    fn prepare_completion_request_enables_prompt_logprobs_for_stream_prompt_only_echo() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "echo": true,
            "stream": true,
            "max_tokens": 0,
            "logprobs": 3
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");

        assert!(prepared.options.prompt_only);
        assert_eq!(prepared.text_request().sampling_params.logprobs, Some(3));
        assert_eq!(
            prepared.text_request().sampling_params.prompt_logprobs,
            Some(3)
        );
    }

    #[test]
    fn prepare_completion_request_enables_prompt_logprobs_for_non_stream_echo() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "echo": true,
            "stream": false,
            "logprobs": 3
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");

        assert_eq!(prepared.text_request().sampling_params.logprobs, Some(3));
        assert_eq!(
            prepared.text_request().sampling_params.prompt_logprobs,
            Some(3)
        );
    }

    #[test]
    fn prepare_completion_request_decodes_token_id_prompt_echo() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": [104, 101, 108, 108, 111],
            "stream": true,
            "echo": true
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");

        assert_eq!(prepared.echo(), Some("hello".to_string()));
        assert_eq!(
            prepared.text_request().prompt,
            Prompt::TokenIds(vec![104, 101, 108, 108, 111])
        );
    }

    #[test]
    fn prepare_completion_request_drops_text_echo_with_return_token_ids() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": true,
            "echo": true,
            "return_token_ids": true
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");

        // The prompt goes back as `prompt_token_ids`, so it stays out of `text`.
        assert_eq!(prepared.echo(), Some(String::new()));
        assert!(prepared.options.return_token_ids);
    }

    #[test]
    fn selected_logprobs_override_completion_top_k_unless_empty() {
        for ids in [vec![10, 20], vec![]] {
            let request = serde_json::from_value(json!({
                "prompt": "hello", "logprobs": 0, "logprob_token_ids": ids,
            }))
            .unwrap();
            let prepared = prepare_completion_request(
                request,
                &served(&["test-model"]),
                ResolvedRequestContext::default(),
                &test_processors(),
            )
            .unwrap();
            let params = &prepared.text_request().sampling_params;
            let selected = !ids.is_empty();
            assert_eq!(params.logprob_token_ids, selected.then_some(ids));
            assert_eq!(params.logprobs, (!selected).then_some(0));
            assert_eq!(prepared.options.requested_logprobs, Some(0));
        }
    }

    #[test]
    fn prepare_completion_request_accepts_logprobs_fields() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": false,
            "logprobs": 1,
            "prompt_logprobs": 2
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");
        assert_eq!(prepared.text_request().sampling_params.logprobs, Some(1));
        assert_eq!(
            prepared.text_request().sampling_params.prompt_logprobs,
            Some(2)
        );
    }

    #[test]
    fn prepare_completion_request_accepts_full_vocab_logprobs() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": false,
            "logprobs": -1
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare full-vocabulary logprobs");

        assert_eq!(prepared.text_request().sampling_params.logprobs, Some(-1));
        assert_eq!(prepared.options.requested_logprobs, Some(-1));
    }

    #[test]
    fn prepare_completion_request_threads_data_parallel_rank() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": false,
        }))
        .expect("parse request");

        let mut headers = HeaderMap::new();
        headers.insert("X-data-parallel-rank", "3".parse().unwrap());
        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            request_context(&headers, None),
            &test_processors(),
        )
        .expect("prepare");
        assert_eq!(prepared.text_request().data_parallel_rank, Some(3));
    }

    #[test]
    fn prepare_completion_request_threads_body_session_id() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": false,
            "session_id": "body-session",
            "vllm_xargs": {"session_id": "xargs-session"},
        }))
        .expect("parse request");

        let mut headers = HeaderMap::new();
        headers.insert("X-Session-ID", "header-session".parse().unwrap());
        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            request_context(&headers, None),
            &test_processors(),
        )
        .expect("prepare");
        assert_eq!(
            prepared.text_request().session_id.as_deref(),
            Some("body-session")
        );
    }

    #[test]
    fn prepare_completion_request_header_priority_overrides_body() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "priority": 10,
        }))
        .expect("parse request");

        let mut headers = HeaderMap::new();
        headers.insert("X-Vllm-Priority", "-5".parse().unwrap());
        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            request_context(&headers, None),
            &test_processors(),
        )
        .expect("prepare");
        assert_eq!(prepared.text_request().priority, -5);
    }

    #[test]
    fn prepare_completion_request_uses_vllm_xargs_session_id_fallback() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": false,
            "vllm_xargs": {"session_id": "xargs-session"},
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");
        assert_eq!(
            prepared.text_request().session_id.as_deref(),
            Some("xargs-session")
        );
    }

    #[test]
    fn prepare_completion_request_ignores_empty_and_non_string_session_id_values() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": false,
            "session_id": "",
            "vllm_xargs": {"session_id": 7},
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");
        assert_eq!(prepared.text_request().session_id, None);
    }

    #[test]
    fn prepare_completion_request_leaves_data_parallel_rank_none_when_absent() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": false,
        }))
        .expect("parse request");

        let prepared = prepare_completion_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            &test_processors(),
        )
        .expect("prepare");
        assert_eq!(prepared.text_request().data_parallel_rank, None);
    }
}
