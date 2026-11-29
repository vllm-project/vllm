// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::num::NonZeroU32;

use vllm_chat::{ChatToolChoice, ResolvedToolContext};
use vllm_engine_core_client::protocol::multimodal::MmFeatures;
use vllm_text::{Prompt, TextDecodeOptions, TextRequest};

use super::types::{GenerateOutputMode, GenerateRequest};
use super::validate;
use crate::error::{ApiError, chat_request_error};
use crate::lora::LoraModelResolution;
use crate::routes::openai::chat_completions::convert::{convert_tool_choice, convert_tools};
use crate::routes::openai::utils::resolve_n;
use crate::routes::openai::utils::types::StringOrArray;
use crate::utils::{ResolvedRequestContext, merge_ec_transfer_params, merge_kv_transfer_params};

/// Lowered generate request plus the response request ID.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PreparedRequest {
    pub request_id: String,
    /// The `model` reported in non-streaming responses.
    pub response_model: String,
    pub text_request: TextRequest,
    /// Number of parallel samples to generate.
    pub n: NonZeroU32,
    pub stream: bool,
    /// Resolved parsing context when `output_mode="derender"`.
    pub derender: Option<PreparedDerender>,
    /// Public response rendering options for route-layer helpers.
    pub options: ResponseOptions,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct PreparedDerender {
    /// Whether the caller explicitly provided `parse_context`.
    pub has_parse_context: bool,
    /// Resolved tool context passed to `vllm-chat` output parsing.
    pub tool_context: ResolvedToolContext,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct DerenderResponseOptions {
    pub include_reasoning: bool,
    pub return_tokens_as_token_ids: Option<bool>,
    pub is_named_tool_choice: bool,
    pub top_logprobs: i32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct ResponseOptions {
    /// Whether the caller asked for the final streamed usage chunk.
    pub include_usage: bool,
    /// Whether the caller asked for usage on every streamed chunk.
    pub include_continuous_usage: bool,
    /// Whether the caller requested output logprobs on generate choices.
    pub include_logprobs: bool,
    /// Whether the caller requested top-level prompt logprobs.
    pub include_prompt_logprobs: bool,
    /// The first scored prompt row; the prompt positions up to it are `None`.
    pub prompt_logprob_start: u32,
    /// Whether the caller requested final prompt token metadata.
    pub return_token_ids: bool,
    /// The response level.
    pub output_mode: GenerateOutputMode,
    /// Derender-specific formatting options when `output_mode="derender"`.
    pub derender: Option<DerenderResponseOptions>,
}

/// Validate and lower one raw generate request into the internal
/// text-generation format.
pub(super) fn prepare_generate_request(
    request: GenerateRequest,
    lora_resolution: &LoraModelResolution,
    ctx: ResolvedRequestContext,
    mm_features: Option<MmFeatures>,
) -> Result<PreparedRequest, ApiError> {
    lora_resolution.model_names.check(request.model.as_deref())?;
    validate::validate_request(&request)?;

    let n = resolve_n(request.sampling_params.n)?;
    let stream = request.stream;
    let include_usage = request
        .stream_options
        .as_ref()
        .and_then(|options| options.include_usage)
        .unwrap_or(false);
    let include_continuous_usage = include_usage
        && request
            .stream_options
            .as_ref()
            .and_then(|options| options.continuous_usage_stats)
            .unwrap_or(false);
    let output_mode = request.output_mode.unwrap_or_default();
    let has_logprob_token_ids = request
        .sampling_params
        .inner
        .logprob_token_ids
        .as_ref()
        .is_some_and(|ids| !ids.is_empty());
    let include_logprobs = request.sampling_params.inner.logprobs.is_some()
        || (output_mode == GenerateOutputMode::Derender && has_logprob_token_ids);
    let include_prompt_logprobs = request.sampling_params.inner.prompt_logprobs.is_some();
    let prompt_logprob_start = request.sampling_params.inner.prompt_logprob_start.unwrap_or(0);
    let return_token_ids = request.return_token_ids.unwrap_or(false);
    let stop_strings = request.sampling_params.stop.map(StringOrArray::into_vec);
    // The `tokens` level returns no text, so its output is decoded just to
    // match stop strings. Python decodes it regardless, with the same response.
    let detokenize = request.sampling_params.detokenize.unwrap_or(true)
        && (output_mode != GenerateOutputMode::Tokens
            || stop_strings.as_ref().is_some_and(|stops| !stops.is_empty()));

    let (derender, derender_options) = if output_mode == GenerateOutputMode::Derender {
        let has_parse_context = request.parse_context.is_some();
        let parse_context = request.parse_context.unwrap_or_default();
        let tools = convert_tools(parse_context.tools)?;
        let tool_choice =
            parse_context.tool_choice.as_ref().map(convert_tool_choice).transpose()?;
        let tool_context = ResolvedToolContext::new(
            &[],
            tools,
            tool_choice,
            parse_context.parallel_tool_calls.unwrap_or(true),
        )
        .map_err(|error| chat_request_error("invalid parse_context", error))?;
        let is_named_tool_choice =
            matches!(tool_context.tool_choice, ChatToolChoice::Function { .. });
        let top_logprobs = if has_logprob_token_ids {
            -1
        } else {
            request.sampling_params.inner.logprobs.unwrap_or(0)
        };
        (
            Some(PreparedDerender {
                has_parse_context,
                tool_context,
            }),
            Some(DerenderResponseOptions {
                include_reasoning: parse_context.include_reasoning,
                return_tokens_as_token_ids: parse_context.return_tokens_as_token_ids,
                is_named_tool_choice,
                top_logprobs,
            }),
        )
    } else {
        (None, None)
    };
    let decode_options = TextDecodeOptions {
        skip_special_tokens: request.sampling_params.skip_special_tokens,
        include_stop_str_in_output: request
            .sampling_params
            .include_stop_str_in_output
            .unwrap_or(false),
        stop_strings,
        min_tokens: request.sampling_params.inner.min_tokens.unwrap_or(0),
        detokenize,
    };
    let mut sampling_params = request.sampling_params.inner;
    sampling_params.vllm_xargs = merge_kv_transfer_params(
        sampling_params.vllm_xargs,
        request.kv_transfer_params.as_ref(),
    );
    sampling_params.vllm_xargs = merge_ec_transfer_params(
        sampling_params.vllm_xargs,
        request.ec_transfer_params.as_ref(),
    );

    let text_request = TextRequest {
        request_id: ctx.request_id.clone(),
        prompt: Prompt::TokenIds(request.token_ids),
        mm_features,
        sampling_params,
        decode_options,
        intermediate: stream,
        prompt_truncation: None,
        priority: ctx.priority.unwrap_or(request.priority),
        cache_salt: request.cache_salt,
        add_special_tokens: false,
        data_parallel_rank: ctx.data_parallel_rank,
        session_id: ctx.session_id,
        kv_hints: None,
        reasoning_parser_kwargs: request.reasoning_parser_kwargs.unwrap_or_default(),
        reasoning_ended: request.reasoning_ended,
        lora_request: lora_resolution.lora_request.clone(),
        arrival_time: None,
    };

    Ok(PreparedRequest {
        request_id: ctx.request_id,
        response_model: lora_resolution.response_model(),
        text_request,
        n,
        stream,
        derender,
        options: ResponseOptions {
            include_usage,
            include_continuous_usage,
            include_logprobs,
            include_prompt_logprobs,
            prompt_logprob_start,
            return_token_ids,
            output_mode,
            derender: derender_options,
        },
    })
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderMap;
    use serde_json::json;
    use vllm_text::{Prompt, TextDecodeOptions};

    use super::prepare_generate_request;
    use crate::lora::LoraModelResolution;
    use crate::model_names::ServedModelNames;
    use crate::routes::inference::generate::types::GenerateRequest;
    use crate::utils::{ResolvedRequestContext, resolve_request_context};

    fn served(names: &[&str]) -> LoraModelResolution {
        LoraModelResolution {
            model_names: ServedModelNames::new(names.iter().map(|s| s.to_string()).collect()),
            lora_request: None,
        }
    }

    #[test]
    fn prepare_generate_request_maps_token_prompt_and_sampling_params() {
        let request: GenerateRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22, 33],
            "priority": -3,
            "cache_salt": "salt",
            "sampling_params": {
                "max_tokens": 7,
                "logprobs": 2,
                "prompt_logprobs": 1,
                "ignore_eos": true,
                "routed_experts_prompt_start": 2
            },
            "kv_transfer_params": {
                "connector": "x"
            }
        }))
        .expect("parse request");

        let prepared = prepare_generate_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            None,
        )
        .expect("prepare");

        assert_eq!(
            prepared.text_request.prompt,
            Prompt::TokenIds(vec![11, 22, 33])
        );
        assert_eq!(prepared.text_request.sampling_params.max_tokens, Some(7));
        assert_eq!(prepared.text_request.sampling_params.logprobs, Some(2));
        assert_eq!(
            prepared.text_request.sampling_params.prompt_logprobs,
            Some(1)
        );
        assert!(prepared.text_request.sampling_params.ignore_eos);
        assert_eq!(
            prepared.text_request.sampling_params.routed_experts_prompt_start,
            Some(2)
        );
        assert_eq!(prepared.text_request.priority, -3);
        assert_eq!(prepared.text_request.cache_salt.as_deref(), Some("salt"));
        assert_eq!(
            prepared
                .text_request
                .sampling_params
                .vllm_xargs
                .and_then(|mut xargs| xargs.remove("kv_transfer_params")),
            Some(json!({"connector": "x"}))
        );
    }

    #[test]
    fn prepare_generate_request_maps_stop_options_to_decode_options() {
        let decode_options = |output_mode: serde_json::Value,
                              sampling_params: serde_json::Value| {
            let request: GenerateRequest = serde_json::from_value(json!({
                "token_ids": [11, 22],
                "output_mode": output_mode,
                "sampling_params": sampling_params,
            }))
            .expect("parse request");
            prepare_generate_request(
                request,
                &served(&["test-model"]),
                ResolvedRequestContext::default(),
                None,
            )
            .expect("prepare request")
            .text_request
            .decode_options
        };

        // Without stop strings there is nothing to decode for.
        assert_eq!(
            decode_options(json!(null), json!({})),
            TextDecodeOptions {
                detokenize: false,
                ..TextDecodeOptions::default()
            }
        );
        // The `text` level returns the decoded output.
        assert_eq!(
            decode_options(json!("text"), json!({})),
            TextDecodeOptions::default()
        );
        assert_eq!(
            decode_options(json!(null), json!({"stop": ["\n"]})),
            TextDecodeOptions {
                stop_strings: Some(vec!["\n".to_string()]),
                ..TextDecodeOptions::default()
            }
        );
        // `detokenize: false` is kept, so the stop strings fail validation.
        assert_eq!(
            decode_options(
                json!(null),
                json!({
                    "stop": "\n",
                    "include_stop_str_in_output": true,
                    "skip_special_tokens": false,
                    "min_tokens": 2,
                    "detokenize": false,
                }),
            ),
            TextDecodeOptions {
                skip_special_tokens: Some(false),
                include_stop_str_in_output: true,
                stop_strings: Some(vec!["\n".to_string()]),
                min_tokens: 2,
                detokenize: false,
            }
        );
    }

    #[test]
    fn prepare_generate_request_header_priority_overrides_body() {
        let request: GenerateRequest = serde_json::from_value(json!({
            "token_ids": [11, 22],
            "sampling_params": {},
            "priority": 10,
        }))
        .expect("parse request");

        let mut headers = HeaderMap::new();
        headers.insert("X-Vllm-Priority", "-5".parse().unwrap());
        let prepared = prepare_generate_request(
            request,
            &served(&["test-model"]),
            resolve_request_context(&headers, "", None).expect("valid headers"),
            None,
        )
        .expect("prepare");
        assert_eq!(prepared.text_request.priority, -5);
    }

    #[test]
    fn prepare_generate_request_accepts_python_extra_args() {
        let request: GenerateRequest = serde_json::from_value(json!({
            "token_ids": [11, 22],
            "sampling_params": {"extra_args": {"custom": 1}},
            "kv_transfer_params": {"connector": "x"}
        }))
        .expect("parse request");

        let prepared = prepare_generate_request(
            request,
            &served(&["test-model"]),
            ResolvedRequestContext::default(),
            None,
        )
        .expect("prepare request");

        let xargs = prepared.text_request.sampling_params.vllm_xargs.expect("xargs");
        assert_eq!(xargs.get("custom"), Some(&json!(1)));
        assert_eq!(
            xargs.get("kv_transfer_params"),
            Some(&json!({"connector": "x"}))
        );
    }

    #[test]
    fn prepare_generate_request_preserves_watermarking_defaults_and_opt_out() {
        // Python's `SamplingParams` declares `watermarking: bool | None`, so an
        // explicit `null` means the same as omitting it.
        for (watermarking, expected) in [
            (None, None),
            (Some(json!(null)), None),
            (Some(json!(true)), Some(true)),
            (Some(json!(false)), Some(false)),
        ] {
            let mut body = json!({
                "token_ids": [11, 22],
                "sampling_params": {}
            });
            if let Some(watermarking) = watermarking {
                body["sampling_params"]["watermarking"] = watermarking;
            }
            let prepared = prepare_generate_request(
                serde_json::from_value(body.clone()).expect("parse request"),
                &served(&["test-model"]),
                ResolvedRequestContext::default(),
                None,
            )
            .expect("prepare request");
            assert_eq!(
                prepared.text_request.sampling_params.watermarking, expected,
                "{body}"
            );
        }
    }

    #[test]
    fn prepare_generate_request_forwards_thinking_token_budget() {
        let request: GenerateRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22, 33],
            "sampling_params": {
                "thinking_token_budget": 64
            }
        }))
        .expect("parse request");

        let prepared = prepare_generate_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            None,
        )
        .expect("prepare");

        // The raw inference route shares `vllm_text::SamplingParams`, so the
        // field is carried through to lowering exactly like the OpenAI routes
        // (normalization/validation then happens in `lower_sampling_params`).
        assert_eq!(
            prepared.text_request.sampling_params.thinking_token_budget,
            Some(64)
        );
    }

    #[test]
    fn prepare_generate_request_forwards_reasoning_controls() {
        for (controls, expected) in [
            (json!({}), (json!({"chat_template_kwargs": {}}), None)),
            (
                json!({
                    "reasoning_ended": false,
                    "reasoning_parser_kwargs": {
                        "chat_template_kwargs": {"enable_thinking": true}
                    }
                }),
                (
                    json!({"chat_template_kwargs": {"enable_thinking": true}}),
                    Some(false),
                ),
            ),
            (
                json!({"reasoning_ended": true, "reasoning_parser_kwargs": {}}),
                (json!({"chat_template_kwargs": {}}), Some(true)),
            ),
        ] {
            let mut body = json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "token_ids": [11, 22, 33],
                "sampling_params": {}
            });
            body.as_object_mut().unwrap().extend(controls.as_object().unwrap().clone());
            let request: GenerateRequest = serde_json::from_value(body).expect("parse request");

            let prepared = prepare_generate_request(
                request,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
                None,
            )
            .expect("prepare");

            assert_eq!(
                (
                    serde_json::to_value(&prepared.text_request.reasoning_parser_kwargs).unwrap(),
                    prepared.text_request.reasoning_ended,
                ),
                expected,
                "controls: {controls}"
            );
        }
    }

    #[test]
    fn prepare_generate_request_gates_continuous_usage_on_include_usage() {
        let request: GenerateRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22],
            "stream": true,
            "stream_options": {
                "continuous_usage_stats": true
            },
            "sampling_params": {}
        }))
        .expect("parse request");

        let prepared = prepare_generate_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            None,
        )
        .expect("prepare");

        assert!(!prepared.options.include_usage);
        assert!(!prepared.options.include_continuous_usage);
    }

    #[test]
    fn prepare_generate_request_derender_lowers_parse_context_and_logprobs() {
        let request: GenerateRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22],
            "output_mode": "derender",
            "sampling_params": {"logprobs": 2},
            "parse_context": {
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                "parallel_tool_calls": false,
                "include_reasoning": false,
                "return_tokens_as_token_ids": true
            }
        }))
        .expect("parse request");
        let prepared = prepare_generate_request(
            request,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            None,
        )
        .expect("prepare");
        assert!(prepared.text_request.decode_options.detokenize);
        let derender_opts = prepared.options.derender.expect("derender opts");
        assert!(!derender_opts.include_reasoning);
        assert_eq!(derender_opts.return_tokens_as_token_ids, Some(true));
        assert!(derender_opts.is_named_tool_choice);
        assert_eq!(derender_opts.top_logprobs, 2);

        // logprob_token_ids keeps all candidates (-1) even when logprobs=1.
        let with_token_ids: GenerateRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22],
            "output_mode": "derender",
            "sampling_params": {"logprobs": 1, "logprob_token_ids": [33]}
        }))
        .expect("parse request");
        let prepared = prepare_generate_request(
            with_token_ids,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            None,
        )
        .expect("prepare");
        assert_eq!(prepared.options.derender.unwrap().top_logprobs, -1);

        // Omitted tool_choice defaults to `none`; unknown named tool_choice is rejected.
        let omitted_choice: GenerateRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22],
            "output_mode": "derender",
            "sampling_params": {},
            "parse_context": {
                "tools": [{"type": "function", "function": {"name": "get_weather"}}]
            }
        }))
        .expect("parse request");
        let prepared = prepare_generate_request(
            omitted_choice,
            &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
            ResolvedRequestContext::default(),
            None,
        )
        .expect("prepare");
        assert_eq!(
            prepared.derender.unwrap().tool_context.tool_choice,
            vllm_chat::ChatToolChoice::None
        );

        let missing_named: GenerateRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22],
            "output_mode": "derender",
            "sampling_params": {},
            "parse_context": {
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": {"type": "function", "function": {"name": "missing"}}
            }
        }))
        .expect("parse request");
        assert!(
            prepare_generate_request(
                missing_named,
                &served(&["Qwen/Qwen1.5-0.5B-Chat"]),
                ResolvedRequestContext::default(),
                None,
            )
            .is_err()
        );
    }
}
