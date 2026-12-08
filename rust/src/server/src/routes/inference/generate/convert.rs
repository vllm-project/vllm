// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::num::NonZeroU32;
use std::sync::Once;

use vllm_engine_core_client::protocol::multimodal::MmFeatures;
use vllm_text::{Prompt, TextDecodeOptions, TextRequest};

use super::types::{GenerateOutputMode, GenerateRequest};
use super::validate;
use crate::error::ApiError;
use crate::lora::LoraModelResolution;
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
    /// Public response rendering options for route-layer helpers.
    pub options: ResponseOptions,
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
    let sampling = &request.sampling_params.inner;
    if sampling.logprob_token_ids.is_some() {
        static DEPRECATED_ALIAS: Once = Once::new();
        DEPRECATED_ALIAS.call_once(|| {
            tracing::warn!(
                "sampling_params.logprob_token_ids is deprecated; pass the token IDs as \
                 sampling_params.logprobs instead."
            );
        });
    }
    // Like Python's `SamplingParams.num_logprobs`, token-ID logprobs count too.
    let include_logprobs = sampling.logprobs.is_some()
        || sampling.logprob_token_ids.as_ref().is_some_and(|ids| !ids.is_empty());
    let include_prompt_logprobs = request.sampling_params.inner.prompt_logprobs.is_some();
    let prompt_logprob_start = request.sampling_params.inner.prompt_logprob_start.unwrap_or(0);
    let return_token_ids = request.return_token_ids.unwrap_or(false);
    let output_mode = request.output_mode.unwrap_or_default();
    let stop_strings = request.sampling_params.stop.map(StringOrArray::into_vec);
    // The `tokens` level returns no text, so its output is decoded just to
    // match stop strings. Python decodes it regardless, with the same response.
    let detokenize = request.sampling_params.detokenize.unwrap_or(true)
        && (output_mode == GenerateOutputMode::Text
            || stop_strings.as_ref().is_some_and(|stops| !stops.is_empty()));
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
        options: ResponseOptions {
            include_usage,
            include_continuous_usage,
            include_logprobs,
            include_prompt_logprobs,
            prompt_logprob_start,
            return_token_ids,
            output_mode,
        },
    })
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderMap;
    use serde_json::json;
    use vllm_text::{Logprobs, Prompt, TextDecodeOptions};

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
        assert_eq!(
            prepared.text_request.sampling_params.logprobs,
            Some(Logprobs::TopK(2))
        );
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
    fn prepare_generate_request_returns_token_id_logprobs() {
        for sampling_params in [
            json!({"logprobs": [5, 6]}),
            json!({"logprob_token_ids": [5]}),
        ] {
            let request: GenerateRequest = serde_json::from_value(json!({
                "token_ids": [11, 22],
                "sampling_params": sampling_params.clone(),
            }))
            .expect("parse request");
            let prepared = prepare_generate_request(
                request,
                &served(&["test-model"]),
                ResolvedRequestContext::default(),
                None,
            )
            .expect("prepare request");
            assert!(prepared.options.include_logprobs, "{sampling_params}");
        }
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
}
