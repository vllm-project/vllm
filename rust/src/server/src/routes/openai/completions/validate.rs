// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde_json::Value;

use super::types::{CompletionPrompt, CompletionRequest};
use crate::error::{ApiError, bail_invalid_request};
use crate::routes::openai::utils::validate_beam_search;

/// Validate OpenAI completions protocol invariants and reject unimplemented
/// request fields.
///
/// Cross-route domain rules (sampling bounds, `max_tokens`, logprobs, token
/// IDs, `cache_salt`, prompt length/truncation) belong in `vllm-text`, not
/// here.
pub(super) fn validate_request(request: &CompletionRequest) -> Result<(), ApiError> {
    if request.stream_options.as_ref().is_some_and(|options| !options.is_empty()) && !request.stream
    {
        bail_invalid_request!(
            param = "stream_options",
            "stream_options are only supported when stream=true."
        );
    }

    if request.max_tokens == Some(0) && !request.echo {
        bail_invalid_request!(
            param = "max_tokens",
            "max_tokens=0 is only supported when echo=true."
        );
    }

    if request.stream && request.prompt_logprobs.is_some_and(|n| n > 0 || n == -1) {
        bail_invalid_request!(
            param = "prompt_logprobs",
            "`prompt_logprobs` are not available when `stream=true`."
        );
    }

    if request.logprob_token_ids.as_ref().is_some_and(|ids| !ids.is_empty()) {
        if request.logprobs.is_none() {
            bail_invalid_request!(
                param = "logprob_token_ids",
                "when using `logprob_token_ids`, `logprobs` must be set."
            );
        }
        if request.echo && request.max_tokens == Some(0) {
            bail_invalid_request!(
                param = "logprob_token_ids",
                "`logprob_token_ids` is not supported when `echo=True` and \
                 `max_tokens=0` because no output tokens are generated."
            );
        }
    }

    validate_pd_prompt_count(request)?;

    reject_unsupported_fields(request)?;

    Ok(())
}

/// Reject a P/D leg with several prompts, like Python's
/// `check_pd_kv_transfer_prompt_count`: its `kv_transfer_params` describe the KV
/// of one prompt, and every other prompt would be decoded from that KV.
fn validate_pd_prompt_count(request: &CompletionRequest) -> Result<(), ApiError> {
    let is_pd_leg = request.kv_transfer_params.as_ref().is_some_and(|params| {
        ["do_remote_prefill", "do_remote_decode"]
            .iter()
            .any(|key| params.get(*key).and_then(Value::as_bool) == Some(true))
    });
    let prompt_count = request.prompt.as_ref().map_or(0, CompletionPrompt::count);
    if is_pd_leg && prompt_count > 1 {
        bail_invalid_request!(
            param = "kv_transfer_params",
            "Completions with P/D `kv_transfer_params` take a single prompt: one KV transfer \
             cannot serve {prompt_count} prompts."
        );
    }
    Ok(())
}

/// Reject request fields that are accepted for deserialization but not yet
/// implemented in the Rust frontend.
fn reject_unsupported_fields(request: &CompletionRequest) -> Result<(), ApiError> {
    // Python's prompt-presence validator treats an empty `prompt_embeds` list
    // like an absent one; lowering ignores it.
    if (request.prompt_embeds.as_ref())
        .is_some_and(|embeds| !matches!(embeds, Value::Array(embeds) if embeds.is_empty()))
    {
        bail_invalid_request!(param = "prompt_embeds", "prompt_embeds is not supported.");
    }

    validate_beam_search(
        request.use_beam_search,
        request.length_penalty,
        &[
            ("kv_transfer_params", request.kv_transfer_params.is_some()),
            ("ec_transfer_params", request.ec_transfer_params.is_some()),
            (
                "response_format",
                request.response_format.as_ref().is_some_and(|format| {
                    format.get("type").and_then(|kind| kind.as_str()) != Some("text")
                }),
            ),
        ],
    )?;
    if request.use_beam_search {
        if request.stream {
            bail_invalid_request!("Streaming is not currently supported with beam search");
        }
        if request.echo && request.logprobs.is_some() {
            bail_invalid_request!(
                param = "echo",
                "`echo` with `logprobs` is not supported with beam search because beam \
                 search does not compute prompt logprobs."
            );
        }
        // TODO: Python returns the bare prompt as a single choice.
        if request.max_tokens == Some(0) {
            bail_invalid_request!(
                param = "max_tokens",
                "max_tokens=0 is not supported with beam search."
            );
        }
    }

    Ok(())
}

/// Reject a batch of more prompts than `VLLM_MAX_COMPLETION_PROMPTS` allows,
/// like Python's `validate_prompt_list_length`. A single prompt, a flat token-ID
/// list included, is never counted.
pub(super) fn validate_prompt_count(
    prompt: Option<&CompletionPrompt>,
    max_completion_prompts: i64,
) -> Result<(), ApiError> {
    let prompt_count = match prompt {
        Some(CompletionPrompt::Texts(texts)) => texts.len(),
        Some(CompletionPrompt::TokenIds(token_ids)) => token_ids.len(),
        Some(CompletionPrompt::Single(_)) | None => return Ok(()),
    };
    if i64::try_from(prompt_count).map_or(true, |count| count > max_completion_prompts) {
        bail_invalid_request!(
            param = "prompt",
            "prompt list length {prompt_count} exceeds the maximum allowed count of \
             {max_completion_prompts}. To increase this limit, set the \
             VLLM_MAX_COMPLETION_PROMPTS environment variable."
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::{Value, json};

    use super::validate_request;
    use crate::routes::openai::completions::types::CompletionRequest;

    fn base_request() -> CompletionRequest {
        serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": true,
        }))
        .expect("parse request")
    }

    fn non_streaming_request(stream_options: serde_json::Value) -> CompletionRequest {
        serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": "hello",
            "stream": false,
            "stream_options": stream_options,
        }))
        .expect("parse request")
    }

    #[test]
    fn validate_request_accepts_empty_stream_options_without_streaming() {
        let request = non_streaming_request(json!({}));
        validate_request(&request).expect("empty stream_options sets nothing");
    }

    #[test]
    fn validate_request_rejects_stream_options_without_streaming() {
        let cases = [
            json!({"include_usage": false}),
            json!({"continuous_usage_stats": true}),
        ];
        for stream_options in cases {
            let request = non_streaming_request(stream_options.clone());
            assert!(validate_request(&request).is_err(), "{stream_options}");
        }
    }

    #[test]
    fn validate_request_rejects_several_prompts_on_a_pd_leg() {
        let validate = |prompt: &Value, kv_transfer_params: Value| {
            let request: CompletionRequest = serde_json::from_value(json!({
                "prompt": prompt,
                "kv_transfer_params": kv_transfer_params,
            }))
            .expect("parse request");
            validate_request(&request)
        };

        let batches = [json!(["first", "second"]), json!([[1, 2], [3, 4]])];
        for flag in ["do_remote_prefill", "do_remote_decode"] {
            for prompt in &batches {
                let error = validate(prompt, json!({ flag: true })).unwrap_err();
                expect![[r#"
                    InvalidRequest {
                        message: "Completions with P/D `kv_transfer_params` take a single prompt: one KV transfer cannot serve 2 prompts.",
                        param: Some(
                            "kv_transfer_params",
                        ),
                    }
                "#]]
                .assert_debug_eq(&error);
            }
            for prompt in [
                json!("one"),
                json!(["one"]),
                json!([1, 2, 3]),
                json!([[1, 2]]),
            ] {
                validate(&prompt, json!({ flag: true })).unwrap();
            }
        }
        // Hints that apply to every prompt are not a P/D leg.
        for params in [
            json!({"max_offload_tokens": 8}),
            json!({"do_remote_decode": false}),
        ] {
            validate(&batches[0], params).unwrap();
        }
    }

    #[test]
    fn validate_request_accepts_spaces_between_special_tokens_false() {
        let request = CompletionRequest {
            spaces_between_special_tokens: false,
            ..base_request()
        };
        validate_request(&request).unwrap();
    }

    #[test]
    fn validate_request_accepts_logprobs() {
        let request = CompletionRequest {
            logprobs: Some(1),
            ..base_request()
        };
        validate_request(&request).unwrap();
    }

    #[test]
    fn validate_request_accepts_full_vocab_logprobs() {
        let request = CompletionRequest {
            logprobs: Some(-1),
            ..base_request()
        };
        validate_request(&request).unwrap();
    }

    #[test]
    fn validate_request_rejects_only_non_default_length_penalty() {
        let request = CompletionRequest {
            length_penalty: Some(1.0),
            ..base_request()
        };
        validate_request(&request).unwrap();

        let request = CompletionRequest {
            length_penalty: Some(2.0),
            ..base_request()
        };
        assert!(validate_request(&request).is_err());
    }

    #[test]
    fn validate_request_rejects_prompt_embeds() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "prompt": "hello",
            "prompt_embeds": "AAAA",
        }))
        .expect("parse request");
        assert!(validate_request(&request).is_err());

        let request: CompletionRequest = serde_json::from_value(json!({
            "prompt": "hello",
            "prompt_embeds": null,
        }))
        .expect("parse request");
        validate_request(&request).unwrap();

        let request: CompletionRequest = serde_json::from_value(json!({
            "prompt": "hello",
            "prompt_embeds": [],
        }))
        .expect("parse request");
        validate_request(&request).unwrap();
    }

    #[test]
    fn validate_request_rejects_streaming_prompt_logprobs() {
        let request = CompletionRequest {
            prompt_logprobs: Some(1),
            ..base_request()
        };
        assert!(validate_request(&request).is_err());
    }

    #[test]
    fn validate_request_accepts_non_stream_prompt_logprobs() {
        let request = CompletionRequest {
            stream: false,
            prompt_logprobs: Some(-1),
            ..base_request()
        };
        validate_request(&request).unwrap();
    }

    #[test]
    fn validate_request_accepts_prompt_only_echo() {
        let request = CompletionRequest {
            stream: false,
            echo: true,
            max_tokens: Some(0),
            ..base_request()
        };
        validate_request(&request).unwrap();
    }

    #[test]
    fn validate_request_accepts_token_id_prompt_echo() {
        let request: CompletionRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "prompt": [104, 101, 108, 108, 111],
            "stream": true,
            "echo": true,
        }))
        .expect("parse request");

        validate_request(&request).unwrap();
    }

    #[test]
    fn validate_request_rejects_prompt_only_without_echo() {
        let request = CompletionRequest {
            stream: false,
            echo: false,
            max_tokens: Some(0),
            ..base_request()
        };
        assert!(validate_request(&request).is_err());
    }
}
