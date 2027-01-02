// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde_json::Value;
use vllm_engine_core_client::protocol::multimodal::MmFeatureSpec;
use vllm_llm::LlmInfo;
use vllm_text::TextDecodeOptions;

use super::types::{GenerateOutputMode, GenerateRequest};
use crate::error::{ApiError, bail_invalid_request};
use crate::mm_wire;

/// Validate raw token-generate protocol invariants and reject unimplemented
/// request fields.
///
/// Cross-route domain rules (sampling bounds, `max_tokens`, logprobs, token
/// IDs, `cache_salt`, prompt length/truncation) belong in `vllm-text`, not
/// here.
pub(crate) fn validate_request(request: &GenerateRequest) -> Result<(), ApiError> {
    if request.output_mode == Some(GenerateOutputMode::Text)
        && request.sampling_params.detokenize == Some(false)
    {
        bail_invalid_request!(
            param = "output_mode",
            "output_mode='text' requires sampling_params.detokenize to be true"
        );
    }

    if request.token_ids.is_empty() {
        bail_invalid_request!(
            param = "token_ids",
            "token_ids must contain at least one token ID."
        );
    }

    if request.stream && request.sampling_params.inner.prompt_logprobs.is_some() {
        bail_invalid_request!(
            param = "sampling_params",
            "`prompt_logprobs` are not available when `stream=true`."
        );
    }

    if request.stream && request.sampling_params.inner.prompt_logprob_token_ids.is_some() {
        bail_invalid_request!(
            param = "sampling_params",
            "`prompt_logprob_token_ids` are not available when `stream=true`."
        );
    }

    reject_unsupported_fields(request)?;

    Ok(())
}

/// Check that a request with metadata-only multimodal items has a transfer that
/// covers them, as Python's `_require_transfer_for_metadata_only` and its
/// serving-side KV consumer check do: EC transfer, or else readable prefill KV
/// (no prompt scoring, no skipped prefix cache, and all embeddings covered) on
/// a KV consumer that accepts missing multimodal embeddings.
pub(crate) fn require_transfer_for_metadata_only(
    request: &GenerateRequest,
    features: &[MmFeatureSpec],
    info: &LlmInfo,
) -> Result<(), ApiError> {
    let mut metadata_only = features.iter().filter(|feature| feature.is_metadata_only).peekable();
    if request.ec_transfer_params.as_ref().is_some_and(|params| !params.is_empty())
        || metadata_only.peek().is_none()
    {
        return Ok(());
    }
    let Some(kv_params) = request
        .kv_transfer_params
        .as_ref()
        .filter(|params| params.get("do_remote_prefill") == Some(&Value::Bool(true)))
    else {
        bail_invalid_request!(
            param = "ec_transfer_params",
            "metadata-only multimodal items require ec_transfer_params or kv_transfer_params with do_remote_prefill=true"
        );
    };

    // FastAPI reports these request-level errors at `body` before checking the consumer role.
    let sampling = &request.sampling_params.inner;
    if sampling.prompt_logprobs.is_some()
        || sampling.prompt_logprob_token_ids.is_some()
        || sampling.skip_reading_prefix_cache == Some(true)
    {
        bail_invalid_request!(
            param = "body",
            "Metadata-only remote prefill requires reading transferred KV. \
             Prompt scoring and skip_reading_prefix_cache require media inputs or an EC consumer."
        );
    }

    // Decode recomputes at least the last token. Connectors may report
    // a shorter prefix when the prefiller stops at a state checkpoint.
    let mut covered_tokens = request.token_ids.len().saturating_sub(1);
    if let Some(remote_tokens) = kv_params
        .get("remote_num_tokens")
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
    {
        covered_tokens = covered_tokens.min(remote_tokens);
    }
    for feature in metadata_only {
        let span = &feature.mm_position;
        let start = covered_tokens.saturating_sub(span.offset);
        if start >= span.length {
            continue;
        }
        if let Some(mask) = &span.is_embed {
            let mask = mm_wire::mask_to_bools(mask)
                .map_err(|error| ApiError::invalid_request(error, Some("features")))?;
            if !mask[start..].contains(&true) {
                continue;
            }
        }
        bail_invalid_request!(
            param = "body",
            "Metadata-only remote prefill cannot end on a media embedding token or leave other \
             media embedding tokens outside transferred KV coverage. Decode needs media inputs \
             or an EC consumer to recompute those tokens."
        );
    }

    // An EC-only consumer also accepts missing embeddings, but no KV reaches it.
    if !(info.is_kv_consumer && info.allow_missing_mm_embeddings) {
        bail_invalid_request!(
            param = "kv_transfer_params",
            "Metadata-only remote prefill requires a multimodal KV consumer."
        );
    }
    Ok(())
}

/// Reject stop strings on an engine that writes auxiliary outputs to an object
/// store, as Python's `prepare_object_request` does: a stop string finishes the
/// request in the frontend, before the engine's terminal output lists the
/// objects.
pub(crate) fn reject_stop_strings_with_aux_objects(
    decode_options: &TextDecodeOptions,
    info: &LlmInfo,
) -> Result<(), ApiError> {
    if info.writes_aux_objects
        && decode_options.stop_strings.as_ref().is_some_and(|stops| !stops.is_empty())
    {
        bail_invalid_request!(
            param = "stop",
            "An engine with AuxOutputConfig.object_key_prefix set does not support stop strings; use stop_token_ids."
        );
    }
    Ok(())
}

/// Reject request fields that are accepted for deserialization but not yet
/// implemented in the Rust frontend.
fn reject_unsupported_fields(request: &GenerateRequest) -> Result<(), ApiError> {
    for (name, value) in [
        ("aux_output_start", request.sampling_params.aux_output_start),
        ("aux_output_end", request.sampling_params.aux_output_end),
    ] {
        if value.is_some() {
            bail_invalid_request!(param = name, "{name} is not supported.");
        }
    }
    if request.sampling_params.trace_decode_token_ids.is_some() {
        bail_invalid_request!(
            param = "trace_decode_token_ids",
            "trace_decode_token_ids is not supported."
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::validate_request;
    use crate::routes::inference::generate::types::GenerateRequest;

    fn base_request() -> GenerateRequest {
        serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22],
            "sampling_params": {}
        }))
        .expect("parse request")
    }

    #[test]
    fn validate_request_accepts_streaming() {
        let request = GenerateRequest {
            stream: true,
            ..base_request()
        };
        validate_request(&request).unwrap();
    }

    /// Python's generate route has no `stream_options` check and ignores the
    /// options when not streaming.
    #[test]
    fn validate_request_accepts_stream_options_without_streaming() {
        let request: GenerateRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22],
            "stream": false,
            "stream_options": {"include_usage": true},
            "sampling_params": {}
        }))
        .expect("parse request");
        validate_request(&request).expect("stream_options without streaming should be ignored");
    }

    /// Like Python, the `text` level needs the output to be detokenized.
    #[test]
    fn validate_request_rejects_text_output_mode_without_detokenize() {
        for (output_mode, detokenize, accepted) in [
            (json!(null), json!(false), true),
            (json!("tokens"), json!(false), true),
            (json!("text"), json!(null), true),
            (json!("text"), json!(true), true),
            (json!("text"), json!(false), false),
        ] {
            let request: GenerateRequest = serde_json::from_value(json!({
                "token_ids": [11, 22],
                "sampling_params": {"detokenize": detokenize},
                "output_mode": output_mode,
            }))
            .expect("parse request");
            assert_eq!(
                validate_request(&request).is_ok(),
                accepted,
                "{output_mode} {detokenize}"
            );
        }
    }

    #[test]
    fn validate_request_rejects_aux_windows() {
        for field in ["aux_output_start", "aux_output_end"] {
            for value in [json!(null), json!(0), json!(35), json!(-1)] {
                let parsed = serde_json::from_value::<GenerateRequest>(json!({
                    "token_ids": [11, 22],
                    "sampling_params": {(field): value},
                }));
                if value == json!(-1) {
                    parsed.unwrap_err();
                } else {
                    assert_eq!(validate_request(&parsed.unwrap()).is_ok(), value.is_null());
                }
            }
        }
    }

    #[test]
    fn validate_request_rejects_trace_decode_token_ids() {
        for (trace_decode_token_ids, accepted) in [(json!(null), true), (json!([7, 8]), false)] {
            let request: GenerateRequest = serde_json::from_value(json!({
                "token_ids": [11, 22],
                "sampling_params": {"trace_decode_token_ids": trace_decode_token_ids},
            }))
            .expect("parse request");
            assert_eq!(
                validate_request(&request).is_ok(),
                accepted,
                "{trace_decode_token_ids}"
            );
        }
    }

    #[test]
    fn validate_request_rejects_empty_token_ids() {
        let request = GenerateRequest {
            token_ids: Vec::new(),
            ..base_request()
        };
        assert!(validate_request(&request).is_err());
    }

    #[test]
    fn validate_request_rejects_streaming_prompt_logprobs() {
        for prompt_logprobs in [0, 1, -1] {
            let request: GenerateRequest = serde_json::from_value(json!({
                "model": "Qwen/Qwen1.5-0.5B-Chat",
                "token_ids": [11, 22],
                "stream": true,
                "sampling_params": {
                    "prompt_logprobs": prompt_logprobs
                }
            }))
            .expect("parse request");
            assert!(validate_request(&request).is_err(), "{prompt_logprobs}");
        }
    }

    #[test]
    fn validate_request_rejects_streaming_prompt_logprob_token_ids() {
        let request: GenerateRequest = serde_json::from_value(json!({
            "token_ids": [11, 22],
            "stream": true,
            "sampling_params": {"prompt_logprob_token_ids": [[1, 2]]}
        }))
        .expect("parse request");
        assert!(validate_request(&request).is_err());
    }

    #[test]
    fn validate_request_accepts_non_stream_prompt_logprobs() {
        let request: GenerateRequest = serde_json::from_value(json!({
            "model": "Qwen/Qwen1.5-0.5B-Chat",
            "token_ids": [11, 22],
            "stream": false,
            "sampling_params": {
                "prompt_logprobs": 1
            }
        }))
        .expect("parse request");
        validate_request(&request).unwrap();
    }
}
