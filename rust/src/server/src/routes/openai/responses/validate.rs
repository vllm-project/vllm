// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::types::ResponsesRequest;
use crate::error::{ApiError, bail_invalid_request};

/// Validate Responses API protocol invariants and reject unimplemented request
/// fields.
///
/// Cross-route domain rules (sampling bounds, `max_tokens`, logprobs, token
/// IDs, `cache_salt`, chat messages/tools) belong in `vllm-text` or
/// `vllm-chat`, not here.
///
/// Store-dependent features are rejected because the Rust frontend has no
/// response store (the Python frontend gates them behind
/// `VLLM_ENABLE_RESPONSES_API_STORE=1`):
/// - `store=true` requests still execute, matching the Python frontend's
///   implicit downgrade when the store is disabled; only the combination
///   with `background=true` is rejected.
/// - `previous_response_id` cannot be resolved without a store, and is
///   rejected with a 404 like an unknown response ID would be.
///
/// Errors use the shared frontend envelope with numeric HTTP codes.
pub(super) fn validate_request(request: &ResponsesRequest) -> Result<(), ApiError> {
    if let Some(metadata) = &request.echo.metadata
        && (metadata.len() > 16
            || metadata
                .iter()
                .any(|(key, value)| key.chars().count() > 64 || value.chars().count() > 512))
    {
        bail_invalid_request!(
            param = "metadata",
            "metadata supports at most 16 pairs, with keys up to 64 characters and values up to 512 characters"
        );
    }

    reject_unsupported_fields(request)?;

    Ok(())
}

/// Reject request fields that are accepted for deserialization but not yet
/// implemented in the Rust frontend.
fn reject_unsupported_fields(request: &ResponsesRequest) -> Result<(), ApiError> {
    if request.background.unwrap_or(false) {
        bail_invalid_request!(
            param = "background",
            "background=true requires the Responses API store, which is not \
             supported by this frontend."
        );
    }

    if let Some(response_id) = &request.previous_response_id {
        return Err(super::response_not_found(response_id));
    }

    if request
        .previous_input_messages
        .as_ref()
        .is_some_and(|messages| !messages.is_empty())
    {
        bail_invalid_request!(
            param = "previous_input_messages",
            "previous_input_messages requires Harmony rendering, which is not supported by this frontend."
        );
    }

    if request.prompt.is_some() {
        bail_invalid_request!(param = "prompt", "prompt template is not supported");
    }

    // Accepted no-ops, as in Python: encrypted reasoning is not generated
    // (Codex also replays plaintext reasoning items), hosted tools never run,
    // so they have no outputs to include, and input images are not echoed.
    // TODO: Support `message.output_text.logprobs`.
    const ACCEPTED_INCLUDES: [&str; 5] = [
        "reasoning.encrypted_content",
        "code_interpreter_call.outputs",
        "computer_call_output.output.image_url",
        "file_search_call.results",
        "message.input_image.image_url",
    ];
    if let Some(include) = &request.include
        && let Some(field) =
            include.iter().find(|field| !ACCEPTED_INCLUDES.contains(&field.as_str()))
    {
        bail_invalid_request!(
            param = "include",
            "include value `{field}` is not supported; accepted values: {}",
            ACCEPTED_INCLUDES.join(", ")
        );
    }

    if request.top_logprobs.is_some_and(|count| count != 0) {
        bail_invalid_request!(
            param = "top_logprobs",
            "output logprobs are not supported by this frontend"
        );
    }

    if request.media_io_kwargs.is_some() {
        bail_invalid_request!(
            param = "media_io_kwargs",
            "media_io_kwargs is not supported."
        );
    }

    if request.mm_processor_kwargs.is_some() {
        bail_invalid_request!(
            param = "mm_processor_kwargs",
            "mm_processor_kwargs is not supported."
        );
    }

    if request.enable_response_messages {
        bail_invalid_request!(
            param = "enable_response_messages",
            "enable_response_messages is not supported by this frontend."
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    fn base_request() -> ResponsesRequest {
        serde_json::from_value(json!({
            "input": "hello",
        }))
        .unwrap()
    }

    #[test]
    fn background_true_is_rejected() {
        let mut request = base_request();
        request.background = Some(true);
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, ApiError::InvalidRequest { .. }));
    }

    #[test]
    fn previous_response_id_is_rejected_with_not_found() {
        let mut request = base_request();
        request.previous_response_id = Some("resp_missing".to_string());
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, ApiError::NotFound { .. }));
        assert_eq!(error.status_code(), axum::http::StatusCode::NOT_FOUND);
    }

    #[test]
    fn store_true_without_background_is_accepted() {
        let request = serde_json::from_value(json!({"input": "hello", "store": true})).unwrap();
        assert!(validate_request(&request).is_ok());
    }

    #[test]
    fn prompt_template_is_rejected() {
        let mut request = base_request();
        request.prompt = Some(json!({"id": "ptmpl"}));
        let error = validate_request(&request).unwrap_err();
        assert!(matches!(error, ApiError::InvalidRequest { .. }));
    }

    #[test]
    fn harmony_history_is_rejected() {
        let mut request = base_request();
        request.previous_input_messages = Some(vec![json!({"role": "user", "content": "hi"})]);
        assert!(matches!(
            validate_request(&request),
            Err(ApiError::InvalidRequest { .. })
        ));
    }

    #[test]
    fn spaces_between_special_tokens_false_is_accepted() {
        let mut request = base_request();
        request.spaces_between_special_tokens = false;
        assert!(validate_request(&request).is_ok());
    }

    #[test]
    fn max_tool_calls_is_accepted() {
        let mut request = base_request();
        request.echo.max_tool_calls = Some(1);
        assert!(validate_request(&request).is_ok());
    }

    #[test]
    fn empty_previous_input_messages_are_accepted_as_no_history() {
        let mut request = base_request();
        request.previous_input_messages = Some(vec![]);

        assert!(validate_request(&request).is_ok());
    }

    #[test]
    fn include_accepts_no_op_values_but_not_logprobs() {
        let include = |values: Value| {
            let request = serde_json::from_value(json!({"input": "hello", "include": values}))
                .expect("deserialize request");
            validate_request(&request)
        };

        assert!(
            include(json!([
                "reasoning.encrypted_content",
                "code_interpreter_call.outputs",
                "computer_call_output.output.image_url",
                "file_search_call.results",
                "message.input_image.image_url"
            ]))
            .is_ok()
        );
        for rejected in [
            "message.output_text.logprobs",
            "web_search_call.action.sources",
        ] {
            assert!(include(json!([rejected])).is_err(), "{rejected}");
        }
    }

    #[test]
    fn output_presentation_controls_are_accepted_for_compatibility() {
        let request = serde_json::from_value(json!({
            "input": "hello",
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"summary": "concise"},
            "text": {"verbosity": "low"},
        }))
        .unwrap();
        assert!(validate_request(&request).is_ok());
    }
}
