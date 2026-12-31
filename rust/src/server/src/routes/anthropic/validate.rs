// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde_json::Value;

use super::types::{
    ContextEdit, ContextManagementInput, MessagesInput, MessagesRequest, ThinkingConfig,
};
use crate::error::{ApiError, bail_invalid_request};

pub(super) fn validate_messages_request(request: &MessagesRequest) -> Result<(), ApiError> {
    // P/D prefill legs are sent with max_tokens=1 and never decode; the decode
    // leg carries the client's max_tokens and is still checked.
    let prefill_leg = (request.kv_transfer_params.as_ref())
        .and_then(|params| params.get("do_remote_decode"))
        .is_some_and(|value| value.as_bool() == Some(true));
    if let Some(ThinkingConfig::Enabled { budget_tokens, .. }) = &request.input.thinking
        && *budget_tokens >= i64::from(request.max_tokens)
        && !prefill_leg
    {
        bail_invalid_request!(
            param = "thinking.budget_tokens",
            "thinking.budget_tokens must be less than max_tokens"
        );
    }
    if request.temperature.is_some_and(|temperature| temperature > 1.0) {
        bail_invalid_request!(param = "temperature", "Temperature must be in [0, 1]");
    }
    reject_unsupported_fields(request)?;
    Ok(())
}

fn reject_unsupported_fields(request: &MessagesRequest) -> Result<(), ApiError> {
    if request.output_format.is_some() {
        bail_invalid_request!(param = "output_format", "output_format is not supported");
    }
    Ok(())
}

pub(super) fn validate_messages_input(input: &MessagesInput) -> Result<(), ApiError> {
    if input.chat_template.is_some()
        || input
            .chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.get("chat_template"))
            .is_some_and(|template| !template.is_null())
    {
        bail_invalid_request!(
            param = "chat_template",
            "This endpoint does not support chat_template overrides. Configure the server with --chat-template instead."
        );
    }
    validate_context_edits(input.context_management.as_ref())?;
    if input.model.is_empty() {
        bail_invalid_request!(param = "model", "model must be non-empty");
    }
    if let Some(ThinkingConfig::Enabled { budget_tokens, .. }) = &input.thinking
        && *budget_tokens < 1024
    {
        bail_invalid_request!(
            param = "thinking.budget_tokens",
            "thinking.budget_tokens must be at least 1024"
        );
    }
    Ok(())
}

fn validate_context_edits(context: Option<&ContextManagementInput>) -> Result<(), ApiError> {
    let edits = context.and_then(|context| context.edits.as_deref()).unwrap_or_default();
    // Keeping all thinking leaves the supplied history intact.
    if edits.iter().any(|edit| {
        !matches!(edit, ContextEdit::ClearThinking { keep }
            if keep.as_ref().and_then(Value::as_str) == Some("all"))
    }) {
        bail_invalid_request!(
            param = "context_management",
            "Context editing is not supported"
        );
    }
    Ok(())
}
