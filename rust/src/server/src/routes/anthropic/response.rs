// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value};
use vllm_chat::{AssistantContentBlock, AssistantMessageExt as _, FinishReason};
use vllm_engine_core_client::protocol::output::StopReason;
use vllm_llm::TokenUsage;

use super::types::{
    ErrorDetail, ErrorResponse, ErrorType, MessagesStopReason, MessagesUsage, OutputContentBlock,
    OutputTokensDetails, StopDelta,
};
use crate::error::{ApiError, chat_request_error, invalid_request, server_error};
use crate::utils::Json;

pub(in crate::routes) struct AnthropicError(ApiError);

impl From<ApiError> for AnthropicError {
    fn from(error: ApiError) -> Self {
        Self(error)
    }
}

impl IntoResponse for AnthropicError {
    fn into_response(self) -> Response {
        // For `--log-error-stack`, which logs the message unsanitized.
        let unsanitized = self.0.to_unsanitized_error_response();
        let mut response = (self.0.status_code(), Json(self.into_body())).into_response();
        response.extensions_mut().insert(unsanitized);
        response
    }
}

impl AnthropicError {
    pub(super) fn into_body(self) -> ErrorResponse {
        let message = self.0.to_error_response().error.message;
        let kind = match &self.0 {
            ApiError::InvalidRequest { .. }
            | ApiError::JsonParseError { .. }
            | ApiError::InvalidQuery { .. }
            | ApiError::Conflict { .. }
            | ApiError::UnprocessableEntity { .. } => ErrorType::InvalidRequestError,
            ApiError::PayloadTooLarge { .. } => ErrorType::RequestTooLarge,
            ApiError::ModelNotFound { .. } | ApiError::NotFound { .. } => ErrorType::NotFoundError,
            ApiError::ServiceUnavailable { .. } => ErrorType::OverloadedError,
            ApiError::ServerError { .. } => ErrorType::ApiError,
        };
        ErrorResponse {
            error: ErrorDetail { kind, message },
        }
    }
}

/// Like [`chat_request_error`], but reports a prompt that does not fit the
/// context window in the words of Anthropic's API. Clients act on that text:
/// Claude Code compacts the conversation when it reads it, and otherwise sends
/// the same history again with every later turn.
pub(super) fn messages_request_error(context: &'static str, error: vllm_chat::Error) -> ApiError {
    use vllm_text::Error::{PromptFillsContext, PromptTooLong};

    let (prompt_len, maximum) = match error {
        vllm_chat::Error::Text(PromptTooLong {
            prompt_len,
            max_model_len,
        }) => (prompt_len, max_model_len),
        // The longest prompt that leaves room for an output token.
        vllm_chat::Error::Text(PromptFillsContext { max_model_len }) => {
            (max_model_len, max_model_len - 1)
        }
        error => return chat_request_error(context, error),
    };
    invalid_request!(
        param = "input_tokens",
        "prompt is too long: {prompt_len} tokens > {maximum} maximum"
    )
}

pub(super) fn convert_output_blocks(
    blocks: Vec<AssistantContentBlock>,
    stop_reason: Option<MessagesStopReason>,
) -> Result<Vec<OutputContentBlock>, ApiError> {
    let stop_reason_allows_truncated_tool_args = matches!(
        stop_reason,
        Some(
            MessagesStopReason::MaxTokens
                | MessagesStopReason::ModelContextWindowExceeded
                | MessagesStopReason::StopSequence
        )
    );
    let mut blocks = blocks.into_iter().peekable();
    let mut content = Vec::with_capacity(blocks.len());
    while let Some(block) = blocks.next() {
        content.push(match block {
            AssistantContentBlock::Text { text, .. } => OutputContentBlock::Text { text },
            AssistantContentBlock::Reasoning { text } => OutputContentBlock::Thinking {
                thinking: text,
                signature: thinking_signature(),
            },
            AssistantContentBlock::ToolCall(call) => {
                let recover_incomplete_arguments =
                    stop_reason_allows_truncated_tool_args && blocks.peek().is_none();
                let input = match parse_tool_input(&call.arguments) {
                    Ok(input) => input,
                    Err(error) if recover_incomplete_arguments && error.is_eof() => Map::new(),
                    Err(_) => return Err(server_error!("Model returned invalid tool arguments")),
                };
                OutputContentBlock::ToolUse {
                    id: call.id,
                    name: call.name,
                    input,
                }
            }
        });
    }
    if content.is_empty() {
        content.push(OutputContentBlock::Text {
            text: String::new(),
        });
    }
    Ok(content)
}

pub(super) fn thinking_signature() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}

fn parse_tool_input(arguments: &str) -> serde_json::Result<Map<String, Value>> {
    serde_json::from_str(arguments)
}

/// The two bounds on the output of a request.
#[derive(Clone, Copy)]
pub(super) struct OutputLimits {
    pub(super) max_tokens: u32,
    pub(super) max_model_len: u32,
}

impl OutputLimits {
    /// Whether prompt and output filled the context window before the output
    /// reached `max_tokens`.
    fn context_window_exceeded(self, usage: TokenUsage) -> bool {
        usage.output_token_count < self.max_tokens as usize
            && usage.prompt_token_count + usage.output_token_count >= self.max_model_len as usize
    }
}

pub(super) fn stop_delta(
    finish: &FinishReason,
    blocks: &[AssistantContentBlock],
    usage: TokenUsage,
    limits: OutputLimits,
) -> Result<StopDelta, ApiError> {
    let (reason, sequence) = match finish {
        FinishReason::Error(error) => return Err(crate::error::engine_error(error.as_deref())),
        FinishReason::Length if limits.context_window_exceeded(usage) => {
            (Some(MessagesStopReason::ModelContextWindowExceeded), None)
        }
        FinishReason::Length => (Some(MessagesStopReason::MaxTokens), None),
        FinishReason::Stop(Some(StopReason::Text(text)))
            if !blocks.has_tool_calls()
                || blocks.tool_calls().any(|call| parse_tool_input(&call.arguments).is_err()) =>
        {
            (Some(MessagesStopReason::StopSequence), Some(text.clone()))
        }
        FinishReason::Stop(_) if blocks.has_tool_calls() => {
            (Some(MessagesStopReason::ToolUse), None)
        }
        FinishReason::Stop(_) => (Some(MessagesStopReason::EndTurn), None),
        FinishReason::Abort | FinishReason::Repetition(_) => (None, None),
    };
    Ok(StopDelta {
        stop_reason: reason,
        stop_sequence: sequence,
    })
}

pub(super) fn convert_usage(
    usage: TokenUsage,
    include_cache: bool,
    reasoning_tokens: Option<usize>,
) -> MessagesUsage {
    let cached = usage.prompt_cache_usage.cached_token_count;
    let created = usage.prompt_cache_usage.cache_creation_token_count;
    MessagesUsage {
        input_tokens: if include_cache {
            usage.prompt_token_count.saturating_sub(cached).saturating_sub(created)
        } else {
            usage.prompt_token_count
        },
        output_tokens: usage.output_token_count,
        cache_read_input_tokens: include_cache.then_some(cached),
        cache_creation_input_tokens: include_cache.then_some(created),
        output_tokens_details: reasoning_tokens
            .map(|thinking_tokens| OutputTokensDetails { thinking_tokens }),
    }
}
