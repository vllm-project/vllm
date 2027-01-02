// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

use serde::de::IgnoredAny;
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use vllm_engine_core_client::protocol::multimodal::MmModality;

use crate::routes::openai::utils::types::{
    VllmXargs, deserialize_request_top_k, deserialize_text_or_list,
};

#[derive(Debug, Deserialize)]
pub(in crate::routes) struct MessagesInput {
    pub(super) model: String,
    pub(super) messages: Vec<InputMessage>,
    pub(super) system: Option<TextContent>,
    pub(super) chat_template_kwargs: Option<HashMap<String, Value>>,
    pub(super) thinking: Option<ThinkingConfig>,
    pub(super) tools: Option<Vec<ClientTool>>,
    pub(super) tool_choice: Option<ToolChoice>,
    pub(super) context_management: Option<ContextManagementInput>,
    pub(super) output_config: Option<OutputConfig>,
}

#[derive(Debug, Deserialize)]
pub(in crate::routes) struct MessagesRequest {
    #[serde(flatten, deserialize_with = "crate::utils::json::flattened")]
    pub(super) input: MessagesInput,
    pub(super) max_tokens: u32,
    pub(super) min_tokens: Option<u32>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_request_top_k")]
    pub(super) top_k: Option<u32>,
    pub(super) stop_sequences: Option<Vec<String>>,
    pub(super) stream: Option<bool>,
    pub(super) cache_salt: Option<String>,
    pub(super) watermarking: Option<bool>,
    pub(super) vllm_xargs: Option<VllmXargs>,
    pub(super) output_format: Option<IgnoredAny>,
    /// KV transfer parameters for disaggregated serving.
    pub(super) kv_transfer_params: Option<HashMap<String, Value>>,
    /// Encoder cache transfer parameters for disaggregated serving.
    pub(super) ec_transfer_params: Option<HashMap<String, Value>>,
}

impl MessagesRequest {
    pub(in crate::routes) fn model(&self) -> &str {
        &self.input.model
    }

    pub(super) fn media_modalities(&self) -> impl Iterator<Item = MmModality> + '_ {
        self.input.messages.iter().filter_map(|message| {
            let InputMessage::User {
                content: UserContent::Blocks(blocks),
            } = message
            else {
                return None;
            };
            blocks
                .iter()
                .any(|block| match block {
                    UserInputBlock::Image { .. } => true,
                    UserInputBlock::ToolResult {
                        content: Some(ToolResultContent::Blocks(result)),
                        ..
                    } => result.iter().any(|part| matches!(part, ToolResultBlock::Image { .. })),
                    _ => false,
                })
                .then_some(MmModality::Image)
        })
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct ContextManagementInput {
    pub(super) edits: Option<Vec<ContextEdit>>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum ContextEdit {
    #[serde(rename = "clear_thinking_20251015")]
    ClearThinking { keep: Option<Value> },
    #[serde(other)]
    Unsupported,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "role", rename_all = "lowercase", deny_unknown_fields)]
pub(super) enum InputMessage {
    System { content: SystemContent },
    User { content: UserContent },
    Assistant { content: AssistantContent },
}

/// Anthropic accepts either a plain string or typed blocks for message content.
/// Dispatch by JSON shape to preserve the error from an invalid block.
#[derive(Debug)]
pub(super) enum Content<T> {
    Text(String),
    Blocks(Vec<T>),
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Content<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(deserialize_text_or_list(deserializer)?.either(Self::Text, Self::Blocks))
    }
}

pub(super) type TextContent = Content<TextBlock>;
pub(super) type SystemContent = Content<SystemBlock>;
pub(super) type UserContent = Content<UserInputBlock>;
pub(super) type AssistantContent = Content<AssistantInputBlock>;
pub(super) type ToolResultContent = Content<ToolResultBlock>;

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub(super) enum TextBlock {
    Text {
        text: String,
        #[expect(dead_code, reason = "Prefix caching is automatic")]
        cache_control: Option<IgnoredAny>,
    },
}

/// Block of a system message inside `messages`. The top-level `system` prompt
/// takes [`TextBlock`] only.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum SystemBlock {
    Text {
        text: String,
        #[expect(dead_code, reason = "Prefix caching is automatic")]
        cache_control: Option<IgnoredAny>,
    },
    ToolAddition {
        tool: AddedTool,
        #[expect(dead_code, reason = "Prefix caching is automatic")]
        cache_control: Option<IgnoredAny>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum AddedTool {
    ToolReference { name: String },
    ToolDefinition { definition: ClientTool },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum UserInputBlock {
    Text {
        text: String,
    },
    Image {
        source: ImageSource,
    },
    Document(DocumentBlock),
    SearchResult(SearchResultBlock),
    ToolResult {
        tool_use_id: String,
        content: Option<ToolResultContent>,
    },
}

#[derive(Debug, Deserialize)]
pub(super) struct DocumentBlock {
    pub(super) source: DocumentSource,
    pub(super) title: Option<String>,
    pub(super) context: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum DocumentSource {
    Text {
        data: String,
    },
    Content {
        content: Content<ReferencePart>,
    },
    #[serde(rename = "base64", alias = "url", alias = "file")]
    Unreadable,
}

#[derive(Debug, Deserialize)]
pub(super) struct SearchResultBlock {
    pub(super) source: String,
    pub(super) title: String,
    pub(super) content: Vec<SearchResultPart>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum SearchResultPart {
    Text { text: String },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum ReferencePart {
    Text { text: String },
    Image,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum ImageSource {
    Url {
        url: String,
    },
    Base64 {
        media_type: ImageMediaType,
        data: String,
    },
}

#[derive(Debug, Deserialize)]
pub(super) enum ImageMediaType {
    #[serde(rename = "image/jpeg")]
    Jpeg,
    #[serde(rename = "image/png")]
    Png,
    #[serde(rename = "image/gif")]
    Gif,
    #[serde(rename = "image/webp")]
    Webp,
}

impl ImageMediaType {
    pub(super) fn as_str(&self) -> &'static str {
        match self {
            Self::Jpeg => "image/jpeg",
            Self::Png => "image/png",
            Self::Gif => "image/gif",
            Self::Webp => "image/webp",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum ToolResultBlock {
    Text { text: String },
    Image { source: ImageSource },
    ToolReference { tool_name: String },
    Document(DocumentBlock),
    SearchResult(SearchResultBlock),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum AssistantInputBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        #[expect(dead_code, reason = "Thinking signatures are ignored on replay")]
        signature: Option<String>,
    },
    RedactedThinking {
        #[expect(dead_code, reason = "Redacted thinking is ignored on replay")]
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Map<String, Value>,
    },
}

#[derive(Debug, Deserialize)]
pub(super) struct ClientTool {
    #[serde(rename = "type")]
    pub(super) kind: Option<String>,
    pub(super) name: String,
    pub(super) description: Option<String>,
    pub(super) input_schema: Option<Map<String, Value>>,
    pub(super) strict: Option<bool>,
    pub(super) defer_loading: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub(super) struct ToolChoice {
    #[serde(flatten, deserialize_with = "crate::utils::json::flattened")]
    pub(super) kind: ToolChoiceKind,
    #[serde(default)]
    pub(super) disable_parallel_tool_use: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum ToolChoiceKind {
    Auto,
    Any,
    None,
    Tool { name: String },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum ThinkingConfig {
    Enabled {
        budget_tokens: i64,
        #[expect(dead_code, reason = "Display hints do not change reasoning output")]
        display: Option<ThinkingDisplay>,
    },
    Disabled,
    Adaptive {
        #[expect(dead_code, reason = "Display hints do not change reasoning output")]
        display: Option<ThinkingDisplay>,
    },
    BetweenTools,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum ThinkingDisplay {
    Summarized,
    Omitted,
    Updates,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OutputConfig {
    pub(super) effort: Option<OutputEffort>,
    pub(super) format: Option<OutputFormat>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum OutputFormat {
    JsonSchema { schema: Map<String, Value> },
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum OutputEffort {
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

#[derive(serde::Serialize)]
#[serde(tag = "type", rename = "message")]
pub(super) struct MessagesResponse {
    pub(super) id: String,
    pub(super) role: &'static str,
    pub(super) content: Vec<OutputContentBlock>,
    pub(super) model: String,
    pub(super) stop_reason: Option<MessagesStopReason>,
    pub(super) stop_sequence: Option<String>,
    pub(super) usage: MessagesUsage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) kv_transfer_params: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) ec_transfer_params: Option<serde_json::Value>,
}

#[derive(serde::Serialize)]
pub(super) struct StopDelta {
    pub(super) stop_reason: Option<MessagesStopReason>,
    pub(super) stop_sequence: Option<String>,
}

#[derive(Clone, Copy, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum MessagesStopReason {
    EndTurn,
    MaxTokens,
    StopSequence,
    ToolUse,
}

impl MessagesStopReason {
    pub(super) fn as_str(&self) -> &'static str {
        match self {
            Self::EndTurn => "end_turn",
            Self::MaxTokens => "max_tokens",
            Self::StopSequence => "stop_sequence",
            Self::ToolUse => "tool_use",
        }
    }
}

#[derive(serde::Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum OutputContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Map<String, Value>,
    },
}

#[derive(serde::Serialize)]
pub(super) struct MessagesUsage {
    pub(super) input_tokens: usize,
    pub(super) output_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cache_read_input_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cache_creation_input_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) output_tokens_details: Option<OutputTokensDetails>,
}

#[derive(serde::Serialize)]
pub(super) struct OutputTokensDetails {
    pub(super) thinking_tokens: usize,
}

#[derive(serde::Serialize)]
pub(super) struct CountTokensResponse {
    pub(super) input_tokens: usize,
    pub(super) context_management: ContextManagement,
}

#[derive(serde::Serialize)]
pub(super) struct ContextManagement {
    pub(super) original_input_tokens: usize,
}

#[derive(Debug, serde::Serialize)]
#[serde(tag = "type", rename = "error")]
pub(super) struct ErrorResponse {
    pub(super) error: ErrorDetail,
}

#[derive(Debug, serde::Serialize)]
pub(super) struct ErrorDetail {
    #[serde(rename = "type")]
    pub(super) kind: ErrorType,
    pub(super) message: String,
}

#[derive(Debug, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ErrorType {
    InvalidRequestError,
    NotFoundError,
    RequestTooLarge,
    OverloadedError,
    ApiError,
}
