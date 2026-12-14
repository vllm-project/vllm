// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! OpenAI Responses API request/response wire types for the Rust frontend.
//!
//! Request types mirror the Python vLLM `ResponsesRequest` class in
//! `vllm/entrypoints/openai/responses/protocol.py`; output item and event
//! types mirror the `openai.types.responses` SDK shapes emitted by the Python
//! frontend.

use std::collections::HashMap;

use crate::routes::openai::utils::metrics::PerRequestMetrics;
use crate::routes::openai::utils::types::{
    Function, FunctionChoice, HostedToolReference, ImageDetail, InputAudio, ReasoningEffort,
    StringOrArray, ToolChoiceValue, ToolReference, VllmXargs, default_true,
    deserialize_request_top_k, deserialize_text_or_list,
};
use itertools::Either;
use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use vllm_chat::AllowedToolsMode;

/// Responses API `input` field: either a plain string (single user message)
/// or a list of input/output items.
#[derive(Debug, Clone, PartialEq)]
pub enum ResponsesInput {
    /// Simple text input; rendered as one user message.
    Text(String),
    /// Ordered list of input/output items (messages, function calls,
    /// function call outputs, reasoning items, ...).
    Items(Vec<ResponseInputItem>),
}

impl<'de> Deserialize<'de> for ResponsesInput {
    /// Deserialize by JSON type rather than `#[serde(untagged)]`, which would
    /// replace a precise per-item error with a generic one.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(match deserialize_text_or_list(deserializer)? {
            Either::Left(text) => Self::Text(text),
            Either::Right(items) => Self::Items(items),
        })
    }
}

/// Responses API reasoning configuration.
///
/// Mirrors the `Reasoning` shared type from the OpenAI SDK. This frontend
/// supports `effort`. `summary` is accepted for compatibility but does not
/// cause reasoning summaries to be generated.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResponsesReasoning {
    #[serde(default)]
    pub effort: Option<ReasoningEffort>,
    #[serde(default)]
    pub summary: Option<ReasoningSummary>,
}

/// Responses API `reasoning.summary` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningSummary {
    Auto,
    Concise,
    Detailed,
}

/// Responses API `text.format` variants.
///
/// Mirrors the `ResponseTextConfig.format` union from the OpenAI SDK. Note
/// the `json_schema` variant is flat here (`type` next to `name`/`schema`),
/// unlike the chat-completions shape where the schema is nested under a
/// `json_schema` key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseTextFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        #[serde(default)]
        description: Option<String>,
        schema: Value,
        #[serde(default)]
        strict: Option<bool>,
    },
}

/// Responses API `text` configuration.
///
/// This frontend supports `format`. `verbosity` is accepted for compatibility
/// but does not control generation separately from the model prompt.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResponseTextConfig {
    #[serde(default)]
    pub format: Option<ResponseTextFormat>,
    #[serde(default)]
    pub verbosity: Option<TextVerbosity>,
}

/// Responses API `text.verbosity` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextVerbosity {
    Low,
    Medium,
    High,
}

/// Responses API `truncation` strategy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseTruncation {
    Auto,
    #[default]
    Disabled,
}

/// Responses API `service_tier` values. Python echoes the requested tier;
/// it does not affect scheduling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceTier {
    #[default]
    Auto,
    Default,
    Flex,
    Scale,
    Priority,
}

/// Request fields the frontend validates at most and echoes back unchanged on
/// the response. Flattened into both [`ResponsesRequest`] and
/// [`ResponsesResponse`], so they need no per-field plumbing in between.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResponseEchoFields {
    /// Only echoed: it limits hosted tool calls, and hosted tools never run.
    #[serde(default)]
    pub max_tool_calls: Option<u32>,
    /// Size-checked in validation.
    #[serde(default)]
    pub metadata: Option<HashMap<String, String>>,
    #[serde(default)]
    pub prompt_cache_key: Option<String>,
    #[serde(default)]
    pub prompt_cache_options: Option<PromptCacheOptions>,
    #[serde(default)]
    pub prompt_cache_retention: Option<PromptCacheRetention>,
    #[serde(default)]
    pub safety_identifier: Option<String>,
    #[serde(default)]
    pub user: Option<String>,
}

/// Responses API `prompt_cache_retention` values. Accepted and echoed; the
/// frontend does not act on them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromptCacheRetention {
    /// Older OpenAI SDKs send `in-memory`; it is echoed as `in_memory`.
    #[serde(rename = "in_memory", alias = "in-memory")]
    InMemory,
    #[serde(rename = "24h")]
    Hours24,
}

/// Responses API `prompt_cache_options`. Accepted and echoed with defaults
/// applied; the frontend does not act on them. The request-only `prewarm`
/// key is not declared: its cache preparation is not implemented, and it is
/// omitted from the echo, like OpenAI's.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PromptCacheOptions {
    #[serde(default)]
    pub mode: PromptCacheMode,
    #[serde(default)]
    pub ttl: PromptCacheTtl,
    #[serde(default)]
    pub comparison_response_id: Option<String>,
}

/// Responses API `prompt_cache_options.mode` values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptCacheMode {
    #[default]
    Implicit,
    Explicit,
}

/// Responses API `prompt_cache_options.ttl` values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PromptCacheTtl {
    #[default]
    #[serde(rename = "30m")]
    Minutes30,
}

/// One Responses API tool.
///
/// The function tool is the chat-completions [`Function`] flattened next to
/// `type`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesTool {
    Function(Function),
    /// Function tools grouped under a namespace. The model sees each one as
    /// `<namespace>__<name>`; see `tools.rs`.
    Namespace(NamespaceTool),
    /// A tool search the client runs. The model sees it as a `tool_search`
    /// function; see `tools.rs`.
    ToolSearch(ToolSearchTool),
    /// A tool called with free-form text. The model sees it as a function
    /// with one string argument; see `tools.rs`.
    Custom(CustomTool),
    // Hosted tools. This frontend has no tool server to run them, so like
    // Python without `--tool-server` they are only echoed and the model never
    // sees them.
    ApplyPatch(HostedTool),
    CodeInterpreter(HostedTool),
    Computer(HostedTool),
    ComputerUsePreview(HostedTool),
    FileSearch(HostedTool),
    ImageGeneration(HostedTool),
    LocalShell(HostedTool),
    Mcp(HostedTool),
    ProgrammaticToolCalling(HostedTool),
    Shell(HostedTool),
    WebSearch(HostedTool),
    #[serde(rename = "web_search_2025_08_26")]
    WebSearch20250826(HostedTool),
    WebSearchPreview(HostedTool),
    #[serde(rename = "web_search_preview_2025_03_11")]
    WebSearchPreview20250311(HostedTool),
}

/// Responses API `tool_search` tool: the model searches for tools to load,
/// the client runs the search, and a `tool_search_output` input item returns
/// the tools it found.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSearchTool {
    pub execution: ToolSearchExecution,
    /// The description the model is shown, instead of the default one.
    #[serde(default)]
    pub description: Option<String>,
    /// The JSON Schema of the search arguments, instead of the default one.
    #[serde(default)]
    pub parameters: Option<Map<String, Value>>,
}

/// Where a tool search runs. This frontend executes no tools, so only the
/// client may run one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSearchExecution {
    Client,
}

/// The configuration of a hosted tool, echoed as sent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct HostedTool(pub serde_json::Map<String, Value>);

/// Responses API `custom` tool.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub format: Option<CustomToolFormat>,
    /// Only echoed: like Python, the function the model sees does not carry
    /// it.
    #[serde(default)]
    pub defer_loading: Option<bool>,
}

/// The input format of a [`CustomTool`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CustomToolFormat {
    /// Unconstrained text.
    Text,
    /// Text constrained by a grammar. Rejected, as in Python.
    Grammar(serde_json::Map<String, Value>),
}

/// Responses API `namespace` tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamespaceTool {
    /// The namespace name used in tool calls.
    pub name: String,
    /// A description of the namespace. Only echoed: like Python, the model
    /// sees the flattened function tools alone.
    pub description: String,
    pub tools: Vec<NamespacedTool>,
}

/// One tool inside a [`NamespaceTool`]. Custom tools are rejected during
/// deserialization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum NamespacedTool {
    Function(Function),
}

/// Responses API `tool_choice` field.
///
/// Mirrors the chat-completions [`ToolChoice`](crate::routes::openai::utils::types::ToolChoice),
/// except that object choices are flat: `{"type": "function", "name": ...}`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum ResponseToolChoice {
    /// `none` / `auto` / `required`.
    Value(ToolChoiceValue),
    Object(ResponseToolChoiceObject),
    /// A hosted tool such as `{"type": "web_search_preview"}`. It never runs
    /// here, so like Python without a tool server the model gets no tool to
    /// call, and the choice is echoed as sent.
    Hosted(HostedToolReference),
}

impl<'de> Deserialize<'de> for ResponseToolChoice {
    /// Dispatches on the JSON shape and `type`, so an invalid choice gets the
    /// error of the form it was meant as.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let choice = if value.is_string() {
            ToolChoiceValue::deserialize(value).map(Self::Value)
        } else if matches!(
            value.get("type").and_then(Value::as_str),
            Some("function" | "custom" | "allowed_tools")
        ) {
            ResponseToolChoiceObject::deserialize(value).map(Self::Object)
        } else {
            HostedToolReference::deserialize(value).map(Self::Hosted)
        };
        choice.map_err(de::Error::custom)
    }
}

/// Object form of [`ResponseToolChoice`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseToolChoiceObject {
    Function(FunctionChoice),
    /// Names a `custom` tool; resolved like a function choice.
    Custom(FunctionChoice),
    AllowedTools {
        mode: AllowedToolsMode,
        tools: Vec<ToolReference>,
    },
}

/// Responses API request body accepted by the Rust frontend.
///
/// Mirrors the Python vLLM `ResponsesRequest` class. Unknown tool,
/// tool-choice, and input-item types fail deserialization; store-dependent
/// features are validated in `validate.rs`/`convert.rs`.
///
/// `background`, `store=true` retention, and `previous_response_id` require
/// server-side state, which this stateless frontend does not provide; see
/// `validate.rs`. Hosted tools are accepted and echoed but never run, so
/// `max_tool_calls`, which limits them, is only echoed.
/// `reasoning.encrypted_content`, `reasoning.summary`, and `text.verbosity`
/// are accepted for Codex/Python compatibility, without generating encrypted
/// state, summaries, or applying a verbosity policy. Other `include` values
/// that this frontend cannot produce are rejected.
#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    /// Fields echoed back unchanged; see [`ResponseEchoFields`].
    #[serde(flatten, deserialize_with = "crate::utils::json::flattened")]
    pub echo: ResponseEchoFields,
    /// The model ID served by this frontend. Optional; defaults to the
    /// served model when omitted.
    #[serde(default)]
    pub model: Option<String>,
    /// Request input: a string or an ordered item list.
    pub input: ResponsesInput,
    /// System-level instructions prepended to the conversation.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Function tools available to the model.
    #[serde(default)]
    pub tools: Vec<ResponsesTool>,
    /// Tool selection behavior.
    #[serde(default)]
    pub tool_choice: Option<ResponseToolChoice>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub previous_response_id: Option<String>,
    /// Harmony-only stateless replay history. The Rust frontend does not
    /// implement Harmony rendering, so this is retained solely to reject the
    /// field instead of silently dropping model-visible history.
    #[serde(default)]
    pub previous_input_messages: Option<Vec<Value>>,
    #[serde(default)]
    pub prompt: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    /// Whether to include reasoning content in the response. When false,
    /// reasoning tokens are still generated but excluded from the final
    /// output items.
    #[serde(default = "default_true")]
    pub include_reasoning: bool,
    #[serde(default)]
    pub service_tier: Option<ServiceTier>,
    #[serde(default)]
    pub background: Option<bool>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Whether to apply the engine's configured watermark to generated text.
    /// `None` requests it like `true`, matching Chat Completions.
    #[serde(default)]
    pub watermarking: Option<bool>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default, deserialize_with = "deserialize_request_top_k")]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub top_logprobs: Option<i32>,
    #[serde(default)]
    pub text: Option<ResponseTextConfig>,
    #[serde(default)]
    pub truncation: Option<ResponseTruncation>,
    #[serde(default)]
    pub include: Option<Vec<String>>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub stop: Option<StringOrArray>,
    #[serde(default)]
    pub ignore_eos: bool,
    pub skip_special_tokens: Option<bool>,
    /// Accepted as a no-op, as on chat completions.
    #[allow(dead_code)]
    #[serde(default = "default_true")]
    pub spaces_between_special_tokens: bool,
    #[serde(default)]
    pub include_stop_str_in_output: bool,
    #[serde(default)]
    pub min_tokens: Option<u32>,
    #[serde(default)]
    pub logit_bias: Option<HashMap<String, f32>>,
    #[serde(default)]
    pub stop_token_ids: Option<Vec<u32>>,
    /// Token budget for reasoning/thinking. Accepts a non-negative integer, or
    /// `-1` for unlimited, as on chat completions.
    #[serde(default)]
    pub thinking_token_budget: Option<i64>,

    // Extra request parameters shared with the other vLLM endpoints.
    /// Caller-supplied request ID used to derive the response and engine IDs.
    #[serde(default)]
    pub request_id: Option<String>,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub priority: Option<i32>,
    #[serde(default)]
    pub cache_salt: Option<String>,
    #[serde(default)]
    pub chat_template_kwargs: Option<HashMap<String, Value>>,
    #[serde(default)]
    pub media_io_kwargs: Option<HashMap<String, Value>>,
    #[serde(default)]
    pub mm_processor_kwargs: Option<HashMap<String, Value>>,
    /// Return the model's input and output messages on the response.
    #[serde(default)]
    pub enable_response_messages: bool,
    #[serde(default)]
    pub structured_outputs: Option<Value>,
    #[serde(default)]
    pub kv_transfer_params: Option<HashMap<String, Value>>,
    #[serde(default)]
    pub ec_transfer_params: Option<HashMap<String, Value>>,
    pub vllm_xargs: Option<VllmXargs>,
}

/// One typed input/output item of [`ResponsesInput::Items`].
///
/// Variants cover the supported Responses API history surface: messages,
/// function, custom and tool search calls and their outputs, and
/// reasoning items, plus the `additional_tools` items that declare tools.
/// Other item types (`mcp_call`, ...) fail
/// deserialization; `item_reference` is kept to report that it requires the
/// response store.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", remote = "Self")]
pub enum ResponseInputItem {
    /// Chat-style message item (`EasyInputMessageParam` or
    /// `ResponseOutputMessage` shapes both land here).
    Message(ResponseInputMessage),
    FunctionCall(ResponseInputFunctionCall),
    FunctionCallOutput(ResponseInputFunctionCallOutput),
    ToolSearchCall(ResponseInputToolSearchCall),
    ToolSearchOutput(ResponseInputToolSearchOutput),
    CustomToolCall(ResponseInputCustomToolCall),
    /// Shaped like a `function_call_output` item.
    CustomToolCallOutput(ResponseInputFunctionCallOutput),
    Reasoning(ResponseInputReasoning),
    /// Tools declared in the input instead of in `tools`, as Codex does.
    /// They are moved into the request tools before the input is converted;
    /// see `tools.rs`.
    AdditionalTools(ResponseInputAdditionalTools),
    ItemReference {},
}

impl<'de> Deserialize<'de> for ResponseInputItem {
    /// Insert `type: "message"` when a message-shaped item omits it, mirroring
    /// the Python `input_item_parsing` validator.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut item = serde_json::Map::deserialize(deserializer)?;
        if !item.contains_key("type") && item.contains_key("role") {
            item.insert("type".to_owned(), Value::from("message"));
        }
        // Calls the derived (`remote = "Self"`) implementation.
        ResponseInputItem::deserialize(Value::Object(item)).map_err(de::Error::custom)
    }
}

/// Role of one message input item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseInputRole {
    User,
    System,
    Developer,
    Assistant,
}

/// One message-shaped input item.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponseInputMessage {
    pub role: ResponseInputRole,
    pub content: ResponseMessageContent,
    /// `in_progress`/`incomplete` on the final assistant item requests a
    /// partial-completion continuation (see `should_continue_final_message`
    /// in the Python frontend).
    #[serde(default)]
    pub status: Option<ResponseItemStatus>,
}

/// Message content: either a plain string or a list of typed parts.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum ResponseMessageContent {
    Text(String),
    Parts(Vec<ResponseInputContentPart>),
}

impl<'de> Deserialize<'de> for ResponseMessageContent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(match deserialize_text_or_list(deserializer)? {
            Either::Left(text) => Self::Text(text),
            Either::Right(parts) => Self::Parts(parts),
        })
    }
}

/// One message content part.
///
/// `output_text`/`refusal` appear on assistant history items echoed back by
/// clients; the rest appear on user/system/developer inputs. File inputs are
/// rejected during conversion.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseInputContentPart {
    InputText {
        text: String,
    },
    InputImage {
        #[serde(default)]
        image_url: Option<String>,
        #[serde(default)]
        detail: Option<ImageDetail>,
        #[serde(default)]
        file_id: Option<String>,
    },
    InputAudio {
        input_audio: InputAudio,
    },
    InputFile {
        #[serde(flatten)]
        extra: serde_json::Map<String, Value>,
    },
    OutputText {
        text: String,
        #[serde(default)]
        annotations: Option<Value>,
    },
    Refusal {
        refusal: String,
    },
}

/// One `function_call` input item (assistant tool invocation in history).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponseInputFunctionCall {
    pub call_id: String,
    pub name: String,
    /// Namespace of a function from a `namespace` tool.
    #[serde(default)]
    pub namespace: Option<String>,
    pub arguments: String,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub status: Option<ResponseItemStatus>,
}

/// One `custom_tool_call` input item (assistant custom tool invocation in
/// history).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponseInputCustomToolCall {
    pub call_id: String,
    pub name: String,
    pub input: String,
    #[serde(default)]
    pub id: Option<String>,
}

/// One `function_call_output` input item (tool result in history).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponseInputFunctionCallOutput {
    pub call_id: String,
    pub output: ResponseMessageContent,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub status: Option<ResponseItemStatus>,
}

/// One `tool_search_call` input item (a tool search call in history).
/// `execution` is not read, so a server-run search replays like a client one.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ResponseInputToolSearchCall {
    pub arguments: Value,
    #[serde(default)]
    pub call_id: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
}

/// One `tool_search_output` input item (the tools a search loaded, in
/// history). Its tools are deserialized like the top-level `tools`;
/// `execution` is not read.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ResponseInputToolSearchOutput {
    pub tools: Vec<ResponsesTool>,
    #[serde(default)]
    pub call_id: Option<String>,
    #[serde(default)]
    pub id: Option<String>,
}

/// One `additional_tools` input item. Its tools are deserialized like the
/// top-level `tools`; its `role` (always `developer`) is not read.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ResponseInputAdditionalTools {
    pub tools: Vec<ResponsesTool>,
}

/// One `reasoning` input item (assistant reasoning in history).
///
/// `content` carries the full reasoning text; `summary` is used as a
/// fallback when `content` is absent, with a warning (mirroring the Python
/// converter). `encrypted_content` requires a response store and is
/// rejected.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponseInputReasoning {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub summary: Option<Vec<TextPart>>,
    #[serde(default)]
    pub content: Option<Vec<TextPart>>,
    #[serde(default)]
    pub encrypted_content: Option<String>,
    #[serde(default)]
    pub status: Option<ResponseItemStatus>,
}

/// One plain-text part used by reasoning items.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TextPart {
    ReasoningText { text: String },
    SummaryText { text: String },
}

impl TextPart {
    /// Construct one `reasoning_text` part with the given text.
    pub fn reasoning_text(text: String) -> Self {
        Self::ReasoningText { text }
    }

    /// Return the carried text.
    pub fn text(&self) -> &str {
        match self {
            Self::ReasoningText { text } | Self::SummaryText { text } => text,
        }
    }
}

/// Status of a response object or one of its output items.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseItemStatus {
    Queued,
    InProgress,
    Incomplete,
    Failed,
    Cancelling,
    Cancelled,
    Completed,
}

/// One `output_text` content part of an output message item.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseOutputContentPart {
    OutputText {
        text: String,
        annotations: Vec<Value>,
        /// Empty on `response.content_part.added`, like Python; omitted
        /// elsewhere.
        ///
        /// TODO: populated when `include=message.output_text.logprobs` is
        /// implemented.
        logprobs: Option<Vec<Value>>,
    },
    Refusal {
        refusal: String,
    },
}

/// One item in the `output` array of a response (or streamed through
/// `response.output_item.*` events).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseOutputItem {
    Message {
        id: String,
        role: AssistantRole,
        status: ResponseItemStatus,
        content: Vec<ResponseOutputContentPart>,
    },
    FunctionCall {
        id: String,
        call_id: String,
        /// The function name, without its namespace.
        name: String,
        /// Namespace of a function from a `namespace` tool.
        #[serde(default)]
        namespace: Option<String>,
        arguments: String,
        #[serde(default)]
        status: Option<ResponseItemStatus>,
    },
    /// A call of a `custom` tool, carrying its free-form text input. Like
    /// Python's, it has no status.
    CustomToolCall {
        id: String,
        call_id: String,
        name: String,
        input: String,
    },
    Reasoning {
        id: String,
        summary: Vec<TextPart>,
        #[serde(default)]
        content: Option<Vec<TextPart>>,
        #[serde(default)]
        status: Option<ResponseItemStatus>,
    },
    /// A call of the `tool_search` tool, which the client runs.
    ToolSearchCall {
        id: String,
        /// The call's arguments as JSON, or as text when they are not JSON.
        arguments: Value,
        call_id: String,
        execution: ToolSearchExecution,
        status: ResponseItemStatus,
    },
}

impl ResponseOutputItem {
    /// Mark a truncated output item incomplete, matching Python.
    pub(super) fn mark_incomplete(&mut self) {
        match self {
            Self::Message { status, .. } | Self::ToolSearchCall { status, .. } => {
                *status = ResponseItemStatus::Incomplete
            }
            Self::FunctionCall { status, .. } | Self::Reasoning { status, .. } => {
                *status = Some(ResponseItemStatus::Incomplete)
            }
            Self::CustomToolCall { .. } => {}
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssistantRole;

impl serde::Serialize for AssistantRole {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str("assistant")
    }
}

/// Usage block of a completed response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponseUsage {
    pub input_tokens: usize,
    pub input_tokens_details: InputTokensDetails,
    pub output_tokens: usize,
    pub output_tokens_details: OutputTokensDetails,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputTokensDetails {
    pub cached_tokens: usize,
    /// Prompt tokens newly written to the prefix cache.
    pub cache_write_tokens: usize,
    /// vLLM extension: per-turn token counts, populated only by multi-turn
    /// builtin-tool execution. Always empty in this single-turn frontend.
    pub input_tokens_per_turn: Vec<usize>,
    pub cached_tokens_per_turn: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutputTokensDetails {
    /// Reasoning tokens reported by the shared chat output processor.
    pub reasoning_tokens: usize,
    pub tool_output_tokens: usize,
    /// vLLM extension: per-turn token counts, populated only by multi-turn
    /// builtin-tool execution. Always empty in this single-turn frontend.
    pub output_tokens_per_turn: Vec<usize>,
    pub tool_output_tokens_per_turn: Vec<usize>,
}

/// `incomplete_details` block set when generation stopped early.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IncompleteDetails {
    /// Currently only `max_output_tokens` is produced; `content_filter` is
    /// not implemented (same as the Python frontend).
    pub reason: String,
}

/// The top-level response object returned by non-streaming requests and
/// carried by lifecycle streaming events.
///
/// Mirrors the Python vLLM `ResponsesResponse` class, which serializes unset
/// optional fields as `null` rather than omitting them. Sampling fields use
/// explicit request values or the model defaults resolved by the handler.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResponsesResponse {
    pub id: String,
    pub object: ResponseObject,
    pub created_at: u64,
    pub status: ResponseItemStatus,
    #[serde(default)]
    pub error: Option<ResponseError>,
    pub background: bool,
    #[serde(default)]
    pub incomplete_details: Option<IncompleteDetails>,
    #[serde(default)]
    pub instructions: Option<String>,
    pub max_output_tokens: u32,
    pub model: String,
    pub output: Vec<ResponseOutputItem>,
    pub parallel_tool_calls: bool,
    #[serde(default)]
    pub previous_response_id: Option<String>,
    #[serde(default)]
    pub prompt: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    pub service_tier: ServiceTier,
    pub temperature: f32,
    #[serde(default)]
    pub text: Option<ResponseTextConfig>,
    /// Echoed resolved tool choice.
    pub tool_choice: ResponseToolChoice,
    /// Echoed request tools.
    pub tools: Vec<ResponsesTool>,
    pub top_p: f32,
    #[serde(default)]
    pub top_logprobs: Option<i32>,
    pub truncation: ResponseTruncation,
    #[serde(default)]
    pub usage: Option<ResponseUsage>,
    /// vLLM-specific per-request metrics. Omitted unless enabled server-side.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<PerRequestMetrics>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    #[serde(default)]
    pub kv_transfer_params: Option<Value>,
    #[serde(default)]
    pub ec_transfer_params: Option<Value>,
    /// Fields echoed back unchanged; see [`ResponseEchoFields`].
    #[serde(flatten)]
    pub echo: ResponseEchoFields,
}

/// The failure detail carried by a failed Responses API response.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResponseError {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct ResponseObject;

impl serde::Serialize for ResponseObject {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str("response")
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::json;
    use thiserror_ext::AsReport as _;

    use super::*;

    #[test]
    fn request_deserializes_minimal_string_input() {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": "test-model",
            "input": "hello",
        }))
        .unwrap();
        assert!(matches!(request.input, ResponsesInput::Text(text) if text == "hello"));
        assert!(request.include_reasoning);
        assert_eq!(request.watermarking, None);
        assert_eq!(request.model.as_deref(), Some("test-model"));
    }

    /// An invalid tool choice gets the error of the form it was meant as.
    #[test]
    fn tool_choice_errors_name_the_unknown_type() {
        let error = |tool_choice: Value| {
            serde_json::from_value::<ResponsesRequest>(json!({
                "input": "hello",
                "tool_choice": tool_choice,
            }))
            .unwrap_err()
            .to_string()
        };

        let allowed_custom = error(json!({
            "type": "allowed_tools",
            "mode": "auto",
            "tools": [{"type": "custom", "name": "grep"}]
        }));
        let custom = error(json!({"type": "custom"}));
        let function = error(json!({"type": "function"}));
        let value = error(json!("sometimes"));

        let unknown_hosted = expect![[
            r#"unknown variant `custom`, expected one of `apply_patch`, `code_interpreter`, `computer`, `computer_use`, `computer_use_preview`, `file_search`, `image_generation`, `local_shell`, `mcp`, `programmatic_tool_calling`, `shell`, `web_search`, `web_search_2025_08_26`, `web_search_preview`, `web_search_preview_2025_03_11`"#
        ]];
        unknown_hosted.assert_eq(&allowed_custom);
        expect!["missing field `name`"].assert_eq(&custom);
        expect!["missing field `name`"].assert_eq(&function);
        expect!["unknown variant `sometimes`, expected one of `auto`, `required`, `none`"]
            .assert_eq(&value);
    }

    #[test]
    fn request_normalizes_top_k_disable_values() {
        for (top_k, expected) in [
            (json!(-1), Some(0)),
            (json!(0), Some(0)),
            (json!(20), Some(20)),
        ] {
            let request: ResponsesRequest = serde_json::from_value(json!({
                "input": "hello",
                "top_k": top_k,
            }))
            .expect("deserialize top_k");

            assert_eq!(request.top_k, expected);
        }
    }

    #[test]
    fn request_deserializes_typed_input_items() {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": "test-model",
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "42"},
                {"type": "reasoning", "id": "rs_1", "content": [{"type": "reasoning_text", "text": "..."}]},
            ],
        }))
        .unwrap();
        let ResponsesInput::Items(items) = request.input else {
            panic!("expected item list");
        };
        assert!(matches!(
            &items[..],
            [
                ResponseInputItem::Message(ResponseInputMessage {
                    role: ResponseInputRole::User,
                    ..
                }),
                ResponseInputItem::FunctionCall(_),
                ResponseInputItem::FunctionCallOutput(_),
                ResponseInputItem::Reasoning(_),
            ]
        ));
    }

    #[test]
    fn request_reports_unsupported_input_item_type() {
        let error = serde_json::from_value::<ResponsesRequest>(json!({
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "mcp_call", "id": "mcp_1", "name": "f", "arguments": "{}"},
            ],
        }))
        .unwrap_err();

        assert!(error.to_string().contains("unknown variant `mcp_call`"));
    }

    #[test]
    fn additional_tools_items_are_validated_like_top_level_tools() {
        for (tools, expected) in [
            (json!("oops"), "expected a sequence"),
            (
                json!([{"type": "tool_search"}]),
                "missing field `execution`",
            ),
        ] {
            let error = serde_json::from_value::<ResponsesRequest>(json!({
                "input": [
                    {"type": "additional_tools", "role": "developer", "tools": tools},
                    {"role": "user", "content": "hi"},
                ],
            }))
            .unwrap_err();

            let report = error.to_report_string();
            assert!(report.contains(expected), "{report}");
        }
    }

    /// The tools of a `tool_search_output` item are validated like `tools`.
    #[test]
    fn tool_search_output_tools_are_validated_like_top_level_tools() {
        for (tools, expected) in [
            (json!("abc"), "expected a sequence"),
            (json!([1, "a"]), "expected internally tagged enum"),
            (
                json!([{"type": "function", "parameters": {}}]),
                "missing field `name`",
            ),
            (
                json!([{"type": "unknown_tool"}]),
                "unknown variant `unknown_tool`",
            ),
        ] {
            let error = serde_json::from_value::<ResponsesRequest>(json!({
                "input": [{"type": "tool_search_output", "tools": tools}],
                "tools": [{"type": "tool_search", "execution": "client"}],
            }))
            .unwrap_err();

            let report = error.to_report_string();
            assert!(report.contains(expected), "{report}");
        }
    }

    /// Tool search items need only their required fields.
    #[test]
    fn minimal_tool_search_items_deserialize() {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "input": [
                {"type": "tool_search_call", "arguments": {"query": "github"}},
                {"type": "tool_search_output", "tools": []},
            ],
        }))
        .unwrap();

        let ResponsesInput::Items(items) = request.input else {
            panic!("expected item list");
        };
        assert_eq!(
            items,
            [
                ResponseInputItem::ToolSearchCall(ResponseInputToolSearchCall {
                    arguments: json!({"query": "github"}),
                    call_id: None,
                    id: None,
                }),
                ResponseInputItem::ToolSearchOutput(ResponseInputToolSearchOutput {
                    tools: vec![],
                    call_id: None,
                    id: None,
                }),
            ]
        );
        assert!(
            serde_json::from_value::<ResponseInputItem>(json!({"type": "tool_search_call"}))
                .is_err()
        );
    }

    #[test]
    fn response_serializes_without_none_fields() {
        let response = ResponsesResponse {
            id: "resp_1".to_string(),
            object: ResponseObject,
            created_at: 1,
            status: ResponseItemStatus::Completed,
            error: None,
            background: false,
            incomplete_details: None,
            instructions: Some("be terse".to_string()),
            max_output_tokens: 16,
            echo: ResponseEchoFields::default(),
            model: "test-model".to_string(),
            output: vec![ResponseOutputItem::Message {
                id: "msg_1".to_string(),
                role: AssistantRole,
                status: ResponseItemStatus::Completed,
                content: vec![ResponseOutputContentPart::OutputText {
                    text: "hi".to_string(),
                    annotations: vec![],
                    logprobs: None,
                }],
            }],
            parallel_tool_calls: true,
            previous_response_id: None,
            prompt: None,
            reasoning: None,
            service_tier: ServiceTier::Auto,
            temperature: 1.0,
            text: None,
            tool_choice: ResponseToolChoice::Value(ToolChoiceValue::Auto),
            tools: vec![],
            top_p: 1.0,
            top_logprobs: None,
            truncation: ResponseTruncation::Disabled,
            usage: Some(ResponseUsage {
                input_tokens: 3,
                input_tokens_details: InputTokensDetails {
                    cached_tokens: 1,
                    cache_write_tokens: 2,
                    input_tokens_per_turn: vec![],
                    cached_tokens_per_turn: vec![],
                },
                output_tokens: 2,
                output_tokens_details: OutputTokensDetails {
                    reasoning_tokens: 0,
                    tool_output_tokens: 0,
                    output_tokens_per_turn: vec![],
                    tool_output_tokens_per_turn: vec![],
                },
                total_tokens: 5,
            }),
            metrics: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            kv_transfer_params: None,
            ec_transfer_params: None,
        };

        expect![[r#"
            {
              "id": "resp_1",
              "object": "response",
              "created_at": 1,
              "status": "completed",
              "error": null,
              "background": false,
              "incomplete_details": null,
              "instructions": "be terse",
              "max_output_tokens": 16,
              "model": "test-model",
              "output": [
                {
                  "type": "message",
                  "id": "msg_1",
                  "role": "assistant",
                  "status": "completed",
                  "content": [
                    {
                      "type": "output_text",
                      "text": "hi",
                      "annotations": []
                    }
                  ]
                }
              ],
              "parallel_tool_calls": true,
              "previous_response_id": null,
              "prompt": null,
              "reasoning": null,
              "service_tier": "auto",
              "temperature": 1.0,
              "text": null,
              "tool_choice": "auto",
              "tools": [],
              "top_p": 1.0,
              "top_logprobs": null,
              "truncation": "disabled",
              "usage": {
                "input_tokens": 3,
                "input_tokens_details": {
                  "cached_tokens": 1,
                  "cache_write_tokens": 2,
                  "input_tokens_per_turn": [],
                  "cached_tokens_per_turn": []
                },
                "output_tokens": 2,
                "output_tokens_details": {
                  "reasoning_tokens": 0,
                  "tool_output_tokens": 0,
                  "output_tokens_per_turn": [],
                  "tool_output_tokens_per_turn": []
                },
                "total_tokens": 5
              },
              "presence_penalty": 0.0,
              "frequency_penalty": 0.0,
              "kv_transfer_params": null,
              "ec_transfer_params": null,
              "max_tool_calls": null,
              "metadata": null,
              "prompt_cache_key": null,
              "prompt_cache_options": null,
              "prompt_cache_retention": null,
              "safety_identifier": null,
              "user": null
            }"#]]
        .assert_eq(&serde_json::to_string_pretty(&response).unwrap());
    }
}
