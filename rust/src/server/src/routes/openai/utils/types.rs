// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::slice;

use indexmap::IndexMap;
use itertools::Either;
use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use vllm_chat::{AllowedToolsMode, ChatTool, InputAudioFormat};
use vllm_engine_core_client::protocol::multimodal::MmModality;
use vllm_engine_core_client::protocol::stats::CachedTokensBySource;
use vllm_llm::{PromptCacheUsage, TokenUsage};

// ============================================================================
// Constants
// ============================================================================

// ============================================================================
// Default value helpers
// ============================================================================

/// Helper function for serde default value (returns true).
pub fn default_true() -> bool {
    true
}

/// Deserialize an OpenAI request `top_k` while preserving explicit disable.
///
/// Null remains `None` so model generation defaults apply. Explicit `-1` and
/// `0` become `Some(0)` so the request overrides those defaults and disables
/// top-k sampling. Positive limits are preserved.
pub fn deserialize_request_top_k<'de, D>(deserializer: D) -> Result<Option<u32>, D::Error>
where
    D: Deserializer<'de>,
{
    match Option::<i64>::deserialize(deserializer)? {
        None => Ok(None),
        Some(value) => vllm_text::normalize_top_k(value)
            .map(|value| Some(value.unwrap_or(0)))
            .map_err(serde::de::Error::custom),
    }
}

/// `vllm_xargs` request parameters for custom extensions.
///
/// Values are strings or numbers, or lists of those, as Python types the field
/// on every endpoint. Booleans become `1` and `0`, as pydantic coerces them to
/// integers.
///
/// These rules exist only for Python parity, and it is unclear they are worth
/// keeping. The custom args RFC (#17191) settled on arbitrary values, each
/// extension validates the values it reads, and the engine passes the map
/// through untouched. Clients already work around the rules by sending objects
/// as JSON strings.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
#[serde(transparent)]
pub struct VllmXargs(HashMap<String, Value>);

impl VllmXargs {
    pub fn as_map(&self) -> &HashMap<String, Value> {
        &self.0
    }

    pub fn into_inner(self) -> HashMap<String, Value> {
        self.0
    }
}

impl<'de> Deserialize<'de> for VllmXargs {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        fn scalar(value: Value) -> Option<Value> {
            match value {
                Value::Bool(value) => Some(u8::from(value).into()),
                Value::String(_) | Value::Number(_) => Some(value),
                Value::Null | Value::Array(_) | Value::Object(_) => None,
            }
        }

        HashMap::<String, Value>::deserialize(deserializer)?
            .into_iter()
            .map(|(key, value)| {
                let value = match value {
                    Value::Array(items) => {
                        items.into_iter().map(scalar).collect::<Option<Vec<_>>>().map(Value::Array)
                    }
                    value => scalar(value),
                };
                value.map(|value| (key.clone(), value)).ok_or_else(|| {
                    de::Error::custom(format!(
                        "vllm_xargs value for `{key}` must be a string, number, or boolean, \
                         or a list of those values"
                    ))
                })
            })
            .collect::<Result<_, _>>()
            .map(Self)
    }
}

/// Effort level for reasoning models.
///
/// Fixed OpenAI HTTP request grades. Request conversion maps these names to
/// the model-independent `vllm_chat::EffortValue` before renderer validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

// ============================================================================
// String/Array Utilities
// ============================================================================

/// A type that can be either a single string or an array of strings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum StringOrArray {
    String(String),
    Array(Vec<String>),
}

impl StringOrArray {
    pub fn as_slice(&self) -> &[String] {
        match self {
            StringOrArray::String(s) => slice::from_ref(s),
            StringOrArray::Array(arr) => arr,
        }
    }

    pub fn into_vec(self) -> Vec<String> {
        match self {
            StringOrArray::String(s) => vec![s],
            StringOrArray::Array(arr) => arr,
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use vllm_chat::ChatTool;

    use super::{ChatMessage, Function, ImageDetail, ImageUrl, VllmXargs};

    /// Like pydantic, booleans become `1` and `0`, while null, objects, and
    /// nested lists are rejected.
    #[test]
    fn vllm_xargs_coerces_booleans_and_rejects_non_scalar_values() {
        let xargs: VllmXargs = serde_json::from_value(json!({
            "label": "a", "size": 3, "ratio": 0.5, "flag": true, "ids": [1, "b", false],
        }))
        .unwrap();
        assert_eq!(
            json!(xargs),
            json!({"label": "a", "size": 3, "ratio": 0.5, "flag": 1, "ids": [1, "b", 0]})
        );

        for value in [
            json!(null),
            json!({"nested": 1}),
            json!([[1]]),
            json!([null]),
        ] {
            let error = serde_json::from_value::<VllmXargs>(json!({"arg": value})).unwrap_err();
            assert!(error.to_string().contains("`arg` must be"), "{error}");
        }
    }

    /// An omitted or `null` schema means none, and is echoed back as `null`.
    #[test]
    fn function_parameters_accept_object_null_and_omitted() {
        for (function, parameters) in [
            (json!({"name": "f"}), Value::Null),
            (json!({"name": "f", "parameters": null}), Value::Null),
            (json!({"name": "f", "parameters": {}}), json!({})),
            (
                json!({"name": "f", "parameters": {"type": "object"}}),
                json!({"type": "object"}),
            ),
        ] {
            let function: Function = serde_json::from_value(function).unwrap();
            assert_eq!(
                serde_json::to_value(&function).unwrap().get("parameters"),
                Some(&parameters)
            );
            assert_eq!(ChatTool::from(function).parameters, parameters);
        }
    }

    /// OpenAI accepts `"detail": null` as omitted, and `original` as its own value.
    #[test]
    fn image_url_detail_reads_null_as_omitted_and_keeps_original() {
        let detail = |json| serde_json::from_str::<ImageUrl>(json).unwrap().detail;
        assert_eq!(detail(r#"{"url": "u", "detail": null}"#), None);
        assert_eq!(
            detail(r#"{"url": "u", "detail": "original"}"#),
            Some(ImageDetail::Original)
        );
    }

    #[test]
    fn assistant_reasoning_aliases_fold_into_reasoning() {
        for (fields, expected) in [
            (
                r#""reasoning":"canonical","reasoning_content":"legacy","thinking":"thought""#,
                Some("canonical"),
            ),
            (
                r#""reasoning_content":"legacy","reasoning":"canonical""#,
                Some("canonical"),
            ),
            (
                r#""reasoning":null,"reasoning_content":"legacy""#,
                Some("legacy"),
            ),
            (r#""reasoning":"","reasoning_content":"legacy""#, Some("")),
            (
                r#""reasoning":"canonical","reasoning_content":42"#,
                Some("canonical"),
            ),
            (
                r#""reasoning_content":"legacy","thinking":"thought""#,
                Some("legacy"),
            ),
            (
                r#""reasoning_content":null,"thinking":"thought""#,
                Some("thought"),
            ),
            (r#""reasoning_content":null"#, None),
        ] {
            let message = serde_json::from_str(&format!(
                r#"{{"role":"assistant","content":"answer",{fields}}}"#
            ))
            .unwrap_or_else(|error| panic!("{fields}: {error}"));
            let ChatMessage::Assistant { reasoning, .. } = message else {
                panic!("{fields}: expected an assistant message, got {message:?}");
            };
            assert_eq!(reasoning.as_deref(), expected, "{fields}");
        }
    }
}

// ============================================================================
// Content Parts (for multimodal messages)
// ============================================================================

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    /// A refusal the model gave earlier. Valid only in assistant messages,
    /// where it is replayed as text.
    #[serde(rename = "refusal")]
    Refusal { refusal: String },
    #[serde(rename = "image_url")]
    ImageUrl {
        image_url: ImageUrl,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    #[serde(rename = "video_url")]
    VideoUrl {
        video_url: VideoUrl,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    #[serde(rename = "audio_url")]
    AudioUrl {
        audio_url: AudioUrl,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    #[serde(rename = "input_audio")]
    InputAudio {
        input_audio: InputAudio,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    /// A vLLM extension naming a tool, as tool search returns it in a tool
    /// result (Anthropic's `tool_reference` block).
    #[serde(rename = "tool_reference")]
    ToolReference { name: String },
}

impl ContentPart {
    /// The media modality this part carries, if any.
    pub fn modality(&self) -> Option<MmModality> {
        match self {
            Self::ImageUrl { .. } => Some(MmModality::Image),
            Self::VideoUrl { .. } => Some(MmModality::Video),
            Self::AudioUrl { .. } | Self::InputAudio { .. } => Some(MmModality::Audio),
            Self::Text { .. } | Self::Refusal { .. } | Self::ToolReference { .. } => None,
        }
    }
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct ImageUrl {
    pub url: String,
    #[serde(default)]
    pub detail: Option<ImageDetail>,
}

/// Image `detail` as OpenAI's chat and Responses APIs spell it.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ImageDetail {
    Auto,
    Low,
    High,
    Original,
}

impl From<ImageDetail> for llm_multimodal::ImageDetail {
    /// Image preprocessing does not read the detail; `original` asks for the full
    /// resolution, which `high` is closest to.
    fn from(detail: ImageDetail) -> Self {
        match detail {
            ImageDetail::Auto => Self::Auto,
            ImageDetail::Low => Self::Low,
            ImageDetail::High | ImageDetail::Original => Self::High,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct VideoUrl {
    pub url: String,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct AudioUrl {
    pub url: String,
}

/// Base64-encoded audio bytes in OpenAI `input_audio` form.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct InputAudio {
    pub data: String,
    pub format: InputAudioFormat,
}

// ============================================================================
// Streaming
// ============================================================================

#[derive(Debug, Serialize)]
pub(crate) struct StreamResponseEnvelope {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
}

impl StreamResponseEnvelope {
    pub(crate) fn new(id: String, object: &'static str, created: u64, model: String) -> Self {
        Self {
            id,
            object,
            created,
            model,
        }
    }

    pub(crate) fn model(&self) -> &str {
        &self.model
    }
}

/// Mirrors the Python vLLM `StreamOptions` class.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StreamOptions {
    pub include_usage: Option<bool>,
    pub continuous_usage_stats: Option<bool>,
}

impl StreamOptions {
    /// Whether no option is set, as in `"stream_options": {}`.
    ///
    /// Python rejects `stream_options` without `stream=true` only when the
    /// object is non-empty, so an empty object must pass that check.
    pub fn is_empty(&self) -> bool {
        let Self {
            include_usage,
            continuous_usage_stats,
        } = self;
        include_usage.is_none() && continuous_usage_stats.is_none()
    }
}

// ============================================================================
// Tools and Function Calling
// ============================================================================

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Tool {
    #[serde(rename = "type")]
    #[serde(default = "default_function_tool_type")]
    pub tool_type: String,
    pub function: Function,
    /// Tool-level form of [`Function::defer_loading`]; the function-level value
    /// takes precedence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defer_loading: Option<bool>,
}

fn default_function_tool_type() -> String {
    "function".to_string()
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct Function {
    pub name: String,
    pub description: Option<String>,
    /// The JSON Schema of the arguments. Python and OpenAI accept only an
    /// object here, or `null` and omitted for no schema.
    #[serialize_always]
    pub parameters: Option<Map<String, Value>>,
    /// Whether to enable strict schema adherence (OpenAI structured outputs).
    pub strict: Option<bool>,
    /// Whether the schema is loaded on demand via tool search (vLLM extension,
    /// mirroring the OpenAI Responses and Anthropic Messages field).
    pub defer_loading: Option<bool>,
}

impl From<Function> for ChatTool {
    fn from(function: Function) -> Self {
        let Function {
            name,
            description,
            parameters,
            strict,
            defer_loading,
        } = function;
        Self {
            name,
            description,
            parameters: parameters.map_or(Value::Null, Value::Object),
            strict,
            defer_loading,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionCallResponse,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionCallResponse {
    pub name: String,
    #[serde(default)]
    pub arguments: Option<String>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCallDelta {
    pub index: u32,
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub tool_type: Option<String>,
    pub function: Option<FunctionCallDelta>,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionCallDelta {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

/// Tool choice value for simple string options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceValue {
    Auto,
    Required,
    None,
}

/// Tool choice for the Chat Completion API.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Value(ToolChoiceValue),
    Object(ToolChoiceObject),
}

/// Object form of [`ToolChoice`].
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolChoiceObject {
    Function { function: FunctionChoice },
    AllowedTools { allowed_tools: AllowedTools },
}

impl Default for ToolChoice {
    fn default() -> Self {
        Self::Value(ToolChoiceValue::Auto)
    }
}

/// Function choice specification for `ToolChoiceObject::Function`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct FunctionChoice {
    pub name: String,
}

/// The allowed set of `ToolChoiceObject::AllowedTools`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct AllowedTools {
    pub mode: AllowedToolsMode,
    pub tools: Vec<AllowedTool>,
}

/// One tool of [`AllowedTools`], named like a function tool choice:
/// `{"type": "function", "function": {"name": ...}}`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct AllowedTool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionChoice,
}

/// Tool reference of the Responses API `allowed_tools` tool choice.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum ToolReference {
    #[serde(rename = "function")]
    Function { name: String },
    #[serde(rename = "mcp")]
    Mcp {
        server_label: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    #[serde(rename = "file_search")]
    FileSearch,
    #[serde(rename = "web_search_preview")]
    WebSearchPreview,
    #[serde(rename = "computer_use_preview")]
    ComputerUsePreview,
    #[serde(rename = "code_interpreter")]
    CodeInterpreter,
    #[serde(rename = "image_generation")]
    ImageGeneration,
}

impl ToolReference {
    /// Get a unique identifier for this tool reference.
    pub fn identifier(&self) -> String {
        match self {
            ToolReference::Function { name } => format!("function:{name}"),
            ToolReference::Mcp {
                server_label,
                name: Some(n),
            } => format!("mcp:{server_label}:{n}"),
            ToolReference::Mcp {
                server_label,
                name: _,
            } => format!("mcp:{server_label}"),
            ToolReference::FileSearch => "file_search".to_string(),
            ToolReference::WebSearchPreview => "web_search_preview".to_string(),
            ToolReference::ComputerUsePreview => "computer_use_preview".to_string(),
            ToolReference::CodeInterpreter => "code_interpreter".to_string(),
            ToolReference::ImageGeneration => "image_generation".to_string(),
        }
    }
}

// ============================================================================
// Chat Messages
// ============================================================================

/// One chat message, tagged by `role`.
///
/// The derived serde impls use `remote = "Self"` and cover only the standard
/// roles; the trait impls below dispatch on the role tag and handle
/// [`ChatMessage::Custom`] separately. A `#[serde(untagged)]` fallback variant
/// would also accept malformed standard messages, such as a `tool` message
/// without `tool_call_id`, and replace their field errors with serde's generic
/// untagged-enum error.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "role", remote = "Self")]
pub enum ChatMessage {
    #[serde(rename = "system")]
    System {
        /// Required unless the message declares `tools`.
        content: Option<MessageContent>,
        /// Tools the message declares, as a `developer` message does. Kimi's
        /// chat API loads tools mid-conversation with this shape.
        tools: Option<Vec<Tool>>,
        name: Option<String>,
    },
    #[serde(rename = "user")]
    User {
        content: MessageContent,
        name: Option<String>,
    },
    #[serde(rename = "assistant")]
    Assistant {
        content: Option<MessageContent>,
        /// The refusal of a refused turn, which the OpenAI SDK replays with
        /// `content` null. The prompt reads it only when `content` is empty.
        refusal: Option<String>,
        name: Option<String>,
        tool_calls: Option<Vec<ToolCall>>,
        /// Reasoning content for reasoning-capable models. Its aliases are
        /// folded in by `normalize_reasoning_aliases`.
        reasoning: Option<String>,
    },
    #[serde(rename = "tool")]
    Tool {
        content: MessageContent,
        tool_call_id: String,
    },
    #[serde(rename = "developer")]
    Developer {
        content: MessageContent,
        tools: Option<Vec<Tool>>,
        name: Option<String>,
    },
    /// Message with a role outside the OpenAI set, such as `root`. Chat
    /// templates receive the role string unchanged.
    #[serde(skip)]
    Custom {
        role: String,
        content: MessageContent,
    },
}

/// Role tags of the standard [`ChatMessage`] variants.
const STANDARD_CHAT_ROLES: &[&str] = &["system", "user", "assistant", "tool", "developer"];

/// Wire shape of [`ChatMessage::Custom`].
#[derive(Deserialize, Serialize)]
struct CustomChatMessage<R, C> {
    role: R,
    content: C,
}

impl Serialize for ChatMessage {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            Self::Custom { role, content } => {
                CustomChatMessage { role, content }.serialize(serializer)
            }
            _ => Self::serialize(self, serializer),
        }
    }
}

/// Fold the `reasoning_content` and `thinking` aliases of a message into
/// `reasoning`, so clients replaying history may send several spellings.
///
/// Mirrors the Python frontend's `_normalize_messages_before`: aliases are
/// always removed, and the first non-null one fills `reasoning` only when it is
/// absent or null. `thinking` is a Rust-only alias with the lowest precedence.
fn normalize_reasoning_aliases(message: &mut Value) {
    let Some(message) = message.as_object_mut() else {
        return;
    };
    for alias in ["reasoning_content", "thinking"] {
        let Some(alias_value) = message.remove(alias) else {
            continue;
        };
        if alias_value.is_null() {
            continue;
        }
        if message.get("reasoning").is_none_or(Value::is_null) {
            message.insert("reasoning".to_string(), alias_value);
        }
    }
}

impl<'de> Deserialize<'de> for ChatMessage {
    /// Normalize the reasoning aliases, then dispatch on the role tag: standard
    /// roles keep their derived errors, and any other string role becomes
    /// [`ChatMessage::Custom`]. A `system` message needs `content` unless it
    /// declares tools.
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut value = Value::deserialize(deserializer)?;
        normalize_reasoning_aliases(&mut value);
        let is_custom = value
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|role| !STANDARD_CHAT_ROLES.contains(&role));

        if is_custom {
            let CustomChatMessage { role, content } =
                CustomChatMessage::deserialize(value).map_err(serde::de::Error::custom)?;
            Ok(Self::Custom { role, content })
        } else {
            let message = Self::deserialize(value).map_err(serde::de::Error::custom)?;
            if let Self::System {
                content: None,
                tools,
                ..
            } = &message
                && tools.as_ref().is_none_or(Vec::is_empty)
            {
                return Err(serde::de::Error::custom(
                    "a system message requires `content` unless it declares `tools`",
                ));
            }
            Ok(message)
        }
    }
}

impl ChatMessage {
    /// The message's content parts; empty for string or absent content.
    pub fn content_parts(&self) -> &[ContentPart] {
        let content = match self {
            Self::User { content, .. }
            | Self::Tool { content, .. }
            | Self::Developer { content, .. }
            | Self::Custom { content, .. } => Some(content),
            Self::System { content, .. } | Self::Assistant { content, .. } => content.as_ref(),
        };
        match content {
            Some(MessageContent::Parts(parts)) => parts,
            Some(MessageContent::Text(_)) | None => &[],
        }
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    /// Whether the content is an empty string or an empty part list.
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Text(text) => text.is_empty(),
            Self::Parts(parts) => parts.is_empty(),
        }
    }
}

impl<'de> Deserialize<'de> for MessageContent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(match deserialize_text_or_list(deserializer)? {
            Either::Left(text) => Self::Text(text),
            Either::Right(parts) => Self::Parts(parts),
        })
    }
}

/// Deserialize a string-or-list field by its JSON type rather than
/// `#[serde(untagged)]`, which would replace a list element's precise error
/// with a generic one.
pub(crate) fn deserialize_text_or_list<'de, D, T>(
    deserializer: D,
) -> Result<Either<String, Vec<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct TextOrList<T>(PhantomData<T>);

    impl<'de, T: Deserialize<'de>> Visitor<'de> for TextOrList<T> {
        type Value = Either<String, Vec<T>>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a string or a list")
        }

        fn visit_str<E: de::Error>(self, text: &str) -> Result<Self::Value, E> {
            Ok(Either::Left(text.to_owned()))
        }

        fn visit_string<E: de::Error>(self, text: String) -> Result<Self::Value, E> {
            Ok(Either::Left(text))
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut items = Vec::with_capacity(seq.size_hint().unwrap_or_default());
            while let Some(item) = seq.next_element()? {
                items.push(item);
            }
            Ok(Either::Right(items))
        }
    }

    deserializer.deserialize_any(TextOrList(PhantomData))
}

// ============================================================================
// Usage and Logging
// ============================================================================

/// Mirrors the Python vLLM `UsageInfo` class.
///
/// Do not skip serializing `None` fields here, except where Python omits them
/// (`prompt_tokens_details`): non-streaming response types should serialize
/// `None` as explicit `null`.
#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
    pub completion_tokens: Option<usize>,
    /// Omitted rather than `null` when not reported, like Python: the OpenAI
    /// spec types it as an object, not nullable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokenUsageInfo>,
    /// Reasoning-token breakdown. `None` when the frontend cannot count
    /// reasoning tokens: on chat without a reasoning parser, and always on
    /// completions and generate.
    pub completion_tokens_details: Option<CompletionTokenUsageInfo>,
}

impl Usage {
    /// Create a Usage with prompt-token cache and reasoning-token details.
    ///
    /// The one mapping from token usage onto the wire: every field comes from
    /// `usage`, and `enable_prompt_tokens_details` only decides whether
    /// prompt-token details are reported. `usage` is destructured exhaustively,
    /// so a new usage field fails to compile until it is mapped here.
    /// `reasoning_tokens` is `None` when the route does not count reasoning
    /// tokens.
    pub fn from_token_usage(
        usage: TokenUsage,
        enable_prompt_tokens_details: bool,
        reasoning_tokens: Option<usize>,
    ) -> Self {
        let TokenUsage {
            prompt_token_count: prompt_tokens,
            output_token_count: completion_tokens,
            prompt_cache_usage:
                PromptCacheUsage {
                    cached_token_count,
                    cached_tokens_by_source,
                    cache_creation_token_count,
                },
        } = usage;
        Self {
            prompt_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            completion_tokens: Some(completion_tokens),
            prompt_tokens_details: enable_prompt_tokens_details.then_some(PromptTokenUsageInfo {
                cached_tokens: cached_token_count,
                cached_tokens_details: cached_tokens_by_source,
                created_cache_tokens: cache_creation_token_count,
            }),
            completion_tokens_details: reasoning_tokens
                .map(|reasoning_tokens| CompletionTokenUsageInfo { reasoning_tokens }),
        }
    }

    /// Fold in the usage of another choice of the same prompt. Like Python
    /// for `n > 1`, the prompt counts once, while completion and reasoning
    /// tokens add up over the choices.
    pub(crate) fn add_choice(&mut self, other: &Usage) {
        if let (Some(completion_tokens), Some(other)) =
            (&mut self.completion_tokens, other.completion_tokens)
        {
            *completion_tokens += other;
        }
        if let (Some(details), Some(other)) = (
            &mut self.completion_tokens_details,
            &other.completion_tokens_details,
        ) {
            details.reasoning_tokens += other.reasoning_tokens;
        }
        self.total_tokens = self.prompt_tokens + self.completion_tokens.unwrap_or_default();
    }

    /// Fold in the usage of the first choice of another prompt of the same
    /// request. Like Python for a batch of prompts, prompt tokens add up over
    /// the prompts, on top of [`Self::add_choice`].
    pub(crate) fn add_prompt(&mut self, other: &Usage) {
        self.prompt_tokens += other.prompt_tokens;
        if let (Some(details), Some(other)) = (
            &mut self.prompt_tokens_details,
            &other.prompt_tokens_details,
        ) {
            details.cached_tokens += other.cached_tokens;
            details.cached_tokens_details += other.cached_tokens_details;
            // A count without a split leaves the split short of the total.
            let split = details.cached_tokens_details.counts().into_iter().sum::<u64>();
            if split != details.cached_tokens as u64 {
                details.cached_tokens_details = Default::default();
            }
            details.created_cache_tokens += other.created_cache_tokens;
        }
        self.add_choice(other);
    }
}

/// Mirrors the Python vLLM `PromptTokenUsageInfo` class.
#[derive(Debug, Clone, Serialize)]
pub struct PromptTokenUsageInfo {
    pub cached_tokens: usize,
    /// `cached_tokens` by the cache tier that supplied them, keyed by the
    /// `source` labels of `vllm:prompt_tokens_cached_by_source`. Omitted when
    /// empty, like Python.
    #[serde(skip_serializing_if = "CachedTokensBySource::is_empty")]
    pub cached_tokens_details: CachedTokensBySource,
    /// Prompt tokens newly written to the prefix cache. Python reports it on
    /// chat only; Rust reports it wherever `cached_tokens` is reported.
    pub created_cache_tokens: usize,
}

/// Mirrors the Python vLLM `CompletionTokenUsageInfo` class.
#[derive(Debug, Clone, Default, Serialize)]
pub struct CompletionTokenUsageInfo {
    pub reasoning_tokens: usize,
}

#[cfg(test)]
mod usage_tests {
    use serde_json::json;
    use vllm_llm::{PromptCacheUsage, TokenUsage};

    use super::{CachedTokensBySource, Usage};

    const USAGE: TokenUsage = TokenUsage {
        prompt_token_count: 5,
        output_token_count: 2,
        prompt_cache_usage: PromptCacheUsage {
            cached_token_count: 3,
            cached_tokens_by_source: CachedTokensBySource {
                device: 1,
                host: 2,
                p2p: 0,
                disk: 0,
                external_unspecified: 0,
            },
            cache_creation_token_count: 1,
        },
    };

    #[test]
    fn token_usage_hides_prompt_token_details_by_default() {
        let usage = Usage::from_token_usage(USAGE, false, None);

        assert_eq!(usage.prompt_tokens, 5);
        assert_eq!(usage.completion_tokens, Some(2));
        let json = serde_json::to_value(&usage).expect("usage serializes");
        assert!(json.get("prompt_tokens_details").is_none(), "{json}");
    }

    #[test]
    fn token_usage_includes_prompt_token_details_when_enabled() {
        let usage = Usage::from_token_usage(USAGE, true, None);

        let json = serde_json::to_value(&usage).expect("usage serializes");
        assert_eq!(
            json["prompt_tokens_details"],
            json!({
                "cached_tokens": 3,
                "cached_tokens_details": {"device": 1, "host": 2},
                "created_cache_tokens": 1,
            })
        );
    }

    /// The prompts of a request add up in whatever order they finish. If one
    /// of them reports cached tokens without a split, the split is left out.
    #[test]
    fn prompt_tokens_details_add_up_in_any_order() {
        let usage = |device, disk| {
            let mut usage = USAGE;
            usage.prompt_cache_usage.cached_tokens_by_source = CachedTokensBySource {
                device,
                disk,
                ..Default::default()
            };
            Usage::from_token_usage(usage, true, None)
        };
        let cases = [
            ((1, 2), json!({"device": 4, "disk": 2})),
            ((0, 0), json!(null)),
        ];
        for ((device, disk), split) in cases {
            for reversed in [false, true] {
                let mut prompts = [usage(3, 0), usage(device, disk)];
                if reversed {
                    prompts.reverse();
                }
                let [mut merged, other] = prompts;
                merged.add_prompt(&other);
                let json = serde_json::to_value(&merged).expect("usage serializes");
                let details = &json["prompt_tokens_details"];
                assert_eq!(details["cached_tokens"], 6);
                assert_eq!(details["cached_tokens_details"], split, "{reversed}");
            }
        }
    }

    #[test]
    fn token_usage_serializes_zero_cached_tokens_when_enabled() {
        let usage = Usage::from_token_usage(
            TokenUsage {
                prompt_token_count: 8,
                output_token_count: 2,
                prompt_cache_usage: Default::default(),
            },
            true,
            None,
        );
        let json = serde_json::to_value(&usage).expect("usage serializes");
        assert_eq!(
            json["prompt_tokens_details"],
            json!({"cached_tokens": 0, "created_cache_tokens": 0})
        );
    }

    /// Like Python's `UsageInfo`, reasoning-token details are reported only
    /// when counted (including a zero count), and `null` otherwise.
    #[test]
    fn token_usage_serializes_reasoning_token_details_only_when_counted() {
        let json = |reasoning_tokens| {
            serde_json::to_value(Usage::from_token_usage(USAGE, false, reasoning_tokens))
                .expect("usage serializes")["completion_tokens_details"]
                .clone()
        };

        assert_eq!(json(Some(3)), json!({"reasoning_tokens": 3}));
        assert_eq!(json(Some(0)), json!({"reasoning_tokens": 0}));
        assert_eq!(json(None), json!(null));
    }
}

/// OpenAI completions-style logprobs.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct LogProbs {
    pub tokens: Vec<String>,
    pub token_logprobs: Vec<Option<f64>>,
    /// Each position's candidates in the engine's order (the sampled token
    /// first), serialized in that order like Python's dict.
    pub top_logprobs: Vec<Option<IndexMap<String, f64>>>,
    pub text_offset: Vec<u32>,
}

/// vLLM prompt-logprob metadata keyed by vocabulary token ID.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PromptLogprob {
    pub logprob: f64,
    pub rank: u32,
    /// `None` when the request's tokens are not decoded.
    pub decoded_token: Option<String>,
}

/// Each scored position's candidates in the engine's order (the prompt token
/// first), serialized in that order like Python's dict.
pub type PromptLogprobs = Vec<Option<IndexMap<u32, PromptLogprob>>>;

/// Mirrors the Python vLLM `ChatCompletionLogProbs` class.
#[derive(Debug, Clone, Serialize)]
pub struct ChatLogProbs {
    pub content: Option<Vec<ChatLogProbsContent>>,
}

/// Mirrors the Python vLLM `ChatCompletionLogProbsContent` class.
#[derive(Debug, Clone, Serialize)]
pub struct ChatLogProbsContent {
    pub token: String,
    pub logprob: f64,
    pub bytes: Option<Vec<u8>>,
    pub top_logprobs: Vec<TopLogProb>,
}

/// Mirrors the Python vLLM `ChatCompletionLogProb` class.
#[derive(Debug, Clone, Serialize)]
pub struct TopLogProb {
    pub token: String,
    pub logprob: f64,
    pub bytes: Option<Vec<u8>>,
}

// ============================================================================
// Error Types
// ============================================================================

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

/// Mirrors the Python vLLM `ErrorInfo` class.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ErrorDetail {
    pub message: String,
    /// The error class, such as `BadRequestError`.
    #[serde(rename = "type")]
    pub error_type: String,
    pub param: Option<String>,
    /// The HTTP status code.
    pub code: u16,
}

// ============================================================================
// Model types
// ============================================================================

/// A single model entry in the `/v1/models` response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelObject {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub owned_by: String,
    /// Backend model path (base cards) or adapter path (LoRA cards).
    pub root: Option<String>,
    /// Base model a LoRA adapter derives from; `null` for base models.
    pub parent: Option<String>,
    /// Maximum context length; `null` for LoRA adapter cards.
    pub max_model_len: Option<u32>,
}

/// Response body for `GET /v1/models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListModelsResponse {
    pub object: String,
    pub data: Vec<ModelObject>,
}
