// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{HashMap, HashSet};

use indexmap::IndexMap;
use llm_multimodal::ImageDetail;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use vllm_engine_core_client::protocol::lora::LoraRequest;
pub use vllm_parser::tool::Tool as ChatTool;
use vllm_text::TextDecodeOptions;
pub use vllm_text::{PromptTruncation, SamplingParams};
use xgrammar_structural_tag::AllowedToolRef;
pub use xgrammar_structural_tag::AllowedToolsMode;

use crate::error::{
    Error, Result, bail_invalid_chat_template_kwargs, bail_invalid_continue_final_message,
    invalid_chat_template_kwargs,
};
use crate::event::{AssistantContentBlock, AssistantMessage};
use crate::multimodal::InputAudioFormat;
use crate::{AssistantMessageExt, EffortValue};

/// One RAG document for the chat template, such as its `title` and `text`.
/// Values are strings, as Python's `dict[str, str]` requires, and keys keep
/// their order for templates that iterate them.
pub type ChatDocument = IndexMap<String, String>;

/// Role label for one text-only chat message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatRole {
    System,
    Developer,
    User,
    Assistant,
    ToolResponse,
    /// Role outside the standard set, passed to chat templates unchanged.
    #[serde(untagged)]
    Custom(String),
}

/// One text-only chat content part in OpenAI-style block format.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatContentPart {
    /// One plain-text content block.
    Text { text: String },
    /// One image URL/data URL content block.
    ImageUrl {
        image_url: String,
        detail: Option<ImageDetail>,
        uuid: Option<String>,
    },
    /// One video URL/data URL content block.
    VideoUrl {
        video_url: String,
        uuid: Option<String>,
    },
    /// One `input_audio` content block carrying base64-encoded audio bytes.
    InputAudio {
        data: String,
        /// `None` when the caller did not name the container (gRPC render), so
        /// the media connector detects it from the bytes.
        format: Option<InputAudioFormat>,
        uuid: Option<String>,
    },
    /// One audio URL/data URL content block.
    AudioUrl {
        audio_url: String,
        uuid: Option<String>,
    },
    /// A reference to a tool by name, as tool search returns it in a tool
    /// result. Renderers that support it expand or name the referenced tool;
    /// the others reject it.
    ToolReference { name: String },
    // ImageData...
    // VideoData...
    // ImageEmbeds...
}

impl ChatContentPart {
    /// Construct one text content part with plain string content.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// Construct one image URL content part with the given URL string.
    pub fn image_url(image_url: impl Into<String>) -> Self {
        Self::ImageUrl {
            image_url: image_url.into(),
            detail: None,
            uuid: None,
        }
    }

    /// Construct one video URL content part with the given URL string.
    pub fn video_url(video_url: impl Into<String>) -> Self {
        Self::VideoUrl {
            video_url: video_url.into(),
            uuid: None,
        }
    }

    /// Construct one base64-encoded input-audio content part.
    pub fn input_audio(data: impl Into<String>, format: Option<InputAudioFormat>) -> Self {
        Self::InputAudio {
            data: data.into(),
            format,
            uuid: None,
        }
    }

    /// Construct one audio URL content part with the given URL string.
    pub fn audio_url(audio_url: impl Into<String>) -> Self {
        Self::AudioUrl {
            audio_url: audio_url.into(),
            uuid: None,
        }
    }

    /// Construct one tool reference content part naming the given tool.
    pub fn tool_reference(name: impl Into<String>) -> Self {
        Self::ToolReference { name: name.into() }
    }

    /// Return the text content of this part when it's a text block, or an
    /// "unsupported content" error otherwise.
    pub(crate) fn as_text(&self) -> Result<&str> {
        match self {
            Self::Text { text } => Ok(text),
            Self::ImageUrl { .. } => Err(Error::UnsupportedMultimodalContent("image_url")),
            Self::VideoUrl { .. } => Err(Error::UnsupportedMultimodalContent("video_url")),
            Self::InputAudio { .. } => Err(Error::UnsupportedMultimodalContent("input_audio")),
            Self::AudioUrl { .. } => Err(Error::UnsupportedMultimodalContent("audio_url")),
            Self::ToolReference { .. } => Err(Error::UnsupportedContentPart("tool_reference")),
        }
    }

    /// Return whether this part is a text block with empty content.
    pub(crate) fn is_empty_text(&self) -> bool {
        matches!(self, Self::Text { text } if text.is_empty())
    }

    /// Return whether this part contains any multimodal content.
    pub(crate) fn is_multimodal(&self) -> bool {
        match self {
            Self::Text { .. } | Self::ToolReference { .. } => false,
            Self::ImageUrl { .. }
            | Self::VideoUrl { .. }
            | Self::InputAudio { .. }
            | Self::AudioUrl { .. } => true,
        }
    }
}

/// Text-only chat content.
///
/// This supports either a simple string or an OpenAI-style list of text blocks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChatContent {
    /// Simple text content.
    Text(String),
    /// OpenAI-style blocks.
    Parts(Vec<ChatContentPart>),
}

impl ChatContent {
    /// Flatten the text content into one plain string without adding
    /// separators.
    // TODO: this method will be truly fallible once we add non-text content parts.
    pub fn try_flatten_to_text(&self) -> Result<String> {
        Ok(match self {
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => {
                parts.iter().map(ChatContentPart::as_text).collect::<Result<Vec<_>>>()?.concat()
            }
        })
    }

    /// Append the content of a following message, as when two messages are
    /// merged into one. Text on either side of the boundary is joined with a
    /// blank line, as Python vLLM merges system messages; parts keep their
    /// order. Empty content adds nothing.
    pub(crate) fn append(&mut self, other: ChatContent) {
        const SEPARATOR: &str = "\n\n";
        if other.is_empty() && !other.has_multimodal() {
            return;
        }
        if self.is_empty() && !self.has_multimodal() {
            *self = other;
            return;
        }
        match (&mut *self, other) {
            (Self::Text(text), Self::Text(other)) => {
                text.push_str(SEPARATOR);
                text.push_str(&other);
            }
            (_, other) => {
                let mut parts = std::mem::replace(self, Self::Text(String::new())).into_parts();
                let mut other = other.into_parts().into_iter();
                if let Some(ChatContentPart::Text { text }) = parts.last_mut()
                    && let Some(ChatContentPart::Text { text: next }) = other.as_slice().first()
                {
                    text.push_str(SEPARATOR);
                    text.push_str(next);
                    other.next();
                }
                parts.extend(other);
                *self = Self::Parts(parts);
            }
        }
    }

    fn into_parts(self) -> Vec<ChatContentPart> {
        match self {
            Self::Text(text) => vec![ChatContentPart::Text { text }],
            Self::Parts(parts) => parts,
        }
    }

    /// Return whether there's no text content or only empty text blocks.
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Text(text) => text.is_empty(),
            Self::Parts(parts) => parts.iter().all(ChatContentPart::is_empty_text),
        }
    }

    /// Return whether this content contains any multimodal parts.
    pub fn has_multimodal(&self) -> bool {
        match self {
            Self::Text(_) => false,
            Self::Parts(parts) => parts.iter().any(ChatContentPart::is_multimodal),
        }
    }

    /// Return the names of the tools this content references, in order.
    pub fn tool_references(&self) -> impl Iterator<Item = &str> {
        let parts = match self {
            Self::Text(_) => &[][..],
            Self::Parts(parts) => parts.as_slice(),
        };
        parts.iter().filter_map(|part| match part {
            ChatContentPart::ToolReference { name } => Some(name.as_str()),
            _ => None,
        })
    }
}

impl From<String> for ChatContent {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for ChatContent {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

impl From<Vec<ChatContentPart>> for ChatContent {
    fn from(value: Vec<ChatContentPart>) -> Self {
        Self::Parts(value)
    }
}

/// One chat message.
///
/// Original Python API reference:
/// <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/entrypoints/chat_utils.py#L309-L333>
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum ChatMessage {
    /// System message content.
    System { content: ChatContent },
    /// Developer message content plus optional message-local tools.
    Developer {
        content: ChatContent,
        tools: Option<Vec<ChatTool>>,
    },
    /// User message content.
    User { content: ChatContent },
    /// Assistant history content assembled from structured assistant blocks.
    Assistant { content: Vec<AssistantContentBlock> },
    /// Tool response content associated with one prior assistant tool call.
    ToolResponse {
        content: ChatContent,
        tool_call_id: String,
    },
    /// Message content under a role outside the standard set, passed to chat
    /// templates unchanged.
    #[serde(untagged)]
    Custom { role: String, content: ChatContent },
}

impl ChatMessage {
    /// Construct one chat message with plain string content.
    pub fn text(role: ChatRole, text: impl Into<String>) -> Self {
        let content: String = text.into();

        match role {
            ChatRole::System => Self::system(content),
            ChatRole::Developer => Self::developer(content, None),
            ChatRole::User => Self::user(content),
            ChatRole::Assistant => Self::assistant_text(content),
            ChatRole::ToolResponse => {
                panic!(
                    "tool response messages require a tool_call_id; \
                     use ChatMessage::tool_response() instead"
                )
            }
            ChatRole::Custom(role) => Self::custom(role, content),
        }
    }

    /// Construct one chat message with system role.
    pub fn system(content: impl Into<ChatContent>) -> Self {
        Self::System {
            content: content.into(),
        }
    }

    /// Construct one chat message with developer role.
    pub fn developer(content: impl Into<ChatContent>, tools: Option<Vec<ChatTool>>) -> Self {
        Self::Developer {
            content: content.into(),
            tools,
        }
    }

    /// Return message-scoped tool declarations carried by this message.
    pub fn declared_tools(&self) -> Option<&[ChatTool]> {
        match self {
            Self::Developer {
                tools: Some(tools), ..
            } if !tools.is_empty() => Some(tools),
            _ => None,
        }
    }

    /// Construct one chat message with user role.
    pub fn user(content: impl Into<ChatContent>) -> Self {
        Self::User {
            content: content.into(),
        }
    }

    /// Construct one chat message with assistant role and plain string content.
    pub fn assistant_text(text: impl Into<String>) -> Self {
        Self::Assistant {
            content: vec![AssistantContentBlock::Text { text: text.into() }],
        }
    }

    /// Construct one chat message with assistant role and structured content
    /// blocks.
    pub fn assistant_blocks(content: Vec<AssistantContentBlock>) -> Self {
        Self::Assistant { content }
    }

    /// Construct one tool-role message.
    pub fn tool_response(content: impl Into<ChatContent>, tool_call_id: impl Into<String>) -> Self {
        Self::ToolResponse {
            content: content.into(),
            tool_call_id: tool_call_id.into(),
        }
    }

    /// Construct one chat message with a role outside the standard set.
    pub fn custom(role: impl Into<String>, content: impl Into<ChatContent>) -> Self {
        Self::Custom {
            role: role.into(),
            content: content.into(),
        }
    }

    /// Return the chat role of this message.
    pub fn role(&self) -> ChatRole {
        match self {
            Self::System { .. } => ChatRole::System,
            Self::Developer { .. } => ChatRole::Developer,
            Self::User { .. } => ChatRole::User,
            Self::Assistant { .. } => ChatRole::Assistant,
            Self::ToolResponse { .. } => ChatRole::ToolResponse,
            Self::Custom { role, .. } => ChatRole::Custom(role.clone()),
        }
    }

    /// Concatenate the visible text carried by this message.
    pub fn text_content(&self) -> Result<String> {
        match self {
            Self::System { content }
            | Self::Developer { content, .. }
            | Self::User { content }
            | Self::ToolResponse { content, .. }
            | Self::Custom { content, .. } => content.try_flatten_to_text(),
            Self::Assistant { content } => Ok(content.text()),
        }
    }

    /// Concatenate assistant reasoning text when present.
    pub fn reasoning_content(&self) -> Option<String> {
        match self {
            Self::Assistant { content } => content.reasoning(),
            Self::System { .. }
            | Self::Developer { .. }
            | Self::User { .. }
            | Self::ToolResponse { .. }
            | Self::Custom { .. } => None,
        }
    }

    /// Return whether this message contains any multimodal content.
    pub fn has_multimodal(&self) -> bool {
        match self {
            Self::System { content }
            | Self::Developer { content, .. }
            | Self::User { content }
            | Self::ToolResponse { content, .. }
            | Self::Custom { content, .. } => content.has_multimodal(),
            Self::Assistant { .. } => false,
        }
    }

    /// Return the names of the tools this message references, in order.
    fn tool_references(&self) -> impl Iterator<Item = &str> {
        let content = match self {
            Self::System { content }
            | Self::Developer { content, .. }
            | Self::User { content }
            | Self::ToolResponse { content, .. }
            | Self::Custom { content, .. } => Some(content),
            Self::Assistant { .. } => None,
        };
        content.into_iter().flat_map(ChatContent::tool_references)
    }
}

impl From<AssistantMessage> for ChatMessage {
    fn from(value: AssistantMessage) -> Self {
        Self::Assistant {
            content: value.content,
        }
    }
}

/// Controls how prompt rendering should end after the existing chat history.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationPromptMode {
    /// Append a generation prompt for a new assistant turn.
    ///
    /// Equivalent to `add_generation_prompt = true` and `continue_final_message
    /// = false`.
    #[default]
    StartNewAssistant,
    /// Leave the final assistant message open so generation continues it.
    ///
    /// Equivalent to `add_generation_prompt = false` and
    /// `continue_final_message = true`.
    ContinueFinalAssistant,
    /// Render the existing chat history without adding any trailing generation
    /// prompt.
    ///
    /// Equivalent to `add_generation_prompt = false` and
    /// `continue_final_message = false`.
    NoGenerationPrompt,
}

/// Chat-template-related request options.
///
/// These are the small subset of chat controls that currently affect prompt
/// rendering in `vllm-chat`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatOptions {
    /// Controls whether rendering starts a new assistant turn, continues the
    /// final assistant message, or emits no trailing generation prompt at
    /// all.
    pub generation_prompt_mode: GenerationPromptMode,

    /// Per-request Jinja chat template override. When set, this template is
    /// used instead of the model's default chat template. Only the HF renderer
    /// honors it, and only with `--trust-request-chat-template`; native
    /// renderers ignore it. A `chat_template` key in `template_kwargs` is
    /// lowered into this field before rendering.
    pub chat_template: Option<String>,

    /// Model-specific reasoning effort, typically `none`, `minimal`, `low`,
    /// `medium`, `high`, `xhigh`, or `max`. Supported names and numeric ranges
    /// are validated by the selected renderer or HF template.
    pub reasoning_effort: Option<EffortValue>,

    /// Standard response format available to model-specific renderers.
    #[serde(default)]
    pub response_format: Option<Value>,

    /// Additional keyword arguments exposed to the chat template.
    pub template_kwargs: HashMap<String, Value>,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            generation_prompt_mode: GenerationPromptMode::StartNewAssistant,
            chat_template: None,
            reasoning_effort: None,
            response_format: None,
            template_kwargs: HashMap::new(),
        }
    }
}

impl ChatOptions {
    /// Whether to add a generation prompt for a new assistant turn after the
    /// existing chat history.
    pub fn add_generation_prompt(&self) -> bool {
        matches!(
            self.generation_prompt_mode,
            GenerationPromptMode::StartNewAssistant
        )
    }

    /// Whether to leave the final assistant message open so generation
    /// continues it.
    pub fn continue_final_message(&self) -> bool {
        matches!(
            self.generation_prompt_mode,
            GenerationPromptMode::ContinueFinalAssistant
        )
    }

    /// Bring the request's `chat_template_kwargs` to their canonical form
    /// before any renderer or parser reads them: a `null` value leaves its key
    /// unset, so server defaults and values derived from typed fields apply,
    /// and a `chat_template` key is the request's chat template, as in Python's
    /// `merge_kwargs`. Python also unsets `"auto"`; here it is an ordinary
    /// value, since the template owns what its kwargs mean.
    pub(crate) fn normalize_template_kwargs(&mut self) -> Result<()> {
        self.template_kwargs.retain(|_, value| !value.is_null());
        match self.template_kwargs.remove("chat_template") {
            // The top-level `chat_template` wins, whatever the kwarg holds.
            None => {}
            Some(_) if self.chat_template.is_some() => {}
            Some(Value::String(template)) => self.chat_template = Some(template),
            Some(other) => bail_invalid_chat_template_kwargs!(
                "template kwarg `chat_template` must be a string, got {other}"
            ),
        }
        Ok(())
    }
}

/// Tool-choice semantics supported by `vllm-chat`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatToolChoice {
    #[default]
    None,
    Auto,
    Required,
    Function {
        name: String,
    },
    /// Calls are restricted to the named tools, while every tool stays in the
    /// prompt so that the prompt prefix does not depend on the choice.
    AllowedTools {
        mode: AllowedToolsMode,
        names: Vec<String>,
    },
}

impl From<&ChatToolChoice> for xgrammar_structural_tag::ToolChoice {
    fn from(tool_choice: &ChatToolChoice) -> Self {
        match tool_choice {
            ChatToolChoice::None => Self::none(),
            ChatToolChoice::Auto => Self::auto(),
            ChatToolChoice::Required => Self::required(),
            ChatToolChoice::Function { name } => Self::function(name.clone()),
            ChatToolChoice::AllowedTools { mode, names } => {
                Self::allowed_tools(*mode, names.iter().map(AllowedToolRef::function).collect())
            }
        }
    }
}

/// Resolved tool state shared by rendering, output parsing, and constraints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedToolContext {
    /// Request-level tools rendered before the ordered chat history.
    pub initial_tools: Vec<ChatTool>,
    /// Request-level and message-scoped tools available for this generation.
    pub effective_tools: Vec<ChatTool>,
    /// Resolved tool-choice behavior for this request.
    pub tool_choice: ChatToolChoice,
    /// Whether more than one parsed tool call may be surfaced northbound.
    pub parallel_tool_calls: bool,
}

impl ResolvedToolContext {
    /// Resolve one complete tool context from request and message declarations.
    pub fn new(
        messages: &[ChatMessage],
        initial_tools: Vec<ChatTool>,
        requested_tool_choice: Option<ChatToolChoice>,
        parallel_tool_calls: bool,
    ) -> Result<Self> {
        let dynamic_tool_count = messages
            .iter()
            .filter_map(ChatMessage::declared_tools)
            .map(<[ChatTool]>::len)
            .sum::<usize>();
        let mut effective_tools = Vec::with_capacity(initial_tools.len() + dynamic_tool_count);
        let mut names = HashSet::with_capacity(effective_tools.capacity());

        for tool in initial_tools
            .iter()
            .chain(messages.iter().filter_map(ChatMessage::declared_tools).flatten())
        {
            if !names.insert(tool.name.clone()) {
                return Err(Error::DuplicateToolName {
                    name: tool.name.clone(),
                });
            }
            effective_tools.push(tool.clone());
        }

        // Renderers look referenced tools up by name, so every reference must
        // name a request-level or message-scoped tool.
        if let Some(name) = messages
            .iter()
            .flat_map(ChatMessage::tool_references)
            .find(|name| !names.contains(*name))
        {
            return Err(Error::ToolReferenceNotFound {
                name: name.to_owned(),
            });
        }

        // With no tool available, `auto` (also the default) has nothing to
        // call and means `none`, while `required` cannot be satisfied.
        let tool_choice = match requested_tool_choice {
            None | Some(ChatToolChoice::Auto) if effective_tools.is_empty() => ChatToolChoice::None,
            None => ChatToolChoice::Auto,
            Some(tool_choice) => tool_choice,
        };

        match &tool_choice {
            ChatToolChoice::Required if effective_tools.is_empty() => {
                return Err(Error::ToolChoiceRequiresTools);
            }
            ChatToolChoice::Function { name } if !names.contains(name) => {
                return Err(Error::ToolChoiceFunctionNotFound { name: name.clone() });
            }
            ChatToolChoice::AllowedTools {
                mode,
                names: allowed,
            } => {
                if let Some(name) = allowed.iter().find(|name| !names.contains(*name)) {
                    return Err(Error::ToolChoiceFunctionNotFound { name: name.clone() });
                }
                if *mode == AllowedToolsMode::Required && allowed.is_empty() {
                    return Err(Error::ToolChoiceRequiresTools);
                }
            }
            ChatToolChoice::None
            | ChatToolChoice::Auto
            | ChatToolChoice::Required
            | ChatToolChoice::Function { .. } => {}
        }

        Ok(Self {
            initial_tools,
            effective_tools,
            tool_choice,
            parallel_tool_calls,
        })
    }

    /// Return whether tool output parsing is active for this request.
    ///
    /// An empty allowed-tools list allows no call, so it parses like `none`
    /// while the tools stay in the prompt.
    pub fn parsing_enabled(&self) -> bool {
        let allows_calls = match &self.tool_choice {
            ChatToolChoice::None => false,
            ChatToolChoice::AllowedTools { names, .. } => !names.is_empty(),
            ChatToolChoice::Auto | ChatToolChoice::Required | ChatToolChoice::Function { .. } => {
                true
            }
        };
        allows_calls && !self.effective_tools.is_empty()
    }

    /// Drop request-level tools when `tool_choice` is `none`, so they are not
    /// rendered into the prompt. Message-scoped tools stay, as they are part of
    /// the chat history.
    pub(crate) fn exclude_initial_tools_if_none(&mut self) {
        if matches!(self.tool_choice, ChatToolChoice::None) {
            // `new` places request-level tools first in `effective_tools`.
            self.effective_tools.drain(..self.initial_tools.len());
            self.initial_tools.clear();
        }
    }
}

impl Default for ResolvedToolContext {
    fn default() -> Self {
        Self {
            initial_tools: Vec::new(),
            effective_tools: Vec::new(),
            tool_choice: ChatToolChoice::None,
            parallel_tool_calls: true,
        }
    }
}

/// One chat request ready to be rendered into a prompt and lowered into a
/// generate request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    /// Stable caller-supplied request ID.
    pub request_id: String,
    /// Ordered chat history to render.
    pub messages: Vec<ChatMessage>,
    /// User-facing sampling parameters accepted by `vllm-chat`.
    pub sampling_params: SamplingParams,
    /// Chat-specific rendering options.
    pub chat_options: ChatOptions,
    /// Resolved request-level and message-scoped tool behavior.
    pub tool_context: ResolvedToolContext,
    /// Text decode options for incremental detokenization.
    pub decode_options: TextDecodeOptions,
    /// Whether to emit intermediate northbound content deltas before the
    /// terminal result.
    ///
    /// If `false`, callers only observe the terminal accumulated assistant
    /// output. If `true`, callers may receive zero or more incremental
    /// content events before the final terminal one.
    pub intermediate: bool,
    /// Prompt-truncation policy resolved by the caller.
    pub prompt_truncation: Option<PromptTruncation>,
    /// Request scheduling priority (lower means earlier handling; default 0).
    pub priority: i32,
    /// Documents for RAG (retrieval-augmented generation), passed to the chat
    /// template.
    pub documents: Option<Vec<ChatDocument>>,
    /// Salt for prefix cache isolation in multi-user environments.
    pub cache_salt: Option<String>,
    /// Whether to add special tokens (e.g. BOS) during prompt tokenization.
    pub add_special_tokens: bool,
    /// Override data parallel rank.
    #[serde(default)]
    pub data_parallel_rank: Option<u32>,
    /// Stable session identity shared by related requests.
    #[serde(default)]
    pub session_id: Option<String>,
    /// LoRA adapter selected for this request.
    #[serde(default)]
    pub lora_request: Option<LoraRequest>,
    /// Whether to report the rendered prompt text through
    /// [`ChatEventStream::prompt_text`](crate::ChatEventStream::prompt_text)
    /// and [`CollectedAssistantMessage::prompt_text`](crate::CollectedAssistantMessage::prompt_text).
    #[serde(default)]
    pub return_prompt_text: bool,
}

impl ChatRequest {
    /// Construct a minimal request carrying only the parsing and decoding
    /// state needed to create and drive a [`crate::ChatOutputProcessor`]
    /// over already-tokenized prompts (e.g. `output_mode="derender"`).
    pub fn for_output_parsing(
        request_id: String,
        sampling_params: SamplingParams,
        tool_context: ResolvedToolContext,
        decode_options: TextDecodeOptions,
    ) -> Self {
        Self {
            request_id,
            messages: Vec::new(),
            sampling_params,
            chat_options: ChatOptions::default(),
            tool_context,
            decode_options,
            intermediate: true,
            prompt_truncation: None,
            priority: 0,
            documents: None,
            cache_salt: None,
            add_special_tokens: false,
            data_parallel_rank: None,
            session_id: None,
            lora_request: None,
            return_prompt_text: false,
        }
    }

    /// Return one minimal valid request fixture for tests.
    pub fn for_test() -> Self {
        Self {
            request_id: "test-request".to_string(),
            messages: vec![ChatMessage::text(ChatRole::User, "test")],
            sampling_params: SamplingParams::default(),
            chat_options: ChatOptions::default(),
            tool_context: ResolvedToolContext::default(),
            decode_options: TextDecodeOptions::default(),
            intermediate: true,
            prompt_truncation: None,
            priority: 0,
            documents: None,
            cache_salt: None,
            add_special_tokens: false,
            data_parallel_rank: None,
            session_id: None,
            lora_request: None,
            return_prompt_text: false,
        }
    }

    /// Validate prompt-independent request invariants before rendering or
    /// fetching remote media.
    pub fn validate(&self) -> Result<()> {
        if self.messages.is_empty() {
            return Err(Error::EmptyMessages);
        }
        match (
            self.chat_options.generation_prompt_mode,
            self.messages.last().map(ChatMessage::role),
        ) {
            (GenerationPromptMode::ContinueFinalAssistant, Some(ChatRole::Assistant)) => {}
            (GenerationPromptMode::ContinueFinalAssistant, _) => {
                bail_invalid_continue_final_message!(
                    "cannot continue the final message when the last message is not from the \
                     assistant"
                );
            }
            (GenerationPromptMode::NoGenerationPrompt, _)
            | (GenerationPromptMode::StartNewAssistant, _) => {}
        }
        self.sampling_params.validate()?;
        self.decode_options.validate(&self.request_id)?;
        if let Some(salt) = self.cache_salt.as_deref() {
            vllm_text::validate_cache_salt(salt)?;
        }
        if self.has_multimodal() && self.prompt_truncation.is_some() {
            return Err(Error::Text(
                vllm_text::Error::TruncateUnsupportedWithMultimodal,
            ));
        }
        Ok(())
    }

    /// Return true if this request contains any multimodal content in its
    /// messages.
    pub fn has_multimodal(&self) -> bool {
        self.messages.iter().any(ChatMessage::has_multimodal)
    }

    /// Return every tool available for this generation.
    pub fn tools(&self) -> &[ChatTool] {
        &self.tool_context.effective_tools
    }

    /// Return the available tool with this name, as a tool reference names it.
    pub fn tool(&self, name: &str) -> Option<&ChatTool> {
        self.tools().iter().find(|tool| tool.name == name)
    }

    /// Return request-level tools before message-scoped declarations.
    ///
    /// Renderers should use [`Self::tools`] unless their prompt format places
    /// initial and message-scoped declarations differently.
    pub fn initial_tools(&self) -> &[ChatTool] {
        &self.tool_context.initial_tools
    }

    /// Return the resolved tool-choice behavior.
    pub fn tool_choice(&self) -> &ChatToolChoice {
        &self.tool_context.tool_choice
    }

    /// Return whether more than one parsed tool call may be surfaced.
    pub fn parallel_tool_calls(&self) -> bool {
        self.tool_context.parallel_tool_calls
    }

    /// Return true if this request should enable tool parsing based on the tool
    /// choice and tool list.
    pub(crate) fn tool_parsing_enabled(&self) -> bool {
        self.tool_context.parsing_enabled()
    }

    /// Return how many parsed tool calls may be surfaced, or `None` for no
    /// limit.
    ///
    /// With tool parsing off (e.g. `tool_choice=none`), calls a parser still
    /// recognizes are dropped rather than surfaced, matching Python's parser
    /// engine.
    pub(crate) fn max_tool_calls(&self) -> Option<usize> {
        if !self.tool_parsing_enabled() {
            Some(0)
        } else if !self.parallel_tool_calls() {
            Some(1)
        } else {
            None
        }
    }

    pub(crate) fn parse_template_bool(&self, key: &str) -> Result<Option<bool>> {
        match self.chat_options.template_kwargs.get(key) {
            None => Ok(None),
            Some(Value::Bool(value)) => Ok(Some(*value)),
            Some(other) => Err(invalid_chat_template_kwargs!(
                "template kwarg `{key}` must be a boolean, got {other}"
            )),
        }
    }
}

impl ChatRole {
    /// Return the chat-template role string used by the current text-only chat
    /// backend.
    pub fn as_str(&self) -> &str {
        match self {
            Self::System => "system",
            Self::Developer => "developer",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::ToolResponse => "tool_response",
            Self::Custom(role) => role,
        }
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use itertools::Itertools as _;
    use serde_json::{json, to_value};

    use super::{
        AllowedToolRef, AllowedToolsMode, ChatContent, ChatContentPart, ChatMessage, ChatRole,
        ChatTool, ChatToolChoice, ResolvedToolContext,
    };
    use crate::Error;
    use crate::event::AssistantContentBlock;

    #[test]
    fn chat_content_deserializes_from_raw_string() {
        let content: ChatContent = serde_json::from_value(json!("hello")).unwrap();
        assert_eq!(content, ChatContent::Text("hello".to_string()));
    }

    #[test]
    fn chat_content_video_url_part_round_trips_through_serde() {
        let content = ChatContent::Parts(vec![ChatContentPart::VideoUrl {
            video_url: "https://example.com/demo.mp4".to_string(),
            uuid: Some("video-1".to_string()),
        }]);

        let value = to_value(&content).unwrap();
        assert_eq!(
            value,
            json!([{
                "type": "video_url",
                "video_url": "https://example.com/demo.mp4",
                "uuid": "video-1",
            }])
        );
        let decoded: ChatContent = serde_json::from_value(value).unwrap();
        assert_eq!(decoded, content);
    }

    #[test]
    fn chat_content_deserializes_from_openai_text_blocks() {
        let content: ChatContent =
            serde_json::from_value(json!([{ "type": "text", "text": "hello" }])).unwrap();
        assert_eq!(
            content,
            ChatContent::Parts(vec![ChatContentPart::text("hello")])
        );
    }

    #[test]
    fn chat_content_from_string_like_values_builds_text() {
        assert_eq!(
            ChatContent::from("hello"),
            ChatContent::Text("hello".to_string())
        );
        assert_eq!(
            ChatContent::from("hello".to_string()),
            ChatContent::Text("hello".to_string())
        );
    }

    #[test]
    fn chat_content_append_joins_text_at_the_boundary() {
        let image = || ChatContentPart::image_url("data:image/png;base64,a");
        let append = |mut content: ChatContent, other: ChatContent| {
            content.append(other);
            match content {
                ChatContent::Text(text) => format!("{text:?}"),
                ChatContent::Parts(parts) => {
                    let parts = parts.iter().map(|part| match part {
                        ChatContentPart::Text { text } => format!("{text:?}"),
                        _ => "<image>".to_string(),
                    });
                    format!("[{}]", parts.collect::<Vec<_>>().join(", "))
                }
            }
        };
        let appended = [
            append("a".into(), "b".into()),
            append("a".into(), vec![ChatContentPart::text("b"), image()].into()),
            append(vec![ChatContentPart::text("a"), image()].into(), "b".into()),
            append("".into(), vec![image()].into()),
            append("a".into(), "".into()),
        ];
        expect![[r#"
            "a\n\nb"
            ["a\n\nb", <image>]
            ["a", <image>, "b"]
            [<image>]
            "a""#]]
        .assert_eq(&appended.join("\n"));
    }

    #[test]
    fn chat_content_try_flattens_text_parts_without_separators() {
        let content = ChatContent::Parts(vec![
            ChatContentPart::text("hello"),
            ChatContentPart::text(" world"),
        ]);
        assert_eq!(content.try_flatten_to_text().unwrap(), "hello world");
    }

    #[test]
    fn assistant_message_collects_visible_and_reasoning_text() {
        let message = ChatMessage::assistant_blocks(vec![
            AssistantContentBlock::Reasoning {
                text: "inner".to_string(),
            },
            AssistantContentBlock::Text {
                text: "outer".to_string(),
            },
        ]);

        assert_eq!(message.role(), ChatRole::Assistant);
        assert_eq!(message.text_content().unwrap(), "outer");
        assert_eq!(message.reasoning_content().as_deref(), Some("inner"));
    }

    #[test]
    fn developer_message_round_trips_through_serde() {
        let message = ChatMessage::developer(
            "hello",
            Some(vec![ChatTool {
                name: "get_weather".to_string(),
                description: Some("Get weather".to_string()),
                parameters: json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                }),
                strict: Some(true),
                defer_loading: None,
            }]),
        );

        let value = to_value(&message).unwrap();
        let decoded: ChatMessage = serde_json::from_value(value).unwrap();
        assert_eq!(decoded, message);
    }

    fn chat_tool(name: &str) -> ChatTool {
        ChatTool {
            name: name.to_string(),
            description: None,
            parameters: json!({"type": "object"}),
            strict: None,
            defer_loading: None,
        }
    }

    #[test]
    fn resolved_tool_context_defaults_dynamic_only_tools_to_auto() {
        let messages = vec![
            ChatMessage::user("hello"),
            ChatMessage::developer("", Some(vec![chat_tool("lookup")])),
        ];

        let context = ResolvedToolContext::new(&messages, Vec::new(), None, false).unwrap();

        assert!(context.initial_tools.is_empty());
        assert_eq!(context.effective_tools, vec![chat_tool("lookup")]);
        assert_eq!(context.tool_choice, ChatToolChoice::Auto);
        assert!(!context.parallel_tool_calls);
        assert!(context.parsing_enabled());
    }

    #[test]
    fn resolved_tool_context_preserves_initial_then_message_order() {
        let messages = vec![
            ChatMessage::developer("", Some(vec![chat_tool("middle")])),
            ChatMessage::developer("policy", Some(vec![chat_tool("last")])),
        ];

        let context = ResolvedToolContext::new(
            &messages,
            vec![chat_tool("first")],
            Some(ChatToolChoice::Required),
            true,
        )
        .unwrap();

        assert_eq!(
            context
                .effective_tools
                .iter()
                .map(|tool| tool.name.as_str())
                .collect::<Vec<_>>(),
            vec!["first", "middle", "last"]
        );
        assert_eq!(context.tool_choice, ChatToolChoice::Required);
    }

    #[test]
    fn resolved_tool_context_rejects_duplicate_names() {
        let messages = vec![ChatMessage::developer("", Some(vec![chat_tool("lookup")]))];

        let error =
            ResolvedToolContext::new(&messages, vec![chat_tool("lookup")], None, true).unwrap_err();

        assert!(matches!(error, Error::DuplicateToolName { name } if name == "lookup"));
    }

    #[test]
    fn resolved_tool_context_rejects_unknown_tool_references() {
        let messages = vec![
            ChatMessage::developer("", Some(vec![chat_tool("scoped")])),
            ChatMessage::tool_response(
                vec![
                    ChatContentPart::tool_reference("lookup"),
                    ChatContentPart::tool_reference("scoped"),
                ],
                "call_0",
            ),
        ];
        ResolvedToolContext::new(&messages, vec![chat_tool("lookup")], None, true).unwrap();

        let error = ResolvedToolContext::new(&messages, Vec::new(), None, true).unwrap_err();
        assert!(matches!(error, Error::ToolReferenceNotFound { name } if name == "lookup"));
    }

    fn allowed(mode: AllowedToolsMode, names: &[&str]) -> ChatToolChoice {
        ChatToolChoice::AllowedTools {
            mode,
            names: names.iter().map(ToString::to_string).collect(),
        }
    }

    /// Without tools, an omitted or `auto` choice resolves to `none`, and every
    /// choice that needs a tool is rejected.
    #[test]
    fn resolved_tool_context_resolves_choice_by_tool_availability() {
        let lookup = || ChatToolChoice::Function {
            name: "lookup".to_string(),
        };
        let cases = [
            (None, Ok(ChatToolChoice::None), Ok(ChatToolChoice::Auto)),
            (
                Some(ChatToolChoice::None),
                Ok(ChatToolChoice::None),
                Ok(ChatToolChoice::None),
            ),
            (
                Some(ChatToolChoice::Auto),
                Ok(ChatToolChoice::None),
                Ok(ChatToolChoice::Auto),
            ),
            (
                Some(ChatToolChoice::Required),
                Err("ToolChoiceRequiresTools"),
                Ok(ChatToolChoice::Required),
            ),
            (
                Some(lookup()),
                Err("ToolChoiceFunctionNotFound"),
                Ok(lookup()),
            ),
            (
                Some(allowed(AllowedToolsMode::Auto, &["lookup"])),
                Err("ToolChoiceFunctionNotFound"),
                Ok(allowed(AllowedToolsMode::Auto, &["lookup"])),
            ),
            (
                Some(allowed(AllowedToolsMode::Required, &[])),
                Err("ToolChoiceRequiresTools"),
                Err("ToolChoiceRequiresTools"),
            ),
        ];

        for (requested, without_tools, with_tools) in cases {
            for (tools, expected) in [
                (Vec::new(), without_tools),
                (vec![chat_tool("lookup")], with_tools),
            ] {
                let case = format!("tools={}, tool_choice={requested:?}", tools.len());
                let resolved = ResolvedToolContext::new(&[], tools, requested.clone(), true)
                    .map(|context| context.tool_choice)
                    .map_err(|error| match error {
                        Error::ToolChoiceRequiresTools => "ToolChoiceRequiresTools",
                        Error::ToolChoiceFunctionNotFound { .. } => "ToolChoiceFunctionNotFound",
                        error => panic!("{case}: {error:?}"),
                    });
                assert_eq!(resolved, expected, "{case}");
            }
        }
    }

    /// `allowed_tools` restricts calls only: every declared tool stays
    /// available to the renderer, so the prompt is the same whatever subset is
    /// allowed.
    #[test]
    fn resolved_tool_context_keeps_every_tool_under_allowed_tools() {
        let messages = vec![ChatMessage::developer("", Some(vec![chat_tool("scoped")]))];
        let context = ResolvedToolContext::new(
            &messages,
            vec![chat_tool("lookup"), chat_tool("search")],
            Some(allowed(AllowedToolsMode::Required, &["scoped"])),
            true,
        )
        .unwrap();

        let names = |tools: &[ChatTool]| tools.iter().map(|tool| tool.name.clone()).collect_vec();
        assert_eq!(names(&context.initial_tools), ["lookup", "search"]);
        assert_eq!(
            names(&context.effective_tools),
            ["lookup", "search", "scoped"]
        );
        assert_eq!(
            xgrammar_structural_tag::ToolChoice::from(&context.tool_choice),
            xgrammar_structural_tag::ToolChoice::allowed_tools(
                AllowedToolsMode::Required,
                vec![AllowedToolRef::function("scoped")],
            )
        );
    }

    #[test]
    fn resolved_tool_context_validates_named_choice_against_effective_tools() {
        let messages = vec![ChatMessage::developer("", Some(vec![chat_tool("lookup")]))];
        let context = ResolvedToolContext::new(
            &messages,
            Vec::new(),
            Some(ChatToolChoice::Function {
                name: "lookup".to_string(),
            }),
            true,
        )
        .unwrap();
        assert_eq!(
            context.tool_choice,
            ChatToolChoice::Function {
                name: "lookup".to_string()
            }
        );

        let error = ResolvedToolContext::new(
            &messages,
            Vec::new(),
            Some(ChatToolChoice::Function {
                name: "missing".to_string(),
            }),
            true,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            Error::ToolChoiceFunctionNotFound { name } if name == "missing"
        ));
    }
}
