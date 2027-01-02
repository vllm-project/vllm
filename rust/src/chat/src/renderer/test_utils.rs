// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::EffortValue;
use crate::event::{AssistantContentBlock, AssistantToolCall};
use crate::request::{
    ChatContent, ChatContentPart, ChatMessage, ChatRequest, ChatTool, ChatToolChoice,
    GenerationPromptMode, OperatorRole, ResolvedToolContext,
};

/// Options for constructing a [`ChatRequest`] from a fixture file.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FixtureRequestOptions {
    /// Optional thinking toggle applied only when the fixture does not already
    /// set `thinking` / `enable_thinking` in [`FixtureRequest::template_kwargs`].
    pub enable_thinking: Option<bool>,
    /// Whether fixtures ending in an assistant message should omit the
    /// trailing generation prompt.
    pub no_generation_prompt_when_last_assistant: bool,
}

/// Read a fixture file from the given path and convert it into a [`ChatRequest`]
/// using the provided options.
pub(crate) fn fixture_chat_request(path: &Path, options: FixtureRequestOptions) -> ChatRequest {
    let fixture = fs::read_to_string(path).unwrap();
    let fixture: FixtureFile = serde_json::from_str(&fixture).unwrap();
    fixture.into_chat_request(options)
}

/// Fixture file format for chat-renderer tests.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum FixtureFile {
    WithRequest(Box<FixtureRequest>),
    MessagesOnly(Vec<FixtureMessage>),
}

#[derive(Debug, Deserialize)]
pub(crate) struct FixtureRequest {
    #[serde(default)]
    tools: Vec<FixtureTool>,
    messages: Vec<FixtureMessage>,
    add_generation_prompt: Option<bool>,
    reasoning_effort: Option<EffortValue>,
    /// Standard response format passed to model-specific renderers.
    #[serde(default)]
    response_format: Option<Value>,
    /// Extra chat-template kwargs (thinking, preserve_thinking, …).
    #[serde(default)]
    template_kwargs: HashMap<String, Value>,
    /// When omitted, defaults to `auto` if tools are present, otherwise `none`.
    #[serde(default)]
    tool_choice: Option<ChatToolChoice>,
}

impl FixtureFile {
    /// Convert the fixture into a [`ChatRequest`] using the provided options.
    pub(crate) fn into_chat_request(self, options: FixtureRequestOptions) -> ChatRequest {
        self.into_request().into_chat_request(options)
    }

    fn into_request(self) -> FixtureRequest {
        match self {
            Self::WithRequest(request) => *request,
            Self::MessagesOnly(messages) => FixtureRequest {
                tools: Vec::new(),
                messages,
                add_generation_prompt: None,
                reasoning_effort: None,
                response_format: None,
                template_kwargs: HashMap::new(),
                tool_choice: None,
            },
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub(crate) enum FixtureMessage {
    System {
        content: FixtureContent,
    },
    Developer {
        #[serde(default)]
        content: FixtureContent,
        #[serde(default)]
        tools: Vec<FixtureTool>,
    },
    User {
        content: FixtureContent,
    },
    Assistant {
        #[serde(default)]
        content: FixtureContent,
        #[serde(default)]
        reasoning_content: String,
        #[serde(default)]
        tool_calls: Vec<FixtureToolCall>,
    },
    Tool {
        content: FixtureContent,
        #[serde(default)]
        tool_call_id: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum FixtureContent {
    Text(String),
    Parts(Vec<FixtureContentPart>),
}

impl Default for FixtureContent {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum FixtureContentPart {
    Text { text: String },
    ImageUrl { image_url: String },
    InputAudio { data: String },
    AudioUrl { audio_url: String },
}

#[derive(Debug, Deserialize)]
pub(crate) struct FixtureTool {
    function: FixtureToolFunction,
}

#[derive(Debug, Deserialize)]
struct FixtureToolFunction {
    name: String,
    description: Option<String>,
    /// Omitted parameters are `null`, as the server lowers them.
    #[serde(default)]
    parameters: Value,
    #[serde(default)]
    strict: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct FixtureToolCall {
    #[serde(default)]
    id: Option<String>,
    function: FixtureToolCallFunction,
}

#[derive(Debug, Deserialize)]
struct FixtureToolCallFunction {
    name: String,
    arguments: String,
}

impl FixtureRequest {
    fn into_chat_request(self, options: FixtureRequestOptions) -> ChatRequest {
        let tools = to_chat_tools(&self.tools);

        let messages = self
            .messages
            .into_iter()
            .enumerate()
            .map(|(index, message)| fixture_message_to_chat_message(index, message))
            .collect::<Vec<_>>();
        let tool_context = ResolvedToolContext::new(&messages, tools, self.tool_choice, true)
            .expect("fixture tool context should resolve");

        let mut request = ChatRequest {
            request_id: "renderer-fixture".to_string(),
            messages,
            tool_context,
            ..ChatRequest::for_test()
        };

        if options.no_generation_prompt_when_last_assistant
            && matches!(request.messages.last(), Some(ChatMessage::Assistant { .. }))
        {
            request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;
        }
        if self.add_generation_prompt == Some(false) {
            request.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;
        }
        request.chat_options.reasoning_effort = self.reasoning_effort;
        request.chat_options.response_format = self.response_format;
        request.chat_options.template_kwargs.extend(self.template_kwargs);

        // Options supply a default thinking toggle only when the fixture did not.
        if let Some(thinking) = options.enable_thinking {
            let kwargs = &mut request.chat_options.template_kwargs;
            if !kwargs.contains_key("thinking") && !kwargs.contains_key("enable_thinking") {
                kwargs.insert("thinking".to_string(), Value::Bool(thinking));
                kwargs.insert("enable_thinking".to_string(), Value::Bool(thinking));
            }
        }

        request
    }
}

fn fixture_message_to_chat_message(index: usize, message: FixtureMessage) -> ChatMessage {
    match message {
        FixtureMessage::System { content } => ChatMessage::system(to_chat_content(content)),
        FixtureMessage::Developer { content, tools } if tools.is_empty() => {
            ChatMessage::developer(to_chat_content(content))
        }
        FixtureMessage::Developer { content, tools } => ChatMessage::tool_declaration_with_text(
            to_chat_tools(&tools),
            OperatorRole::Developer,
            to_chat_content(content),
        ),
        FixtureMessage::User { content } => ChatMessage::user(to_chat_content(content)),
        FixtureMessage::Assistant {
            content,
            reasoning_content,
            tool_calls,
        } => {
            let mut blocks = Vec::new();
            if !reasoning_content.is_empty() {
                blocks.push(AssistantContentBlock::Reasoning {
                    text: reasoning_content,
                });
            }
            match content {
                FixtureContent::Text(text) => {
                    if !text.is_empty() {
                        blocks.push(AssistantContentBlock::Text { text, phase: None });
                    }
                }
                // One text block per part, as the server lowers them.
                FixtureContent::Parts(parts) => {
                    blocks.extend(parts.into_iter().map(|part| match part {
                        FixtureContentPart::Text { text } => {
                            AssistantContentBlock::Text { text, phase: None }
                        }
                        _ => panic!("assistant fixture content parts must be text"),
                    }))
                }
            }
            blocks.extend(
                tool_calls.into_iter().enumerate().map(|(tool_index, tool_call)| {
                    AssistantContentBlock::ToolCall(AssistantToolCall {
                        id: tool_call
                            .id
                            .unwrap_or_else(|| format!("fixture-tool-call-{index}-{tool_index}")),
                        name: tool_call.function.name,
                        arguments: tool_call.function.arguments,
                    })
                }),
            );
            ChatMessage::assistant_blocks(blocks)
        }
        FixtureMessage::Tool {
            content,
            tool_call_id,
        } => ChatMessage::tool_response(
            to_chat_content(content),
            tool_call_id.unwrap_or_else(|| format!("fixture-tool-response-{index}")),
        ),
    }
}

fn to_chat_content(content: FixtureContent) -> ChatContent {
    match content {
        FixtureContent::Text(text) => ChatContent::Text(text),
        FixtureContent::Parts(parts) => ChatContent::Parts(
            parts
                .into_iter()
                .map(|part| match part {
                    FixtureContentPart::Text { text } => ChatContentPart::text(text),
                    FixtureContentPart::ImageUrl { image_url } => {
                        ChatContentPart::image_url(image_url)
                    }
                    FixtureContentPart::InputAudio { data } => ChatContentPart::InputAudio {
                        data,
                        format: None,
                        uuid: None,
                        extra_fields: Default::default(),
                    },
                    FixtureContentPart::AudioUrl { audio_url } => ChatContentPart::AudioUrl {
                        audio_url,
                        uuid: None,
                        extra_fields: Default::default(),
                    },
                })
                .collect(),
        ),
    }
}

fn to_chat_tools(tools: &[FixtureTool]) -> Vec<ChatTool> {
    tools
        .iter()
        .map(|tool| ChatTool {
            name: tool.function.name.clone(),
            description: tool.function.description.clone(),
            parameters: tool.function.parameters.clone(),
            strict: tool.function.strict,
            defer_loading: None,
        })
        .collect()
}

/// One tool with a description, optionally deferred.
pub(crate) fn tool(
    name: &str,
    description: &str,
    parameters: Value,
    defer_loading: bool,
) -> ChatTool {
    ChatTool {
        name: name.to_string(),
        description: Some(description.to_string()),
        parameters,
        strict: None,
        defer_loading: defer_loading.then_some(true),
    }
}

/// A DeepSeek tool search turn with thinking off: `tool_search` and two
/// deferred tools, and a search result referencing `references`, followed by
/// user text. Matches the Messages request of the deepseek-recipe goldens.
pub(crate) fn tool_search_request(references: &[&str]) -> ChatRequest {
    let messages = vec![
        ChatMessage::user("weather in Paris?"),
        ChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(AssistantToolCall {
            id: "call_1".to_string(),
            name: "tool_search".to_string(),
            arguments: r#"{"query": "weather"}"#.to_string(),
        })]),
        ChatMessage::tool_response(
            references
                .iter()
                .map(|name| ChatContentPart::tool_reference(*name))
                .collect::<Vec<_>>(),
            "call_1",
        ),
        ChatMessage::user("go on"),
    ];
    let tools = vec![
        tool(
            "tool_search",
            "Search tools",
            json!({"type": "object", "properties": {"query": {"type": "string"}}}),
            false,
        ),
        tool(
            "get_weather",
            "Weather",
            json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            true,
        ),
        tool("get_time", "Time", json!({"type": "object"}), true),
    ];
    let tool_context = ResolvedToolContext::new(&messages, tools, None, true).unwrap();
    let mut request = ChatRequest {
        messages,
        tool_context,
        ..ChatRequest::for_test()
    };
    request
        .chat_options
        .template_kwargs
        .insert("thinking".into(), Value::Bool(false));
    request
}

/// A tool search turn whose result loads a tool the request does not declare,
/// as a Responses `tool_search_output` does, with thinking off: `tool_search`
/// is the only declared tool. With `searched`, the user turn is followed by a
/// search call, a result that references `get_weather` and carries its
/// definition, and user text.
pub(crate) fn loaded_tool_search_request(searched: bool) -> ChatRequest {
    let mut messages = vec![ChatMessage::user("weather in Paris?")];
    if searched {
        let get_weather = tool(
            "get_weather",
            "Weather",
            json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            false,
        );
        messages.extend([
            ChatMessage::assistant_blocks(vec![AssistantContentBlock::ToolCall(
                AssistantToolCall {
                    id: "call_1".to_string(),
                    name: "tool_search".to_string(),
                    arguments: r#"{"query": "weather"}"#.to_string(),
                },
            )]),
            ChatMessage::ToolResponse {
                content: vec![ChatContentPart::tool_reference("get_weather")].into(),
                tool_call_id: "call_1".to_string(),
                tools: Some(vec![get_weather]),
            },
            ChatMessage::user("go on"),
        ]);
    }
    let tools = vec![tool(
        "tool_search",
        "Search tools",
        json!({"type": "object", "properties": {"query": {"type": "string"}}}),
        false,
    )];
    let tool_context = ResolvedToolContext::new(&messages, tools, None, true).unwrap();
    let mut request = ChatRequest {
        messages,
        tool_context,
        ..ChatRequest::for_test()
    };
    request
        .chat_options
        .template_kwargs
        .insert("thinking".into(), Value::Bool(false));
    request
}

/// Render [`loaded_tool_search_request`] before and after the search, check
/// that the prompt up to the end of the first user turn is the same, so the
/// loaded tool is not listed up front, and return the prompt after the search.
pub(crate) fn assert_tool_search_keeps_prompt_prefix(
    render: impl Fn(&ChatRequest) -> String,
) -> String {
    let mut before = loaded_tool_search_request(false);
    before.chat_options.generation_prompt_mode = GenerationPromptMode::NoGenerationPrompt;
    let before = render(&before);
    let after = render(&loaded_tool_search_request(true));
    assert!(
        after.starts_with(&before),
        "prompt before the search:\n{before}\nafter:\n{after}"
    );
    after
}

/// Render a conversation with a tool declaration that has text, and check
/// that the prompt is the one for the text as a message of its role with the
/// declared tool on the request, for each role and wherever the declaration
/// stands: the renderer lists the tool up front and writes only the text.
pub(crate) fn assert_tool_declaration_lists_tools_up_front<T: PartialEq + std::fmt::Debug>(
    render: impl Fn(&ChatRequest) -> T,
) {
    let tools = vec![tool("lookup", "Look up", json!({"type": "object"}), false)];
    let request = |position: usize, message: ChatMessage, request_tools: &[ChatTool]| {
        let mut messages = vec![
            ChatMessage::user("question"),
            ChatMessage::assistant_text("answer"),
            ChatMessage::user("next"),
        ];
        messages.insert(position, message);
        ChatRequest {
            tool_context: ResolvedToolContext::new(&messages, request_tools.to_vec(), None, true)
                .unwrap(),
            messages,
            ..ChatRequest::for_test()
        }
    };
    for role in [OperatorRole::System, OperatorRole::Developer] {
        for position in [0, 2] {
            let declared = ChatMessage::tool_declaration_with_text(tools.clone(), role, "policy");
            let listed = match role {
                OperatorRole::System => ChatMessage::system("policy"),
                OperatorRole::Developer => ChatMessage::developer("policy"),
            };
            assert_eq!(
                render(&request(position, declared, &[])),
                render(&request(position, listed, &tools)),
                "{role:?} text at {position}"
            );
        }
    }
}

/// A user turn followed by a tool declaration for `lookup`, with `policy` as
/// its text of `role` if any.
pub(crate) fn tool_declaration_request(role: Option<OperatorRole>) -> ChatRequest {
    let tools = vec![tool("lookup", "Look up", json!({"type": "object"}), false)];
    let declaration = match role {
        Some(role) => ChatMessage::tool_declaration_with_text(tools, role, "policy"),
        None => ChatMessage::tool_declaration(tools),
    };
    let messages = vec![ChatMessage::user("question"), declaration];
    ChatRequest {
        tool_context: ResolvedToolContext::new(&messages, Vec::new(), None, true).unwrap(),
        messages,
        ..ChatRequest::for_test()
    }
}
