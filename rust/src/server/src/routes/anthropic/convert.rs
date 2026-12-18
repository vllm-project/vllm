// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

use serde_json::{Value, json};
use thiserror_ext::AsReport as _;
use vllm_chat::{
    AssistantContentBlock, AssistantMessageExt as _, AssistantToolCall, ChatContent,
    ChatContentPart, ChatMessage, ChatOptions, ChatRequest, ChatTool, ChatToolChoice, EffortValue,
    GenerationPromptMode, ResolvedToolContext, SamplingParams,
};
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;

use super::types::{
    AddedTool, AssistantContent, AssistantInputBlock, ClientTool, Content, DocumentBlock,
    DocumentSource, ImageSource, InputMessage, MessagesInput, MessagesRequest, OutputConfig,
    OutputEffort, OutputFormat, ReferencePart, SearchResultBlock, SearchResultPart, SystemBlock,
    SystemContent, TextBlock, TextContent, ThinkingConfig, ToolChoice, ToolChoiceKind,
    ToolResultBlock, ToolResultContent, UserContent, UserInputBlock,
};
use super::validate::{validate_messages_input, validate_messages_request};
use crate::error::{ApiError, chat_request_error, invalid_request};
use crate::lora::LoraModelResolution;
use crate::routes::openai::utils::types::VllmXargs;
use crate::utils::{
    ResolvedRequestContext, merge_ec_transfer_params, merge_kv_transfer_params, resolve_session_id,
    strip_billing_header_line,
};

pub(in crate::routes) fn prepare_messages_request(
    body: MessagesRequest,
    model: &LoraModelResolution,
    mut request_context: ResolvedRequestContext,
) -> Result<ChatRequest, ApiError> {
    validate_messages_request(&body)?;
    request_context.session_id = resolve_session_id(
        &request_context,
        None,
        body.vllm_xargs.as_ref().map(VllmXargs::as_map),
    );
    let mut request = prepare_chat_request(body.input, model, request_context)?;
    request.sampling_params.max_tokens = Some(body.max_tokens);
    request.sampling_params.min_tokens = body.min_tokens;
    request.sampling_params.temperature = body.temperature;
    request.sampling_params.top_p = body.top_p;
    request.sampling_params.top_k = body.top_k;
    request.sampling_params.watermarking = body.watermarking;
    request.sampling_params.vllm_xargs = merge_kv_transfer_params(
        merge_ec_transfer_params(
            body.vllm_xargs.map(VllmXargs::into_inner),
            body.ec_transfer_params.as_ref(),
        ),
        body.kv_transfer_params.as_ref(),
    );
    request.decode_options.stop_strings = body.stop_sequences;
    request.decode_options.min_tokens = body.min_tokens.unwrap_or(0);
    request.intermediate = body.stream == Some(true);
    request.cache_salt = body.cache_salt;
    Ok(request)
}

pub(super) fn prepare_chat_request(
    mut input: MessagesInput,
    model: &LoraModelResolution,
    request_context: ResolvedRequestContext,
) -> Result<ChatRequest, ApiError> {
    input.strip_system_billing_headers();
    validate_messages_input(&input)?;
    model.model_names.check(Some(&input.model))?;
    let OutputConfig { effort, format } = input.output_config.unwrap_or_default();
    let (response_format, structured_outputs) = match format {
        Some(OutputFormat::JsonSchema { schema }) => {
            let params = StructuredOutputsParams::json(Value::Object(schema));
            params.validate().map_err(|error| {
                ApiError::invalid_request(error.to_report_string(), Some("output_config.format"))
            })?;
            let schema = params.constraint.as_json().expect("constructed with a JSON schema");
            let format = json!({
                "type": "json_schema",
                "json_schema": {"name": "json_schema", "schema": schema},
            });
            (Some(format), Some(params))
        }
        None => (None, None),
    };
    let reasoning_effort = effort.map(EffortValue::from);
    let (reasoning_effort, thinking_token_budget) = match input.thinking {
        Some(ThinkingConfig::Disabled | ThinkingConfig::BetweenTools) => {
            (Some("none".into()), None)
        }
        Some(ThinkingConfig::Enabled { budget_tokens, .. }) => {
            (reasoning_effort, Some(budget_tokens))
        }
        Some(ThinkingConfig::Adaptive { .. }) | None => (reasoning_effort, None),
    };
    let mut messages = Vec::new();
    if let Some(system) = input.system {
        let text = match system {
            TextContent::Text(text) => text,
            TextContent::Blocks(blocks) => {
                blocks.into_iter().map(|TextBlock::Text { text, .. }| text).collect()
            }
        };
        if !text.is_empty() {
            messages.push(ChatMessage::system(text));
        }
    }
    let mut additions = Vec::new();
    for message in input.messages {
        append_message(&mut messages, &mut additions, message);
    }
    let tools = input
        .tools
        .unwrap_or_default()
        .into_iter()
        .map(ChatTool::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let tools = apply_tool_additions(&mut messages, tools, additions)?;
    let tool_context = resolve_tool_context(&messages, tools, input.tool_choice)?;
    // A final turn that calls tools is closed history: continuing it cuts the
    // prompt after its text and drops the calls.
    let continuation = matches!(messages.last(), Some(ChatMessage::Assistant { content })
        if content.iter().any(|b| matches!(b, AssistantContentBlock::Text { text } if !text.is_empty()))
            && !content.has_tool_calls());
    Ok(ChatRequest {
        request_id: request_context.request_id,
        messages,
        sampling_params: SamplingParams {
            thinking_token_budget,
            structured_outputs,
            ..Default::default()
        },
        chat_options: ChatOptions {
            reasoning_effort,
            response_format,
            template_kwargs: input.chat_template_kwargs.unwrap_or_default(),
            generation_prompt_mode: if continuation {
                GenerationPromptMode::ContinueFinalAssistant
            } else {
                GenerationPromptMode::StartNewAssistant
            },
            ..Default::default()
        },
        tool_context,
        decode_options: Default::default(),
        intermediate: false,
        prompt_truncation: None,
        priority: request_context.priority.unwrap_or(0),
        documents: None,
        cache_salt: None,
        add_special_tokens: false,
        data_parallel_rank: request_context.data_parallel_rank,
        session_id: request_context.session_id,
        lora_request: model.lora_request.clone(),
        return_prompt_text: false,
        attach_logprobs_to_blocks: false,
    })
}

/// Move each added tool to the message that adds it, and return the tools left
/// at the request level.
///
/// A name has one definition, the latest, so an addition takes the tool away
/// from wherever it was declared before. Naming a tool that is already loaded
/// changes nothing.
fn apply_tool_additions(
    messages: &mut Vec<ChatMessage>,
    tools: Vec<ChatTool>,
    additions: Vec<(usize, AddedTool)>,
) -> Result<Vec<ChatTool>, ApiError> {
    if additions.is_empty() {
        return Ok(tools);
    }

    // Each tool with the index of its message, in declaration order, and the
    // position of each name's definition in that list.
    let mut latest: HashMap<_, _> =
        tools.iter().enumerate().map(|(slot, tool)| (tool.name.clone(), slot)).collect();
    let mut declared: Vec<_> = tools.into_iter().map(|tool| Some((None, tool))).collect();
    for (message_index, added) in additions {
        let mut tool = match added {
            AddedTool::ToolReference { name } => {
                let Some(&slot) = latest.get(&name) else {
                    return Err(invalid_request!(
                        param = "messages",
                        "tool_addition references tool '{name}', which is not declared in tools"
                    ));
                };
                match declared[slot].take_if(|(_, tool)| tool.defer_loading == Some(true)) {
                    Some((_, tool)) => tool,
                    None => continue,
                }
            }
            AddedTool::ToolDefinition { definition } => {
                let tool = ChatTool::try_from(definition)?;
                if let Some(&slot) = latest.get(&tool.name) {
                    declared[slot] = None;
                }
                tool
            }
        };
        tool.defer_loading = None;
        latest.insert(tool.name.clone(), declared.len());
        declared.push(Some((Some(message_index), tool)));
    }

    let mut request_tools = Vec::new();
    for (message_index, tool) in declared.into_iter().flatten() {
        let Some(message_index) = message_index else {
            request_tools.push(tool);
            continue;
        };
        let ChatMessage::Developer { tools, .. } = &mut messages[message_index] else {
            unreachable!("only system messages add tools");
        };
        tools.get_or_insert_default().push(tool);
    }
    // A message without text is empty once its additions changed nothing or
    // moved to a later message.
    messages.retain(|message| {
        !matches!(message, ChatMessage::Developer { content, tools: None } if content.is_empty())
    });
    Ok(request_tools)
}

fn resolve_tool_context(
    messages: &[ChatMessage],
    tools: Vec<ChatTool>,
    tool_choice: Option<ToolChoice>,
) -> Result<ResolvedToolContext, ApiError> {
    let (tool_choice, parallel) = match tool_choice {
        Some(choice) => (
            Some(match choice.kind {
                ToolChoiceKind::Auto => ChatToolChoice::Auto,
                ToolChoiceKind::Any => ChatToolChoice::Required,
                ToolChoiceKind::None => ChatToolChoice::None,
                ToolChoiceKind::Tool { name } => ChatToolChoice::Function { name },
            }),
            !choice.disable_parallel_tool_use.unwrap_or(false),
        ),
        None => (None, true),
    };
    ResolvedToolContext::new(messages, tools, tool_choice, parallel)
        .map_err(|error| chat_request_error("invalid Messages tools", error))
}

impl MessagesInput {
    fn strip_system_billing_headers(&mut self) {
        if let Some(system_content) = &mut self.system {
            system_content.strip_billing_headers();
        }
        self.messages.retain_mut(|message| match message {
            InputMessage::System { content } => content.strip_billing_headers(),
            _ => true,
        });
    }
}

/// Append `message`, and to `additions` the tools it adds with its index.
fn append_message(
    messages: &mut Vec<ChatMessage>,
    additions: &mut Vec<(usize, AddedTool)>,
    message: InputMessage,
) {
    match message {
        InputMessage::System { content } => {
            let content = match content {
                SystemContent::Text(text) => ChatContent::Text(text),
                SystemContent::Blocks(blocks) => {
                    let mut parts = Vec::new();
                    for block in blocks {
                        match block {
                            SystemBlock::Text { text, .. } => {
                                parts.push(ChatContentPart::text(text))
                            }
                            SystemBlock::ToolAddition { tool, .. } => {
                                additions.push((messages.len(), tool))
                            }
                        }
                    }
                    parts_to_content(parts)
                }
            };
            messages.push(ChatMessage::developer(content, None));
        }
        InputMessage::Assistant { content } => messages.push(match content {
            AssistantContent::Text(text) => ChatMessage::assistant_text(text),
            AssistantContent::Blocks(blocks) => ChatMessage::assistant_blocks(
                blocks
                    .into_iter()
                    .filter_map(|block| match block {
                        AssistantInputBlock::Text { text } => {
                            Some(AssistantContentBlock::Text { text })
                        }
                        AssistantInputBlock::Thinking { thinking, .. } => {
                            Some(AssistantContentBlock::Reasoning { text: thinking })
                        }
                        AssistantInputBlock::ToolUse { id, name, input } => {
                            Some(AssistantContentBlock::ToolCall(AssistantToolCall {
                                id,
                                name,
                                arguments: Value::Object(input).to_string(),
                            }))
                        }
                        AssistantInputBlock::RedactedThinking { .. } => None,
                    })
                    .collect(),
            ),
        }),
        InputMessage::User {
            content: UserContent::Text(text),
        } => {
            if !text.is_empty() {
                messages.push(ChatMessage::user(text));
            }
        }
        InputMessage::User {
            content: UserContent::Blocks(blocks),
        } => append_user_blocks(messages, blocks),
    }
}

fn append_user_blocks(messages: &mut Vec<ChatMessage>, blocks: Vec<UserInputBlock>) {
    let mut parts = Vec::new();
    for block in blocks {
        match block {
            UserInputBlock::Text { text } if !text.is_empty() => {
                parts.push(ChatContentPart::text(text));
            }
            UserInputBlock::Text { .. } => {}
            UserInputBlock::Image { source } => parts.push(source.into_part()),
            UserInputBlock::Document(document) => {
                parts.extend(non_empty(document.into_text()).map(ChatContentPart::text));
            }
            UserInputBlock::SearchResult(result) => {
                parts.extend(non_empty(result.into_text()).map(ChatContentPart::text));
            }
            UserInputBlock::ToolResult {
                tool_use_id,
                content,
            } => {
                if !parts.is_empty() {
                    messages.push(ChatMessage::user(parts_to_content(std::mem::take(
                        &mut parts,
                    ))));
                }
                append_tool_result(messages, tool_use_id, content);
            }
        }
    }
    if !parts.is_empty() {
        messages.push(ChatMessage::user(parts_to_content(parts)));
    }
}

fn parts_to_content(mut parts: Vec<ChatContentPart>) -> ChatContent {
    if let [ChatContentPart::Text { text }] = parts.as_mut_slice() {
        ChatContent::Text(std::mem::take(text))
    } else {
        ChatContent::Parts(parts)
    }
}

impl ImageSource {
    fn into_part(self) -> ChatContentPart {
        ChatContentPart::image_url(match self {
            Self::Url { url } => url,
            Self::Base64 { media_type, data } => {
                format!("data:{};base64,{data}", media_type.as_str())
            }
        })
    }
}

const DOCUMENT_OMITTED: &str = "[Document omitted: only inline text documents can be read.]";
const DOCUMENT_IMAGES_OMITTED: &str = "[Document images omitted.]";

fn non_empty(text: String) -> Option<String> {
    (!text.is_empty()).then_some(text)
}

/// Join the lines the Python frontend joins, so both render the same prompt.
fn reference_text(lines: impl IntoIterator<Item = String>) -> String {
    lines.into_iter().filter(|line| !line.is_empty()).collect::<Vec<_>>().join("\n")
}

impl DocumentBlock {
    /// An unreadable document becomes a note, so a request carrying one in its history is served.
    fn into_text(self) -> String {
        let header = [
            self.title
                .filter(|title| !title.is_empty())
                .map(|title| format!("Title: {title}")),
            self.context
                .filter(|context| !context.is_empty())
                .map(|context| format!("Context: {context}")),
        ];
        let body: Vec<String> = match self.source {
            DocumentSource::Text { data } => vec![data],
            DocumentSource::Content {
                content: Content::Text(text),
            } => vec![text],
            DocumentSource::Content {
                content: Content::Blocks(parts),
            } => {
                let has_image = parts.iter().any(|part| matches!(part, ReferencePart::Image));
                let text = parts.into_iter().filter_map(|part| match part {
                    ReferencePart::Text { text } => Some(text),
                    ReferencePart::Image => None,
                });
                text.chain(has_image.then(|| DOCUMENT_IMAGES_OMITTED.to_owned())).collect()
            }
            DocumentSource::Unreadable => vec![DOCUMENT_OMITTED.to_owned()],
        };
        reference_text(header.into_iter().flatten().chain(body))
    }
}

impl SearchResultBlock {
    fn into_text(self) -> String {
        let header = [
            non_empty(self.title).map(|title| format!("Title: {title}")),
            non_empty(self.source).map(|source| format!("Source: {source}")),
        ];
        let body = self.content.into_iter().map(|SearchResultPart::Text { text }| text);
        reference_text(header.into_iter().flatten().chain(body))
    }
}

fn append_tool_result(
    messages: &mut Vec<ChatMessage>,
    id: String,
    content: Option<ToolResultContent>,
) {
    let mut images = Vec::new();
    let content = match content {
        None => ChatContent::Text(String::new()),
        Some(ToolResultContent::Text(text)) => ChatContent::Text(text),
        Some(ToolResultContent::Blocks(blocks)) => {
            let mut text = Vec::new();
            let mut references = Vec::new();
            for block in blocks {
                match block {
                    ToolResultBlock::Text { text: part } => text.push(part),
                    ToolResultBlock::Image { source } => images.push(source.into_part()),
                    ToolResultBlock::ToolReference { tool_name } => {
                        references.push(ChatContentPart::tool_reference(tool_name))
                    }
                    ToolResultBlock::Document(document) => {
                        text.extend(non_empty(document.into_text()));
                    }
                    ToolResultBlock::SearchResult(result) => {
                        text.extend(non_empty(result.into_text()));
                    }
                }
            }
            let text = text.join("\n");
            if references.is_empty() {
                ChatContent::Text(text)
            } else {
                if !text.is_empty() {
                    references.push(ChatContentPart::text(text));
                }
                ChatContent::Parts(references)
            }
        }
    };
    messages.push(ChatMessage::tool_response(content, id));
    // Match Python's rendering of image-bearing results for templates whose tool role is text-only.
    if !images.is_empty() {
        messages.push(ChatMessage::user(ChatContent::Parts(images)));
    }
}

impl TryFrom<ClientTool> for ChatTool {
    type Error = ApiError;

    fn try_from(tool: ClientTool) -> Result<Self, ApiError> {
        if let Some(kind) = tool.kind
            && kind != "custom"
        {
            return Err(invalid_request!(
                param = "tools",
                "tool type '{kind}' is not supported; only custom tools are supported"
            ));
        }
        if tool.name.is_empty()
            || tool.name.len() > 128
            || !tool.name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(invalid_request!(param = "tools", "Invalid tool name"));
        }
        let mut input_schema = tool
            .input_schema
            .ok_or_else(|| invalid_request!(param = "tools", "Tool input_schema is required"))?;
        let schema_type = input_schema.entry("type").or_insert_with(|| Value::from("object"));
        if schema_type.as_str() != Some("object") {
            return Err(invalid_request!(
                param = "tools",
                "Tool input schemas must have type object"
            ));
        }
        Ok(Self {
            name: tool.name,
            description: tool.description,
            parameters: Value::Object(input_schema),
            strict: tool.strict,
            defer_loading: tool.defer_loading,
        })
    }
}

impl From<OutputEffort> for EffortValue {
    fn from(effort: OutputEffort) -> Self {
        Self::from(match effort {
            OutputEffort::Low => "low",
            OutputEffort::Medium => "medium",
            OutputEffort::High => "high",
            OutputEffort::XHigh => "xhigh",
            OutputEffort::Max => "max",
        })
    }
}

impl TextContent {
    /// Strip leading billing header lines and return whether content remains.
    fn strip_billing_headers(&mut self) -> bool {
        match self {
            Self::Text(text) => strip_billing_header_line(text),
            Self::Blocks(blocks) => {
                blocks.retain_mut(|TextBlock::Text { text, .. }| strip_billing_header_line(text));
                !blocks.is_empty()
            }
        }
    }
}

impl SystemContent {
    /// Strip leading billing header lines and return whether content remains.
    fn strip_billing_headers(&mut self) -> bool {
        match self {
            Self::Text(text) => strip_billing_header_line(text),
            Self::Blocks(blocks) => {
                blocks.retain_mut(|block| match block {
                    SystemBlock::Text { text, .. } => strip_billing_header_line(text),
                    SystemBlock::ToolAddition { .. } => true,
                });
                !blocks.is_empty()
            }
        }
    }
}
