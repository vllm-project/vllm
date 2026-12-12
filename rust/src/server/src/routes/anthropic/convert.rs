// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::io::{self, Write as _};

use bytes::BufMut as _;
use indexmap::IndexMap;
use serde::Serialize;
use serde_json::{Value, json};
use thiserror_ext::AsReport as _;
use vllm_chat::{
    AssistantContentBlock, AssistantMessageExt as _, AssistantToolCall, ChatContent,
    ChatContentPart, ChatMessage, ChatOptions, ChatRequest, ChatTool, ChatToolChoice, EffortValue,
    GenerationPromptMode, ResolvedToolContext, SamplingParams,
};
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;

use super::types::{
    AssistantContent, AssistantInputBlock, ClientTool, Content, ImageSource, InputMessage,
    MessagesInput, MessagesRequest, OutputConfig, OutputEffort, OutputFormat, SystemBlock,
    TextBlock, TextContent, ThinkingConfig, ToolChangeTarget, ToolChoice, ToolChoiceKind,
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
    input: MessagesInput,
    model: &LoraModelResolution,
    request_context: ResolvedRequestContext,
) -> Result<ChatRequest, ApiError> {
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
            TextContent::Text(mut text) => {
                strip_billing_header_line(&mut text);
                text
            }
            TextContent::Blocks(blocks) => blocks
                .into_iter()
                .filter_map(|TextBlock::Text(mut block)| {
                    strip_billing_header_line(&mut block.text).then_some(block.text)
                })
                .collect(),
        };
        if !text.is_empty() {
            messages.push(ChatMessage::system(text));
        }
    }
    let mut changes = Vec::new();
    for message in input.messages {
        append_message(&mut messages, message, &mut changes);
    }
    let tool_context = resolve_tool_context(
        &mut messages,
        input.tools.unwrap_or_default(),
        changes,
        input.tool_choice,
    )?;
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
    })
}

fn resolve_tool_context(
    messages: &mut [ChatMessage],
    tools: Vec<ClientTool>,
    changes: Vec<(usize, ToolChange)>,
    tool_choice: Option<ToolChoice>,
) -> Result<ResolvedToolContext, ApiError> {
    let tools = tools.into_iter().map(ChatTool::try_from).collect::<Result<Vec<_>, _>>()?;
    let tools = apply_tool_changes(messages, tools, changes)?;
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

enum ToolChange {
    Add(ToolChangeTarget),
    Remove(ToolChangeTarget),
}

/// Index into the definitions in request order. A removal hides the tool
/// without losing the definition needed to enable it again by reference.
struct DeclaredTool {
    definition: usize,
    active: bool,
}

fn apply_tool_changes(
    messages: &mut [ChatMessage],
    mut definitions: Vec<ChatTool>,
    changes: Vec<(usize, ToolChange)>,
) -> Result<Vec<ChatTool>, ApiError> {
    if changes.is_empty() {
        return Ok(definitions);
    }
    let mut declared = IndexMap::new();
    for (definition, tool) in definitions.iter().enumerate() {
        if declared
            .insert(
                tool.name.clone(),
                DeclaredTool {
                    definition,
                    active: true,
                },
            )
            .is_some()
        {
            return Err(chat_request_error(
                "invalid Messages tools",
                vllm_chat::Error::DuplicateToolName {
                    name: tool.name.clone(),
                },
            ));
        }
    }

    // Capture the definitions that each earlier tool result referred to.
    // Results after the last change are validated by ResolvedToolContext.
    let mut history = messages.iter_mut().enumerate().peekable();
    let mut historical_results = Vec::new();
    for (at, change) in changes {
        while let Some((_, message)) = history.next_if(|(index, _)| *index < at) {
            if let ChatMessage::ToolResponse { content, .. } = message {
                let mut references = Vec::new();
                for name in content.tool_references() {
                    let entry =
                        declared.get(name).filter(|entry| entry.active).ok_or_else(|| {
                            chat_request_error(
                                "invalid Messages tools",
                                vllm_chat::Error::ToolReferenceNotFound {
                                    name: name.to_owned(),
                                },
                            )
                        })?;
                    references.push(entry.definition);
                }
                if !references.is_empty() {
                    historical_results.push((content, references));
                }
            }
        }
        let (name, active) = match change {
            ToolChange::Add(ToolChangeTarget::Definition { definition }) => {
                let tool = ChatTool::try_from(definition)?;
                declared.insert(
                    tool.name.clone(),
                    DeclaredTool {
                        definition: definitions.len(),
                        active: true,
                    },
                );
                definitions.push(tool);
                continue;
            }
            ToolChange::Add(ToolChangeTarget::Reference { name }) => (name, true),
            ToolChange::Remove(ToolChangeTarget::Reference { name }) => (name, false),
            ToolChange::Remove(ToolChangeTarget::Definition { .. }) => {
                return Err(invalid_request!(
                    param = "messages",
                    "tool_removal only accepts a tool_reference"
                ));
            }
        };
        let entry = declared.get_mut(&name).ok_or_else(|| {
            invalid_request!(param = "messages", "Tool '{name}' is not declared in tools")
        })?;
        entry.active = active;
        if active {
            definitions[entry.definition].defer_loading = None;
        }
    }
    if !historical_results.is_empty() {
        // A replayed definition can occupy a new slot but still render identically.
        // Compare once per definition, even if many results reference it.
        let can_use_native_reference: Vec<_> = definitions
            .iter()
            .enumerate()
            .map(|(id, tool)| {
                let entry = &declared[&tool.name];
                entry.active
                    && (entry.definition == id
                        || same_tool_definition(&definitions[entry.definition], tool))
            })
            .collect();
        // Bound the generated history separately from the incoming HTTP body.
        let mut remaining = crate::DEFAULT_REQUEST_BODY_LIMIT_BYTES;
        for (content, references) in historical_results {
            if references.iter().all(|&id| can_use_native_reference[id]) {
                continue;
            }
            if let ChatContent::Parts(parts) = content {
                let tools = references.into_iter().map(|id| &definitions[id]);
                *content = ChatContent::Text(
                    render_historical_tools(tools, parts, &mut remaining).map_err(|_| {
                        invalid_request!(
                            param = "messages",
                            "Expanded historical tool results exceed the {}-byte limit",
                            crate::DEFAULT_REQUEST_BODY_LIMIT_BYTES
                        )
                    })?,
                );
            }
        }
    }
    Ok(declared
        .into_values()
        .filter(|entry| entry.active)
        .map(|entry| definitions[entry.definition].clone())
        .collect())
}

fn same_tool_definition(left: &ChatTool, right: &ChatTool) -> bool {
    left.name == right.name
        && left.description == right.description
        && left.strict == right.strict
        && left.defer_loading == right.defer_loading
        && same_rendered_json(&left.parameters, &right.parameters)
}

/// Templates serialize schema objects in insertion order, including objects
/// nested inside arrays. Value equality alone ignores that order.
fn same_rendered_json(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|((ak, av), (bk, bv))| ak == bk && same_rendered_json(av, bv))
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(av, bv)| same_rendered_json(av, bv))
        }
        // Negative and positive zero are equal floats with different JSON representations.
        (Value::Number(a), Value::Number(b)) if a.is_f64() && b.is_f64() => {
            a.as_f64().map(f64::to_bits) == b.as_f64().map(f64::to_bits)
        }
        _ => left == right,
    }
}

/// Templates such as GLM cannot mix native references and plain text in one
/// result. Emit one schema per line followed by the original result text.
fn render_historical_tools<'a>(
    tools: impl Iterator<Item = &'a ChatTool>,
    parts: &[ChatContentPart],
    remaining: &mut usize,
) -> io::Result<String> {
    #[derive(Serialize)]
    struct SchemaLine<'a> {
        name: &'a str,
        parameters: &'a Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        description: Option<&'a str>,
    }

    let mut bytes = Vec::new();
    let mut output = (&mut bytes).limit(*remaining).writer();
    for (index, tool) in tools.enumerate() {
        if index > 0 {
            output.write_all(b"\n")?;
        }
        serde_json::to_writer(
            &mut output,
            &SchemaLine {
                name: &tool.name,
                parameters: &tool.parameters,
                description: tool.description.as_deref(),
            },
        )?;
    }
    for part in parts {
        if let ChatContentPart::Text { text } = part {
            output.write_all(b"\n")?;
            output.write_all(text.as_bytes())?;
        }
    }
    *remaining -= bytes.len();
    Ok(String::from_utf8(bytes).expect("JSON and result text are UTF-8"))
}

fn append_message(
    messages: &mut Vec<ChatMessage>,
    message: InputMessage,
    changes: &mut Vec<(usize, ToolChange)>,
) {
    match message {
        InputMessage::System { content } => {
            let content = match content {
                Content::Text(mut text) => {
                    strip_billing_header_line(&mut text).then_some(ChatContent::Text(text))
                }
                Content::Blocks(blocks) => {
                    let parts: Vec<_> = blocks
                        .into_iter()
                        .filter_map(|block| match block {
                            SystemBlock::Text(mut block) => {
                                strip_billing_header_line(&mut block.text)
                                    .then(|| ChatContentPart::text(block.text))
                            }
                            SystemBlock::ToolAddition { tool } => {
                                changes.push((messages.len(), ToolChange::Add(tool)));
                                None
                            }
                            SystemBlock::ToolRemoval { tool } => {
                                changes.push((messages.len(), ToolChange::Remove(tool)));
                                None
                            }
                        })
                        .collect();
                    (!parts.is_empty()).then(|| parts_to_content(parts))
                }
            };
            if let Some(content) = content {
                messages.push(ChatMessage::developer(content, None));
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn historical_tool_results_share_one_byte_budget() {
        let tool = ChatTool {
            name: "lookup".into(),
            parameters: json!({}),
            description: None,
            strict: None,
            defer_loading: None,
        };
        let expected = "{\"name\":\"lookup\",\"parameters\":{}}\né";
        let parts = [ChatContentPart::text("é")];
        let mut remaining = 2 * expected.len() - 1;
        let rendered =
            render_historical_tools([&tool].into_iter(), &parts, &mut remaining).unwrap();
        assert_eq!(rendered, expected);
        assert_eq!(remaining, expected.len() - 1);
        assert!(render_historical_tools([&tool].into_iter(), &parts, &mut remaining).is_err());
        let mut exact = expected.len();
        assert_eq!(
            render_historical_tools([&tool].into_iter(), &parts, &mut exact).unwrap(),
            expected
        );
        assert_eq!(exact, 0);
    }
}
