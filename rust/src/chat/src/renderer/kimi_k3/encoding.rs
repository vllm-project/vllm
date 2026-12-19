// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Kimi K3 XTML prompt renderer.
//!
//! Port of Moonshot remote-code `encoding_k3.py::build_chat_segments()`.

use std::borrow::Cow;
use std::collections::HashMap;

use serde_json::{Map, Value, json};
use vllm_tokenizer::Tokenizer;

use super::super::MediaPartSource;
use super::super::tool_reference::run_schema_lines;
use super::KimiK3Variant;
use crate::EffortValue;
use crate::error::{Error, Result, invalid_messages};
use crate::event::AssistantMessageExt as _;
use crate::reasoning::ReasoningControl;
use crate::request::{
    ChatContent, ChatContentPart, ChatMessage, ChatRequest, ChatTool, ChatToolChoice,
    ResolvedToolContext,
};
use crate::{AssistantContentBlock, AssistantToolCall};

pub(super) const OPEN: &str = "<|open|>";
pub(super) const CLOSE: &str = "<|close|>";
pub(super) const SEP: &str = "<|sep|>";
pub(super) const END_OF_MSG: &str = "<|end_of_msg|>";
pub(super) const IMAGE_PLACEHOLDER: &str = "<|media_pad|>";

const DEFAULT_THINKING_EFFORT: &str = "max";

/// K3 prompt encoder preserving Python's per-segment tokenization boundaries.
pub(super) struct K3TokenWriter<'a> {
    tokenizer: &'a dyn Tokenizer,
    token_ids: Vec<u32>,
    media_order: Vec<MediaPartSource>,
}

impl<'a> K3TokenWriter<'a> {
    pub(super) fn new(tokenizer: &'a dyn Tokenizer) -> Self {
        Self {
            tokenizer,
            token_ids: Vec::new(),
            media_order: Vec::new(),
        }
    }

    /// Encode one trusted segment with normal added-token recognition.
    pub(super) fn control(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            self.token_ids.extend(self.tokenizer.encode(text, false)?);
        }
        Ok(())
    }

    /// Encode one literal segment while bypassing every added-token matcher.
    pub(super) fn ordinary(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            self.token_ids.extend(self.tokenizer.encode_ordinary(text)?);
        }
        Ok(())
    }

    fn image(&mut self, message_index: usize, content_part_index: usize) -> Result<()> {
        self.control(IMAGE_PLACEHOLDER)?;
        self.media_order.push(MediaPartSource {
            message_index,
            content_part_index,
        });
        Ok(())
    }

    pub(super) fn finish(self) -> (Vec<u32>, Vec<MediaPartSource>) {
        (self.token_ids, self.media_order)
    }
}

/// Render and tokenize one chat request while recording media in placeholder order.
pub(super) fn render_request_with_media_order(
    request: &ChatRequest,
    tokenizer: &dyn Tokenizer,
    reasoning: &ReasoningControl,
) -> Result<(Vec<u32>, Vec<MediaPartSource>)> {
    let thinking = reasoning.is_enabled();
    let thinking_effort = reasoning.effort().and_then(EffortValue::as_str);
    let tools = request_tools(request);
    let tool_context = &request.tool_context;
    let mut out = K3TokenWriter::new(tokenizer);

    if !tools.is_empty() {
        write_tool_declare(&mut out, tools, false)?;
    }

    if let Some(effort) = thinking_effort {
        // Preserve the checkpoint's literal guidance text: it names `medium`
        // even for K3, whose encoder does not accept it.
        write_internal_system(
            &mut out,
            "thinking-effort",
            &format!(
                "`thinking_effort` guides on how much to think in your \
                 thinking channel (not including the response channel), \
                 supported values include `low`, `medium`, `high`, and `max`.\n\
                 Now the system is invoked with `thinking_effort={effort}`."
            ),
        )?;
    }

    let mut tool_runs = ToolRunTracker::default();

    for (message_index, message) in request.messages.iter().enumerate() {
        if let ChatMessage::ToolResponse {
            content,
            tool_call_id,
            name,
            ..
        } = message
        {
            tool_runs.push(PendingToolResponse {
                message_index,
                content,
                tool_call_id,
                name: name.as_deref(),
            });
            continue;
        }
        tool_runs.flush(&mut out, tool_context)?;

        match message {
            // Python: role=system with a `tools` field renders a dynamic
            // tool-declare (`## New Tools Available`). Map that to Developer
            // messages that carry tools (OpenAI "developer" / system-tools).
            ChatMessage::Developer {
                content,
                tools: Some(local_tools),
            } if !local_tools.is_empty() => {
                write_tool_declare(&mut out, local_tools, true)?;
                if !content_is_empty(content) {
                    write_role_message(
                        &mut out,
                        tool_context,
                        "system",
                        None,
                        message_index,
                        content,
                    )?;
                }
            }
            ChatMessage::System { content } | ChatMessage::Developer { content, .. } => {
                write_role_message(
                    &mut out,
                    tool_context,
                    "system",
                    None,
                    message_index,
                    content,
                )?;
            }
            ChatMessage::User { content } => {
                write_role_message(&mut out, tool_context, "user", None, message_index, content)?;
            }
            ChatMessage::Assistant { content } => {
                tool_runs.record_assistant_calls(content);
                write_assistant_message(&mut out, content, thinking)?;
            }
            ChatMessage::ToolResponse { .. } => unreachable!("handled above"),
            ChatMessage::Custom { role, .. } => {
                return Err(Error::UnsupportedChatRole { role: role.clone() });
            }
        }
    }
    tool_runs.flush(&mut out, tool_context)?;

    match request.tool_choice() {
        ChatToolChoice::Required => {
            write_internal_system(
                &mut out,
                "tool-choice",
                "The system is invoked with `tool_choice=required`.\n\
                 You MUST call tools in the next message.",
            )?;
        }
        // Emit only when tools are present: Rust defaults tool_choice to None
        // for tool-free requests, which must not inject a tool-choice message.
        ChatToolChoice::None if !request.listed_tools().is_empty() => {
            write_internal_system(
                &mut out,
                "tool-choice",
                "The system is invoked with `tool_choice=none`.\n\
                 You MUST NOT call any tools in the next message.",
            )?;
        }
        // Like the reference encoder, an object choice injects no message.
        ChatToolChoice::None
        | ChatToolChoice::Auto
        | ChatToolChoice::Function { .. }
        | ChatToolChoice::AllowedTools { .. } => {}
    }

    write_response_format(&mut out, request)?;

    if request.chat_options.add_generation_prompt() {
        write_open_tag(&mut out, "message", &[("role", "assistant")])?;
        write_open_tag(&mut out, if thinking { "think" } else { "response" }, &[])?;
    }

    Ok(out.finish())
}

#[derive(Clone, Copy)]
struct PendingToolResponse<'a> {
    message_index: usize,
    content: &'a ChatContent,
    tool_call_id: &'a str,
    name: Option<&'a str>,
}

/// Tracks the latest assistant message's tool calls and renders each run of
/// consecutive tool responses against them.
///
/// A run whose `tool_call_id`s all match the latest assistant turn (by
/// explicit `id` or synthetic `{name}:{zero_based_index}` alias, matching
/// Python's `_order_k3_tool_messages`) is reordered into call order. Any
/// other run keeps its message order and ignores the ids, as
/// `encoding_k3.py::build_chat_segments()` does: each message takes the
/// non-empty `name` sent with it, else the call at its position among the tool
/// messages since that assistant message.
#[derive(Default)]
struct ToolRunTracker<'a> {
    id_index: HashMap<Cow<'a, str>, (usize, &'a str)>,
    preceding_tool_names: Vec<&'a str>,
    tool_index: usize,
    pending: Vec<PendingToolResponse<'a>>,
}

impl<'a> ToolRunTracker<'a> {
    fn record_assistant_calls(&mut self, content: &'a [AssistantContentBlock]) {
        self.id_index.clear();
        self.preceding_tool_names.clear();
        self.tool_index = 0;
        for (zero_based_position, call) in content.tool_calls().enumerate() {
            let call_position = zero_based_position + 1;
            self.preceding_tool_names.push(call.name.as_str());
            if !call.name.is_empty() {
                if !call.id.is_empty() {
                    self.id_index
                        .entry(Cow::Borrowed(call.id.as_str()))
                        .or_insert((call_position, call.name.as_str()));
                }
                self.id_index
                    .entry(Cow::Owned(format!("{}:{zero_based_position}", call.name)))
                    .or_insert((call_position, call.name.as_str()));
            }
        }
    }

    fn push(&mut self, response: PendingToolResponse<'a>) {
        self.pending.push(response);
    }

    fn flush(
        &mut self,
        out: &mut K3TokenWriter<'_>,
        tool_context: &ResolvedToolContext,
    ) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }

        let matched: Option<Vec<_>> = self
            .pending
            .iter()
            .copied()
            .map(|response| {
                self.id_index
                    .get(response.tool_call_id)
                    .map(|&(position, tool_name)| (position, tool_name, response))
            })
            .collect();

        if let Some(mut resolved) = matched {
            self.pending.clear();
            self.tool_index += resolved.len();
            resolved.sort_by_key(|&(position, _, _)| position);
            for (position, tool_name, response) in resolved {
                write_tool_message(
                    out,
                    tool_context,
                    tool_name,
                    position,
                    response.message_index,
                    response.content,
                )?;
            }
        } else {
            for response in self.pending.drain(..) {
                self.tool_index += 1;
                let tool_name = response
                    .name
                    .filter(|name| !name.is_empty())
                    .or_else(|| {
                        self.preceding_tool_names
                            .get(self.tool_index - 1)
                            .copied()
                            .filter(|name| !name.is_empty())
                    })
                    .ok_or_else(|| {
                        invalid_messages!(
                            "Tool messages need a resolvable tool name: \
                             carry a matching tool_call_id, an explicit `name`, or \
                             match a preceding assistant tool_call by order."
                        )
                    })?;
                write_tool_message(
                    out,
                    tool_context,
                    tool_name,
                    self.tool_index,
                    response.message_index,
                    response.content,
                )?;
            }
        }
        Ok(())
    }
}

fn request_tools(request: &ChatRequest) -> &[ChatTool] {
    // Declare tools whenever the request carries them. K3 tool-declare is
    // independent of tool_choice; tool_choice only injects control messages.
    request.initial_tools()
}

/// Resolve standard reasoning controls and validate K3's supported effort grades.
pub(super) fn resolve_reasoning(
    request: &ChatRequest,
    defaults: &HashMap<String, Value>,
    variant: KimiK3Variant,
) -> Result<ReasoningControl> {
    let reasoning = ReasoningControl::resolve(request, defaults)?
        .fallback(ReasoningControl::enabled(DEFAULT_THINKING_EFFORT));
    if let Some(value) = reasoning.effort() {
        let effort = value.as_str().ok_or_else(|| {
            Error::InvalidReasoningEffort(format!(
                "Kimi K3 reasoning_effort must be a string, got {value}"
            ))
        })?;
        let efforts = variant.thinking_efforts();
        if !efforts.contains(&effort) {
            let (last, rest) = efforts.split_last().expect("every variant accepts some effort");
            let supported: String = rest.iter().map(|effort| format!("`{effort}`, ")).collect();
            return Err(Error::InvalidReasoningEffort(format!(
                "unsupported reasoning_effort={effort:?}; supported values are {supported}and `{last}`"
            )));
        }
    }
    Ok(reasoning)
}

fn content_is_empty(content: &ChatContent) -> bool {
    match content {
        ChatContent::Text(text) => text.is_empty(),
        ChatContent::Parts(parts) => parts.iter().all(|part| match part {
            ChatContentPart::Text { text } => text.is_empty(),
            ChatContentPart::ImageUrl { .. }
            | ChatContentPart::VideoUrl { .. }
            | ChatContentPart::InputAudio { .. }
            | ChatContentPart::AudioUrl { .. }
            | ChatContentPart::ToolReference { .. } => false,
        }),
    }
}

fn write_tool_declare(
    out: &mut K3TokenWriter<'_>,
    tools: &[ChatTool],
    dynamic: bool,
) -> Result<()> {
    let mut specs = Vec::with_capacity(tools.len());
    for tool in tools {
        let mut function = Map::new();
        if let Some(description) = &tool.description {
            function.insert(
                "description".to_string(),
                Value::String(description.clone()),
            );
        }
        function.insert("name".to_string(), Value::String(tool.name.clone()));
        // A tool sent without `parameters` reaches here as `null`.
        if !tool.parameters.is_null() {
            function.insert("parameters".to_string(), sort_json(&tool.parameters));
        }
        if let Some(strict) = tool.strict {
            function.insert("strict".to_string(), Value::Bool(strict));
        }
        specs.push(json!({
            "function": Value::Object(function),
            "type": "function",
        }));
    }
    let payload = compact_json(&sort_json(&Value::Array(specs)))?;

    let body = if dynamic {
        format!(
            "## New Tools Available\n\
             The system dynamically extends the toolset via lazy-loading.\n\
             You have access to all existing and extended tools.\n\
             Here are the specs for the extended tools.\n\n\
             ```json\n\
             {payload}\n\
             ```"
        )
    } else {
        format!(
            "# Tools\n\
             Here are the available tools, described in JSONSchema.\n\n\
             ```json\n\
             {payload}\n\
             ```"
        )
    };

    write_internal_system(out, "tool-declare", &body)
}

fn write_internal_system(
    out: &mut K3TokenWriter<'_>,
    message_type: &str,
    body: &str,
) -> Result<()> {
    write_open_tag(
        out,
        "message",
        &[("role", "system"), ("type", message_type)],
    )?;
    out.ordinary(body.trim())?;
    write_close_tag(out, "message")?;
    out.control(END_OF_MSG)
}

fn write_role_message(
    out: &mut K3TokenWriter<'_>,
    tool_context: &ResolvedToolContext,
    role: &str,
    name: Option<&str>,
    message_index: usize,
    content: &ChatContent,
) -> Result<()> {
    let mut attrs = vec![("role", role.to_string())];
    if let Some(name) = name.filter(|name| !name.is_empty()) {
        attrs.push(("name", name.to_string()));
    }
    let attr_refs: Vec<(&str, &str)> = attrs.iter().map(|(k, v)| (*k, v.as_str())).collect();
    write_open_tag(out, "message", &attr_refs)?;
    write_content(out, tool_context, message_index, content)?;
    write_close_tag(out, "message")?;
    out.control(END_OF_MSG)
}

fn write_tool_message(
    out: &mut K3TokenWriter<'_>,
    tool_context: &ResolvedToolContext,
    tool_name: &str,
    index: usize,
    message_index: usize,
    content: &ChatContent,
) -> Result<()> {
    let index_str = index.to_string();
    write_open_tag(
        out,
        "message",
        &[("role", "tool"), ("tool", tool_name), ("index", &index_str)],
    )?;
    write_content(out, tool_context, message_index, content)?;
    write_close_tag(out, "message")?;
    out.control(END_OF_MSG)
}

fn write_assistant_message(
    out: &mut K3TokenWriter<'_>,
    content: &[AssistantContentBlock],
    thinking: bool,
) -> Result<()> {
    write_open_tag(out, "message", &[("role", "assistant")])?;

    let mut reasoning = String::new();
    let mut response = String::new();
    let mut tool_calls = Vec::new();
    for block in content {
        match block {
            AssistantContentBlock::Reasoning { text } => reasoning.push_str(text),
            AssistantContentBlock::Text { text } => response.push_str(text),
            AssistantContentBlock::ToolCall(call) => tool_calls.push(call),
        }
    }

    // The think channel is structural: in thinking mode every assistant
    // message carries open/close tags even when there is no reasoning content.
    // In non-thinking mode the channel is dropped entirely.
    if thinking {
        write_open_tag(out, "think", &[])?;
        if !reasoning.trim().is_empty() {
            out.ordinary(&reasoning)?;
        }
        write_close_tag(out, "think")?;
    }

    write_open_tag(out, "response", &[])?;
    out.ordinary(&response)?;
    write_close_tag(out, "response")?;

    if !tool_calls.is_empty() {
        write_open_tag(out, "tools", &[])?;
        for (index, tool_call) in tool_calls.into_iter().enumerate() {
            write_assistant_tool_call(out, tool_call, index + 1)?;
        }
        write_close_tag(out, "tools")?;
    }

    write_close_tag(out, "message")?;
    out.control(END_OF_MSG)
}

fn write_assistant_tool_call(
    out: &mut K3TokenWriter<'_>,
    tool_call: &AssistantToolCall,
    index: usize,
) -> Result<()> {
    let index_str = index.to_string();
    write_open_tag(
        out,
        "call",
        &[
            ("tool", tool_call.name.as_str()),
            ("index", index_str.as_str()),
        ],
    )?;

    match normalize_tool_arguments(&tool_call.arguments) {
        ToolArguments::Raw(raw) => {
            write_open_tag(out, "json", &[("type", "object")])?;
            out.ordinary(raw)?;
            write_close_tag(out, "json")?;
        }
        ToolArguments::Fields(args) => {
            for (key, value) in args {
                let typ = xtml_type(&value);
                write_open_tag(out, "argument", &[("key", key.as_str()), ("type", typ)])?;
                out.ordinary(&xtml_value(&value))?;
                write_close_tag(out, "argument")?;
            }
        }
    }

    write_close_tag(out, "call")
}

fn write_content(
    out: &mut K3TokenWriter<'_>,
    tool_context: &ResolvedToolContext,
    message_index: usize,
    content: &ChatContent,
) -> Result<()> {
    match content {
        ChatContent::Text(text) => write_text_with_images(out, text),
        ChatContent::Parts(parts) => {
            // Consecutive text parts are encoded as one segment, as the
            // checkpoint encoder merges them so BPE can cross part boundaries;
            // a media part ends the run.
            let mut text_run = String::new();
            for (content_part_index, part) in parts.iter().enumerate() {
                match part {
                    ChatContentPart::Text { text } => text_run.push_str(text),
                    ChatContentPart::ImageUrl { .. } => {
                        write_text_with_images(out, &std::mem::take(&mut text_run))?;
                        out.image(message_index, content_part_index)?;
                    }
                    ChatContentPart::VideoUrl { .. } => {
                        return Err(Error::UnsupportedMultimodalContent("video_url"));
                    }
                    ChatContentPart::InputAudio { .. } => {
                        return Err(Error::UnsupportedMultimodalContent("input_audio"));
                    }
                    ChatContentPart::AudioUrl { .. } => {
                        return Err(Error::UnsupportedMultimodalContent("audio_url"));
                    }
                    // K3 has no form of a tool reference: each run of them is
                    // written as one text of the tools' schema lines.
                    ChatContentPart::ToolReference { .. } => {
                        if let Some(lines) =
                            run_schema_lines(tool_context, parts, content_part_index)
                        {
                            text_run.push_str(&lines);
                        }
                    }
                }
            }
            write_text_with_images(out, &text_run)
        }
    }
}

fn write_text_with_images(out: &mut K3TokenWriter<'_>, text: &str) -> Result<()> {
    // Placeholder expansion is left as the literal K3 image token; multimodal
    // preprocessing can replace it once image prompts are known.
    out.ordinary(text)
}

fn write_response_format(out: &mut K3TokenWriter<'_>, request: &ChatRequest) -> Result<()> {
    let Some(rf) = request.chat_options.response_format.as_ref() else {
        return Ok(());
    };

    let rf_type = rf.get("type").and_then(Value::as_str).or_else(|| rf.as_str()).unwrap_or("");

    match rf_type {
        "json_object" => {
            write_internal_system(
                out,
                "response-format",
                "The system is invoked with `response_format=json_object`.\n\
                 Your response must be raw JSON data without markdown code \
                 blocks (```json) or any additional formatting.",
            )?;
        }
        "json_schema" => {
            let schema = extract_response_schema(rf);
            let schema_json = compact_json(&sort_json(&schema.unwrap_or(Value::Null)))?;
            write_internal_system(
                out,
                "response-format",
                &format!(
                    "The system is invoked with `response_format=json_schema`.\n\
                     Your response must be raw JSON data without markdown code \
                     blocks (```json) or any additional formatting.\n\
                     The JSON data must match the following schema:\n\
                     ```json\n\
                     {schema_json}\n\
                     ```"
                ),
            )?;
        }
        _ => {}
    }
    Ok(())
}

fn extract_response_schema(response_format: &Value) -> Option<Value> {
    let json_schema = response_format.get("json_schema")?;
    if let Some(schema) = json_schema.get("schema") {
        return Some(schema.clone());
    }
    if let Some(schema) = json_schema.get("json_schema") {
        return Some(schema.clone());
    }
    Some(json_schema.clone())
}

enum ToolArguments<'a> {
    Fields(Map<String, Value>),
    Raw(&'a str),
}

fn normalize_tool_arguments(arguments: &str) -> ToolArguments<'_> {
    let trimmed = arguments.trim();
    if trimmed.is_empty() {
        return ToolArguments::Fields(Map::new());
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(Value::Object(map)) => ToolArguments::Fields(map),
        Ok(_) | Err(_) => ToolArguments::Raw(arguments),
    }
}

fn xtml_type(value: &Value) -> &'static str {
    match value {
        Value::Bool(_) => "boolean",
        Value::Null => "null",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Object(_) => "object",
        Value::Array(_) => "array",
    }
}

fn xtml_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => compact_json(other).unwrap_or_else(|_| other.to_string()),
    }
}

fn write_open_tag(out: &mut K3TokenWriter<'_>, tag: &str, attrs: &[(&str, &str)]) -> Result<()> {
    out.control(OPEN)?;
    out.ordinary(tag)?;
    for (key, value) in attrs {
        out.ordinary(&format!(" {key}"))?;
        out.ordinary("=\"")?;
        out.ordinary(&escape_attr_value(value))?;
        out.ordinary("\"")?;
    }
    out.control(SEP)
}

fn write_close_tag(out: &mut K3TokenWriter<'_>, tag: &str) -> Result<()> {
    out.control(CLOSE)?;
    out.ordinary(tag)?;
    out.control(SEP)
}

fn escape_attr_value(value: &str) -> String {
    value.replace('&', "&amp;").replace('"', "&quot;")
}

fn compact_json(value: &Value) -> Result<String> {
    serde_json::to_string(value).map_err(|error| Error::ChatTemplate(error.to_string()))
}

fn sort_json(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(sort_json).collect()),
        Value::Object(map) => {
            let mut sorted = Map::new();
            let mut keys = map.keys().collect::<Vec<_>>();
            keys.sort();
            for key in keys {
                sorted.insert(key.clone(), sort_json(&map[key]));
            }
            Value::Object(sorted)
        }
        _ => value.clone(),
    }
}
