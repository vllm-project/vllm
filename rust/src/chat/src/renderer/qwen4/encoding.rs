// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Port of the checkpoint's `encoding_qwen4.py::Qwen4ChatEncoder`.

use std::collections::HashMap;

use serde::Serialize;
use serde_json::{Value, json};
use serde_json_fmt::JsonFormat;
use vllm_tokenizer::Tokenizer;

use super::super::hf::to_template_tools;
use super::super::tool_reference::run_schema_lines;
use super::super::{MediaPartSource, tool_call_arguments_or_empty};
use crate::error::{Result, invalid_chat_template_kwargs, invalid_messages};
use crate::reasoning::ReasoningControl;
use crate::request::{
    ChatContent, ChatContentPart, ChatMessage, ChatRequest, OperatorText, ResolvedToolContext,
};
use crate::{
    AssistantContentBlock, AssistantMessageExt as _, AssistantToolCall, EffortValue, Error,
};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

pub(super) struct Qwen4Controls {
    effort: String,
    preserve_thinking: bool,
    pub(super) effective_template_kwargs: HashMap<String, Value>,
}

impl Qwen4Controls {
    pub(super) fn resolve(
        request: &ChatRequest,
        defaults: &HashMap<String, Value>,
    ) -> Result<Self> {
        // Qwen4's `off` disables thinking. Lower it to the shared `none` per source
        // before request precedence, or a deployment `off` would be inherited as an
        // enabled effort by a request that sets `thinking=true`.
        let typed_effort = request.chat_options.reasoning_effort.as_ref().map(off_as_none);
        let reasoning = ReasoningControl::from_kwargs(
            &kwargs_off_as_none(&request.chat_options.template_kwargs),
            typed_effort.as_ref(),
        )?
        .fallback(ReasoningControl::from_template_kwargs(
            &kwargs_off_as_none(defaults),
        )?);
        validate_control_source(
            &request.chat_options.template_kwargs,
            request.chat_options.reasoning_effort.as_ref(),
        )?;
        validate_control_source(defaults, None)?;
        let effort = match &reasoning {
            ReasoningControl::Default => "high",
            ReasoningControl::Disabled => "off",
            ReasoningControl::Enabled { effort: None } => "high",
            ReasoningControl::Enabled {
                effort: Some(EffortValue::String(effort)),
            } => effort.as_str(),
            ReasoningControl::Enabled { effort: Some(_) } => {
                return Err(invalid_chat_template_kwargs!(
                    "Qwen4 reasoning_effort must be xhigh, high, low, or off"
                ));
            }
        };
        if !matches!(effort, "xhigh" | "high" | "low" | "off") {
            return Err(invalid_chat_template_kwargs!(
                "unsupported Qwen4 reasoning_effort {effort:?}; expected xhigh, high, low, or off"
            ));
        }

        let preserve_thinking = match request
            .chat_options
            .template_kwargs
            .get("preserve_thinking")
            .or_else(|| defaults.get("preserve_thinking"))
        {
            None | Some(Value::Null) => true,
            Some(Value::Bool(value)) => *value,
            Some(value) => {
                return Err(invalid_chat_template_kwargs!(
                    "template kwarg `preserve_thinking` must be a boolean or null, got {value}"
                ));
            }
        };

        let mut effective_template_kwargs = reasoning.template_kwargs(request);
        effective_template_kwargs.insert("reasoning_effort".to_string(), json!(effort));
        effective_template_kwargs.insert("thinking".to_string(), json!(effort != "off"));
        effective_template_kwargs.insert("enable_thinking".to_string(), json!(effort != "off"));
        effective_template_kwargs.insert("preserve_thinking".to_string(), json!(preserve_thinking));
        Ok(Self {
            effort: effort.to_string(),
            preserve_thinking,
            effective_template_kwargs,
        })
    }
}

fn off_as_none(effort: &EffortValue) -> EffortValue {
    match effort {
        EffortValue::String(effort) if effort == "off" => EffortValue::String("none".to_string()),
        effort => effort.clone(),
    }
}

fn kwargs_off_as_none(kwargs: &HashMap<String, Value>) -> HashMap<String, Value> {
    let mut kwargs = kwargs.clone();
    if let Some(effort) = kwargs.get_mut("reasoning_effort")
        && effort == "off"
    {
        *effort = json!("none");
    }
    kwargs
}

fn validate_control_source(
    kwargs: &HashMap<String, Value>,
    typed_effort: Option<&EffortValue>,
) -> Result<()> {
    let toggle = ["thinking", "enable_thinking"]
        .into_iter()
        .find_map(|key| kwargs.get(key))
        .and_then(Value::as_bool);
    let effort = typed_effort
        .and_then(EffortValue::as_str)
        .or_else(|| kwargs.get("reasoning_effort").and_then(Value::as_str));
    if matches!((toggle, effort), (Some(true), Some("off" | "none")))
        || (toggle == Some(false) && effort.is_some_and(|effort| !matches!(effort, "off" | "none")))
    {
        return Err(invalid_chat_template_kwargs!(
            "conflicting Qwen4 thinking settings: enable_thinking={toggle:?}, reasoning_effort={effort:?}"
        ));
    }
    Ok(())
}

struct IndexedMessage<'a> {
    message_index: usize,
    message: &'a ChatMessage,
}

struct Qwen4TokenWriter<'a> {
    tokenizer: &'a dyn Tokenizer,
    token_ids: Vec<u32>,
    media_order: Vec<MediaPartSource>,
}

impl<'a> Qwen4TokenWriter<'a> {
    fn new(tokenizer: &'a dyn Tokenizer) -> Self {
        Self {
            tokenizer,
            token_ids: Vec::new(),
            media_order: Vec::new(),
        }
    }

    fn control(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            self.token_ids.extend(self.tokenizer.encode(text, false)?);
        }
        Ok(())
    }

    fn ordinary(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            self.token_ids.extend(self.tokenizer.encode_ordinary(text)?);
        }
        Ok(())
    }

    fn media(
        &mut self,
        placeholder: &str,
        message_index: usize,
        content_part_index: usize,
    ) -> Result<()> {
        self.control(placeholder)?;
        self.media_order.push(MediaPartSource {
            message_index,
            content_part_index,
        });
        Ok(())
    }
}

pub(super) fn render_request_with_media_order(
    request: &ChatRequest,
    tokenizer: &dyn Tokenizer,
    controls: &Qwen4Controls,
) -> Result<(Vec<u32>, Vec<MediaPartSource>)> {
    if request.chat_options.continue_final_message() {
        return Err(Error::UnsupportedContinueFinalMessage { renderer: "qwen4" });
    }
    let messages = normalize_messages(request);
    let last_user = messages
        .iter()
        .rposition(|item| matches!(item.message, ChatMessage::User { .. }));
    // Qwen4 has no form for tools declared at a message, so they are listed
    // up front with the request's.
    let tools = request.listed_tools();
    let tool_context = &request.tool_context;
    let mut out = Qwen4TokenWriter::new(tokenizer);

    render_system(
        &mut out,
        tool_context,
        &ChatContent::Text(format!("Reasoning effort is set to {}.", controls.effort)),
        0,
        tools,
    )?;
    for (normalized_index, item) in messages.iter().enumerate() {
        match item.message {
            ChatMessage::System { content, .. }
            | ChatMessage::Developer { content, .. }
            | ChatMessage::ToolDeclaration {
                text: Some(OperatorText { content, .. }),
                ..
            } => {
                render_system(&mut out, tool_context, content, item.message_index, &[])?;
            }
            ChatMessage::ToolDeclaration { text: None, .. } => {
                unreachable!("`normalize_messages` skips it")
            }
            ChatMessage::User { content, .. } => {
                out.control(&format!("{IM_START}user\n"))?;
                render_content(&mut out, tool_context, content, item.message_index)?;
                out.control(&format!("{IM_END}\n"))?;
            }
            ChatMessage::ToolResponse { content, .. } => {
                out.control(&format!("{IM_START}tool\n"))?;
                render_content(&mut out, tool_context, content, item.message_index)?;
                out.control(&format!("\n{IM_END}\n"))?;
            }
            ChatMessage::Assistant { content, .. } => {
                let preserve_reasoning = controls.preserve_thinking
                    || last_user.is_none_or(|last_user| normalized_index >= last_user);
                render_assistant(&mut out, content, preserve_reasoning)?;
            }
            ChatMessage::Custom { role, .. } => {
                return Err(invalid_messages!(
                    "unsupported Qwen4 message role {role:?}; expected system, developer, user, assistant, or tool"
                ));
            }
        }
    }

    if request.chat_options.add_generation_prompt() {
        out.control(&format!("{IM_START}assistant\n"))?;
        out.control(THINK_OPEN)?;
        if controls.effort == "off" {
            out.control(THINK_CLOSE)?;
        }
    }
    Ok((out.token_ids, out.media_order))
}

fn normalize_messages(request: &ChatRequest) -> Vec<IndexedMessage<'_>> {
    let mut normalized = Vec::with_capacity(request.messages.len());
    let mut id_index: HashMap<String, usize> = HashMap::new();
    let mut index = 0;
    while index < request.messages.len() {
        let message = &request.messages[index];
        if message.only_declares_tools() {
            index += 1;
            continue;
        }
        if let ChatMessage::Assistant { content, .. } = message {
            id_index = HashMap::new();
            for (position, call) in content.tool_calls().enumerate() {
                id_index.entry(call.id.clone()).or_insert(position);
            }
            normalized.push(IndexedMessage {
                message_index: index,
                message,
            });
            index += 1;
            continue;
        }
        if !matches!(message, ChatMessage::ToolResponse { .. }) {
            normalized.push(IndexedMessage {
                message_index: index,
                message,
            });
            index += 1;
            continue;
        }

        let mut run = Vec::new();
        let mut unresolved = false;
        while index < request.messages.len() {
            let message = &request.messages[index];
            // Skipped inside the run too, so the tool results around it stay
            // one run.
            if message.only_declares_tools() {
                index += 1;
                continue;
            }
            let ChatMessage::ToolResponse { tool_call_id, .. } = message else {
                break;
            };
            let position = id_index.get(tool_call_id).copied();
            unresolved |= position.is_none();
            run.push((
                position,
                IndexedMessage {
                    message_index: index,
                    message,
                },
            ));
            index += 1;
        }
        if unresolved {
            normalized.extend(run.into_iter().map(|(_, message)| message));
        } else {
            run.sort_by_key(|(position, _)| *position);
            normalized.extend(run.into_iter().map(|(_, message)| message));
        }
    }
    normalized
}

fn render_system(
    out: &mut Qwen4TokenWriter<'_>,
    tool_context: &ResolvedToolContext,
    content: &ChatContent,
    message_index: usize,
    tools: &[crate::ChatTool],
) -> Result<()> {
    out.control(&format!("{IM_START}system\n"))?;
    let content_start = out.token_ids.len();
    render_content(out, tool_context, content, message_index)?;
    let has_content = out.token_ids.len() != content_start;
    if !tools.is_empty() {
        if has_content {
            out.control("\n\n")?;
        }
        render_tools(out, tools)?;
    }
    out.control(&format!("{IM_END}\n"))
}

fn render_assistant(
    out: &mut Qwen4TokenWriter<'_>,
    content: &[AssistantContentBlock],
    preserve_reasoning: bool,
) -> Result<()> {
    out.control(&format!("{IM_START}assistant\n"))?;
    out.control(THINK_OPEN)?;
    if preserve_reasoning && let Some(reasoning) = content.reasoning() {
        out.ordinary(reasoning.trim())?;
    }
    out.control(THINK_CLOSE)?;

    let mut text_parts: Vec<&str> = content
        .iter()
        .filter_map(|block| match block {
            AssistantContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    for text in &mut text_parts {
        if text.is_empty() {
            continue;
        }
        *text = text.trim_start();
        if !text.is_empty() {
            break;
        }
    }
    for text in text_parts.iter_mut().rev() {
        if text.is_empty() {
            continue;
        }
        *text = text.trim_end();
        if !text.is_empty() {
            break;
        }
    }
    for text in text_parts {
        out.ordinary(text)?;
    }
    for call in content.tool_calls() {
        render_tool_call(out, call)?;
    }
    out.control(IM_END)?;
    out.control("\n")
}

fn render_tool_call(out: &mut Qwen4TokenWriter<'_>, call: &AssistantToolCall) -> Result<()> {
    let mut body = format!("<function={}>\n", call.name);
    for (key, value) in tool_call_arguments_or_empty(&call.arguments) {
        let text = match value {
            Value::String(value) => value,
            value => json_dumps(&value),
        };
        body.push_str(&format!("<parameter={key}>\n{text}\n</parameter>\n"));
    }
    body.push_str("</function>\n");
    out.control(&format!("{TOOL_CALL_OPEN}\n"))?;
    out.ordinary(&body)?;
    out.control(TOOL_CALL_CLOSE)
}

fn render_tools(out: &mut Qwen4TokenWriter<'_>, tools: &[crate::ChatTool]) -> Result<()> {
    out.control(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    )?;
    for tool in to_template_tools(tools) {
        out.ordinary(&json_dumps(&tool))?;
        out.control("\n")?;
    }
    out.control("</tools>\n\nIf you choose to call a function, use exactly this format:\n")?;
    out.control(&format!("{TOOL_CALL_OPEN}\n"))?;
    out.ordinary(
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n\
         </parameter>\n</function>\n",
    )?;
    out.control(TOOL_CALL_CLOSE)
}

fn render_content(
    out: &mut Qwen4TokenWriter<'_>,
    tool_context: &ResolvedToolContext,
    content: &ChatContent,
    message_index: usize,
) -> Result<()> {
    match content {
        ChatContent::Text(text) => out.ordinary(text),
        ChatContent::Parts(parts) => {
            for (part_index, part) in parts.iter().enumerate() {
                match part {
                    ChatContentPart::Text { text } => out.ordinary(text)?,
                    ChatContentPart::ImageUrl { .. } => {
                        out.media(
                            "<|vision_start|><|image_pad|><|vision_end|>",
                            message_index,
                            part_index,
                        )?;
                    }
                    ChatContentPart::VideoUrl { .. } => {
                        out.media(
                            "<|vision_start|><|video_pad|><|vision_end|>",
                            message_index,
                            part_index,
                        )?;
                    }
                    ChatContentPart::InputAudio { .. } | ChatContentPart::AudioUrl { .. } => {
                        out.media(
                            "<|audio_start|><|audio_pad|><|audio_end|>",
                            message_index,
                            part_index,
                        )?;
                    }
                    // Qwen4 has no form of a tool reference: each run of them
                    // is written as one text of the tools' schema lines.
                    ChatContentPart::ToolReference { .. } => {
                        if let Some(lines) = run_schema_lines(tool_context, parts, part_index) {
                            out.ordinary(&lines)?;
                        }
                    }
                }
            }
            Ok(())
        }
    }
}

/// `json.dumps(value, ensure_ascii=False)`, as the reference encoder writes
/// tool schemas and non-string argument values.
fn json_dumps<T: Serialize>(value: &T) -> String {
    JsonFormat::new()
        .comma(", ")
        .expect("literal comma separator is valid JSON")
        .colon(": ")
        .expect("literal colon separator is valid JSON")
        .ascii(false)
        .format_to_string(value)
        .expect("JSON serialization cannot fail")
}
