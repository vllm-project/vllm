// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Chat encoding of `mistral_common`'s v11, v13 and v15 instruct tokenizers.

use std::io;

use serde::Serialize as _;
use serde_json::ser::Formatter;
use serde_json::{Value, json};

use crate::error::{Error, Result, invalid_reasoning_control};
use crate::event::AssistantContentBlock;
use crate::reasoning::ReasoningControl;
use crate::request::{ChatContent, ChatMessage, ChatRequest, ChatTool, GenerationPromptMode};

/// Tekken instruct versions, in order of introduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Version {
    /// Tool calls carry an id (`[CALL_ID]`), tool results repeat it.
    V11,
    /// Adds `[THINK]` blocks; tool calls and results no longer carry ids, and
    /// tools are declared before the first non-system message.
    V13,
    /// Adds `[MODEL_SETTINGS]` (reasoning effort) and joins content parts
    /// without a separator.
    V15,
}

/// One piece of the prompt: a control token, or text encoded as plain text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Piece {
    Token(&'static str),
    Text(String),
}

/// Control tokens the encoding of `version` writes.
pub(super) fn control_tokens(version: Version) -> &'static [&'static str] {
    const V11: &[&str] = &[
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_CALLS]",
        "[CALL_ID]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[TOOL_CONTENT]",
    ];
    const V13: &[&str] = &[
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[THINK]",
        "[/THINK]",
    ];
    const V15: &[&str] = &[
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[THINK]",
        "[/THINK]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
    ];
    match version {
        Version::V11 => V11,
        Version::V13 => V13,
        Version::V15 => V15,
    }
}

/// The v15 `reasoning_effort`: `none` (the default) or `high`.
pub(super) fn resolve_effort(control: &ReasoningControl) -> Result<&'static str> {
    match control {
        ReasoningControl::Default | ReasoningControl::Disabled => Ok("none"),
        ReasoningControl::Enabled { effort: None } => Ok("high"),
        ReasoningControl::Enabled {
            effort: Some(effort),
        } => match effort.as_str() {
            Some("none") => Ok("none"),
            Some("high") => Ok("high"),
            _ => Err(invalid_reasoning_control!(
                "Mistral reasoning_effort must be `none` or `high`, got {effort}"
            )),
        },
    }
}

/// Encode `request` as `mistral_common` does. `effort` is the v15
/// `reasoning_effort`, ignored by older versions.
pub(super) fn encode(
    request: &ChatRequest,
    version: Version,
    effort: Option<&str>,
) -> Result<Vec<Piece>> {
    let mut out = Vec::new();
    out.push(Piece::Token("<s>"));
    let messages = &request.messages;
    let tools = request.listed_tools();
    let is_preamble = |message: &ChatMessage| {
        matches!(
            message,
            ChatMessage::System { .. } | ChatMessage::Developer { .. }
        )
    };
    let first_body = messages.iter().position(|m| !is_preamble(m)).unwrap_or(messages.len());
    let last_user = messages.iter().rposition(|m| matches!(m, ChatMessage::User { .. }));
    let continue_final =
        request.chat_options.generation_prompt_mode == GenerationPromptMode::ContinueFinalAssistant;

    for (index, message) in messages.iter().enumerate() {
        // v13+ declare tools (then settings) right after the system prompts; v11
        // declares them before the last user message.
        if version >= Version::V13 && index == first_body {
            write_declarations(&mut out, version, tools, effort)?;
        }
        if version == Version::V11 && Some(index) == last_user {
            write_tools(&mut out, tools)?;
        }
        match message {
            ChatMessage::System { content } | ChatMessage::Developer { content, .. } => {
                out.push(Piece::Token("[SYSTEM_PROMPT]"));
                out.push(Piece::Text(content_text(content, version)?));
                out.push(Piece::Token("[/SYSTEM_PROMPT]"));
            }
            ChatMessage::User { content } => {
                out.push(Piece::Token("[INST]"));
                out.push(Piece::Text(content_text(content, version)?));
                out.push(Piece::Token("[/INST]"));
            }
            ChatMessage::Assistant { content } => {
                write_assistant(&mut out, version, content)?;
                if !(continue_final && index + 1 == messages.len()) {
                    out.push(Piece::Token("</s>"));
                }
            }
            ChatMessage::ToolResponse {
                content,
                tool_call_id,
                ..
            } => {
                out.push(Piece::Token("[TOOL_RESULTS]"));
                if version == Version::V11 {
                    out.push(Piece::Text(tool_call_id.clone()));
                    out.push(Piece::Token("[TOOL_CONTENT]"));
                }
                out.push(Piece::Text(content_text(content, version)?));
                out.push(Piece::Token("[/TOOL_RESULTS]"));
            }
            ChatMessage::Custom { role, .. } => {
                return Err(Error::ChatTemplate(format!(
                    "the mistral renderer does not support the message role {role:?}"
                )));
            }
        }
    }
    if version >= Version::V13 && first_body == messages.len() {
        write_declarations(&mut out, version, tools, effort)?;
    }
    Ok(out)
}

fn write_declarations(
    out: &mut Vec<Piece>,
    version: Version,
    tools: &[ChatTool],
    effort: Option<&str>,
) -> Result<()> {
    write_tools(out, tools)?;
    if version == Version::V15 {
        out.push(Piece::Token("[MODEL_SETTINGS]"));
        out.push(Piece::Text(to_json(&json!({
            "reasoning_effort": effort.unwrap_or("none")
        }))));
        out.push(Piece::Token("[/MODEL_SETTINGS]"));
    }
    Ok(())
}

fn write_tools(out: &mut Vec<Piece>, tools: &[ChatTool]) -> Result<()> {
    if tools.is_empty() {
        return Ok(());
    }
    let specs: Vec<Value> = tools
        .iter()
        .map(|tool| {
            let parameters = if tool.parameters.is_null() {
                json!({})
            } else {
                tool.parameters.clone()
            };
            json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description.as_deref().unwrap_or(""),
                    "parameters": parameters,
                },
            })
        })
        .collect();
    out.push(Piece::Token("[AVAILABLE_TOOLS]"));
    out.push(Piece::Text(to_json(&Value::Array(specs))));
    out.push(Piece::Token("[/AVAILABLE_TOOLS]"));
    Ok(())
}

fn write_assistant(
    out: &mut Vec<Piece>,
    version: Version,
    blocks: &[AssistantContentBlock],
) -> Result<()> {
    for block in blocks {
        match block {
            AssistantContentBlock::Text { text } => out.push(Piece::Text(text.clone())),
            // Before v13 there is no [THINK]: the reasoning is not replayed.
            AssistantContentBlock::Reasoning { text } if version >= Version::V13 => {
                out.push(Piece::Token("[THINK]"));
                out.push(Piece::Text(text.clone()));
                out.push(Piece::Token("[/THINK]"));
            }
            AssistantContentBlock::Reasoning { .. } => {}
            AssistantContentBlock::ToolCall(call) => {
                out.push(Piece::Token("[TOOL_CALLS]"));
                out.push(Piece::Text(call.name.clone()));
                if version == Version::V11 {
                    out.push(Piece::Token("[CALL_ID]"));
                    out.push(Piece::Text(call.id.clone()));
                }
                out.push(Piece::Token("[ARGS]"));
                // `mistral_common` parses the arguments and dumps them again.
                let arguments = match serde_json::from_str::<Value>(&call.arguments) {
                    Ok(value) => to_json(&value),
                    Err(_) => call.arguments.clone(),
                };
                out.push(Piece::Text(arguments));
            }
        }
    }
    Ok(())
}

/// The text of `content`: v15 joins parts directly, earlier versions with a
/// blank line, as `mistral_common` does.
fn content_text(content: &ChatContent, version: Version) -> Result<String> {
    match content {
        ChatContent::Text(text) => Ok(text.clone()),
        ChatContent::Parts(parts) => {
            let separator = if version == Version::V15 { "" } else { "\n\n" };
            Ok(parts
                .iter()
                .map(|part| part.as_text())
                .collect::<Result<Vec<_>>>()?
                .join(separator))
        }
    }
}

/// JSON as Python's `json.dumps(value, ensure_ascii=False)` writes it: `", "`
/// and `": "` separators, keys in insertion order.
fn to_json(value: &Value) -> String {
    let mut buffer = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut buffer, PythonFormatter);
    value.serialize(&mut serializer).expect("writing JSON to memory cannot fail");
    String::from_utf8(buffer).expect("JSON output is UTF-8")
}

struct PythonFormatter;

impl Formatter for PythonFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}
