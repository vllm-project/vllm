// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Ergo chat renderer: messages are encoded straight to token IDs.
//!
//! A turn is `<label><ctrl0>body<ctrl100>`, turns are joined by a newline, and
//! the generation header opens an assistant turn in reasoning.
//!
//! Port of `vllm/renderers/ergo.py::encode_ergo_messages`.

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::io;

use serde::Serialize as _;
use serde_json::ser::Formatter;
use serde_json::{Map, Value, json};
use thiserror_ext::AsReport as _;
use vllm_text::Prompt;
use vllm_text::tokenizer::{DynTokenizer, Tokenizer};

use super::{ChatRenderer, RenderedPrompt};
use crate::error::{
    Error, Result, bail_chat_template_render, bail_incompatible_model_files, chat_template_render,
};
use crate::reasoning::ReasoningControl;
use crate::request::{ChatContent, ChatContentPart, ChatMessage, ChatRequest, ChatTool};
use crate::{AssistantContentBlock, AssistantToolCall};

const INTERACTION_START: &str = "<ctrl0>";
const REASONING_START: &str = "<ctrl1>";
const REASONING_END: &str = "<ctrl2>";
const FUNCTION_START: &str = "<ctrl3>";
const FUNCTION_END: &str = "<ctrl4>";
const INTERACTION_END: &str = "<ctrl100>";

const DEFAULT_SYSTEM_PROMPT: &str = "You are Ergo, a model built by Amazon. You are a helpful \
     agent that is good at everything. Do not present yourself as a real human being; act as a \
     helpful assistant.";

/// Token IDs of the CONTROL pieces that frame Ergo chat turns.
#[derive(Debug, Clone, Copy)]
struct ErgoControlIds {
    interaction_start: u32,
    reasoning_start: u32,
    reasoning_end: u32,
    function_start: u32,
    function_end: u32,
    interaction_end: u32,
}

impl ErgoControlIds {
    /// Resolve every framing piece to a special token, like `ErgoTokenizer`,
    /// which requires all of them to be CONTROL pieces.
    fn resolve(tokenizer: &dyn Tokenizer) -> Result<Self> {
        let control = |piece: &str| {
            tokenizer
                .token_to_id(piece)
                .filter(|&id| tokenizer.is_special_id(id))
                .ok_or_else(|| {
                    Error::ChatTemplate(format!("Ergo tokenizer lacks the special token `{piece}`"))
                })
        };
        Ok(Self {
            interaction_start: control(INTERACTION_START)?,
            reasoning_start: control(REASONING_START)?,
            reasoning_end: control(REASONING_END)?,
            function_start: control(FUNCTION_START)?,
            function_end: control(FUNCTION_END)?,
            interaction_end: control(INTERACTION_END)?,
        })
    }

    /// Each framing piece with its token ID.
    fn pieces(self) -> [(&'static str, u32); 6] {
        [
            (INTERACTION_START, self.interaction_start),
            (REASONING_START, self.reasoning_start),
            (REASONING_END, self.reasoning_end),
            (FUNCTION_START, self.function_start),
            (FUNCTION_END, self.function_end),
            (INTERACTION_END, self.interaction_end),
        ]
    }
}

/// Native Ergo renderer that emits token IDs directly.
#[derive(Clone)]
pub struct ErgoChatRenderer {
    tokenizer: DynTokenizer,
    control: ErgoControlIds,
    default_template_kwargs: HashMap<String, Value>,
}

impl ErgoChatRenderer {
    pub fn new(
        tokenizer: DynTokenizer,
        default_template_kwargs: HashMap<String, Value>,
    ) -> Result<Self> {
        let control = ErgoControlIds::resolve(tokenizer.as_ref())?;
        // `ErgoTokenizer` never encodes text to a CONTROL piece, but an HF tokenizer
        // whose `tokenizer_config.json` sets `split_special_tokens: false` does,
        // and then chat or `/v1/completions` text could open or end a turn.
        for (piece, id) in control.pieces() {
            if tokenizer.encode(piece, false)?.contains(&id) {
                bail_incompatible_model_files!(
                    "the Ergo tokenizer encodes the text `{piece}` to its CONTROL token; \
                     tokenizer_config.json must not set `split_special_tokens: false`"
                );
            }
        }
        Ok(Self {
            tokenizer,
            control,
            default_template_kwargs,
        })
    }

    fn encode_messages(&self, request: &ChatRequest, thinking: bool) -> Result<Vec<u32>> {
        let control = self.control;
        let mut out = TokenWriter {
            tokenizer: self.tokenizer.as_ref(),
            ids: Vec::new(),
        };

        let default_system = ChatMessage::system(DEFAULT_SYSTEM_PROMPT);
        let mut messages: Vec<&ChatMessage> = request.messages.iter().collect();
        if !messages.iter().any(|message| {
            matches!(
                message,
                ChatMessage::System { .. } | ChatMessage::Developer { .. }
            )
        }) {
            messages.insert(0, &default_system);
        }
        let messages = order_tool_results(messages);
        // `ChatRequest::validate` guarantees the final message is the assistant's.
        let continuing = request.chat_options.continue_final_message();

        let tool_definitions =
            request.tools().iter().map(tool_definition).collect::<Result<Vec<_>>>()?;
        let mut tool_block = if tool_definitions.is_empty() {
            None
        } else {
            let payload = to_python_compact_json(&Value::Array(tool_definitions))
                .map_err(|error| chat_template_render!("{}", error.as_report()))?;
            Some(format!(
                "\nThe tool definition is:\n\n```json\n{payload}\n```"
            ))
        };

        for (index, message) in messages.iter().enumerate() {
            if index > 0 {
                out.text("\n")?;
            }
            out.text(label(message)?)?;
            out.control(control.interaction_start);
            match message {
                ChatMessage::Assistant { content } => {
                    let mut reasoning = String::new();
                    let mut text = String::new();
                    let mut tool_calls = Vec::new();
                    for block in content {
                        match block {
                            AssistantContentBlock::Reasoning { text } => reasoning.push_str(text),
                            AssistantContentBlock::Text { text: part } => text.push_str(part),
                            AssistantContentBlock::ToolCall(call) => tool_calls.push(call),
                        }
                    }
                    out.control(control.reasoning_start);
                    out.text(&reasoning)?;
                    out.control(control.reasoning_end);
                    out.text(&text)?;
                    for call in tool_calls {
                        out.control(control.function_start);
                        out.text(&tool_call_payload(call)?)?;
                        out.control(control.function_end);
                    }
                }
                ChatMessage::System { content } | ChatMessage::Developer { content, .. } => {
                    let mut text = content_text(content)?;
                    if let Some(block) = tool_block.take() {
                        // One string, so a system prompt ending in "\n" merges with
                        // the block's leading "\n" as in training.
                        text.push_str(&block);
                    }
                    out.text(&text)?;
                }
                ChatMessage::User { content } | ChatMessage::ToolResponse { content, .. } => {
                    out.text(&content_text(content)?)?;
                }
                ChatMessage::Custom { .. } => unreachable!("`label` rejects custom roles"),
            }
            if !(continuing && index == messages.len() - 1) {
                out.control(control.interaction_end);
            }
        }

        if continuing || !request.chat_options.add_generation_prompt() {
            return Ok(out.ids);
        }
        out.text("\nAssistant")?;
        out.control(control.interaction_start);
        out.control(control.reasoning_start);
        if !thinking {
            out.control(control.reasoning_end);
        }
        Ok(out.ids)
    }
}

impl ChatRenderer for ErgoChatRenderer {
    fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
        request.validate()?;
        // Ergo reasons unless the request turns `thinking` off; it has no effort levels.
        let reasoning = ReasoningControl::resolve(request, &self.default_template_kwargs)?
            .fallback(ReasoningControl::Enabled { effort: None });
        let token_ids = self.encode_messages(request, reasoning.is_enabled())?;
        Ok(RenderedPrompt {
            prompt: Prompt::TokenIds(token_ids),
            media_order: None,
            effective_template_kwargs: reasoning.template_kwargs(request),
        })
    }

    fn turn_end_token_id(&self) -> Option<u32> {
        Some(self.control.interaction_end)
    }
}

/// Prompt token IDs built from CONTROL IDs and encoded text segments, each
/// segment encoded on its own as the reference encoder does. Text keeps the
/// non-special added pieces and never encodes to framing tokens, which
/// [`ErgoChatRenderer::new`] checks.
struct TokenWriter<'a> {
    tokenizer: &'a dyn Tokenizer,
    ids: Vec<u32>,
}

impl TokenWriter<'_> {
    fn text(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            self.ids.extend(self.tokenizer.encode(text, false)?);
        }
        Ok(())
    }

    fn control(&mut self, id: u32) {
        self.ids.push(id);
    }
}

/// The turn label of a message's role.
fn label(message: &ChatMessage) -> Result<&'static str> {
    Ok(match message {
        ChatMessage::System { .. } | ChatMessage::Developer { .. } => "System",
        ChatMessage::User { .. } => "User",
        ChatMessage::Assistant { .. } => "Assistant",
        ChatMessage::ToolResponse { .. } => "CodeExecutor",
        ChatMessage::Custom { role, .. } => {
            return Err(Error::UnsupportedChatRole { role: role.clone() });
        }
    })
}

/// The text of a message; Ergo messages accept only text content. The
/// Responses `input_text`, `output_text`, and `refusal` parts arrive here as
/// text parts, lowered by `vllm-server`.
fn content_text(content: &ChatContent) -> Result<String> {
    match content {
        ChatContent::Text(text) => Ok(text.clone()),
        ChatContent::Parts(parts) => parts.iter().map(ChatContentPart::as_text).collect(),
    }
}

/// Order each run of tool results after an assistant turn by the position of
/// its call; unmatched results go last.
fn order_tool_results(mut messages: Vec<&ChatMessage>) -> Vec<&ChatMessage> {
    let mut index = 0;
    while index < messages.len() {
        let ChatMessage::Assistant { content } = messages[index] else {
            index += 1;
            continue;
        };
        index += 1;
        let call_ids: Vec<&str> = content
            .iter()
            .filter_map(|block| match block {
                AssistantContentBlock::ToolCall(call) => Some(call.id.as_str()),
                _ => None,
            })
            .collect();
        if call_ids.is_empty() {
            continue;
        }
        let end = index
            + messages[index..]
                .iter()
                .take_while(|message| matches!(message, ChatMessage::ToolResponse { .. }))
                .count();
        messages[index..end].sort_by_key(|message| {
            let ChatMessage::ToolResponse { tool_call_id, .. } = message else {
                unreachable!("the run holds only tool results");
            };
            call_ids.iter().position(|id| id == tool_call_id).unwrap_or(call_ids.len())
        });
        index = end;
    }
    messages
}

/// Preserve the tool name, description, and complete parameter schema in
/// client key order, inserting only missing root defaults (`type` and
/// `properties`).
fn tool_definition(tool: &ChatTool) -> Result<Value> {
    let mut parameters = match &tool.parameters {
        Value::Null => Map::new(),
        Value::Object(params) => params.clone(),
        _ => bail_chat_template_render!("tool {:?}: parameters must be a JSON object", tool.name),
    };
    if !parameters.contains_key("type") {
        let mut with_type = Map::with_capacity(parameters.len() + 1);
        with_type.insert("type".to_string(), json!("object"));
        with_type.extend(parameters);
        parameters = with_type;
    }
    if !parameters.contains_key("properties") {
        let mut with_props = Map::with_capacity(parameters.len() + 1);
        for (key, value) in parameters {
            let is_type = key == "type";
            with_props.insert(key, value);
            if is_type {
                with_props.insert("properties".to_string(), json!({}));
            }
        }
        parameters = with_props;
    }
    Ok(json!({
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description.as_deref().unwrap_or(""),
            "parameters": Value::Object(parameters),
        },
    }))
}

/// Compact JSON formatter that formats finite `f64` values like Python's
/// `json.dumps` (scientific notation below `1e-4` or at/above `1e16` with an
/// explicit sign and at least two exponent digits, e.g. `1e-05`, `1e-07`,
/// `1e+16`; fixed decimal otherwise).
struct PythonCompactFormatter;

impl Formatter for PythonCompactFormatter {
    fn write_f64<W>(&mut self, writer: &mut W, value: f64) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        writer.write_all(format_python_f64(value).as_bytes())
    }
}

fn format_python_f64(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    // `serde_json` emits the shortest round-trip decimal representation.
    let raw = serde_json::to_string(&value.abs()).expect("finite f64 serializes");
    let (mantissa, raw_exp) = match raw.split_once(['e', 'E']) {
        Some((m, exp)) => (m, exp.parse::<i32>().expect("valid exponent")),
        None => (raw.as_str(), 0),
    };
    let (int_part, frac_part) = match mantissa.split_once('.') {
        Some((i, f)) => (i, f),
        None => (mantissa, ""),
    };
    let mut digits = String::with_capacity(int_part.len() + frac_part.len());
    digits.push_str(int_part);
    digits.push_str(frac_part);
    let first_nz = digits
        .bytes()
        .position(|b| b != b'0')
        .expect("non-zero finite float has a non-zero digit");
    let exp = (int_part.len() as i32) - 1 - (first_nz as i32) + raw_exp;
    let sig = digits[first_nz..].trim_end_matches('0');

    if !(-4..16).contains(&exp) {
        let exp_sign = if exp < 0 { '-' } else { '+' };
        if sig.len() == 1 {
            format!("{sign}{sig}e{exp_sign}{:02}", exp.unsigned_abs())
        } else {
            format!(
                "{sign}{}.{}e{exp_sign}{:02}",
                &sig[..1],
                &sig[1..],
                exp.unsigned_abs()
            )
        }
    } else if exp < 0 {
        let zeros = (-exp - 1) as usize;
        format!("{sign}0.{}{sig}", "0".repeat(zeros))
    } else {
        let int_digits = (exp + 1) as usize;
        if int_digits >= sig.len() {
            format!("{sign}{sig}{}.0", "0".repeat(int_digits - sig.len()))
        } else {
            format!("{sign}{}.{}", &sig[..int_digits], &sig[int_digits..])
        }
    }
}

fn to_python_compact_json(value: &Value) -> serde_json::Result<String> {
    let mut buf = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut buf, PythonCompactFormatter);
    value.serialize(&mut serializer)?;
    Ok(String::from_utf8(buf).expect("serde_json emits valid UTF-8"))
}

/// The compact JSON payload of a tool call in the history.
///
/// Unlike most renderers (see `tool_call_arguments_or_empty`), arguments that
/// are not a JSON object are rejected, as the reference encoder does.
fn tool_call_payload(call: &AssistantToolCall) -> Result<String> {
    let arguments = if call.arguments.trim().is_empty() {
        Map::new()
    } else {
        match serde_json::from_str(&call.arguments) {
            Ok(Value::Object(arguments)) => arguments,
            Ok(_) => bail_chat_template_render!("Ergo tool-call arguments must be a JSON object"),
            Err(error) => {
                bail_chat_template_render!("Invalid Ergo chat request: {}", error.as_report())
            }
        }
    };
    to_python_compact_json(&json!({"name": call.name, "arguments": arguments}))
        .map_err(|error| chat_template_render!("{}", error.as_report()))
}
