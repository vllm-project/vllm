// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Map, Value, json};
use thiserror_ext::AsReport as _;
use vllm_text::Prompt;
use vllm_text::tokenizer::{DynTokenizer, Tokenizer};

use super::{
    ChatRenderer, DynChatRenderer, RenderedPrompt, RendererContext, tool_call_arguments_or_empty,
};
use crate::EffortValue;
use crate::error::{Error, Result};
use crate::reasoning::ReasoningControl;
use crate::request::{
    ChatContent, ChatContentPart, ChatMessage, ChatRequest, ChatTool, ResolvedToolContext,
};
use crate::{AssistantContentBlock, AssistantToolCall};

/// Config `model_type` of Inkling2 checkpoints.
pub(crate) const INKLING2_MODEL_TYPE: &str = "inkling2";
/// Config `model_type` of looped Inkling2 checkpoints.
pub(crate) const INKLING2_LOOP_MODEL_TYPE: &str = "inkling2_loop";

const MESSAGE_USER: &str = "<|message_user|>";
const MESSAGE_MODEL: &str = "<|message_model|>";
const MESSAGE_SYSTEM: &str = "<|message_system|>";
const MESSAGE_TOOL: &str = "<|message_tool|>";
const CONTENT_TEXT: &str = "<|content_text|>";
const CONTENT_IMAGE: &str = "<|content_image|>";
const CONTENT_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";
const CONTENT_AUDIO_INPUT: &str = "<|content_audio_input|>";
const CONTENT_THINKING: &str = "<|content_thinking|>";
// Inkling renderer semantics use this slot for structured payloads such as tool
// declarations.
const CONTENT_XML: &str = "<|content_xml|>";
const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
const END_MESSAGE: &str = "<|end_message|>";
const AUDIO_END: &str = "<|audio_end|>";
/// Soft placeholders the Inkling checkpoint template writes after the image
/// and audio markers. The Inkling multimodal spec expands them, keeping the
/// marker as a structural prefix.
const IMAGE_SOFT_PLACEHOLDER: &str = "<|unused_200054|>";
const AUDIO_SOFT_PLACEHOLDER: &str = "<|unused_200053|>";
const MAX_REASONING_EFFORT: f64 = 0.99;

/// Native Inkling renderer that emits token IDs directly.
#[derive(Clone)]
pub struct InklingChatRenderer {
    tokenizer: DynTokenizer,
    special: InklingSpecialTokenIds,
    default_template_kwargs: HashMap<String, Value>,
    /// Render with the Inkling2 reference semantics (see [`inkling2`]).
    inkling2: bool,
}

#[derive(Debug, Clone, Copy)]
struct InklingSpecialTokenIds {
    message_user: u32,
    message_model: u32,
    message_system: u32,
    message_tool: u32,
    content_text: u32,
    content_image: u32,
    content_model_end_sampling: u32,
    content_audio_input: Option<u32>,
    content_thinking: u32,
    content_xml: u32,
    content_invoke_tool_json: u32,
    end_message: u32,
    audio_end: Option<u32>,
    image_soft_placeholder: Option<u32>,
    audio_soft_placeholder: Option<u32>,
}

impl InklingSpecialTokenIds {
    fn resolve(tokenizer: &dyn Tokenizer) -> Result<Self> {
        Ok(Self {
            message_user: resolve_special_token(tokenizer, MESSAGE_USER)?,
            message_model: resolve_special_token(tokenizer, MESSAGE_MODEL)?,
            message_system: resolve_special_token(tokenizer, MESSAGE_SYSTEM)?,
            message_tool: resolve_special_token(tokenizer, MESSAGE_TOOL)?,
            content_text: resolve_special_token(tokenizer, CONTENT_TEXT)?,
            content_image: resolve_special_token(tokenizer, CONTENT_IMAGE)?,
            content_model_end_sampling: resolve_special_token(
                tokenizer,
                CONTENT_MODEL_END_SAMPLING,
            )?,
            // Inkling2 has no audio input.
            content_audio_input: tokenizer.token_to_id(CONTENT_AUDIO_INPUT),
            content_thinking: resolve_special_token(tokenizer, CONTENT_THINKING)?,
            content_xml: resolve_special_token(tokenizer, CONTENT_XML)?,
            content_invoke_tool_json: resolve_special_token(tokenizer, CONTENT_INVOKE_TOOL_JSON)?,
            end_message: resolve_special_token(tokenizer, END_MESSAGE)?,
            audio_end: tokenizer.token_to_id(AUDIO_END),
            image_soft_placeholder: tokenizer.token_to_id(IMAGE_SOFT_PLACEHOLDER),
            audio_soft_placeholder: tokenizer.token_to_id(AUDIO_SOFT_PLACEHOLDER),
        })
    }
}

impl InklingChatRenderer {
    pub fn new(
        tokenizer: DynTokenizer,
        default_template_kwargs: HashMap<String, Value>,
    ) -> Result<Self> {
        let special = InklingSpecialTokenIds::resolve(tokenizer.as_ref())?;
        Ok(Self {
            tokenizer,
            special,
            default_template_kwargs,
            inkling2: false,
        })
    }

    /// Create a renderer for Inkling2 checkpoints.
    pub fn new_inkling2(
        tokenizer: DynTokenizer,
        default_template_kwargs: HashMap<String, Value>,
    ) -> Result<Self> {
        Ok(Self {
            inkling2: true,
            ..Self::new(tokenizer, default_template_kwargs)?
        })
    }

    fn write_text_tokens(&self, out: &mut Vec<u32>, text: &str) -> Result<()> {
        if self.inkling2 {
            // Payload text never encodes to framing tokens.
            out.extend(self.tokenizer.encode_ordinary(text)?);
        } else {
            out.extend(self.tokenizer.encode(text, false)?);
        }
        Ok(())
    }

    fn write_message_start(
        &self,
        out: &mut Vec<u32>,
        role_token_id: u32,
        author_name: Option<&str>,
    ) -> Result<()> {
        out.push(role_token_id);
        if let Some(author_name) = author_name
            && !author_name.is_empty()
        {
            self.write_text_tokens(out, author_name)?;
        }
        Ok(())
    }

    fn write_text_block(
        &self,
        out: &mut Vec<u32>,
        role_token_id: u32,
        author_name: Option<&str>,
        text: &str,
    ) -> Result<()> {
        self.write_message_start(out, role_token_id, author_name)?;
        out.push(self.special.content_text);
        self.write_text_tokens(out, text)?;
        out.push(self.special.end_message);
        Ok(())
    }

    /// Write one image block: the `<|content_image|>` marker, then, for
    /// Inkling, the soft placeholder the checkpoint template writes after it.
    ///
    /// Multimodal preprocessing expands the block into the marker followed by
    /// one image pad per patch, as the Python `InklingMultiModalProcessor`
    /// does from the marker alone. The Inkling spec anchors on the soft
    /// placeholder; the local Inkling2 spec anchors on the marker.
    fn write_image_block(
        &self,
        out: &mut Vec<u32>,
        role_token_id: u32,
        author_name: Option<&str>,
    ) -> Result<()> {
        self.write_message_start(out, role_token_id, author_name)?;
        out.push(self.special.content_image);
        if !self.inkling2 {
            let soft_placeholder = self
                .special
                .image_soft_placeholder
                .ok_or(Error::UnsupportedMultimodalContent("image_url"))?;
            out.push(soft_placeholder);
        }
        out.push(self.special.end_message);
        Ok(())
    }

    /// Write one audio block as the checkpoint template does: the
    /// `<|content_audio_input|>` marker, the soft placeholder the Inkling spec
    /// expands into one audio pad per frame, and the `<|audio_end|>`
    /// terminator.
    fn write_audio_block(
        &self,
        out: &mut Vec<u32>,
        role_token_id: u32,
        author_name: Option<&str>,
    ) -> Result<()> {
        let (Some(content_audio_input), Some(soft_placeholder), Some(audio_end)) = (
            self.special.content_audio_input,
            self.special.audio_soft_placeholder,
            self.special.audio_end,
        ) else {
            return Err(Error::UnsupportedMultimodalContent("input_audio"));
        };
        self.write_message_start(out, role_token_id, author_name)?;
        out.push(content_audio_input);
        out.push(soft_placeholder);
        out.push(audio_end);
        out.push(self.special.end_message);
        Ok(())
    }

    fn write_reasoning_block(&self, out: &mut Vec<u32>, text: &str) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        out.push(self.special.message_model);
        out.push(self.special.content_thinking);
        self.write_text_tokens(out, text)?;
        out.push(self.special.end_message);
        Ok(())
    }

    fn write_reasoning_effort(&self, out: &mut Vec<u32>, effort: f64) -> Result<()> {
        let formatted = format!("{effort:.2}");
        let effort = formatted.trim_end_matches('0').trim_end_matches('.');
        let effort = if matches!(effort, "0" | "-0") {
            "0.0"
        } else {
            effort
        };
        self.write_text_block(
            out,
            self.special.message_system,
            None,
            &format!("Thinking effort level: {effort}"),
        )
    }

    fn write_tool_declarations(&self, out: &mut Vec<u32>, tools: &[ChatTool]) -> Result<()> {
        if tools.is_empty() {
            return Ok(());
        }

        let mut specs = Vec::with_capacity(tools.len());
        for tool in tools {
            specs.push(json!({
                "description": tool.description.as_deref().unwrap_or(""),
                "name": tool.name,
                "parameters": sort_json(&tool.parameters),
                "type": "function",
            }));
        }
        let payload = compact_json(&sort_json(&Value::Array(specs)))?;

        self.write_message_start(out, self.special.message_system, Some("tool_declare"))?;
        out.push(self.special.content_xml);
        self.write_text_tokens(out, &payload)?;
        out.push(self.special.end_message);
        Ok(())
    }

    fn write_chat_content(
        &self,
        out: &mut Vec<u32>,
        tool_context: &ResolvedToolContext,
        role_token_id: u32,
        content: &ChatContent,
    ) -> Result<()> {
        match content.tool_references_as_schema_lines(tool_context).as_ref() {
            ChatContent::Text(text) => {
                if !text.is_empty() {
                    self.write_text_block(out, role_token_id, None, text)?;
                }
            }
            ChatContent::Parts(parts) => {
                for part in parts {
                    self.write_part_block(out, role_token_id, None, part)?;
                }
            }
        }
        Ok(())
    }

    /// Write one content part as its own block.
    fn write_part_block(
        &self,
        out: &mut Vec<u32>,
        role_token_id: u32,
        author_name: Option<&str>,
        part: &ChatContentPart,
    ) -> Result<()> {
        match part {
            ChatContentPart::Text { text, .. } => {
                self.write_text_block(out, role_token_id, author_name, text)
            }
            ChatContentPart::ImageUrl { .. } => {
                self.write_image_block(out, role_token_id, author_name)
            }
            ChatContentPart::InputAudio { .. } | ChatContentPart::AudioUrl { .. } => {
                self.write_audio_block(out, role_token_id, author_name)
            }
            // Inkling has no video modality.
            ChatContentPart::VideoUrl { .. } => {
                Err(Error::UnsupportedMultimodalContent("video_url"))
            }
            ChatContentPart::ToolReference { .. } => {
                unreachable!("tool references are written as schema lines")
            }
        }
    }

    fn write_assistant_tool_call(
        &self,
        out: &mut Vec<u32>,
        tool_call: &AssistantToolCall,
    ) -> Result<()> {
        let payload = tool_call_json(tool_call)?;

        self.write_message_start(out, self.special.message_model, Some(&tool_call.name))?;
        out.push(self.special.content_invoke_tool_json);
        self.write_text_tokens(out, &payload)?;
        out.push(self.special.end_message);
        Ok(())
    }

    fn write_assistant_content(
        &self,
        out: &mut Vec<u32>,
        content: &[AssistantContentBlock],
        tool_call_id_to_name: &mut HashMap<String, String>,
    ) -> Result<()> {
        for block in content {
            match block {
                AssistantContentBlock::Reasoning { text } => {
                    self.write_reasoning_block(out, text)?;
                }
                AssistantContentBlock::Text { text, .. } => {
                    if !text.is_empty() {
                        self.write_text_block(out, self.special.message_model, None, text)?;
                    }
                }
                AssistantContentBlock::ToolCall(tool_call) => {
                    if !tool_call.id.is_empty() {
                        tool_call_id_to_name.insert(tool_call.id.clone(), tool_call.name.clone());
                    }
                    self.write_assistant_tool_call(out, tool_call)?;
                }
            }
        }
        out.push(self.special.content_model_end_sampling);
        Ok(())
    }

    fn write_tool_response(
        &self,
        out: &mut Vec<u32>,
        tool_context: &ResolvedToolContext,
        content: &ChatContent,
        tool_call_id: &str,
        tool_call_id_to_name: &HashMap<String, String>,
    ) -> Result<()> {
        let role_token_id = self.special.message_tool;
        let tool_name = tool_call_id_to_name.get(tool_call_id).map(String::as_str).unwrap_or("");
        let content = content.tool_references_as_schema_lines(tool_context);
        let parts = match content.as_ref() {
            ChatContent::Text(text) => {
                return self.write_text_block(out, role_token_id, Some(tool_name), text);
            }
            ChatContent::Parts(parts) => parts,
        };

        // Tool results may carry media, such as screenshots: each media part
        // gets its own block, while adjacent text parts share one, so a
        // text-only result keeps the single-block framing.
        let mut text = None::<String>;
        for part in parts {
            if let ChatContentPart::Text {
                text: part_text, ..
            } = part
            {
                text.get_or_insert_default().push_str(part_text);
                continue;
            }
            if let Some(text) = text.take() {
                self.write_text_block(out, role_token_id, Some(tool_name), &text)?;
            }
            self.write_part_block(out, role_token_id, Some(tool_name), part)?;
        }
        // An empty result still writes a block, so its tool call is answered.
        if text.is_some() || parts.is_empty() {
            let text = text.unwrap_or_default();
            self.write_text_block(out, role_token_id, Some(tool_name), &text)?;
        }
        Ok(())
    }

    pub fn create(ctx: RendererContext<'_>) -> Result<DynChatRenderer> {
        let renderer = if matches!(
            ctx.model_type,
            INKLING2_MODEL_TYPE | INKLING2_LOOP_MODEL_TYPE
        ) {
            Self::new_inkling2(ctx.tokenizer, ctx.default_chat_template_kwargs)?
        } else {
            Self::new(ctx.tokenizer, ctx.default_chat_template_kwargs)?
        };
        Ok(Arc::new(renderer))
    }
}

impl ChatRenderer for InklingChatRenderer {
    fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
        request.validate()?;
        if self.inkling2 {
            return self.render_inkling2(request);
        }
        if request.chat_options.continue_final_message() {
            return Err(Error::UnsupportedContinueFinalMessage {
                renderer: "Inkling",
            });
        }

        let mut out = Vec::new();
        let tool_context = &request.tool_context;
        let mut tool_call_id_to_name = HashMap::new();
        let reasoning = resolve_reasoning(ReasoningControl::resolve(
            request,
            &self.default_template_kwargs,
        )?)?;
        let effective_template_kwargs = reasoning.template_kwargs(request);
        self.write_tool_declarations(&mut out, request.listed_tools())?;
        let mut reasoning_effort = if reasoning.is_enabled() {
            reasoning.effort().and_then(EffortValue::as_f64)
        } else {
            Some(0.0)
        };

        for message in &request.messages {
            if !matches!(
                message,
                ChatMessage::System { .. }
                    | ChatMessage::Developer { .. }
                    | ChatMessage::ToolDeclaration { .. }
            ) && let Some(effort) = reasoning_effort.take()
            {
                self.write_reasoning_effort(&mut out, effort)?;
            }

            match message {
                ChatMessage::System { content } => {
                    self.write_chat_content(
                        &mut out,
                        tool_context,
                        self.special.message_system,
                        content,
                    )?;
                }
                ChatMessage::Developer { content } => {
                    self.write_chat_content(
                        &mut out,
                        tool_context,
                        self.special.message_system,
                        content,
                    )?;
                }
                // Its tools are declared up front: only its text is written.
                ChatMessage::ToolDeclaration { text, .. } => {
                    if let Some(text) = text {
                        self.write_chat_content(
                            &mut out,
                            tool_context,
                            self.special.message_system,
                            &text.content,
                        )?;
                    }
                }
                ChatMessage::User { content } => {
                    self.write_chat_content(
                        &mut out,
                        tool_context,
                        self.special.message_user,
                        content,
                    )?;
                }
                ChatMessage::Assistant { content } => {
                    self.write_assistant_content(&mut out, content, &mut tool_call_id_to_name)?;
                }
                ChatMessage::ToolResponse {
                    content,
                    tool_call_id,
                    ..
                } => {
                    self.write_tool_response(
                        &mut out,
                        tool_context,
                        content,
                        tool_call_id,
                        &tool_call_id_to_name,
                    )?;
                }
                ChatMessage::Custom { role, .. } => {
                    return Err(Error::UnsupportedChatRole { role: role.clone() });
                }
            }
        }

        if let Some(effort) = reasoning_effort {
            self.write_reasoning_effort(&mut out, effort)?;
        }

        if request.chat_options.add_generation_prompt() {
            out.push(self.special.message_model);
        }

        Ok(RenderedPrompt {
            prompt: Prompt::TokenIds(out),
            media_order: None,
            effective_template_kwargs,
        })
    }
}

fn resolve_reasoning(control: ReasoningControl) -> Result<ReasoningControl> {
    let control = control.fallback(ReasoningControl::enabled("high"));
    if !control.is_enabled() {
        return Ok(control);
    }
    let effort = resolve_reasoning_effort(control.effort());
    if let Some(effort) = effort {
        if !(0.0..=MAX_REASONING_EFFORT).contains(&effort) {
            return Err(Error::InvalidReasoningEffort(format!(
                "Inkling reasoning_effort must be in [0.0, 0.99], got {effort}"
            )));
        }
        if effort == 0.0 {
            return Ok(ReasoningControl::Disabled);
        }
    }
    Ok(ReasoningControl::Enabled {
        effort: effort.map(EffortValue::try_from).transpose()?,
    })
}

fn resolve_reasoning_effort(value: Option<&EffortValue>) -> Option<f64> {
    let Some(value) = value else {
        return Some(0.9);
    };
    match value {
        EffortValue::String(name) => match name.as_str() {
            "none" => Some(0.0),
            "minimal" => Some(0.1),
            "low" => Some(0.2),
            "medium" => Some(0.7),
            "high" => Some(0.9),
            "xhigh" | "max" => Some(0.99),
            _ => None,
        },
        EffortValue::Number(number) => number.as_f64(),
    }
}

fn resolve_special_token(tokenizer: &dyn Tokenizer, token: &str) -> Result<u32> {
    tokenizer.token_to_id(token).ok_or_else(|| {
        Error::ChatTemplate(format!(
            "Inkling tokenizer is missing special token `{token}`"
        ))
    })
}

fn tool_call_json(tool_call: &AssistantToolCall) -> Result<String> {
    let (name, arguments) = tool_call_json_value(tool_call);
    let name_json = compact_json(&Value::from(name))?;
    let args_json = compact_json(&sort_json(&arguments))?;
    Ok(format!("{{\"name\":{name_json},\"args\":{args_json}}}"))
}

/// Return a tool call's name and its arguments as a JSON object (anything but
/// an object is coerced to an empty one; see `tool_call_arguments_or_empty`).
fn tool_call_json_value(tool_call: &AssistantToolCall) -> (&str, Value) {
    (
        &tool_call.name,
        Value::Object(tool_call_arguments_or_empty(&tool_call.arguments)),
    )
}

fn compact_json(value: &Value) -> Result<String> {
    serde_json::to_string(value).map_err(|error| Error::ChatTemplate(error.as_report().to_string()))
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

mod inkling2;

#[cfg(test)]
mod tests;
