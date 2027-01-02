// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Chat renderer for Mistral checkpoints with a v15 `tekken.json`, matching
//! the prompts of `mistral_common`. Text only.

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Map, Value, json};
use vllm_text::Prompt;
use vllm_text::tokenizer::{DynTokenizer, ModelSettings, ReasoningEfforts, Tokenizer};

use super::{ChatRenderer, DynChatRenderer, RenderedPrompt, RendererContext, python_json};
use crate::AssistantContentBlock;
use crate::error::{Error, Result, invalid_reasoning_control};
use crate::reasoning::{EffortValue, ReasoningControl};
use crate::request::{ChatMessage, ChatRequest, ChatTool};

pub struct MistralChatRenderer {
    tokenizer: DynTokenizer,
    default_template_kwargs: HashMap<String, Value>,
    model_settings: ModelSettings,
}

impl MistralChatRenderer {
    pub fn new(
        tokenizer: DynTokenizer,
        default_template_kwargs: HashMap<String, Value>,
    ) -> Result<Self> {
        let model_settings = tokenizer.model_settings().cloned().ok_or_else(|| {
            Error::ChatTemplate("the mistral renderer needs a v15 tekken.json".to_string())
        })?;
        Ok(Self {
            tokenizer,
            default_template_kwargs,
            model_settings,
        })
    }

    pub fn create(ctx: RendererContext<'_>) -> Result<DynChatRenderer> {
        Ok(Arc::new(Self::new(
            ctx.tokenizer,
            ctx.default_chat_template_kwargs,
        )?))
    }

    fn encode(&self, request: &ChatRequest, settings: &Map<String, Value>) -> Result<Vec<u32>> {
        let mut out = TokenWriter {
            tokenizer: self.tokenizer.as_ref(),
            ids: Vec::new(),
        };
        out.control("<s>")?;
        let messages: Vec<_> = request
            .messages
            .iter()
            .filter_map(ChatMessage::without_declared_tools)
            .collect();
        // Tools and settings follow the leading system messages.
        let declarations_at = messages
            .iter()
            .position(|message| {
                !matches!(
                    **message,
                    ChatMessage::System { .. } | ChatMessage::Developer { .. }
                )
            })
            .unwrap_or(messages.len());
        for (index, message) in messages.iter().enumerate() {
            if index == declarations_at {
                write_declarations(&mut out, request.listed_tools(), settings)?;
            }
            match &**message {
                ChatMessage::System { content } | ChatMessage::Developer { content, .. } => {
                    out.block("SYSTEM_PROMPT", &content.try_flatten_to_text()?)?;
                }
                ChatMessage::User { content } => {
                    out.block("INST", &content.try_flatten_to_text()?)?;
                }
                ChatMessage::Assistant { content } => {
                    write_assistant(&mut out, content)?;
                    let is_last = index + 1 == messages.len();
                    if !(is_last && request.chat_options.continue_final_message()) {
                        out.control("</s>")?;
                    }
                }
                ChatMessage::ToolResponse { content, .. } => {
                    out.block("TOOL_RESULTS", &content.try_flatten_to_text()?)?;
                }
                ChatMessage::ToolDeclaration { .. } => unreachable!("replaced by its text"),
                ChatMessage::Custom { role, .. } => {
                    return Err(Error::UnsupportedChatRole { role: role.clone() });
                }
            }
        }
        if declarations_at == messages.len() {
            write_declarations(&mut out, request.listed_tools(), settings)?;
        }
        Ok(out.ids)
    }
}

impl ChatRenderer for MistralChatRenderer {
    fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
        request.validate()?;
        let mut settings = Map::new();
        if self.model_settings.json_schema
            && let Some(schema) = response_schema(request)
        {
            settings.insert("json_schema".to_string(), schema);
        }
        let mut control = ReasoningControl::resolve(request, &self.default_template_kwargs)?;
        if let Some(efforts) = &self.model_settings.reasoning_effort {
            let effort = resolve_effort(&control, efforts)?;
            settings.insert("reasoning_effort".to_string(), json!(effort));
            control = match effort.as_str() {
                "none" => ReasoningControl::Disabled,
                effort => ReasoningControl::enabled(effort),
            };
        }
        Ok(RenderedPrompt {
            prompt: Prompt::TokenIds(self.encode(request, &settings)?),
            media_order: None,
            effective_template_kwargs: control.template_kwargs(request),
        })
    }
}

struct TokenWriter<'a> {
    tokenizer: &'a dyn Tokenizer,
    ids: Vec<u32>,
}

impl TokenWriter<'_> {
    fn control(&mut self, token: &str) -> Result<()> {
        let id = self.tokenizer.token_to_id(token).ok_or_else(|| {
            Error::ChatTemplate(format!("tokenizer lacks the control token {token:?}"))
        })?;
        self.ids.push(id);
        Ok(())
    }

    /// Control-token spellings in `text` stay plain text.
    fn text(&mut self, text: &str) -> Result<()> {
        if !text.is_empty() {
            self.ids.extend(self.tokenizer.encode_ordinary(text)?);
        }
        Ok(())
    }

    /// Write `[NAME]text[/NAME]`.
    fn block(&mut self, name: &str, text: &str) -> Result<()> {
        self.control(&format!("[{name}]"))?;
        self.text(text)?;
        self.control(&format!("[/{name}]"))
    }
}

/// The effort to write for `control`, one of those the model accepts.
fn resolve_effort(control: &ReasoningControl, efforts: &ReasoningEfforts) -> Result<String> {
    let effort = match control {
        ReasoningControl::Disabled => EffortValue::from("none"),
        ReasoningControl::Enabled {
            effort: Some(effort),
        } => effort.clone(),
        ReasoningControl::Enabled { effort: None } if efforts.default == "none" => {
            EffortValue::from("high")
        }
        _ => EffortValue::from(efforts.default.as_str()),
    };
    match effort {
        EffortValue::String(effort) if efforts.values.contains(&effort) => Ok(effort),
        effort => Err(invalid_reasoning_control!(
            "reasoning_effort must be one of {:?} for this model, got {effort}",
            efforts.values
        )),
    }
}

fn response_schema(request: &ChatRequest) -> Option<Value> {
    let format = request.chat_options.response_format.as_ref()?;
    match format.get("type")?.as_str()? {
        "json_object" => Some(json!({"anyOf": [{"type": "object"}, {"type": "array"}]})),
        "json_schema" => format.pointer("/json_schema/schema").cloned(),
        _ => None,
    }
}

fn write_declarations(
    out: &mut TokenWriter<'_>,
    tools: &[ChatTool],
    settings: &Map<String, Value>,
) -> Result<()> {
    if !tools.is_empty() {
        let tools: Vec<_> = tools
            .iter()
            .map(|tool| {
                let parameters = match &tool.parameters {
                    Value::Null => json!({}),
                    parameters => parameters.clone(),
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
        out.block("AVAILABLE_TOOLS", &python_json::dumps(&tools))?;
    }
    if !settings.is_empty() {
        out.block("MODEL_SETTINGS", &python_json::dumps(settings))?;
    }
    Ok(())
}

fn write_assistant(out: &mut TokenWriter<'_>, blocks: &[AssistantContentBlock]) -> Result<()> {
    for block in blocks {
        match block {
            AssistantContentBlock::Text { text, .. } => out.text(text)?,
            AssistantContentBlock::Reasoning { text } => out.block("THINK", text)?,
            AssistantContentBlock::ToolCall(call) => {
                out.control("[TOOL_CALLS]")?;
                out.text(&call.name)?;
                out.control("[ARGS]")?;
                match serde_json::from_str::<Value>(&call.arguments) {
                    Ok(arguments) => out.text(&python_json::dumps(&arguments))?,
                    Err(_) => out.text(&call.arguments)?,
                }
            }
        }
    }
    Ok(())
}
