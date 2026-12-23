// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Map, Value};
use tracing::warn;
use vllm_text::Prompt;

use crate::error::{Result, bail_invalid_message_tools};
use crate::request::{ChatMessage, ChatRequest};

mod deepseek;
pub mod deepseek_v32;
pub mod deepseek_v4;
pub mod deepseek_v41;
mod ergo;
mod glm5_next;
pub mod harmony;
pub mod hf;
mod inkling;
mod kimi_k3;
mod prompt_writer;
mod qwen4;
mod selection;
#[cfg(test)]
mod test_utils;
mod tool_reference;

pub use deepseek_v4::DeepSeekV4ChatRenderer;
pub use deepseek_v32::DeepSeekV32ChatRenderer;
pub use deepseek_v41::DeepSeekV41ChatRenderer;
pub use ergo::ErgoChatRenderer;
pub use glm5_next::Glm5NextChatRenderer;
pub use harmony::HarmonyChatRenderer;
pub use inkling::InklingChatRenderer;
pub(crate) use inkling::{INKLING2_LOOP_MODEL_TYPE, INKLING2_MODEL_TYPE};
pub use kimi_k3::{KimiK3ChatRenderer, KimiK3Variant};
pub use qwen4::Qwen4ChatRenderer;
pub(crate) use selection::register_builtin;
pub use selection::{RendererContext, RendererRegistry, RendererSelection};

/// Location of one multimodal content part in the source chat request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaPartSource {
    /// Zero-based message index in the source request.
    pub message_index: usize,
    /// Zero-based content-part index within the source message.
    pub content_part_index: usize,
}

/// Rendered chat prompt submitted to the text backend.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderedPrompt {
    /// The rendered prompt, either as text or already tokenized.
    pub prompt: Prompt,
    /// Media sources in rendered placeholder order.
    /// `None` uses the message and content-part order in the request (e.g. Jinja).
    /// `Some` uses exactly the listed sources; an empty list omits all media.
    pub media_order: Option<Vec<MediaPartSource>>,
    /// Effective chat-template kwargs visible to the renderer after applying
    /// server defaults, request overrides, and typed reasoning controls.
    pub effective_template_kwargs: HashMap<String, Value>,
}

/// Decode the `arguments` of an assistant tool call replayed in the history,
/// coercing anything but a JSON object to an empty object.
///
/// The model produced this string in an earlier turn, and OpenAI carries it as
/// a string, so rejecting it would fail every later turn of the conversation.
/// Renderers whose reference encoding defines its own handling of such strings
/// keep it instead of calling this.
fn tool_call_arguments_or_empty(arguments: &str) -> Map<String, Value> {
    let problem = match serde_json::from_str(arguments) {
        Ok(Value::Object(arguments)) => return arguments,
        Ok(Value::Null) => return Map::new(),
        Ok(_) => "decoded to a non-object JSON value",
        Err(_) => "are not valid JSON",
    };
    warn!(
        bytes = arguments.len(),
        "tool call arguments {problem}; coercing to an empty object so the conversation can continue"
    );
    Map::new()
}

/// Minimal chat-prompt renderer used by `vllm-chat`.
pub trait ChatRenderer: Send + Sync {
    /// Render one chat request into the text prompt submitted to the text
    /// backend.
    fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt>;

    /// Whether [`render`](Self::render) renders a request's `chat_template`
    /// override. Requests carrying one are rejected for other renderers.
    fn renders_request_chat_template(&self) -> bool {
        false
    }

    /// Render an OpenAI completions `prompt` and `suffix` into the model's
    /// fill-in-the-middle prompt text, or `None` if the model has none.
    fn render_completion_suffix(&self, _prompt: &str, _suffix: &str) -> Option<String> {
        None
    }

    /// The effort to use for `none` if this renderer cannot turn reasoning off,
    /// or `None` if `none` turns it off.
    fn none_effort_fallback(&self) -> Option<&'static str> {
        None
    }
}

/// Shared trait-object form of [`ChatRenderer`].
pub type DynChatRenderer = Arc<dyn ChatRenderer>;

/// Reject system declarations in native renderers that do not render them.
fn reject_system_tools(request: &ChatRequest) -> Result<()> {
    if request.messages.iter().any(|message| {
        matches!(message, ChatMessage::System { tools: Some(tools), .. } if !tools.is_empty())
    }) {
        bail_invalid_message_tools!(
            "system-message tools are not supported by this chat renderer"
        );
    }
    Ok(())
}
