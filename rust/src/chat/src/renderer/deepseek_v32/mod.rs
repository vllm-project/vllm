// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod encoding;

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;
use vllm_text::Prompt;

use super::{ChatRenderer, DynChatRenderer, RenderedPrompt, RendererContext};
use crate::Result;
use crate::reasoning::ReasoningControl;
use crate::request::ChatRequest;

/// Dedicated DeepSeek V3.2 renderer.
#[derive(Debug, Clone, Default)]
pub struct DeepSeekV32ChatRenderer {
    default_template_kwargs: HashMap<String, Value>,
}

impl DeepSeekV32ChatRenderer {
    /// Create the dedicated DeepSeek V3.2 renderer.
    pub fn new(default_template_kwargs: HashMap<String, Value>) -> Self {
        Self {
            default_template_kwargs,
        }
    }

    pub fn create(ctx: RendererContext<'_>) -> Result<DynChatRenderer> {
        Ok(Arc::new(Self::new(ctx.default_chat_template_kwargs)))
    }

    fn reasoning(&self, request: &ChatRequest) -> Result<ReasoningControl> {
        Ok(
            ReasoningControl::resolve(request, &self.default_template_kwargs)?
                .fallback(ReasoningControl::Disabled),
        )
    }
}

impl ChatRenderer for DeepSeekV32ChatRenderer {
    fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
        request.validate()?;
        let reasoning = self.reasoning(request)?;

        Ok(RenderedPrompt {
            prompt: Prompt::Text(encoding::render_request(request, &reasoning)?),
            media_order: None,
            effective_template_kwargs: reasoning.template_kwargs(request),
        })
    }

    fn template_kwargs(&self, request: &ChatRequest) -> Result<HashMap<String, Value>> {
        Ok(self.reasoning(request)?.template_kwargs(request))
    }
}

#[cfg(test)]
mod tests;
