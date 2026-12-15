// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;
use vllm_text::tokenizer::DynTokenizer;

use super::deepseek::{self, DsDialect};
use super::prompt_writer::SpecialTokenizer;
use super::{ChatRenderer, DynChatRenderer, RenderedPrompt, RendererContext};
use crate::Result;
use crate::reasoning::ReasoningControl;
use crate::request::ChatRequest;

/// Dedicated DeepSeek V4 renderer.
#[derive(Debug, Clone, Default)]
pub struct DeepSeekV4ChatRenderer {
    default_template_kwargs: HashMap<String, Value>,
    tokenizer: Option<Arc<SpecialTokenizer>>,
}

impl DeepSeekV4ChatRenderer {
    pub fn new(default_template_kwargs: HashMap<String, Value>) -> Self {
        Self {
            default_template_kwargs,
            tokenizer: None,
        }
    }

    /// Render token IDs in which special-token spellings in client text are
    /// plain text, as in deepseek-recipe.
    pub fn with_tokenizer(mut self, tokenizer: DynTokenizer) -> Result<Self> {
        self.tokenizer = Some(Arc::new(deepseek::special_tokenizer(
            tokenizer,
            DsDialect::V4,
        )?));
        Ok(self)
    }

    pub fn create(ctx: RendererContext<'_>) -> Result<DynChatRenderer> {
        Ok(Arc::new(
            Self::new(ctx.default_chat_template_kwargs).with_tokenizer(ctx.tokenizer)?,
        ))
    }

    fn reasoning(&self, request: &ChatRequest) -> Result<ReasoningControl> {
        deepseek::resolve_reasoning(
            ReasoningControl::resolve(request, &self.default_template_kwargs)?,
            DsDialect::V4,
        )
    }
}

impl ChatRenderer for DeepSeekV4ChatRenderer {
    fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
        request.validate()?;
        let reasoning = self.reasoning(request)?;

        let (prompt, _) = deepseek::render_request_with_media_order(
            request,
            DsDialect::V4,
            &reasoning,
            self.tokenizer.as_deref(),
        )?;

        Ok(RenderedPrompt {
            prompt,
            media_order: None,
            effective_template_kwargs: reasoning.template_kwargs(request),
        })
    }

    fn render_completion_suffix(&self, prompt: &str, suffix: &str) -> Option<String> {
        Some(deepseek::render_completion_suffix(prompt, suffix))
    }

    fn template_kwargs(&self, request: &ChatRequest) -> Result<HashMap<String, Value>> {
        Ok(self.reasoning(request)?.template_kwargs(request))
    }
}

#[cfg(test)]
mod tests;
