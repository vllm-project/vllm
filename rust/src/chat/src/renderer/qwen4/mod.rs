// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Native Qwen4 segment-based chat renderer.

mod encoding;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;
use vllm_text::Prompt;
use vllm_text::tokenizer::DynTokenizer;

use super::{ChatRenderer, DynChatRenderer, RenderedPrompt, RendererContext};
use crate::Result;
use crate::request::ChatRequest;

/// Qwen4 chat renderer using the checkpoint's native encoding protocol.
#[derive(Clone)]
pub struct Qwen4ChatRenderer {
    tokenizer: DynTokenizer,
    default_template_kwargs: HashMap<String, Value>,
}

impl Qwen4ChatRenderer {
    pub fn new(tokenizer: DynTokenizer, default_template_kwargs: HashMap<String, Value>) -> Self {
        Self {
            tokenizer,
            default_template_kwargs,
        }
    }

    pub fn create(ctx: RendererContext<'_>) -> Result<DynChatRenderer> {
        Ok(Arc::new(Self::new(
            ctx.tokenizer,
            ctx.default_chat_template_kwargs,
        )))
    }
}

impl ChatRenderer for Qwen4ChatRenderer {
    fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
        request.validate()?;
        let controls = encoding::Qwen4Controls::resolve(request, &self.default_template_kwargs)?;
        let (token_ids, media_order) =
            encoding::render_request_with_media_order(request, self.tokenizer.as_ref(), &controls)?;
        Ok(RenderedPrompt {
            prompt: Prompt::TokenIds(token_ids),
            media_order: Some(media_order),
            effective_template_kwargs: controls.effective_template_kwargs,
        })
    }

    fn template_kwargs(&self, request: &ChatRequest) -> Result<HashMap<String, Value>> {
        Ok(
            encoding::Qwen4Controls::resolve(request, &self.default_template_kwargs)?
                .effective_template_kwargs,
        )
    }
}
