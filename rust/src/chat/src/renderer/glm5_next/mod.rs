// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod encoding;

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;
use vllm_text::tokenizer::DynTokenizer;

use super::prompt_writer::{PromptWriter, SpecialTokenizer};
use super::{ChatRenderer, DynChatRenderer, RenderedPrompt, RendererContext};
use crate::error::Result;
use crate::request::ChatRequest;

/// Config `model_type` of the multimodal GLM-5.3 checkpoints.
pub(crate) const GLM5_NEXT_MODEL_TYPE: &str = "glm5_next";
/// Config `model_type` of GLM-5.4, which reuses the GLM-5.3 template.
pub(crate) const GLM_LOOP_MODEL_TYPE: &str = "glm_loop";

#[derive(Clone, Default)]
pub struct Glm5NextChatRenderer {
    default_template_kwargs: HashMap<String, Value>,
    multimodal: bool,
    tokenizer: Option<Arc<SpecialTokenizer>>,
}

impl Glm5NextChatRenderer {
    pub fn new(default_template_kwargs: HashMap<String, Value>) -> Self {
        Self {
            default_template_kwargs,
            multimodal: false,
            tokenizer: None,
        }
    }

    /// Render token IDs: control tokens use added-vocabulary IDs and literal
    /// text uses the base vocabulary.
    pub fn with_tokenizer(mut self, tokenizer: DynTokenizer) -> Result<Self> {
        self.tokenizer = Some(Arc::new(SpecialTokenizer::new(
            tokenizer,
            &encoding::CONTROL_TOKENS,
            &[],
        )?));
        Ok(self)
    }

    pub fn with_multimodal(mut self, enabled: bool) -> Self {
        self.multimodal = enabled;
        self
    }

    pub fn create(ctx: RendererContext<'_>) -> Result<DynChatRenderer> {
        Ok(Arc::new(
            Self::new(ctx.default_chat_template_kwargs)
                .with_multimodal(matches!(
                    ctx.model_type,
                    GLM5_NEXT_MODEL_TYPE | GLM_LOOP_MODEL_TYPE
                ))
                .with_tokenizer(ctx.tokenizer)?,
        ))
    }
}

impl ChatRenderer for Glm5NextChatRenderer {
    fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
        request.validate()?;
        let mut kwargs = self.default_template_kwargs.clone();
        kwargs.extend(request.chat_options.template_kwargs.clone());
        if let Some(effort) = &request.chat_options.reasoning_effort {
            kwargs.insert("reasoning_effort".into(), serde_json::json!(effort));
        }
        let messages = encoding::messages(&request.messages);
        let tools = encoding::tools(request.listed_tools(), request.loaded_tools());
        let mut out = PromptWriter::new(self.tokenizer.as_deref());
        let media_order = encoding::render_into(
            &mut out,
            &messages,
            &tools,
            request.chat_options.generation_prompt_mode,
            &kwargs,
            self.multimodal,
        )?;
        Ok(RenderedPrompt {
            prompt: out.finish()?,
            media_order: Some(media_order),
            effective_template_kwargs: kwargs,
        })
    }

    /// `none` renders as `Max`; `low` is the lowest effort.
    fn none_effort_fallback(&self) -> Option<&'static str> {
        Some("low")
    }
}

#[cfg(test)]
mod tests;
