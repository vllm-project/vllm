// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Native chat renderer for Mistral checkpoints that ship a `tekken.json`
//! (tekken v11, v13 and v15), matching `mistral_common`'s chat encoding.
//!
//! The prompt is built as token ids: control tokens such as `[INST]` are
//! written as their ids, and all other text is encoded without special-token
//! matching, so a control-token spelling in client text stays plain text.
//!
//! Not covered: tokenizers before v11, images, audio, and `[PREFIX]`/`[SUFFIX]`
//! fill-in-the-middle.

mod encoding;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;
use vllm_text::Prompt;
use vllm_text::tokenizer::DynTokenizer;

use super::{ChatRenderer, DynChatRenderer, RenderedPrompt, RendererContext};
use crate::reasoning::ReasoningControl;
use crate::request::ChatRequest;
use crate::{Error, Result};
use encoding::{Piece, Version};

/// Dedicated Mistral renderer for tekken v11+ chat.
pub struct MistralChatRenderer {
    tokenizer: DynTokenizer,
    default_template_kwargs: HashMap<String, Value>,
    version: Version,
    /// Ids of the control tokens the encoding writes.
    ids: HashMap<&'static str, u32>,
}

impl MistralChatRenderer {
    /// The tekken version is read from the tokenizer's control tokens, as
    /// each version adds some: `[THINK]` in v13, `[MODEL_SETTINGS]` in v15.
    pub fn new(
        tokenizer: DynTokenizer,
        default_template_kwargs: HashMap<String, Value>,
    ) -> Result<Self> {
        let has = |token: &str| tokenizer.token_to_id(token).is_some();
        let version = if has("[MODEL_SETTINGS]") {
            Version::V15
        } else if has("[THINK]") {
            Version::V13
        } else if has("[CALL_ID]") && has("[ARGS]") {
            Version::V11
        } else {
            return Err(Error::ChatTemplate(
                "the mistral renderer needs a tekken v11 or newer tokenizer (it has no \
                 [CALL_ID]/[ARGS] control tokens)"
                    .to_string(),
            ));
        };
        let mut ids = HashMap::new();
        for token in encoding::control_tokens(version) {
            let id = tokenizer.token_to_id(token).ok_or_else(|| {
                Error::ChatTemplate(format!("tokenizer lacks the control token {token:?}"))
            })?;
            ids.insert(*token, id);
        }
        Ok(Self {
            tokenizer,
            default_template_kwargs,
            version,
            ids,
        })
    }

    pub fn create(ctx: RendererContext<'_>) -> Result<DynChatRenderer> {
        Ok(Arc::new(Self::new(
            ctx.tokenizer,
            ctx.default_chat_template_kwargs,
        )?))
    }

    fn token_ids(&self, pieces: &[Piece]) -> Result<Vec<u32>> {
        let mut token_ids = Vec::new();
        for piece in pieces {
            match piece {
                Piece::Token(token) => token_ids.push(self.ids[token]),
                Piece::Text(text) if text.is_empty() => {}
                Piece::Text(text) => token_ids.extend(self.tokenizer.encode_ordinary(text)?),
            }
        }
        Ok(token_ids)
    }
}

impl ChatRenderer for MistralChatRenderer {
    fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
        request.validate()?;
        // Only v15 files declare settings, written as [MODEL_SETTINGS].
        let declared = self.tokenizer.model_settings();
        let effort = declared
            .and_then(|declared| declared.reasoning_effort.as_ref())
            .map(|efforts| {
                let control = ReasoningControl::resolve(request, &self.default_template_kwargs)?;
                encoding::resolve_effort(&control, efforts)
            })
            .transpose()?;
        let effective_template_kwargs = match effort.as_deref() {
            Some("none") => ReasoningControl::Disabled.template_kwargs(request),
            Some(effort) => ReasoningControl::enabled(effort).template_kwargs(request),
            None => request.chat_options.template_kwargs.clone(),
        };
        let settings = declared
            .map(|declared| encoding::settings(request, declared, effort.as_deref()))
            .unwrap_or_default();
        let pieces = encoding::encode(request, self.version, &settings)?;
        Ok(RenderedPrompt {
            prompt: Prompt::TokenIds(self.token_ids(&pieces)?),
            media_order: None,
            effective_template_kwargs,
        })
    }
}
