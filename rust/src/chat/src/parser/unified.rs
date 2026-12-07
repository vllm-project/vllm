// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Unified parser registration and selection boundary for `vllm-chat`.

use std::sync::Arc;

use vllm_parser::unified::UnifiedParserContext;
pub use vllm_parser::unified::{HfTemplateError, HfUnifiedParser, ResponseTemplate, UnifiedParser};
use vllm_tokenizer::DynTokenizer;

use crate::parser::registered;
use crate::registry::Registry;
use crate::request::ChatTool;

/// Canonical public names for registered unified parsers.
pub mod names {
    /// Executes the checkpoint's Hugging Face `response_template`.
    pub const HF: &str = "hf";
}

/// Constructor of one registered unified parser implementation, given the
/// model's `response_template` or why it is unavailable, as a registry stores
/// it.
pub type UnifiedParserCreator = Arc<
    dyn Fn(UnifiedParserContext<'_>) -> vllm_parser::unified::Result<Box<dyn UnifiedParser>>
        + Send
        + Sync,
>;

/// Registry and model matcher for unified parsers.
pub type UnifiedParserRegistry = Registry<UnifiedParserCreator>;

impl UnifiedParserRegistry {
    /// Register `create` under `name`: a parser type's `create` function, or a
    /// closure for a parser built with captured configuration.
    pub fn register(
        &mut self,
        name: &str,
        create: impl Fn(
            UnifiedParserContext<'_>,
        ) -> vllm_parser::unified::Result<Box<dyn UnifiedParser>>
        + Send
        + Sync
        + 'static,
    ) -> &mut Self {
        self.insert(name, Arc::new(create))
    }

    /// Construct a parser from an exact name, given the model's
    /// `response_template` or why it is unavailable.
    pub fn create(
        &self,
        name: &str,
        tools: &[ChatTool],
        tokenizer: DynTokenizer,
        response_template: &std::result::Result<Arc<ResponseTemplate>, HfTemplateError>,
    ) -> crate::Result<Box<dyn UnifiedParser>> {
        create(
            name,
            registered(self, "unified", name)?,
            tools,
            tokenizer,
            response_template,
        )
    }
}

/// Build a unified parser with the creator resolved for `name`.
pub(crate) fn create(
    name: &str,
    creator: &UnifiedParserCreator,
    tools: &[ChatTool],
    tokenizer: DynTokenizer,
    response_template: &std::result::Result<Arc<ResponseTemplate>, HfTemplateError>,
) -> crate::Result<Box<dyn UnifiedParser>> {
    creator.as_ref()(UnifiedParserContext {
        tools,
        tokenizer,
        response_template,
    })
    .map_err(|error| crate::Error::ParserInitialization {
        kind: "unified",
        name: name.to_string(),
        error: error.into(),
    })
}
