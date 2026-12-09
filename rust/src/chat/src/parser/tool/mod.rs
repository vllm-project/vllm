// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Tool parser registration and selection boundary for `vllm-chat`.

use std::sync::Arc;

use vllm_tokenizer::DynTokenizer;

use vllm_parser::tool::ToolParserContext;
pub use vllm_parser::tool::{ToolParser, ToolParserError};

use crate::parser::registered;
use crate::registry::Registry;
use crate::request::ChatTool;

/// Constructor of one registered tool parser implementation, as a registry
/// stores it.
pub type ToolParserCreator = Arc<
    dyn Fn(ToolParserContext<'_>) -> vllm_parser::tool::Result<Box<dyn ToolParser>> + Send + Sync,
>;

/// Registry and model matcher for tool parsers.
pub type ToolParserRegistry = Registry<ToolParserCreator>;

impl ToolParserRegistry {
    /// Register `create` under `name`: a parser type's `create` function, or a
    /// closure for a parser built with captured configuration or of a type
    /// chosen at construction.
    pub fn register(
        &mut self,
        name: &str,
        create: impl Fn(ToolParserContext<'_>) -> vllm_parser::tool::Result<Box<dyn ToolParser>>
        + Send
        + Sync
        + 'static,
    ) -> &mut Self {
        self.insert(name, Arc::new(create))
    }

    /// Construct a parser from an exact name.
    pub fn create(
        &self,
        name: &str,
        tools: &[ChatTool],
        tokenizer: DynTokenizer,
    ) -> crate::Result<Box<dyn ToolParser>> {
        create(name, registered(self, "tool", name)?, tools, tokenizer)
    }
}

/// Build a tool parser with the creator resolved for `name`.
pub(crate) fn create(
    name: &str,
    creator: &ToolParserCreator,
    tools: &[ChatTool],
    tokenizer: DynTokenizer,
) -> crate::Result<Box<dyn ToolParser>> {
    creator.as_ref()(ToolParserContext { tools, tokenizer }).map_err(|error| {
        crate::Error::ParserInitialization {
            kind: "tool",
            name: name.to_string(),
            error: error.into(),
        }
    })
}

#[cfg(test)]
mod tests;
