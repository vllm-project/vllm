// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Reasoning parser registration and selection boundary for `vllm-chat`.

use std::sync::Arc;

use vllm_parser::reasoning::ReasoningParserContext;
pub use vllm_parser::reasoning::{ReasoningDelta, ReasoningError, ReasoningParser};
use vllm_tokenizer::DynTokenizer;

use crate::parser::registered;
use crate::registry::Registry;

/// Constructor of one registered reasoning parser implementation, as a registry
/// stores it.
pub type ReasoningParserCreator = Arc<
    dyn Fn(ReasoningParserContext) -> vllm_parser::reasoning::Result<Box<dyn ReasoningParser>>
        + Send
        + Sync,
>;

/// Registry and model matcher for reasoning parsers.
pub type ReasoningParserRegistry = Registry<ReasoningParserCreator>;

impl ReasoningParserRegistry {
    /// Register `create` under `name`: a parser type's `create` function, or a
    /// closure for a parser built with captured configuration.
    pub fn register(
        &mut self,
        name: &str,
        create: impl Fn(
            ReasoningParserContext,
        ) -> vllm_parser::reasoning::Result<Box<dyn ReasoningParser>>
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
        tokenizer: DynTokenizer,
    ) -> crate::Result<Box<dyn ReasoningParser>> {
        create(name, registered(self, "reasoning", name)?, tokenizer)
    }
}

/// Build a reasoning parser with the creator resolved for `name`.
pub(crate) fn create(
    name: &str,
    creator: &ReasoningParserCreator,
    tokenizer: DynTokenizer,
) -> crate::Result<Box<dyn ReasoningParser>> {
    creator.as_ref()(ReasoningParserContext { tokenizer }).map_err(|error| {
        crate::Error::ParserInitialization {
            kind: "reasoning",
            name: name.to_string(),
            error: error.into(),
        }
    })
}

#[cfg(test)]
mod tests;
