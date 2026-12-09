// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_parser::output_grammar::{self, OutputGrammarContext};
use vllm_parser::reasoning::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta, ReasoningParser,
    ReasoningParserContext, Result,
};
use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::format::Format;

/// Reasoning parser for GLM-4.5/4.6 models using `<think>`/`</think>`
/// delimiters.
pub struct Glm45ReasoningParser {
    inner: DelimitedReasoningParser,
}

impl Glm45ReasoningParser {
    /// Create a GLM-4.5/4.6 parser backed by the shared delimited state machine.
    pub fn new(tokenizer: DynTokenizer) -> Result<Self> {
        Ok(Self {
            inner: DelimitedReasoningParserBuilder::new(tokenizer, "<think>", "</think>")
                .with_before_start("\n")
                .with_after_end("\n")
                .build()?,
        })
    }

    pub fn create(ctx: ReasoningParserContext) -> Result<Box<dyn ReasoningParser>> {
        Ok(Box::new(Self::new(ctx.tokenizer)?))
    }
}

impl ReasoningParser for Glm45ReasoningParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.inner.initialize(prompt_token_ids)
    }

    fn wrap_visible_format(
        &self,
        _ctx: &OutputGrammarContext<'_>,
        visible: &Format,
    ) -> output_grammar::Result<Option<Format>> {
        Ok(Some(self.inner.wrap_visible_format(visible)))
    }

    fn push(&mut self, delta: DecodedText) -> Result<ReasoningDelta> {
        Ok(self.inner.push(delta))
    }

    fn finish(&mut self) -> Result<ReasoningDelta> {
        Ok(self.inner.finish())
    }
}
