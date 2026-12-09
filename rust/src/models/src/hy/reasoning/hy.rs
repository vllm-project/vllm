// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_parser::output_grammar::{self, OutputGrammarContext};
use vllm_parser::reasoning::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta, ReasoningParser,
    Result,
};
use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::format::Format;

/// Internal HY reasoning stage used by the unified HY parsers.
pub(crate) struct HyReasoningParser {
    inner: DelimitedReasoningParser,
}

impl HyReasoningParser {
    /// Create a HY reasoning parser for the tokenizer-specific marker suffix.
    pub(crate) fn new(tokenizer: DynTokenizer, suffix: &str) -> Result<Self> {
        Ok(Self {
            inner: DelimitedReasoningParserBuilder::new(
                tokenizer,
                format!("<think{suffix}>"),
                format!("</think{suffix}>"),
            )
            .build()?,
        })
    }
}

// No `create`: suffix discovery belongs to the unified HY parser so its
// reasoning and tool delimiters always use the same tokenizer-derived value.
impl ReasoningParser for HyReasoningParser {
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
