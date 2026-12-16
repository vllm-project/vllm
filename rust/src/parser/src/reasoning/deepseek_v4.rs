// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::format::Format;

use crate::output_grammar::{self, OutputGrammarContext};
use crate::tool::DeepSeekV4ToolParser;

use super::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta, ReasoningParser,
    ReasoningParserContext, ReasoningTokenBoundaries, Result,
};

/// Reasoning parser for DeepSeek V4 models, which use bare
/// `<think>`/`</think>` delimiters.
///
/// A `<｜DSML｜tool_calls>` emitted before `</think>` ends reasoning and starts
/// the tool calls. Unlike single-token openers, the output grammar does not
/// keep it out of reasoning, since it begins with an ordinary `<`; see
/// `DelimitedReasoningParser::reasoning_format`.
pub struct DeepSeekV4ReasoningParser {
    inner: DelimitedReasoningParser,
}

impl DeepSeekV4ReasoningParser {
    /// Create a DeepSeek V4 parser backed by the shared delimited state machine.
    pub fn new(tokenizer: DynTokenizer) -> Result<Self> {
        let tool_call_start = DeepSeekV4ToolParser::tool_calls_start(tokenizer.as_ref());
        Ok(Self {
            inner: DelimitedReasoningParserBuilder::new(tokenizer, "<think>", "</think>")
                .with_implicit_ends([tool_call_start])
                .build()?,
        })
    }

    pub fn create(ctx: ReasoningParserContext) -> Result<Box<dyn ReasoningParser>> {
        Ok(Box::new(Self::new(ctx.tokenizer)?))
    }
}

impl ReasoningParser for DeepSeekV4ReasoningParser {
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

    fn reasoning_token_boundaries(&self) -> Option<ReasoningTokenBoundaries> {
        Some(self.inner.token_boundaries())
    }

    fn push(&mut self, delta: DecodedText) -> Result<ReasoningDelta> {
        Ok(self.inner.push(delta))
    }

    fn finish(&mut self) -> Result<ReasoningDelta> {
        Ok(self.inner.finish())
    }
}
