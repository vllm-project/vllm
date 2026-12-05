// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_parser::reasoning::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta, ReasoningParser,
    ReasoningParserContext, Result,
};
use vllm_tokenizer::{DecodedText, DynTokenizer};

/// Reasoning parser for Cohere Command models that use explicit START/END tags.
pub struct CohereCmdReasoningParser {
    inner: DelimitedReasoningParser,
}

impl CohereCmdReasoningParser {
    /// Create a Cohere Command parser backed by the shared delimited state
    /// machine.
    pub fn new(tokenizer: DynTokenizer) -> Result<Self> {
        Ok(Self {
            inner: DelimitedReasoningParserBuilder::new(
                tokenizer,
                "<|START_THINKING|>",
                "<|END_THINKING|>",
            )
            .build()?,
        })
    }

    pub fn create(ctx: ReasoningParserContext) -> Result<Box<dyn ReasoningParser>> {
        Ok(Box::new(Self::new(ctx.tokenizer)?))
    }
}

impl ReasoningParser for CohereCmdReasoningParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.inner.initialize(prompt_token_ids)
    }

    fn push(&mut self, delta: DecodedText) -> Result<ReasoningDelta> {
        Ok(self.inner.push(delta))
    }

    fn finish(&mut self) -> Result<ReasoningDelta> {
        Ok(self.inner.finish())
    }
}
