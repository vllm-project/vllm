// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use vllm_parser::reasoning::{ReasoningDelta, ReasoningParser, ReasoningParserContext, Result};
use vllm_tokenizer::DecodedText;
use vllm_tokenizer::test_utils::TestTokenizer;

use super::ReasoningParserRegistry;

struct FakeReasoningParser;

impl FakeReasoningParser {
    fn create(_ctx: ReasoningParserContext) -> Result<Box<dyn ReasoningParser>> {
        Ok(Box::new(Self))
    }
}

impl ReasoningParser for FakeReasoningParser {
    fn push(&mut self, delta: DecodedText) -> Result<ReasoningDelta> {
        Ok(ReasoningDelta {
            reasoning: None,
            content: Some(delta),
        })
    }
}

#[test]
fn factory_rejects_unknown_parser_names() {
    let tokenizer = Arc::new(TestTokenizer::new());
    let mut factory = ReasoningParserRegistry::default();
    factory.register("qwen3", FakeReasoningParser::create);
    let error = match factory.create("missing", tokenizer) {
        Ok(_) => panic!("expected parser lookup to fail"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("choose from: qwen3"));
}
