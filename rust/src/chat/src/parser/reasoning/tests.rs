// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use vllm_parser::reasoning::Qwen3ReasoningParser;
use vllm_tokenizer::test_utils::TestTokenizer;

use super::ReasoningParserRegistry;

#[test]
fn factory_rejects_unknown_parser_names() {
    let tokenizer = Arc::new(TestTokenizer::new());
    let mut factory = ReasoningParserRegistry::default();
    factory.register("qwen3", Qwen3ReasoningParser::create);
    let error = match factory.create("missing", tokenizer) {
        Ok(_) => panic!("expected parser lookup to fail"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("choose from: qwen3"));
}
