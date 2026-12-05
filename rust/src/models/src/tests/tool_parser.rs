// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use serde_json::json;
use vllm_parser::output_grammar::{OutputGrammarContext, ToolStrictLevel};
use vllm_parser::tool::test_utils::test_tools;
use vllm_tokenizer::test_utils::TestTokenizer;
use xgrammar_structural_tag::ToolChoice;

use crate::test_utils::tool_parser;

#[test]
fn family_grammars_force_the_tool_call_tokens_the_tokenizer_has() {
    let tools = test_tools();
    let ctx = OutputGrammarContext {
        tools: &tools[..1],
        tool_choice: &ToolChoice::required(),
        tool_strict_level: ToolStrictLevel::Auto,
        parallel_tool_calls: false,
        answer: None,
    };
    // The Qwen3 tokenizers have the tool-call wrappers as added tokens.
    let tokenizer = || {
        TestTokenizer::new()
            .with_regular_token("<tool_call>", 256)
            .with_regular_token("</tool_call>", 257)
    };
    let with_think = tokenizer()
        .with_regular_token("<think>", 258)
        .with_regular_token("</think>", 259);

    for name in ["qwen3_coder", "mimo", "step5"] {
        let grammar = |tokenizer: TestTokenizer| {
            let parser = tool_parser(name, &tools, Arc::new(tokenizer));
            serde_json::to_value(parser.build_call_format(&ctx).unwrap().unwrap()).unwrap()
        };
        let tag = &grammar(with_think.clone())["tags"][0];
        assert_eq!(
            tag["begin"],
            json!({"type": "token", "token": "<tool_call>"}),
            "{name}"
        );
        assert_eq!(
            tag["end"],
            json!({"type": "token", "token": "</tool_call>"}),
            "{name}"
        );
        // A token format naming a missing token does not compile, so a
        // tokenizer without `<think>` / `</think>` keeps the string grammar.
        let strings = grammar(tokenizer()).to_string();
        assert!(!strings.contains(r#""type":"token""#), "{name}");
    }
}
