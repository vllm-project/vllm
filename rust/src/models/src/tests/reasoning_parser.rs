// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use vllm_chat::ReasoningParserRegistry;
use vllm_tokenizer::test_utils::TestTokenizer;

/// The built-in reasoning parsers.
fn builtin() -> ReasoningParserRegistry {
    crate::registry().reasoning_parsers
}

#[test]
fn tight_delimiters_preserve_reasoning_and_content_whitespace_across_chunks() {
    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::decode_chunks;

    let tokenizer = Arc::new(
        TestTokenizer::new()
            .with_regular_token("<think>", 256)
            .with_regular_token("</think>", 257),
    );
    let factory = builtin();
    let prompt = tokenizer.encode("<|im_start|>assistant\n<think>", false).unwrap();
    let wire = "\nreasoning\n</think>\n\nanswer\n";
    for model in [
        "stepfun-ai/Step-5-Preview",
        "stepfun-ai/Step-5-Preview-BF16",
        "step5",
        // Qwen4 must not apply Qwen3's newline framing.
        "qwen4",
        "Qwen/Qwen4-35B-A3B",
    ] {
        for split in wire.char_indices().map(|(index, _)| index).chain(std::iter::once(wire.len()))
        {
            let mut parser = factory
                .create(
                    factory.resolve_auto(None, model).unwrap_or(model),
                    tokenizer.clone(),
                )
                .unwrap();
            parser.initialize(&prompt).unwrap();
            let mut reasoning = String::new();
            let mut content = String::new();
            let [head, rest] = decode_chunks(tokenizer.as_ref(), &[&wire[..split], &wire[split..]])
                .try_into()
                .unwrap();
            for delta in [
                parser.push(head).unwrap(),
                parser.push(rest).unwrap(),
                parser.finish().unwrap(),
            ] {
                if let Some(text) = delta.reasoning {
                    reasoning.push_str(&text.text);
                }
                if let Some(text) = delta.content {
                    content.push_str(&text.text);
                }
            }
            assert_eq!(
                (reasoning.as_str(), content.as_str()),
                ("\nreasoning\n", "\n\nanswer\n"),
                "{model} split {split}"
            );
        }
    }
}
