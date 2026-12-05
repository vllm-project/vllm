// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use vllm_chat::ReasoningParserRegistry;
use vllm_parser::reasoning::test_utils::{
    MINIMAX_THINK_START_ID, MM_THINK_START_ID, SEED_THINK_START_ID, START_THINKING_ID,
    THINK_START_ID, attributed_chunks, collect_attributed, fake_tokenizer,
};
use vllm_tokenizer::Tokenizer as _;
use vllm_tokenizer::test_utils::{TestTokenizer, decode_ids};

use crate::test_utils::reasoning_parser;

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

/// One delimited reasoning family: registered name, start token ID, and end
/// delimiter in [`fake_tokenizer`].
type FamilyCase = (&'static str, u32, &'static str);

/// The reasoning families built on
/// [`DelimitedReasoningParser`](vllm_parser::reasoning::DelimitedReasoningParser). `deepseek_v3`
/// stands for the families whose wrappers use the same bare `<think>`
/// configuration: DeepSeek V4, GLM-4.7, Kimi K2, MiMo, Qwen4, and Step 5.
fn delimited_families() -> Vec<FamilyCase> {
    vec![
        ("qwen3", THINK_START_ID, "</think>"),
        ("deepseek_r1", THINK_START_ID, "</think>"),
        ("deepseek_v3", THINK_START_ID, "</think>"),
        ("glm45", THINK_START_ID, "</think>"),
        ("kimi", MINIMAX_THINK_START_ID, "◁/think▷"),
        ("cohere_cmd", START_THINKING_ID, "<|END_THINKING|>"),
        ("seed_oss", SEED_THINK_START_ID, "</seed:think>"),
        ("minimax_m3", MM_THINK_START_ID, "</mm:think>"),
        ("step3p5", THINK_START_ID, "</think>"),
    ]
}

#[test]
fn deepseek_v3_preserves_special_tokens_only_for_special_delimiters() {
    let create = |tokenizer: TestTokenizer| reasoning_parser("deepseek_v3", Arc::new(tokenizer));
    let special = TestTokenizer::new()
        .with_regular_token("<think>", 300)
        .with_special_token("</think>", 301);

    assert!(!create(fake_tokenizer()).preserve_special_tokens());
    assert!(create(special).preserve_special_tokens());
}

#[test]
fn reasoning_parsers_conserve_token_attributions() {
    for (name, think_start_id, end_marker) in delimited_families() {
        let mut parser = reasoning_parser(name, Arc::new(fake_tokenizer()));
        // Prompt prefills the start marker, opening reasoning before the stream.
        parser.initialize(&[think_start_id]).unwrap();

        // Script: reasoning text (1), a zero-width token inside reasoning (2),
        // the end marker token, then visible content (4). The zero-width token
        // is attributed to reasoning, matching Python's current-state rule;
        // the marker token is dropped with its span.
        let chunks = attributed_chunks(&[Some("reason"), None, Some(end_marker), Some("answer")]);

        let collected = collect_attributed(parser.as_mut(), chunks);

        assert_eq!(collected.reasoning_text, "reason", "{name}");
        assert_eq!(collected.content_text, "answer", "{name}");
        assert_eq!(collected.reasoning_ids, [1, 2], "{name}");
        assert_eq!(collected.content_ids, [4], "{name}");
    }
}

#[test]
fn delimited_families_end_reasoning_only_at_the_dedicated_end_token() {
    let tokenizer = fake_tokenizer();
    let dedicated = |text: &str| tokenizer.encode(text, false).unwrap();
    for (name, think_start_id, end_marker) in delimited_families() {
        let mut parser = reasoning_parser(name, Arc::new(fake_tokenizer()));
        parser.initialize(&[think_start_id]).unwrap();

        // The model quotes the end delimiter with ordinary tokens, then ends
        // reasoning with the dedicated token.
        let ids = [
            dedicated("quote "),
            tokenizer.encode_ordinary(end_marker).unwrap(),
            dedicated(" then"),
            dedicated(end_marker),
            dedicated("answer"),
        ]
        .concat();
        let collected = collect_attributed(parser.as_mut(), vec![decode_ids(&tokenizer, &ids)]);

        assert_eq!(
            collected.reasoning_text,
            format!("quote {end_marker} then"),
            "{name}"
        );
        assert_eq!(collected.content_text, "answer", "{name}");
    }
}
