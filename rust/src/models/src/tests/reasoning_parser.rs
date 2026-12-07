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
fn factory_contains_and_lists_registered_parsers() {
    let factory = builtin();
    assert!(factory.contains("qwen3"));
    assert!(factory.contains("deepseek_v4"));
    assert!(factory.contains("seed_oss"));
    assert!(factory.contains("step3p5"));
    assert!(factory.contains("minimax_m3"));
    assert!(factory.contains("mistral"));
    assert!(factory.list().contains(&"qwen3".to_string()));
    assert!(factory.list().contains(&"deepseek_v4".to_string()));
    assert!(factory.list().contains(&"seed_oss".to_string()));
    assert!(factory.list().contains(&"step3p5".to_string()));
    assert!(factory.list().contains(&"minimax_m3".to_string()));
    assert!(factory.list().contains(&"mistral".to_string()));
}

#[test]
fn factory_resolves_deepseek_v4() {
    let factory = builtin();
    assert_eq!(
        factory.resolve_auto(None, "deepseek-ai/DeepSeek-V4"),
        Some("deepseek_v4")
    );
    assert_eq!(
        factory.resolve_auto(None, "deepseek_v4"),
        Some("deepseek_v4")
    );
    assert_eq!(
        factory.resolve_auto(None, "deepseek-ai/DeepSeek-V4.1-Flash"),
        Some("deepseek_v41")
    );
}

#[test]
fn factory_distinguishes_qwen_model_families() {
    let factory = builtin();
    assert_eq!(
        factory.resolve_auto(None, "Qwen/QwQ-32B"),
        Some("deepseek_r1")
    );
    assert_eq!(factory.resolve_auto(None, "Qwen/Qwen3-8B"), Some("qwen3"));
    assert_eq!(
        factory.resolve_auto(None, "Qwen/Qwen2.5-0.5B-Instruct"),
        None
    );
    assert_eq!(
        factory.resolve_auto(None, "Qwen/Qwen4-35B-A3B"),
        Some("qwen4")
    );
}

#[test]
fn factory_routes_step3p5_models_to_dedicated_parser() {
    let factory = builtin();
    // step3p5 patterns must beat the bare `step3` substring.
    assert_eq!(
        factory.resolve_auto(None, "step-3p5-instruct"),
        Some("step3p5")
    );
    assert_eq!(factory.resolve_auto(None, "step3p5"), Some("step3p5"));
    assert_eq!(factory.resolve_auto(None, "step-3.5-base"), Some("step3p5"));
    assert_eq!(factory.resolve_auto(None, "step3-base"), Some("step3"));
}

#[test]
fn factory_routes_seed_oss_models() {
    let factory = builtin();
    assert_eq!(
        factory.resolve_auto(None, "ByteDance-Seed/Seed-OSS-36B-Instruct"),
        Some("seed_oss")
    );
    assert_eq!(factory.resolve_auto(None, "seedoss-7b"), Some("seed_oss"));
}

#[test]
fn factory_resolves_minimax_m3_before_generic_minimax() {
    let factory = builtin();
    assert_eq!(
        factory.resolve_auto(None, "MiniMaxAI/Minimax-M3-preview"),
        Some("minimax_m3")
    );
    assert_eq!(factory.resolve_auto(None, "mm-m3"), Some("minimax_m3"));
}

#[test]
fn factory_distinguishes_glm_reasoning_framing() {
    let factory = builtin();
    for model in ["zai-org/GLM-4.5", "zai-org/GLM-4.6"] {
        assert_eq!(factory.resolve_auto(None, model), Some("glm45"));
    }
    for model in ["zai-org/GLM-4.7-Flash", "zai-org/GLM-5.2-FP8"] {
        assert_eq!(factory.resolve_auto(None, model), Some("glm47"));
    }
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
