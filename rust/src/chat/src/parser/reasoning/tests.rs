// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use vllm_tokenizer::test_utils::TestTokenizer;

use super::{ReasoningParserRegistry, names, register_builtin};

/// The built-in reasoning parsers.
fn builtin() -> ReasoningParserRegistry {
    let mut registry = ReasoningParserRegistry::default();
    register_builtin(&mut registry);
    registry
}

#[test]
fn factory_contains_and_lists_registered_parsers() {
    let factory = builtin();
    assert!(factory.contains(names::QWEN3));
    assert!(factory.contains(names::DEEPSEEK_V4));
    assert!(factory.contains(names::SEED_OSS));
    assert!(factory.contains(names::STEP3P5));
    assert!(factory.contains(names::MINIMAX_M3));
    assert!(factory.contains(names::MISTRAL));
    assert!(factory.list().contains(&names::QWEN3.to_string()));
    assert!(factory.list().contains(&names::DEEPSEEK_V4.to_string()));
    assert!(factory.list().contains(&names::SEED_OSS.to_string()));
    assert!(factory.list().contains(&names::STEP3P5.to_string()));
    assert!(factory.list().contains(&names::MINIMAX_M3.to_string()));
    assert!(factory.list().contains(&names::MISTRAL.to_string()));
}

#[test]
fn factory_resolves_deepseek_v4() {
    let factory = builtin();
    assert_eq!(
        factory.resolve_auto(None, "deepseek-ai/DeepSeek-V4"),
        Some(names::DEEPSEEK_V4)
    );
    assert_eq!(
        factory.resolve_auto(None, "deepseek_v4"),
        Some(names::DEEPSEEK_V4)
    );
    assert_eq!(
        factory.resolve_auto(None, "deepseek-ai/DeepSeek-V4.1-Flash"),
        Some(names::DEEPSEEK_V41)
    );
}

#[test]
fn factory_distinguishes_qwen_model_families() {
    let factory = builtin();
    assert_eq!(
        factory.resolve_auto(None, "Qwen/QwQ-32B"),
        Some(names::DEEPSEEK_R1)
    );
    assert_eq!(
        factory.resolve_auto(None, "Qwen/Qwen3-8B"),
        Some(names::QWEN3)
    );
    assert_eq!(
        factory.resolve_auto(None, "Qwen/Qwen2.5-0.5B-Instruct"),
        None
    );
    assert_eq!(
        factory.resolve_auto(None, "Qwen/Qwen4-35B-A3B"),
        Some(names::QWEN4)
    );
}

#[test]
fn factory_routes_step3p5_models_to_dedicated_parser() {
    let factory = builtin();
    // step3p5 patterns must beat the bare `step3` substring.
    assert_eq!(
        factory.resolve_auto(None, "step-3p5-instruct"),
        Some(names::STEP3P5)
    );
    assert_eq!(factory.resolve_auto(None, "step3p5"), Some(names::STEP3P5));
    assert_eq!(
        factory.resolve_auto(None, "step-3.5-base"),
        Some(names::STEP3P5)
    );
    assert_eq!(factory.resolve_auto(None, "step3-base"), Some(names::STEP3));
}

#[test]
fn factory_routes_seed_oss_models() {
    let factory = builtin();
    assert_eq!(
        factory.resolve_auto(None, "ByteDance-Seed/Seed-OSS-36B-Instruct"),
        Some(names::SEED_OSS)
    );
    assert_eq!(
        factory.resolve_auto(None, "seedoss-7b"),
        Some(names::SEED_OSS)
    );
}

#[test]
fn factory_resolves_minimax_m3_before_generic_minimax() {
    let factory = builtin();
    assert_eq!(
        factory.resolve_auto(None, "MiniMaxAI/Minimax-M3-preview"),
        Some(names::MINIMAX_M3)
    );
    assert_eq!(factory.resolve_auto(None, "mm-m3"), Some(names::MINIMAX_M3));
}

#[test]
fn factory_routes_nemotron_v3_only_for_nemotron_models() {
    let factory = builtin();
    for model in [
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
        "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
    ] {
        assert_eq!(
            factory.resolve_auto(None, model),
            Some(names::NEMOTRON_V3),
            "{model}"
        );
    }
    // An automatic match that cannot build refuses startup, so `nano` alone
    // must not select a parser for unrelated models.
    assert_eq!(factory.resolve_auto(None, "nanonets/Nanonets-OCR-s"), None);
}

#[test]
fn factory_rejects_unknown_parser_names() {
    let tokenizer = Arc::new(TestTokenizer::new());
    let factory = builtin();
    let error = match factory.create("missing", tokenizer) {
        Ok(_) => panic!("expected parser lookup to fail"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("choose from"));
}

#[test]
fn factory_distinguishes_glm_reasoning_framing() {
    let factory = builtin();
    for model in ["zai-org/GLM-4.5", "zai-org/GLM-4.6"] {
        assert_eq!(factory.resolve_auto(None, model), Some(names::GLM45));
    }
    for model in ["zai-org/GLM-4.7-Flash", "zai-org/GLM-5.2-FP8"] {
        assert_eq!(factory.resolve_auto(None, model), Some(names::GLM47));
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
        names::QWEN4,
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

#[test]
fn qwen4_tool_call_opener_ends_reasoning() {
    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::decode_chunks;

    let tokenizer = Arc::new(
        TestTokenizer::new()
            .with_regular_token("<think>", 256)
            .with_regular_token("</think>", 257)
            .with_regular_token("<tool_call>", 258)
            .with_regular_token("</tool_call>", 259),
    );
    let prompt = tokenizer.encode("<|im_start|>assistant\n<think>", false).unwrap();
    let call = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
    let wire = format!("Let me check.{call}");
    let mut parser = builtin().create(names::QWEN4, tokenizer.clone()).unwrap();
    parser.initialize(&prompt).unwrap();

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut deltas: Vec<_> = decode_chunks(tokenizer.as_ref(), &[wire.as_str()])
        .into_iter()
        .map(|chunk| parser.push(chunk).unwrap())
        .collect();
    deltas.push(parser.finish().unwrap());
    for delta in deltas {
        reasoning.extend(delta.reasoning.map(|text| text.text));
        content.extend(delta.content.map(|text| text.text));
    }
    assert_eq!(
        (reasoning.as_str(), content.as_str()),
        ("Let me check.", call)
    );
}
