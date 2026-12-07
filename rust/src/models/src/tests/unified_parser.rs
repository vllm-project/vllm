// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use vllm_chat::UnifiedParserRegistry;
use vllm_parser::unified::HfTemplateError;
use vllm_tokenizer::test_utils::TestTokenizer;

/// The built-in unified parsers.
fn builtin() -> UnifiedParserRegistry {
    crate::registry().unified_parsers
}

fn tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_regular_token("<|channel>", 256)
        .with_regular_token("<channel|>", 257)
}

fn inkling_tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_regular_token("<|message_model|>", 200001)
        .with_regular_token("<|content_text|>", 200004)
        .with_regular_token("<|content_thinking|>", 200008)
        .with_regular_token("<|end_message|>", 200010)
        .with_regular_token("<|content_invoke_tool_json|>", 200049)
}

#[test]
fn factory_registers_gemma4() {
    let factory = builtin();

    assert!(factory.contains("gemma4"));
    assert_eq!(
        factory.resolve_auto(None, "google/gemma-4-27b-it"),
        Some("gemma4")
    );
    factory
        .create(
            "gemma4",
            &[],
            Arc::new(tokenizer()),
            &Err(HfTemplateError::Missing),
        )
        .unwrap();
}

#[test]
fn factory_registers_inkling() {
    let factory = builtin();

    assert!(factory.contains("inkling"));
    assert_eq!(
        factory.resolve_auto(None, "thinkingmachines/Inkling"),
        Some("inkling")
    );
    factory
        .create(
            "inkling",
            &[],
            Arc::new(inkling_tokenizer()),
            &Err(HfTemplateError::Missing),
        )
        .unwrap();
}

#[test]
fn factory_registers_ergo() {
    let factory = builtin();
    let tokenizer = [
        "<ctrl0>",
        "<ctrl1>",
        "<ctrl2>",
        "<ctrl3>",
        "<ctrl4>",
        "<ctrl100>",
        "<eos>",
    ]
    .into_iter()
    .zip(256..)
    .fold(TestTokenizer::new(), |tokenizer, (token, id)| {
        tokenizer.with_special_token(token, id)
    });

    let model_id = "Amazon-FMR/Ergo";
    assert_eq!(factory.resolve_auto(None, model_id), Some("ergo"));
    assert_eq!(
        crate::registry().resolve_reasoning_parser(&vllm_chat::ParserSelection::Auto, model_id),
        Some("ergo")
    );
    factory
        .create(
            "ergo",
            &[],
            Arc::new(tokenizer),
            &Err(HfTemplateError::Missing),
        )
        .unwrap();
}

#[test]
fn factory_registers_kimi_k3() {
    let factory = builtin();
    let tokenizer = TestTokenizer::new()
        .with_regular_token("<|open|>", 1001)
        .with_regular_token("<|close|>", 1002)
        .with_regular_token("<|sep|>", 1003)
        .with_regular_token("<|end_of_msg|>", 1004);

    assert!(factory.contains("kimi_k3"));
    assert_eq!(
        factory.resolve_auto(None, "moonshotai/Kimi-K3"),
        Some("kimi_k3")
    );
    factory
        .create(
            "kimi_k3",
            &[],
            Arc::new(tokenizer),
            &Err(HfTemplateError::Missing),
        )
        .unwrap();
}

#[test]
fn factory_registers_muse_spark() {
    let factory = builtin();
    let tokenizer = TestTokenizer::new()
        .with_regular_token("<|start|>", 200022)
        .with_regular_token("<|message|>", 200023)
        .with_regular_token("<|eom|>", 200007)
        .with_regular_token("<|eot|>", 200008);

    let model_id = "meta-models/Muse-Spark-open-816B-A42B-NVFP4";
    assert_eq!(factory.resolve_auto(None, model_id), Some("muse"));
    assert_eq!(
        crate::registry().resolve_reasoning_parser(&vllm_chat::ParserSelection::Auto, model_id),
        Some("muse")
    );
    assert_eq!(
        crate::registry().resolve_tool_parser(&vllm_chat::ParserSelection::Auto, model_id),
        Some("muse")
    );
    // Do not change automatic parser selection for existing Glimmer deployments.
    assert_eq!(
        factory.resolve_auto(None, "meta-models/Muse-Glimmer-30B"),
        None
    );
    for name in ["muse", "musespark"] {
        factory
            .create(
                name,
                &[],
                Arc::new(tokenizer.clone()),
                &Err(HfTemplateError::Missing),
            )
            .unwrap();
        let explicit = vllm_chat::ParserSelection::Explicit(name.to_owned());
        crate::registry().validate_parser_overrides(&explicit, &explicit).unwrap();
    }
}

#[test]
fn factory_registers_hy_v4() {
    let factory = builtin();
    let tokenizer = [
        "<think:opensource>",
        "</think:opensource>",
        "<tool_calls:opensource>",
        "</tool_calls:opensource>",
        "<tool_call:opensource>",
        "</tool_call:opensource>",
        "<arg_key:opensource>",
        "</arg_key:opensource>",
        "<arg_value:opensource>",
        "</arg_value:opensource>",
    ]
    .into_iter()
    .enumerate()
    .fold(TestTokenizer::new(), |tokenizer, (index, token)| {
        tokenizer.with_regular_token(token, 1000 + index as u32)
    });

    assert!(factory.contains("hy_v4"));
    assert_eq!(
        factory.resolve_auto(None, "tencent/Hy4-preview"),
        Some("hy_v4")
    );
    factory
        .create(
            "hy_v4",
            &[],
            Arc::new(tokenizer),
            &Err(HfTemplateError::Missing),
        )
        .unwrap();
}
