// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::assert_matches;
use std::sync::Arc;

use vllm_parser::tool::{Result, ToolParserContext, ToolParserOutput};
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{DecodedText, DynTokenizer};

use super::{ToolParser, ToolParserRegistry, names, register_builtin};
use crate::Error;

/// The built-in tool parsers.
fn builtin() -> ToolParserRegistry {
    let mut registry = ToolParserRegistry::default();
    register_builtin(&mut registry);
    registry
}

fn tokenizer() -> DynTokenizer {
    Arc::new(TestTokenizer::new())
}

struct FakeToolParser;

impl FakeToolParser {
    fn create(_ctx: ToolParserContext<'_>) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self))
    }
}

impl ToolParser for FakeToolParser {
    fn preserve_special_tokens(&self) -> bool {
        true
    }

    fn parse_into(&mut self, _chunk: DecodedText, _output: &mut ToolParserOutput) -> Result<()> {
        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        Ok(ToolParserOutput::default())
    }

    fn reset(&mut self) -> DecodedText {
        DecodedText::default()
    }
}

#[test]
fn default_factory_starts_empty() {
    let factory = ToolParserRegistry::default();
    assert!(factory.list().is_empty());
}

#[test]
fn factory_contains_and_creates_registered_parsers() {
    let mut factory = ToolParserRegistry::default();
    factory.register("fake", FakeToolParser::create);

    assert!(factory.contains("fake"));
    assert!(factory.list().contains(&"fake".to_string()));
    factory.create("fake", &[], tokenizer()).unwrap();
}

#[test]
fn factory_rejects_unknown_parser_names() {
    let factory = ToolParserRegistry::default();
    let error = match factory.create("missing", &[], tokenizer()) {
        Ok(_) => panic!("expected parser lookup to fail"),
        Err(error) => error,
    };
    assert_matches!(error, Error::ParserUnavailableByName { .. });
}

#[test]
fn factory_distinguishes_qwen_tool_formats() {
    let factory = builtin();

    for (model, expected) in [
        ("Qwen/Qwen3.5-0.8B", Some(names::QWEN3_CODER)),
        ("Qwen/Qwen3-0.6B", Some(names::QWEN3_JSON)),
        ("Qwen/Qwen3-Coder-30B", Some(names::QWEN3_CODER)),
        ("Qwen/QwQ-32B", Some(names::QWEN3_JSON)),
        ("Qwen/Qwen2.5-0.5B-Instruct", Some(names::QWEN3_JSON)),
        ("Qwen/Qwen2-1.5B-Instruct", None),
        ("Qwen/Qwen4-35B-A3B", Some(names::QWEN4)),
    ] {
        assert_eq!(factory.resolve_auto(None, model), expected, "{model}");
    }
}

#[test]
fn factory_parses_qwen2_5_coder_template_with_qwen3_json() {
    let factory = builtin();
    let tool_call = r#"<tool_call>
{"name":"get_weather","arguments":{"location":"Tokyo"}}
</tool_call>"#;

    let mut parser = factory
        .create(
            factory.resolve_auto(None, "Qwen/Qwen2.5-Coder-7B-Instruct").unwrap(),
            &[],
            tokenizer(),
        )
        .unwrap();
    let mut output = ToolParserOutput::default();
    parser.parse_into(DecodedText::unattributed(tool_call), &mut output).unwrap();
    output.append(parser.finish().unwrap());
    let output = output.coalesce();

    assert!(output.normal_text().is_empty());
    assert_eq!(output.calls().len(), 1);
    assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
    assert_eq!(output.calls()[0].arguments, r#"{"location":"Tokyo"}"#);
}

#[test]
fn factory_parses_qwen3_coder_format_with_qwen3_xml() {
    let factory = builtin();
    let tool_call = "<tool_call>
<function=get_weather>
<parameter=location>
Tokyo
</parameter>
</function>
</tool_call>";

    let mut parser = factory.create(names::QWEN3_XML, &[], tokenizer()).unwrap();
    let mut output = ToolParserOutput::default();
    parser.parse_into(DecodedText::unattributed(tool_call), &mut output).unwrap();
    output.append(parser.finish().unwrap());
    let output = output.coalesce();

    assert!(output.normal_text().is_empty());
    assert_eq!(output.calls().len(), 1);
    assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
    assert_eq!(output.calls()[0].arguments, r#"{"location": "Tokyo"}"#);
}

#[test]
fn factory_new_resolves_default_patterns() {
    let factory = builtin();

    assert_eq!(
        factory.resolve_auto(None, "meta-llama-4-maverick"),
        Some(names::LLAMA4_JSON)
    );
    assert_eq!(
        factory.resolve_auto(None, "meta-llama-3.2-3b-instruct"),
        Some(names::LLAMA3_JSON)
    );
    assert_eq!(
        factory.resolve_auto(None, "meta-llama/Llama-3.1-8B-Instruct"),
        Some(names::LLAMA3_JSON)
    );
    assert_eq!(
        factory.resolve_auto(None, "deepseek-ai/DeepSeek-V4"),
        Some(names::DEEPSEEK_V4)
    );
    assert_eq!(
        factory.resolve_auto(None, "deepseek-ai/DeepSeek-V3.2-Exp"),
        Some(names::DEEPSEEK_V32)
    );
    assert_eq!(
        factory.resolve_auto(None, "deepseek-ai/DeepSeek-V4-Chat"),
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
    assert_eq!(
        factory.resolve_auto(None, "deepseek-ai/DeepSeek-R1-0528"),
        Some(names::DEEPSEEK_V3)
    );
    assert_eq!(
        factory.resolve_auto(None, "deepseek-ai/DeepSeek-V3.1"),
        Some(names::DEEPSEEK_V31)
    );
    assert_eq!(
        factory.resolve_auto(None, "zai-org/GLM-5-32B-Chat"),
        Some(names::GLM47)
    );
    assert_eq!(
        factory.resolve_auto(None, "zai-org/GLM-5.1-32B-Instruct"),
        Some(names::GLM47)
    );
    assert_eq!(factory.resolve_auto(None, "glm-4.7"), Some(names::GLM47));
    assert_eq!(
        factory.resolve_auto(None, "ibm-granite/granite-4.0-h-tiny"),
        Some(names::GRANITE4)
    );
    assert_eq!(
        factory.resolve_auto(None, "ibm-granite/granite-3.0-8b-instruct"),
        Some(names::GRANITE)
    );
    assert_eq!(
        factory.resolve_auto(None, "ibm-granite/granite-3.1-8b-instruct"),
        Some(names::GRANITE)
    );
    assert_eq!(
        factory.resolve_auto(None, "vllm/granite-20b-functioncalling-FP8-KV"),
        None
    );
    assert_eq!(
        factory.resolve_auto(None, "NousResearch/Hermes-3-Llama-3.1-8B"),
        Some(names::HERMES)
    );
    assert_eq!(
        factory.resolve_auto(None, "MiniMax/MiniMax-M3-Text"),
        Some(names::MINIMAX_M3)
    );
    assert_eq!(
        factory.resolve_auto(None, "org/mm-m3-base"),
        Some(names::MINIMAX_M3)
    );
    assert_eq!(
        factory.resolve_auto(None, "MiniMax/MiniMax-M2-01"),
        Some(names::MINIMAX_M2)
    );
    assert_eq!(
        factory.resolve_auto(None, "org/mm-m2-base"),
        Some(names::MINIMAX_M2)
    );
    assert_eq!(
        factory.resolve_auto(None, "ByteDance-Seed/Seed-OSS-36B-Instruct"),
        Some(names::SEED_OSS)
    );

    // InternLM2 positive: both dashed and underscored versioned names route.
    assert_eq!(
        factory.resolve_auto(None, "internlm/internlm2-chat-7b"),
        Some(names::INTERNLM)
    );
    assert_eq!(
        factory.resolve_auto(None, "internlm/internlm2_5-7b-chat"),
        Some(names::INTERNLM)
    );

    // Negative: other internlm-org models do NOT route to the InternLM2 parser,
    // since they use unrelated prompt formats.
    //   - InternLM v1 (`internlm-chat-7b`) routes to Llama
    //   - InternLM3 (`internlm3-8b-instruct`) routes to Llama
    //   - Intern-S1 / Intern-S1-Pro have their own parser (Python PR #40115)
    assert_eq!(
        factory.resolve_auto(None, "internlm/internlm-chat-7b"),
        None
    );
    assert_eq!(
        factory.resolve_auto(None, "internlm/internlm3-8b-instruct"),
        None
    );
    assert_eq!(factory.resolve_auto(None, "internlm/Intern-S1"), None);
    assert_eq!(factory.resolve_auto(None, "internlm/Intern-S1-Pro"), None);
}

#[test]
fn factory_parses_mimo_parameter_tags() {
    let factory = builtin();
    for model in ["XiaomiMiMo/MiMo-V2.5", "XiaomiMiMo/MiMo-V2.5-Pro"] {
        assert_eq!(factory.resolve_auto(None, model), Some(names::MIMO));
        let mut parser = factory
            .create(factory.resolve_auto(None, model).unwrap(), &[], tokenizer())
            .unwrap();
        let mut output = ToolParserOutput::default();
        parser.parse_into(DecodedText::unattributed("<tool_call>\n<function=lookup>\n<parameter=query>\n杭州\n</parameter>\n</function>\n</tool_call>"), &mut output).unwrap();
        output.append(parser.finish().unwrap());
        let output = output.coalesce();
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("lookup"));
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&output.calls()[0].arguments).unwrap(),
            serde_json::json!({"query":"\n杭州\n"})
        );
    }
}

#[test]
fn factory_parses_granite_tool_calls() {
    let factory = builtin();
    let mut parser = factory.create(names::GRANITE, &[], tokenizer()).unwrap();
    let tool_call = r#"<tool_call> [{"arguments": {"city": "Dallas", "state": "TX"}, "name": "get_current_weather"}]"#;
    let mut output = ToolParserOutput::default();
    parser.parse_into(DecodedText::unattributed(tool_call), &mut output).unwrap();
    output.append(parser.finish().unwrap());
    let output = output.coalesce();

    assert!(output.normal_text().is_empty());
    assert_eq!(output.calls().len(), 1);
    assert_eq!(
        output.calls()[0].name.as_deref(),
        Some("get_current_weather")
    );
    assert_eq!(
        output.calls()[0].arguments,
        r#"{"city": "Dallas", "state": "TX"}"#
    );
}
