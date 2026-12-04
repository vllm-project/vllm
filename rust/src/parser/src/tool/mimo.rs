// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::Model;
use xgrammar_structural_tag::format::Format;

use super::qwen_coder::{Qwen3CoderToolParser, QwenCoderConfig};
use super::{Result, Tool, ToolParser, ToolParserOutput};
use crate::output_grammar::{self, OutputGrammarContext};

const MIMO_CONFIG: QwenCoderConfig = QwenCoderConfig {
    parser_name: "MiMo",
    tool_call_start: "<tool_call>",
    first_tool_call_framing: "",
    next_tool_call_framing: "",
    tool_call_end: "</tool_call>",
    trim_parameter_newlines: false,
    // MiMo's template emits compact tags without the newlines Qwen3-Coder uses.
    structural_tag_builder: Some(&Model::Mimo),
};

/// MiMo V2 uses Qwen Coder's XML grammar with unframed content and parameter values.
pub struct MiMoToolParser {
    inner: Qwen3CoderToolParser,
}

impl ToolParser for MiMoToolParser {
    fn create(tools: &[Tool], tokenizer: DynTokenizer) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self {
            inner: Qwen3CoderToolParser::with_config(tools, MIMO_CONFIG, tokenizer.as_ref()),
        }))
    }

    fn build_call_format(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<Format>> {
        self.inner.build_call_format(ctx)
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.inner.parse_into(chunk, output)
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        self.inner.finish()
    }

    fn reset(&mut self) -> String {
        self.inner.reset()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::ToolParserTestExt as _;
    use crate::tool::test_utils::{collect_stream, split_by_chars, test_tokenizer};
    use crate::tool::tests::assert_tool_framing_preserves_body_whitespace;
    use serde_json::{Value, json};

    #[test]
    fn bare_tool_boundaries_preserve_body_whitespace() {
        assert_tool_framing_preserves_body_whitespace::<MiMoToolParser>(
            "",
            "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
        );
    }

    #[test]
    fn adjacent_calls_preserve_parameter_whitespace_and_scalar_types_across_chunks() {
        let tools = [Tool {
            name: "convert".into(),
            description: None,
            strict: None,
            defer_loading: None,
            parameters: json!({"type": "object", "properties": {
                "flag": {"type": "boolean"}, "empty": {"type": ["string", "null"]},
                "text": {"type": "string"}, "literal": {"type": "string"}, "payload": {"type": "object"}
            }}),
        }];
        let call = "<tool_call>\n<function=convert>\n<parameter=flag>True</parameter>\n<parameter=empty>None</parameter>\n<parameter=text>\n value\n</parameter>\n<parameter=literal>None</parameter>\n<parameter=payload>{\"city\":\"杭州\"}</parameter>\n</function>\n</tool_call>";
        let input = format!("answer\n\n{call}{call}");
        let expected = MiMoToolParser::create(&tools, test_tokenizer())
            .unwrap()
            .parse_complete(&input)
            .unwrap();
        assert_eq!(expected.normal_text(), "answer\n\n");
        assert_eq!(expected.calls().len(), 2);
        for call in expected.calls() {
            assert_eq!(
                serde_json::from_str::<Value>(&call.arguments).unwrap(),
                json!({"flag": true, "empty": null, "text": "\n value\n", "literal": "None", "payload": {"city": "杭州"}})
            );
        }
        for size in 1..=input.chars().count() {
            let mut parser = MiMoToolParser::create(&tools, test_tokenizer()).unwrap();
            assert_eq!(
                collect_stream(parser.as_mut(), &split_by_chars(&input, size)),
                expected
            );
        }
    }

    #[test]
    fn grammar_uses_compact_mimo_tags() {
        use xgrammar_structural_tag::ToolChoice;

        use crate::output_grammar::ToolStrictLevel;

        let tools = [Tool {
            name: "get_weather".into(),
            description: None,
            strict: None,
            defer_loading: None,
            parameters: json!({"type": "object", "properties": {}}),
        }];
        let format = MiMoToolParser::create(&tools, test_tokenizer())
            .unwrap()
            .build_call_format(&OutputGrammarContext {
                tools: &tools,
                tool_choice: &ToolChoice::required(),
                tool_strict_level: ToolStrictLevel::Auto,
                parallel_tool_calls: true,
                answer: None,
            })
            .unwrap()
            .unwrap();
        let value = serde_json::to_value(format).unwrap();
        assert_eq!(value["triggers"], json!(["<tool_call>"]));
        assert_eq!(
            value["tags"][0]["begin"],
            "<tool_call><function=get_weather>"
        );
        assert_eq!(value["tags"][0]["end"], "</function></tool_call>");
    }
}
