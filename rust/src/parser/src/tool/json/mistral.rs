// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer};

use super::{JsonToolCallConfig, JsonToolCallParser, JsonToolCallWhitespace};
use crate::tool::utils::{Marker, SpecialToken};
use crate::tool::{Result, Tool, ToolParser, ToolParserOutput};

const TOOL_CALLS: &str = "[TOOL_CALLS]";

const MISTRAL_CONFIG: JsonToolCallConfig = JsonToolCallConfig {
    parser_name: "Mistral",
    start_marker: TOOL_CALLS,
    framed_start_marker: None,
    end_marker: "]",
    marker_whitespace: JsonToolCallWhitespace::Optional,
    delimiter: Some(","),
    name_key: "name",
    arguments_key: &["arguments"],
};

/// Tool parser for the pre-v11 Mistral JSON-array tool calls.
///
/// Example tool call content:
///
/// ```text
/// [TOOL_CALLS] [{"name": "get_weather", "arguments": {"location":"Tokyo"}}]
/// ```
///
/// Arguments are already OpenAI-style JSON text, so they are streamed as raw
/// argument deltas without schema conversion or JSON normalization.
pub(crate) struct MistralJsonArrayToolParser {
    inner: JsonToolCallParser,
    preserve_special_tokens: bool,
}

impl MistralJsonArrayToolParser {
    /// Create a Mistral tool parser.
    fn new(_tools: &[Tool]) -> Self {
        let mut inner = JsonToolCallParser::new(MISTRAL_CONFIG);
        inner.start_marker_suffix = Some("[");
        inner.trailing_id = true;
        Self {
            inner,
            preserve_special_tokens: false,
        }
    }
}

impl ToolParser for MistralJsonArrayToolParser {
    fn create(tools: &[Tool], tokenizer: DynTokenizer) -> Result<Box<dyn ToolParser>>
    where
        Self: Sized + 'static,
    {
        let mut parser = Self::new(tools);
        if let Some(id) =
            tokenizer.token_to_id(TOOL_CALLS).filter(|&id| tokenizer.is_special_id(id))
        {
            let token = SpecialToken {
                text: TOOL_CALLS.to_string(),
                id,
            };
            parser.inner.start_markers = vec![Marker::special(&token)];
            parser.preserve_special_tokens = true;
        }
        Ok(Box::new(parser))
    }

    fn preserve_special_tokens(&self) -> bool {
        self.preserve_special_tokens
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
    use std::sync::Arc;

    use expect_test::expect;
    use thiserror_ext::AsReport;
    use vllm_tokenizer::Tokenizer;
    use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks, decode_ids};

    use super::MistralJsonArrayToolParser;
    use crate::tool::test_utils::{collect_stream, split_by_chars, test_tools};
    use crate::tool::{ToolParser, ToolParserOutput, ToolParserTestExt as _};

    fn build_tool_call(function_name: &str, arguments: &str) -> String {
        format!(r#"{{"name":"{function_name}","arguments":{arguments}}}"#)
    }

    fn build_tool_calls(tool_calls: &[String]) -> String {
        format!("[TOOL_CALLS] [{}]", tool_calls.join(","))
    }

    #[test]
    fn mistral_parse_complete_without_tool_call_keeps_text() {
        let mut parser = MistralJsonArrayToolParser::new(&test_tools());
        let output = parser.parse_complete("Hello, world!").unwrap();

        assert_eq!(output.normal_text(), "Hello, world!");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn mistral_keeps_literal_tool_call_marker_as_text() {
        let tokenizer = Arc::new(TestTokenizer::new().with_special_token("[TOOL_CALLS]", 256));
        let mut parser =
            MistralJsonArrayToolParser::create(&test_tools(), tokenizer.clone()).unwrap();
        let text = r#"Example: [TOOL_CALLS] [{"name":"get_weather","arguments":{"city":"Tokyo"}}]"#;
        let tokens = tokenizer.encode_ordinary(text).unwrap();
        let mut output = ToolParserOutput::default();

        parser.parse_into(decode_ids(tokenizer.as_ref(), &tokens), &mut output).unwrap();
        output.append(parser.finish().unwrap());

        assert_eq!(output.normal_text(), text);
        assert!(output.calls().is_empty());
    }

    #[test]
    fn mistral_streams_tool_arrays_with_optional_whitespace_and_trailing_id() {
        let tools = test_tools();
        for tokenizer in [
            Arc::new(TestTokenizer::new()),
            Arc::new(TestTokenizer::new().with_special_token("[TOOL_CALLS]", 256)),
        ] {
            for whitespace in ["", " ", "  ", "\n\t"] {
                let mut parser =
                    MistralJsonArrayToolParser::create(&tools, tokenizer.clone()).unwrap();
                let chunks = [
                    "before [TOOL_CALLS]",
                    whitespace,
                    r#"[{"name":"get_weather","arguments":{"city":"Tokyo"}"#,
                    r#","i"#,
                    r#"d":"a1"#,
                    r#"b2c3d4e"}] after"#,
                ];
                let mut output = ToolParserOutput::default();
                for chunk in decode_chunks(tokenizer.as_ref(), &chunks) {
                    parser.parse_into(chunk, &mut output).unwrap();
                }
                assert_eq!(parser.tool_call_id(0), None);
                output.append(parser.finish().unwrap());

                let output = output.coalesce();
                let calls = output.calls();
                assert_eq!(output.normal_text(), "before  after", "{whitespace:?}");
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].name.as_deref(), Some("get_weather"));
                assert_eq!(calls[0].arguments, r#"{"city":"Tokyo"}"#);
            }
        }
    }

    #[test]
    fn mistral_keeps_a_marker_without_a_tool_array_as_text() {
        for tokenizer in [
            Arc::new(TestTokenizer::new()),
            Arc::new(TestTokenizer::new().with_special_token("[TOOL_CALLS]", 256)),
        ] {
            for tail in ["", "ordinary text"] {
                let mut parser =
                    MistralJsonArrayToolParser::create(&test_tools(), tokenizer.clone()).unwrap();
                let chunks = ["before [TOOL_CALLS]", "\n  ", tail];
                let mut output = ToolParserOutput::default();
                for chunk in decode_chunks(tokenizer.as_ref(), &chunks) {
                    parser.parse_into(chunk, &mut output).unwrap();
                }
                output.append(parser.finish().unwrap());

                assert_eq!(output.normal_text(), chunks.concat());
                assert!(output.calls().is_empty());
            }
        }
    }

    #[test]
    fn mistral_parse_complete_extracts_raw_json_arguments() {
        let mut parser = MistralJsonArrayToolParser::new(&test_tools());
        let arguments = r#"{ "location": "Tokyo", "days": "3" }"#;
        let output = parser
            .parse_complete(&format!(
                "Let me check.\n{}",
                build_tool_calls(&[build_tool_call("get_weather", arguments)])
            ))
            .unwrap();

        assert_eq!(output.normal_text(), "Let me check.\n");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].tool_index, 0);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[0].arguments, arguments);
    }

    #[test]
    fn mistral_parse_complete_extracts_pretty_multiple_tool_calls() {
        let mut parser = MistralJsonArrayToolParser::new(&test_tools());
        let output = parser
            .parse_complete(
                r#"I'll help.
[TOOL_CALLS] [
    {"name": "get_weather", "arguments": {"city": "Tokyo", "units": "celsius"}}
    ,
    {"name": "add", "arguments": {"x": 1, "y": 2}}
]"#,
            )
            .unwrap();

        expect![[r#"
            ToolParserOutput {
                events: [
                    Text(
                        "I'll help.\n",
                    ),
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 0,
                            name: Some(
                                "get_weather",
                            ),
                            arguments: "{\"city\": \"Tokyo\", \"units\": \"celsius\"}",
                        },
                    ),
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 1,
                            name: Some(
                                "add",
                            ),
                            arguments: "{\"x\": 1, \"y\": 2}",
                        },
                    ),
                ],
            }
        "#]]
        .assert_debug_eq(&output);
    }

    #[test]
    fn mistral_does_not_validate_or_normalize_arguments() {
        let mut parser = MistralJsonArrayToolParser::new(&test_tools());
        let arguments = r#"{"location":"Tokyo",}"#;
        let output = parser
            .parse_complete(&build_tool_calls(&[build_tool_call(
                "get_weather",
                arguments,
            )]))
            .unwrap();

        assert_eq!(output.calls()[0].arguments, arguments);
    }

    #[test]
    fn mistral_streaming_emits_argument_deltas() {
        let mut parser = MistralJsonArrayToolParser::new(&test_tools());
        let chunks = [
            "preface [TOOL",
            "_CALLS] [{\"name\":\"get_weather\",\"arguments\":",
            "{\"location\":",
            "\"Beijing\"",
            "}",
            "}] suffix",
        ];

        let mut output = ToolParserOutput::default();
        let mut observed_arguments = Vec::new();
        for chunk in chunks {
            let next = parser.parse_chunk(chunk).unwrap();
            observed_arguments.extend(
                next.calls()
                    .iter()
                    .filter(|call| call.name.is_none())
                    .map(|call| call.arguments.clone()),
            );
            output.append(next);
        }
        output.append(parser.finish().unwrap());

        assert_eq!(observed_arguments, ["{\"location\":", "\"Beijing\"", "}"]);
        assert_eq!(output.normal_text(), "preface  suffix");
        assert_eq!(
            output.coalesce().calls()[0].arguments,
            r#"{"location":"Beijing"}"#
        );
    }

    #[test]
    fn mistral_streaming_handles_split_markers() {
        let input = format!(
            "hello {}",
            build_tool_calls(&[build_tool_call("get_weather", r#"{"location":"Tokyo"}"#)])
        );
        let chunks = split_by_chars(&input, 5);
        let mut parser = MistralJsonArrayToolParser::new(&test_tools());

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.normal_text(), "hello ");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].arguments, r#"{"location":"Tokyo"}"#);
    }

    #[test]
    fn mistral_keeps_array_bracket_literal_inside_json_string() {
        let mut parser = MistralJsonArrayToolParser::new(&test_tools());
        let arguments = r#"{"text":"Array notation: arr[0] = value[1]"}"#;
        let output = parser
            .parse_complete(&build_tool_calls(&[build_tool_call("echo", arguments)]))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].arguments, arguments);
    }

    #[test]
    fn mistral_finish_fails_incomplete_tool_call() {
        let mut parser = MistralJsonArrayToolParser::new(&test_tools());
        parser
            .parse_chunk(r#"[TOOL_CALLS] [{"name":"get_weather","arguments":{"location""#)
            .unwrap();

        let error = parser.finish().unwrap_err();

        expect!["incomplete Mistral tool call"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn mistral_malformed_field_order_fails_fast() {
        let mut parser = MistralJsonArrayToolParser::new(&test_tools());
        let error = parser
            .parse_chunk(r#"[TOOL_CALLS] [{"arguments":{},"name":"get_weather"}]"#)
            .unwrap_err();

        expect![[r#"
            tool parser parsing failed: near "{\"arguments\":{},\"name\":\"get_weather\"}]": invalid Mistral
            expected `name`"#]]
        .assert_eq(&error.to_report_string());
    }
}
