// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::DecodedText;
use winnow::ascii::{digit1, multispace0 as ws0};
use winnow::combinator::{alt, eof, opt, seq};
use winnow::prelude::*;
use winnow::stream::Partial;
use winnow::token::{literal, rest, take_until, take_while};

use super::utils::{JsonObjectScanState, parse_buffered_event, safe_text_len, take_json_object};
use super::{
    Result, ToolCallDelta, ToolParser, ToolParserContext, ToolParserError, ToolParserOutput,
};
use crate::tool::{StructuralTagBuilder, Tool};

const TOOL_CALLS_START: &str = "<|tool_calls_section_begin|>";
const TOOL_CALLS_END: &str = "<|tool_calls_section_end|>";
const TOOL_CALL_START: &str = "<|tool_call_begin|>";
const TOOL_CALL_END: &str = "<|tool_call_end|>";
const TOOL_CALL_ARGUMENT_START: &str = "<|tool_call_argument_begin|>";

type KimiK2Input<'i> = Partial<&'i str>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum KimiK2Mode {
    Text,
    ToolBlock,
    Header,
    Arguments { json_scan: JsonObjectScanState },
    Done,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum KimiK2Event {
    Text {
        len: usize,
    },
    ToolCallsStart,
    ToolCallStart,
    ToolCallHeader {
        tool_call_id: String,
        function_name: String,
    },
    Arguments {
        len: usize,
    },
    ToolCallEnd,
    ToolCallsEnd,
    IgnoredRest,
}

/// Tool parser for Kimi K2 token-delimited tool calls.
///
/// Example tool call content:
///
/// ```text
/// <|tool_calls_section_begin|>
/// <|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{"location":"NYC"}<|tool_call_end|>
/// <|tool_calls_section_end|>
/// ```
///
/// Arguments are already OpenAI-style JSON text, so they are streamed as raw
/// argument deltas without schema conversion or JSON normalization.
pub struct KimiK2ToolParser {
    buffer: DecodedText,
    mode: KimiK2Mode,
    active_tool_index: Option<usize>,
    /// Model-generated tool-call IDs indexed by parser-local sequential
    /// `tool_index` (`0, 1, ...`).
    call_ids: Vec<String>,
}

impl KimiK2ToolParser {
    /// Create a Kimi K2 tool parser.
    fn new(_tools: &[Tool]) -> Self {
        Self {
            buffer: DecodedText::default(),
            mode: KimiK2Mode::Text,
            active_tool_index: None,
            call_ids: Vec::new(),
        }
    }

    /// Apply one parsed Kimi K2 event to parser state and output.
    fn apply_event(&mut self, event: KimiK2Event, output: &mut ToolParserOutput) -> Result<()> {
        match event {
            KimiK2Event::Text { len: consumed_len } => {
                output.push_text_prefix(&self.buffer, consumed_len);
            }
            KimiK2Event::ToolCallsStart => self.mode = KimiK2Mode::ToolBlock,
            KimiK2Event::ToolCallStart => self.mode = KimiK2Mode::Header,
            KimiK2Event::ToolCallHeader {
                tool_call_id,
                function_name,
            } => {
                let tool_index = self.call_ids.len();
                self.active_tool_index = Some(tool_index);
                self.mode = KimiK2Mode::Arguments {
                    json_scan: JsonObjectScanState::default(),
                };
                self.call_ids.push(tool_call_id);
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: Some(function_name),
                    arguments: String::new(),
                });
            }
            KimiK2Event::Arguments { len: consumed_len } => {
                let Some(tool_index) = self.active_tool_index else {
                    return Err(parsing_failed!(
                        "Kimi K2 arguments without an active tool call"
                    ));
                };
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: None,
                    arguments: self.buffer.text[..consumed_len].to_string(),
                });
            }
            KimiK2Event::ToolCallEnd => {
                self.active_tool_index = None;
                self.mode = KimiK2Mode::ToolBlock;
            }
            KimiK2Event::ToolCallsEnd => {
                self.active_tool_index = None;
                self.mode = KimiK2Mode::Done;
            }
            KimiK2Event::IgnoredRest => {}
        }
        Ok(())
    }

    fn reset(&mut self) -> DecodedText {
        self.mode = KimiK2Mode::Text;
        self.active_tool_index = None;
        self.call_ids.clear();
        std::mem::take(&mut self.buffer)
    }

    pub fn create(ctx: ToolParserContext<'_>) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self::new(ctx.tools)))
    }
}

impl ToolParser for KimiK2ToolParser {
    fn preserve_special_tokens(&self) -> bool {
        true
    }

    fn structural_tag_builder(&self) -> Option<&dyn StructuralTagBuilder> {
        Some(xgrammar_structural_tag::Model::Kimi.builder())
    }

    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        self.call_ids.get(tool_index).map(String::as_str)
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.append(chunk);

        while let Some((event, consumed_len)) = parse_buffered_event(&self.buffer.text, |input| {
            parse_next_kimi_k2_event(input, &mut self.mode)
        })? {
            self.apply_event(event, output)?;
            self.buffer.discard_prefix(consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        match &self.mode {
            KimiK2Mode::Text => output.push_text(self.buffer.take()),
            KimiK2Mode::ToolBlock | KimiK2Mode::Done => {}
            KimiK2Mode::Header | KimiK2Mode::Arguments { .. } => {
                return Err(ToolParserError::IncompleteToolCall { parser: "Kimi K2" });
            }
        }
        let _ = self.reset();
        Ok(output)
    }

    fn reset(&mut self) -> DecodedText {
        KimiK2ToolParser::reset(self)
    }
}

/// Parse a Kimi K2 event for the current parser mode.
fn parse_next_kimi_k2_event(
    input: &mut KimiK2Input<'_>,
    mode: &mut KimiK2Mode,
) -> ModalResult<KimiK2Event> {
    match mode {
        KimiK2Mode::Text => parse_text_event(input),
        KimiK2Mode::ToolBlock => parse_tool_block_event(input),
        KimiK2Mode::Header => tool_call_header_event(input),
        KimiK2Mode::Arguments { json_scan } => parse_arguments_event(input, json_scan),
        KimiK2Mode::Done => ignored_rest_event(input),
    }
}

/// Parse a text-mode Kimi K2 event.
fn parse_text_event(input: &mut KimiK2Input<'_>) -> ModalResult<KimiK2Event> {
    alt((tool_calls_start_event, safe_text_event)).parse_next(input)
}

/// Parse one event inside the Kimi K2 tool-calls section.
fn parse_tool_block_event(input: &mut KimiK2Input<'_>) -> ModalResult<KimiK2Event> {
    alt((tool_calls_end_event, tool_call_start_event)).parse_next(input)
}

/// Parse one event inside a Kimi K2 tool-call arguments payload.
fn parse_arguments_event(
    input: &mut KimiK2Input<'_>,
    json_scan: &mut JsonObjectScanState,
) -> ModalResult<KimiK2Event> {
    if json_scan.complete() {
        tool_call_end_event(input)
    } else {
        argument_delta_event(input, json_scan)
    }
}

/// Parse a Kimi K2 tool-calls section start marker.
fn tool_calls_start_event(input: &mut KimiK2Input<'_>) -> ModalResult<KimiK2Event> {
    literal(TOOL_CALLS_START).value(KimiK2Event::ToolCallsStart).parse_next(input)
}

/// Parse a Kimi K2 tool-calls section end marker.
fn tool_calls_end_event(input: &mut KimiK2Input<'_>) -> ModalResult<KimiK2Event> {
    (ws0, literal(TOOL_CALLS_END))
        .value(KimiK2Event::ToolCallsEnd)
        .parse_next(input)
}

/// Parse a Kimi K2 tool-call start marker.
fn tool_call_start_event(input: &mut KimiK2Input<'_>) -> ModalResult<KimiK2Event> {
    (ws0, literal(TOOL_CALL_START))
        .value(KimiK2Event::ToolCallStart)
        .parse_next(input)
}

/// Parse a Kimi K2 tool-call end marker.
fn tool_call_end_event(input: &mut KimiK2Input<'_>) -> ModalResult<KimiK2Event> {
    literal(TOOL_CALL_END).value(KimiK2Event::ToolCallEnd).parse_next(input)
}

/// Parse a Kimi K2 tool-call header before the argument marker.
fn tool_call_header_event(input: &mut KimiK2Input<'_>) -> ModalResult<KimiK2Event> {
    let (raw_header, _) = (
        take_until(1.., TOOL_CALL_ARGUMENT_START),
        literal(TOOL_CALL_ARGUMENT_START),
    )
        .parse_next(input)?;

    let tool_call_id = raw_header.trim().to_string();
    let mut header_input = raw_header;
    let (function_name, _, _) = (tool_header, ws0, eof).parse_next(&mut header_input)?;

    Ok(KimiK2Event::ToolCallHeader {
        tool_call_id,
        function_name: function_name.to_string(),
    })
}

/// Parse a Kimi K2 raw JSON arguments delta.
fn argument_delta_event(
    input: &mut KimiK2Input<'_>,
    json_scan: &mut JsonObjectScanState,
) -> ModalResult<KimiK2Event> {
    take_json_object(input, json_scan).map(|len| KimiK2Event::Arguments { len })
}

/// Parse a safe text run before the next Kimi K2 tool-calls section.
fn safe_text_event(input: &mut KimiK2Input<'_>) -> ModalResult<KimiK2Event> {
    safe_text_len(input, TOOL_CALLS_START).map(|len| KimiK2Event::Text { len })
}

/// Parse ignored rest after the Kimi K2 tool-calls section ends.
fn ignored_rest_event(input: &mut KimiK2Input<'_>) -> ModalResult<KimiK2Event> {
    rest.value(KimiK2Event::IgnoredRest).parse_next(input)
}

/// Parse a Kimi K2 tool-call header, `functions.{name}:{index}`, returning
/// the function name. Only the `functions.` prefix is stripped, so a dotted
/// tool name stays whole.
fn tool_header<'i>(input: &mut &'i str) -> ModalResult<&'i str> {
    let (function_name,) = seq!(
        _: ws0,
        _: opt(literal("functions.")),
        tool_name,
        _: literal(":"),
        _: digit1,
    )
    .parse_next(input)?;

    Ok(function_name)
}

/// Parse a Kimi K2 tool name.
fn tool_name<'i>(input: &mut &'i str) -> ModalResult<&'i str> {
    take_while(1.., |ch: char| {
        !ch.is_whitespace() && ch != '<' && ch != ':'
    })
    .parse_next(input)
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use thiserror_ext::AsReport;

    use super::{
        KimiK2ToolParser, TOOL_CALL_ARGUMENT_START, TOOL_CALL_END, TOOL_CALL_START, TOOL_CALLS_END,
        TOOL_CALLS_START, ToolParser, tool_header,
    };
    use crate::tool::test_utils::{collect_stream, split_by_chars, test_tools};
    use crate::tool::{ToolParserOutput, ToolParserTestExt as _};

    fn build_tool_call(function_name: &str, index: usize, arguments: &str) -> String {
        format!(
            "{TOOL_CALL_START}functions.{function_name}:{index}{TOOL_CALL_ARGUMENT_START}{arguments}{TOOL_CALL_END}"
        )
    }

    fn build_tool_section(tool_calls: &[String]) -> String {
        format!("{TOOL_CALLS_START}{}{TOOL_CALLS_END}", tool_calls.join(""))
    }

    #[test]
    fn kimi_k2_parse_complete_without_tool_call_keeps_text() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let output = parser.parse_complete("Hello, world!").unwrap();

        assert_eq!(output.normal_text(), "Hello, world!");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn kimi_k2_parse_complete_extracts_raw_json_arguments() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let arguments = r#"{ "location": "NYC", "days": "3" }"#;
        let output = parser
            .parse_complete(&format!(
                "Checking. {} trailing text",
                build_tool_section(&[build_tool_call("get_weather", 0, arguments)])
            ))
            .unwrap();

        assert_eq!(output.normal_text(), "Checking. ");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].tool_index, 0);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[0].arguments, arguments);
    }

    #[test]
    fn kimi_k2_does_not_validate_or_normalize_arguments() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let arguments = r#"{"location":"NYC",}"#;
        let output = parser
            .parse_complete(&build_tool_section(&[build_tool_call(
                "get_weather",
                0,
                arguments,
            )]))
            .unwrap();

        assert_eq!(output.calls()[0].arguments, arguments);
    }

    #[test]
    fn kimi_k2_streaming_emits_argument_deltas() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let chunks = [
            TOOL_CALLS_START,
            TOOL_CALL_START,
            "functions.get_weather:0",
            TOOL_CALL_ARGUMENT_START,
            "{\"location\":",
            "\"Paris\"",
            "}",
            TOOL_CALL_END,
            TOOL_CALLS_END,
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

        assert_eq!(observed_arguments, ["{\"location\":", "\"Paris\"", "}"]);
        let output = output.coalesce();
        assert_eq!(output.calls()[0].arguments, r#"{"location":"Paris"}"#);
    }

    #[test]
    fn kimi_k2_streaming_holds_back_split_markers() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let chunks = [
            "hello <|tool_calls",
            "_section_begin|>",
            TOOL_CALL_START,
            "functions.get_weather:0",
            TOOL_CALL_ARGUMENT_START,
            r#"{"location":"NYC"}"#,
            "<|tool_call",
            "_end|>",
            TOOL_CALLS_END,
        ];

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.normal_text(), "hello ");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].arguments, r#"{"location":"NYC"}"#);
    }

    #[test]
    fn kimi_k2_keeps_end_marker_literal_inside_json_string() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let arguments = format!(r#"{{"text":"literal {TOOL_CALL_END} inside"}}"#);
        let input = build_tool_section(&[build_tool_call("echo", 0, &arguments)]);

        let output = parser.parse_complete(&input).unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].arguments, arguments);
    }

    #[test]
    fn kimi_k2_streaming_keeps_split_end_marker_literal_inside_json_string() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let chunks = [
            TOOL_CALLS_START,
            TOOL_CALL_START,
            "functions.echo:0",
            TOOL_CALL_ARGUMENT_START,
            r#"{"text":"literal <|tool"#,
            r#"_call_end|> inside"}"#,
            TOOL_CALL_END,
            TOOL_CALLS_END,
        ];

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            output.calls()[0].arguments,
            r#"{"text":"literal <|tool_call_end|> inside"}"#
        );
    }

    #[test]
    fn kimi_k2_streaming_extracts_multiple_tool_calls() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let input = build_tool_section(&[
            build_tool_call("get_weather", 0, r#"{"location":"Shanghai"}"#),
            build_tool_call("add", 1, r#"{"x":1,"y":2}"#),
        ]);

        let chunks = split_by_chars(&input, 7);
        let output = collect_stream(&mut parser, &chunks);

        expect![[r#"
            ToolParserOutput {
                events: [
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 0,
                            name: Some(
                                "get_weather",
                            ),
                            arguments: "{\"location\":\"Shanghai\"}",
                        },
                    ),
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 1,
                            name: Some(
                                "add",
                            ),
                            arguments: "{\"x\":1,\"y\":2}",
                        },
                    ),
                ],
            }
        "#]]
        .assert_debug_eq(&output);
    }

    #[test]
    fn kimi_k2_preserves_model_generated_tool_call_ids() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let input = build_tool_section(&[
            build_tool_call("get_weather", 0, r#"{"location":"Shanghai"}"#),
            build_tool_call("add", 1, r#"{"x":1,"y":2}"#),
        ]);

        for chunk in split_by_chars(&input, 7) {
            parser.parse_chunk(chunk).unwrap();
        }

        // IDs are available after parsing but before finish(), which calls reset().
        assert_eq!(parser.tool_call_id(0), Some("functions.get_weather:0"));
        assert_eq!(parser.tool_call_id(1), Some("functions.add:1"));
        parser.finish().unwrap();
        assert_eq!(parser.tool_call_id(0), None);
    }

    #[test]
    fn kimi_k2_keeps_dotted_tool_names() {
        let input =
            build_tool_section(&[build_tool_call("get-weather.v2", 0, r#"{"city":"Paris"}"#)]);

        for chunk_size in [input.len(), 3] {
            let mut parser = KimiK2ToolParser::new(&test_tools());
            let mut output = ToolParserOutput::default();
            for chunk in split_by_chars(&input, chunk_size) {
                output.append(parser.parse_chunk(chunk).unwrap());
            }
            assert_eq!(parser.tool_call_id(0), Some("functions.get-weather.v2:0"));
            output.append(parser.finish().unwrap());

            let output = output.coalesce();
            assert_eq!(output.calls()[0].name.as_deref(), Some("get-weather.v2"));
            assert_eq!(output.calls()[0].arguments, r#"{"city":"Paris"}"#);
        }
    }

    #[test]
    fn kimi_k2_accepts_non_functions_header_prefix() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let input = format!(
            "{TOOL_CALLS_START}{TOOL_CALL_START}api.tools.search:42{TOOL_CALL_ARGUMENT_START}{{}}{TOOL_CALL_END}{TOOL_CALLS_END}"
        );

        let output = parser.parse_chunk(&input).unwrap().coalesce();

        assert_eq!(output.calls()[0].tool_index, 0);
        assert_eq!(parser.tool_call_id(0), Some("api.tools.search:42"));
        assert_eq!(parser.tool_call_id(42), None);
        assert_eq!(output.calls()[0].name.as_deref(), Some("api.tools.search"));
        assert_eq!(output.calls()[0].arguments, "{}");
    }

    #[test]
    fn kimi_k2_assigns_sequential_tool_indices_for_duplicate_and_nonzero_suffixes() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let input = format!(
            "{TOOL_CALLS_START}\
             {TOOL_CALL_START}functions.get_weather:2{TOOL_CALL_ARGUMENT_START}{{\"location\":\"NYC\"}}{TOOL_CALL_END}\
             {TOOL_CALL_START}functions.get_time:2{TOOL_CALL_ARGUMENT_START}{{\"tz\":\"UTC\"}}{TOOL_CALL_END}\
             {TOOL_CALL_START}functions.search:999999999999999999999999{TOOL_CALL_ARGUMENT_START}{{\"q\":\"vllm\"}}{TOOL_CALL_END}\
             {TOOL_CALLS_END}"
        );

        let mut output = ToolParserOutput::default();
        for chunk in split_by_chars(&input, 9) {
            output.append(parser.parse_chunk(chunk).unwrap());
        }
        assert_eq!(parser.tool_call_id(0), Some("functions.get_weather:2"));
        assert_eq!(parser.tool_call_id(1), Some("functions.get_time:2"));
        assert_eq!(
            parser.tool_call_id(2),
            Some("functions.search:999999999999999999999999")
        );
        output.append(parser.finish().unwrap());

        expect![[r#"
            ToolParserOutput {
                events: [
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 0,
                            name: Some(
                                "get_weather",
                            ),
                            arguments: "{\"location\":\"NYC\"}",
                        },
                    ),
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 1,
                            name: Some(
                                "get_time",
                            ),
                            arguments: "{\"tz\":\"UTC\"}",
                        },
                    ),
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 2,
                            name: Some(
                                "search",
                            ),
                            arguments: "{\"q\":\"vllm\"}",
                        },
                    ),
                ],
            }
        "#]]
        .assert_debug_eq(&output.coalesce());
    }

    #[test]
    fn kimi_k2_tool_header_strips_only_the_functions_prefix() {
        let mut input = "functions.functions.search:0";
        let function_name = tool_header(&mut input).unwrap();

        assert_eq!(function_name, "functions.search");
    }

    #[test]
    fn kimi_k2_finish_fails_incomplete_tool_call() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        parser
            .parse_chunk(&format!(
                "{TOOL_CALLS_START}{TOOL_CALL_START}functions.get_weather:0{TOOL_CALL_ARGUMENT_START}{{\"location\""
            ))
            .unwrap();

        let error = parser.finish().unwrap_err();

        expect!["incomplete Kimi K2 tool call"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn kimi_k2_malformed_header_fails_fast() {
        let mut parser = KimiK2ToolParser::new(&test_tools());
        let input =
            format!("{TOOL_CALLS_START}{TOOL_CALL_START}get_weather{TOOL_CALL_ARGUMENT_START}{{}}");

        let error = parser.parse_chunk(&input).unwrap_err();

        expect![[
            r#"tool parser parsing failed: near "get_weather<|tool_call_argument_begin|>{}": "#
        ]]
        .assert_eq(&error.to_report_string());
    }
}
