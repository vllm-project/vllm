// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use rand::distr::{Alphanumeric, SampleString as _};
use serde_json::{Value, json};
use vllm_tokenizer::{DecodedText, Tokenizer};
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, opt, seq};
use winnow::error::{ErrMode, ModalResult};
use winnow::prelude::*;
use winnow::stream::Stream;
use winnow::token::literal;
use xgrammar_structural_tag::NormalizedToolChoice;
use xgrammar_structural_tag::format::{
    Format, TagFormat, TokenBoundary, TokenFormat, TokenTriggeredTagsFormat, TokenValue,
    TriggeredTagsFormat,
};
use xgrammar_structural_tag::tool::{
    BuilderToolChoice, FunctionDefinition, FunctionToolParam, function_parameters,
};

use super::{
    JsonToolCallConfig, JsonToolCallEvent, JsonToolCallWhitespace, JsonToolInput,
    argument_delta_event, json_key, tool_call_header_event,
};
use crate::output_grammar::{self, OutputGrammarContext};
use crate::tool::utils::{
    Attributed, AttributedExt, JsonObjectScanState, Marker, MarkerLike, MarkerStream, MarkerToken,
    Scan, incomplete, json_str, parse_buffered_event, parse_buffered_event_attributed,
    scan_markers,
};
use crate::tool::{
    Result, ToolCallDelta, ToolParser, ToolParserContext, ToolParserError, ToolParserOutput,
};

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

#[derive(Debug, Clone, PartialEq, Eq)]
enum Mode {
    Text,
    Header,
    Arguments { json_scan: JsonObjectScanState },
}

/// Tool parser for pre-v11 Mistral JSON-array tool calls.
///
/// Example tool call content:
///
/// ```text
/// [TOOL_CALLS] [{"name": "get_weather", "arguments": {"location":"Tokyo"}}]
/// ```
///
/// When `[TOOL_CALLS]` is in the active tokenizer, it is matched by token ID
/// rather than by text spelling alone, and special tokens are preserved when
/// the tokenizer flags it as special. Arguments are already OpenAI-style JSON
/// text, so they are streamed as raw argument deltas without schema conversion
/// or JSON normalization.
///
/// The chat template renders each history call's ID and accepts only 9
/// alphanumeric characters, so every call gets such an ID here, like Python's
/// `MistralToolCall.generate_random_id`; the model's own `"id"` member arrives
/// after the arguments, too late for the call's first delta.
pub(crate) struct MistralJsonArrayToolParser {
    tool_calls: Marker,
    tool_calls_token_id: Option<u32>,
    preserve_special_tokens: bool,
    buffer: DecodedText,
    mode: Mode,
    active_tool_index: Option<usize>,
    emitted_tool_count: usize,
    /// The ID of each call so far, by tool index.
    call_ids: Vec<String>,
}

impl MistralJsonArrayToolParser {
    /// Create a pre-v11 Mistral parser configured from `tokenizer`.
    fn with_tokenizer(tokenizer: &dyn Tokenizer) -> Self {
        let tool_calls_token_id = tokenizer.token_to_id(TOOL_CALLS);
        let preserve_special_tokens =
            tool_calls_token_id.is_some_and(|id| tokenizer.is_special_id(id));
        let tool_calls = match tool_calls_token_id {
            Some(id) => Marker::token(&MarkerToken {
                text: TOOL_CALLS.to_string(),
                id,
            }),
            None => Marker::text(TOOL_CALLS),
        };
        Self {
            tool_calls,
            tool_calls_token_id,
            preserve_special_tokens,
            buffer: DecodedText::default(),
            mode: Mode::Text,
            active_tool_index: None,
            emitted_tool_count: 0,
            call_ids: Vec::new(),
        }
    }

    pub(crate) fn create(ctx: ToolParserContext<'_>) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self::with_tokenizer(ctx.tokenizer.as_ref())))
    }

    /// Apply one parsed event to parser state and output.
    fn apply_event(
        &mut self,
        event: JsonToolCallEvent,
        output: &mut ToolParserOutput,
    ) -> Result<()> {
        match event {
            JsonToolCallEvent::Text { len } => output.push_text(&self.buffer.text[..len]),
            JsonToolCallEvent::ToolCallStart => self.mode = Mode::Header,
            JsonToolCallEvent::ToolCallHeader { function_name } => {
                let tool_index = self.emitted_tool_count;
                self.emitted_tool_count += 1;
                self.active_tool_index = Some(tool_index);
                self.call_ids.push(Alphanumeric.sample_string(&mut rand::rng(), 9));
                self.mode = Mode::Arguments {
                    json_scan: JsonObjectScanState::default(),
                };
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: Some(function_name),
                    arguments: String::new(),
                });
            }
            JsonToolCallEvent::Arguments { len } => {
                let Some(tool_index) = self.active_tool_index else {
                    return Err(parsing_failed!(
                        "Mistral arguments without an active tool call"
                    ));
                };
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: None,
                    arguments: self.buffer.text[..len].to_string(),
                });
            }
            JsonToolCallEvent::ToolCallDelimiter => {
                self.active_tool_index = None;
                self.mode = Mode::Header;
            }
            JsonToolCallEvent::ToolCallEnd => {
                self.active_tool_index = None;
                self.mode = Mode::Text;
            }
        }
        Ok(())
    }
}

impl ToolParser for MistralJsonArrayToolParser {
    fn preserve_special_tokens(&self) -> bool {
        self.preserve_special_tokens
    }

    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        self.call_ids.get(tool_index).map(String::as_str)
    }

    fn build_call_format(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<Format>> {
        let Some(NormalizedToolChoice {
            function_tools,
            choice,
            ..
        }) = output_grammar::normalize_tool_choice(ctx)?
        else {
            return Ok(None);
        };
        if function_tools.is_empty() {
            return Ok(None);
        }

        let single_call = choice == BuilderToolChoice::Forced || !ctx.parallel_tool_calls;
        let payload = Format::sequence(vec![
            Format::regex(r"[ \t\n\r]*"),
            pre_v11_array_format(&function_tools, single_call),
        ]);

        let format = match choice {
            BuilderToolChoice::Auto => match self.tool_calls_token_id {
                Some(id) => Format::TokenTriggeredTags(TokenTriggeredTagsFormat {
                    trigger_tokens: vec![TokenValue::Id(id.into())],
                    tags: vec![TagFormat::new(
                        TokenBoundary::new(i64::from(id)),
                        payload,
                        "",
                    )],
                    exclude_tokens: vec![],
                    at_least_one: false,
                    stop_after_first: true,
                }),
                None => Format::TriggeredTags(
                    TriggeredTagsFormat::new(
                        &[TOOL_CALLS],
                        vec![TagFormat::new(TOOL_CALLS, payload, "")],
                    )
                    .with_stop_after_first(true),
                ),
            },
            BuilderToolChoice::Required | BuilderToolChoice::Forced => {
                let marker = match self.tool_calls_token_id {
                    Some(id) => Format::Token(TokenFormat {
                        token: TokenValue::Id(id.into()),
                    }),
                    None => Format::const_string(TOOL_CALLS),
                };
                Format::sequence(vec![marker, payload])
            }
        };

        Ok(Some(format))
    }
    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.append(chunk);

        while let Some((event, consumed_len)) = match &mut self.mode {
            Mode::Text => {
                parse_buffered_event_attributed(&self.buffer, &self.tool_calls, parse_text_event)
            }
            Mode::Header => parse_buffered_event(&self.buffer.text, |input| {
                tool_call_header_event(input, MISTRAL_CONFIG)
            }),
            Mode::Arguments { json_scan } => parse_buffered_event(&self.buffer.text, |input| {
                parse_arguments_event(input, json_scan)
            }),
        }? {
            self.apply_event(event, output)?;
            let _ = self.buffer.drain_prefix(consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        match self.mode {
            Mode::Text => output.push_text(&self.buffer.text),
            Mode::Header | Mode::Arguments { .. } => {
                return Err(ToolParserError::IncompleteToolCall { parser: "Mistral" });
            }
        }
        let _ = self.reset();
        Ok(output)
    }

    fn reset(&mut self) -> String {
        self.mode = Mode::Text;
        self.active_tool_index = None;
        self.emitted_tool_count = 0;
        self.call_ids.clear();
        self.buffer.take().text
    }
}

/// Build the JSON-array tool-call grammar for pre-v11 Mistral.
fn pre_v11_array_format(tools: &[FunctionToolParam], single_call: bool) -> Format {
    let mut call_formats: Vec<Format> = tools.iter().map(pre_v11_call_format).collect();
    let any_call = if call_formats.len() == 1 {
        call_formats.pop().expect("one tool")
    } else {
        Format::or(call_formats)
    };
    let items = if single_call {
        any_call
    } else {
        Format::sequence(vec![
            any_call.clone(),
            Format::star(Format::sequence(vec![
                Format::regex(r",[ \t\n\r]*"),
                any_call,
            ])),
        ])
    };
    Format::tag("[", items, "]")
}

/// Build the grammar of one pre-v11 JSON call object `{"name": "...", "arguments": <schema>}`.
fn pre_v11_call_format(tool: &FunctionToolParam) -> Format {
    let encoded_name = serde_json::to_string(&tool.function.name).expect("valid JSON string");
    Format::tag(
        format!(r#"{{"name": {encoded_name}, "arguments": "#),
        Format::json_schema(tool_arguments_schema(&tool.function)),
        "}",
    )
}

/// Return the JSON schema constraining a pre-v11 Mistral tool's arguments.
fn tool_arguments_schema(function: &FunctionDefinition) -> Value {
    if function.strict == Some(false) {
        json!({ "type": "object" })
    } else {
        function_parameters(function)
    }
}

/// Parse a text-mode event up to or across a `[TOOL_CALLS]` marker.
fn parse_text_event(input: &mut Attributed<'_, Marker>) -> ModalResult<JsonToolCallEvent> {
    let start = input.offset();
    let marker = input.markers();
    let end = match scan_markers(input, &[marker], start)? {
        Scan::Found { at, .. } if at == start => return parse_after_marker(input, marker),
        Scan::Found { at, .. } | Scan::Pending(at) | Scan::Clear(at) => at,
    };
    let len = end - start;
    if len == 0 {
        return incomplete();
    }
    input.next_slice(len);
    Ok(JsonToolCallEvent::Text { len })
}

/// Parse one or more consecutive `[TOOL_CALLS]` markers and start a tool-call
/// array only when `[` is followed by `{`.
fn parse_after_marker(
    input: &mut Attributed<'_, Marker>,
    marker: &Marker,
) -> ModalResult<JsonToolCallEvent> {
    let start = input.offset();
    input.next_slice(marker.as_str().len());

    loop {
        skip_ascii_ws(input);
        if input.remaining().is_empty() {
            return incomplete();
        }
        match marker.as_marker().parse_next(input) {
            Ok(_) => continue,
            Err(ErrMode::Incomplete(_)) => return incomplete(),
            Err(ErrMode::Backtrack(_)) => break,
            Err(err @ ErrMode::Cut(_)) => return Err(err),
        }
    }

    let marker_run_checkpoint = input.checkpoint();
    let marker_run_len = input.offset() - start;
    if input.remaining().as_bytes()[0] == b'[' {
        input.next_slice(1);
        skip_ascii_ws(input);
        if input.remaining().is_empty() {
            return incomplete();
        }
        if input.remaining().as_bytes()[0] == b'{' {
            return Ok(JsonToolCallEvent::ToolCallStart);
        }
        input.reset(&marker_run_checkpoint);
    }

    Ok(JsonToolCallEvent::Text {
        len: marker_run_len,
    })
}

/// Consume leading ASCII whitespace without reporting `Incomplete` at EOF.
fn skip_ascii_ws(input: &mut Attributed<'_, Marker>) {
    let rem = input.remaining();
    let ws_len = rem.len() - rem.trim_start_matches(|c: char| c.is_ascii_whitespace()).len();
    if ws_len > 0 {
        input.next_slice(ws_len);
    }
}

/// Parse one event inside a pre-v11 Mistral arguments payload or its close.
fn parse_arguments_event(
    input: &mut JsonToolInput<'_>,
    json_scan: &mut JsonObjectScanState,
) -> ModalResult<JsonToolCallEvent> {
    if !json_scan.complete() {
        return argument_delta_event(input, json_scan);
    }
    ws0.parse_next(input)?;
    // Official pre-v11 chat templates append `"id"` after `"arguments"`;
    // callers assign a fresh 9-character response ID, matching Python.
    opt(seq!(
        _: literal(","),
        _: ws0,
        _: |input: &mut JsonToolInput<'_>| json_key(input, "id"),
        _: ws0,
        _: literal(":"),
        _: ws0,
        _: json_str,
        _: ws0,
    ))
    .parse_next(input)?;
    literal("}").parse_next(input)?;

    alt((
        (ws0, literal("]")).value(JsonToolCallEvent::ToolCallEnd),
        (ws0, literal(",")).value(JsonToolCallEvent::ToolCallDelimiter),
    ))
    .parse_next(input)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use expect_test::expect;
    use serde_json::json;
    use thiserror_ext::AsReport;
    use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks};
    use vllm_tokenizer::{DecodedText, Tokenizer};
    use xgrammar_structural_tag::ToolChoice;

    use super::{MistralJsonArrayToolParser, TOOL_CALLS};
    use crate::output_grammar::test_utils::outline;
    use crate::output_grammar::{OutputGrammarContext, ToolStrictLevel};
    use crate::tool::test_utils::{
        collect_attributed_stream, collect_stream, decode_ids, split_by_chars, test_tools,
    };
    use crate::tool::{
        Tool, ToolParser, ToolParserContext, ToolParserOutput, ToolParserTestExt as _,
    };

    fn create_parser(tokenizer: Arc<TestTokenizer>) -> Box<dyn ToolParser> {
        MistralJsonArrayToolParser::create(ToolParserContext {
            tools: &test_tools(),
            tokenizer,
        })
        .unwrap()
    }

    fn text_parser() -> MistralJsonArrayToolParser {
        MistralJsonArrayToolParser::with_tokenizer(&TestTokenizer::new())
    }

    fn special_tokenizer() -> Arc<TestTokenizer> {
        Arc::new(TestTokenizer::new().with_special_token(TOOL_CALLS, 256))
    }

    fn regular_tokenizer() -> Arc<TestTokenizer> {
        Arc::new(TestTokenizer::new().with_regular_token(TOOL_CALLS, 256))
    }

    fn build_tool_call(function_name: &str, arguments: &str) -> String {
        format!(r#"{{"name":"{function_name}","arguments":{arguments}}}"#)
    }

    fn build_tool_calls(tool_calls: &[String]) -> String {
        format!("[TOOL_CALLS] [{}]", tool_calls.join(","))
    }

    #[test]
    fn mistral_parse_complete_without_tool_call_keeps_text() {
        let mut parser = text_parser();
        let output = parser.parse_complete("Hello, world!").unwrap();

        assert_eq!(output.normal_text(), "Hello, world!");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn mistral_preserves_special_tokens_only_when_marker_is_special() {
        assert!(
            !MistralJsonArrayToolParser::with_tokenizer(&TestTokenizer::new())
                .preserve_special_tokens()
        );
        assert!(
            !MistralJsonArrayToolParser::with_tokenizer(regular_tokenizer().as_ref())
                .preserve_special_tokens()
        );
        assert!(
            MistralJsonArrayToolParser::with_tokenizer(special_tokenizer().as_ref())
                .preserve_special_tokens()
        );
    }

    /// The chat template accepts only 9 alphanumeric characters as a call ID,
    /// so every call gets such an ID, also one committed before a later call
    /// fails to parse.
    #[test]
    fn mistral_assigns_nine_character_call_ids() {
        for (completion, calls) in [
            (
                r#"[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Tokyo"}}, {"name": "add", "arguments": {"x": 1}}]"#,
                2,
            ),
            (
                r#"[TOOL_CALLS] [{"name": "get_weather", "arguments": {"city": "Tokyo"}}, {"arguments": {}}]"#,
                1,
            ),
        ] {
            let mut parser = text_parser();
            let mut output = ToolParserOutput::default();
            let result = parser.parse_into(DecodedText::unattributed(completion), &mut output);
            assert_eq!(result.is_err(), calls == 1, "{completion}");

            let ids: Vec<&str> =
                (0..calls).map(|index| parser.tool_call_id(index).unwrap()).collect();
            for id in &ids {
                assert_eq!(id.len(), 9, "{id:?}");
                assert!(id.chars().all(|c| c.is_ascii_alphanumeric()), "{id:?}");
            }
            assert!(ids.windows(2).all(|pair| pair[0] != pair[1]), "{ids:?}");
            assert_eq!(parser.tool_call_id(calls), None);
        }
    }

    #[test]
    fn mistral_parse_complete_extracts_raw_json_arguments() {
        let mut parser = text_parser();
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
        let mut parser = text_parser();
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
        let mut parser = text_parser();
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
        let mut parser = text_parser();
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
        let mut parser = text_parser();

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.normal_text(), "hello ");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].arguments, r#"{"location":"Tokyo"}"#);
    }

    #[test]
    fn mistral_keeps_array_bracket_literal_inside_json_string() {
        let mut parser = text_parser();
        let arguments = r#"{"text":"Array notation: arr[0] = value[1]"}"#;
        let output = parser
            .parse_complete(&build_tool_calls(&[build_tool_call("echo", arguments)]))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].arguments, arguments);
    }

    #[test]
    fn mistral_finish_fails_incomplete_tool_call() {
        let mut parser = text_parser();
        parser
            .parse_chunk(r#"[TOOL_CALLS] [{"name":"get_weather","arguments":{"location""#)
            .unwrap();

        let error = parser.finish().unwrap_err();

        expect!["incomplete Mistral tool call"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn mistral_malformed_field_order_fails_fast() {
        let mut parser = text_parser();
        let error = parser
            .parse_chunk(r#"[TOOL_CALLS] [{"arguments":{},"name":"get_weather"}]"#)
            .unwrap_err();

        expect![[r#"
            tool parser parsing failed: near "{\"arguments\":{},\"name\":\"get_weather\"}]": invalid Mistral
            expected `name`"#]]
        .assert_eq(&error.to_report_string());
    }

    #[test]
    fn mistral_accepts_marker_whitespace_and_split_trailing_id() {
        for tokenizer in [Arc::new(TestTokenizer::new()), special_tokenizer()] {
            for whitespace in ["", " ", "\n  "] {
                let mut parser = create_parser(tokenizer.clone());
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
                // The model's ID arrives too late for the call's first delta.
                assert_ne!(parser.tool_call_id(0), Some("a1b2c3d4e"));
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
    fn mistral_token_marker_rejects_ordinary_spelling() {
        let tokenizer = special_tokenizer();
        let mut parser = create_parser(tokenizer.clone());
        let text = r#"Example: [TOOL_CALLS] [{"name":"search","arguments":{"query":"x"}}]"#;
        let ids = tokenizer.encode_ordinary(text).unwrap();
        let mut output = ToolParserOutput::default();
        parser.parse_into(decode_ids(tokenizer.as_ref(), &ids), &mut output).unwrap();
        output.append(parser.finish().unwrap());

        assert_eq!(output.normal_text(), text);
        assert!(output.calls().is_empty());
    }

    #[test]
    fn mistral_handles_repeated_markers_bracketed_prose_and_empty_array() {
        let tokenizer = special_tokenizer();

        let input = r#"[TOOL_CALLS] [TOOL_CALLS] [{"name":"add","arguments":{"a":1}}]"#;
        for chunk_size in [1, 5, input.len()] {
            let mut parser = create_parser(tokenizer.clone());
            let chunks = split_by_chars(input, chunk_size);
            let output = collect_attributed_stream(parser.as_mut(), tokenizer.as_ref(), &chunks);
            assert_eq!(output.normal_text(), "", "chunk={chunk_size}");
            assert_eq!(output.calls().len(), 1, "chunk={chunk_size}");
            assert_eq!(output.calls()[0].name.as_deref(), Some("add"));
            assert_eq!(output.calls()[0].arguments, r#"{"a":1}"#);
        }

        for (input, expected_text) in [
            (
                r#"[TOOL_CALLS] [note] hello [TOOL_CALLS] [{"name":"add","arguments":{"a":1}}]"#,
                "[TOOL_CALLS] [note] hello ",
            ),
            (
                r#"[TOOL_CALLS] [] then [TOOL_CALLS] [{"name":"add","arguments":{"a":1}}]"#,
                "[TOOL_CALLS] [] then ",
            ),
            (
                r#"[TOOL_CALLS] ordinary text [TOOL_CALLS] [{"name":"add","arguments":{"a":1}}]"#,
                "[TOOL_CALLS] ordinary text ",
            ),
        ] {
            let mut parser = create_parser(tokenizer.clone());
            let output = collect_attributed_stream(
                parser.as_mut(),
                tokenizer.as_ref(),
                &split_by_chars(input, 3),
            );
            assert_eq!(output.normal_text(), expected_text, "{input}");
            assert_eq!(output.calls().len(), 1, "{input}");
            assert_eq!(output.calls()[0].name.as_deref(), Some("add"));
            assert_eq!(output.calls()[0].arguments, r#"{"a":1}"#);
        }

        for tail in ["", " ", " ordinary text", " []", " [note]"] {
            let input = format!("before [TOOL_CALLS]{tail}");
            let mut parser = create_parser(tokenizer.clone());
            let output = collect_attributed_stream(
                parser.as_mut(),
                tokenizer.as_ref(),
                &split_by_chars(&input, 4),
            );
            assert_eq!(output.normal_text(), input);
            assert!(output.calls().is_empty());
        }
    }

    #[test]
    fn mistral_pre_v11_output_grammar_covers_tool_choices() {
        let tools = vec![
            Tool {
                name: "search".to_string(),
                description: None,
                parameters: json!({
                    "type": "object",
                    "properties": { "query": { "type": "string" } },
                    "required": ["query"]
                }),
                strict: None,
                defer_loading: None,
            },
            Tool {
                name: "add".to_string(),
                description: None,
                parameters: json!({ "type": "object", "properties": {} }),
                strict: Some(true),
                defer_loading: None,
            },
        ];
        let parser = MistralJsonArrayToolParser::with_tokenizer(special_tokenizer().as_ref());

        let required = parser
            .build_call_format(&OutputGrammarContext {
                tools: &tools,
                tool_choice: &ToolChoice::required(),
                tool_strict_level: ToolStrictLevel::Auto,
                parallel_tool_calls: true,
                answer: None,
            })
            .unwrap()
            .unwrap();
        assert!(outline(&required).contains("token 256"));
        assert!(outline(&required).contains("search"));
        assert!(outline(&required).contains("add"));

        let named = parser
            .build_call_format(&OutputGrammarContext {
                tools: &tools,
                tool_choice: &ToolChoice::function("search"),
                tool_strict_level: ToolStrictLevel::Auto,
                parallel_tool_calls: true,
                answer: None,
            })
            .unwrap()
            .unwrap();
        let named_outline = outline(&named);
        assert!(named_outline.contains("search"));
        assert!(!named_outline.contains("add"));
        assert!(!named_outline.contains("star"));

        let auto_non_strict = parser
            .build_call_format(&OutputGrammarContext {
                tools: &tools[..1],
                tool_choice: &ToolChoice::auto(),
                tool_strict_level: ToolStrictLevel::Auto,
                parallel_tool_calls: true,
                answer: None,
            })
            .unwrap();
        assert!(auto_non_strict.is_none());

        let auto_strict = parser
            .build_call_format(&OutputGrammarContext {
                tools: &tools,
                tool_choice: &ToolChoice::auto(),
                tool_strict_level: ToolStrictLevel::Auto,
                parallel_tool_calls: true,
                answer: None,
            })
            .unwrap()
            .unwrap();
        assert!(outline(&auto_strict).contains("token_triggered_tags"));
    }
}
