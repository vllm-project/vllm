// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, Tokenizer};
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, opt, seq};
use winnow::error::{AddContext, ContextError, ErrMode, ModalResult, StrContext, StrContextValue};
use winnow::prelude::*;
use winnow::stream::Stream;
use winnow::token::literal;

use super::{JsonToolInput, json_key};
use crate::tool::utils::{
    Attributed, AttributedExt, JsonObjectScanState, Marker, MarkerStream, MarkerToken, Scan,
    incomplete, json_str, parse_buffered_event, parse_buffered_event_attributed, scan_markers,
    take_json_object,
};
use crate::tool::{
    Result, ToolCallDelta, ToolParser, ToolParserContext, ToolParserError, ToolParserOutput,
};

const TOOL_TOKEN: &str = "<|tool_call|>";
const TOOL_STRING: &str = "<tool_call>";

#[derive(Debug, Clone, PartialEq, Eq)]
enum Mode {
    Text,
    /// Just consumed `<|tool_call|> [` or `<tool_call> [`; expecting `{` or `]`.
    ArrayStart,
    /// Just consumed `,` between array elements; expecting `{`.
    NextCall,
    /// Inside `{ ... }`, before the first member key (`"name"` or `"arguments"`).
    FirstField,
    /// `"name"` came first and was emitted; expecting `, "arguments":` or `}`.
    AfterName,
    /// Streaming `"arguments"` JSON object directly (`"name"` came first).
    StreamArguments {
        json_scan: JsonObjectScanState,
    },
    /// Buffering `"arguments"` JSON object until `"name"` arrives.
    BufferArguments {
        json_scan: JsonObjectScanState,
        arguments: String,
    },
    /// Buffered `"arguments"` closed; expecting `, "name": "..."`.
    AfterBufferedArguments {
        arguments: String,
    },
    /// Both fields parsed; expecting closing `}` of the call object.
    CloseObject,
    /// Call object closed; expecting `,` for another call or `]` to end the array.
    AfterCall,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GraniteEvent {
    Text { len: usize },
    ArrayStart,
    ArrayEnd,
    CallStart,
    CallDelimiter,
    NameFirst { function_name: String },
    ArgumentsKey,
    CallCloseDefaultArgs,
    ArgumentsFirst,
    ArgumentsDelta { len: usize, complete: bool },
    NameAfterArguments { function_name: String },
    CallClose,
}

/// Tool parser for Granite 3.0 / 3.1 JSON-array tool calls.
///
/// Example tool call content:
///
/// ```text
/// <|tool_call|> [{"name": "get_weather", "arguments": {"city": "SF"}}]   # Granite 3.0
/// <tool_call> [{"name": "get_weather", "arguments": {"city": "SF"}}]     # Granite 3.1
/// ```
///
/// `<|tool_call|>` is matched by token ID when the active tokenizer contains it
/// (preserving special tokens when flagged special), while `<tool_call>` is
/// always matched as plain text. The array ends at `]` with no closing tag, and
/// surrounding prose is emitted as normal content.
///
/// Granite's chat template uses Jinja `tojson`, which sorts object keys
/// alphabetically (`"arguments"` before `"name"`). Both key orders are
/// supported: `"name"`-first streams raw argument deltas incrementally, while
/// `"arguments"`-first buffers the raw arguments object until `"name"` arrives
/// so the function name is always emitted first.
///
/// Matching `vllm/parser/granite.py`, `arguments` must be a JSON object
/// (kept verbatim without re-serialization); an omitted `"arguments"` member
/// after `"name"` defaults to `{}`.
pub struct GraniteToolParser {
    markers: [Marker; 2],
    preserve_special_tokens: bool,
    buffer: DecodedText,
    mode: Mode,
    active_tool_index: Option<usize>,
    emitted_tool_count: usize,
}

impl GraniteToolParser {
    /// Create a Granite tool parser configured from `tokenizer`.
    fn with_tokenizer(tokenizer: &dyn Tokenizer) -> Self {
        let tool_token_id = tokenizer.token_to_id(TOOL_TOKEN);
        let preserve_special_tokens = tool_token_id.is_some_and(|id| tokenizer.is_special_id(id));
        let tool_token = match tool_token_id {
            Some(id) => Marker::token(&MarkerToken {
                text: TOOL_TOKEN.to_string(),
                id,
            }),
            None => Marker::text(TOOL_TOKEN),
        };
        Self {
            markers: [tool_token, Marker::text(TOOL_STRING)],
            preserve_special_tokens,
            buffer: DecodedText::default(),
            mode: Mode::Text,
            active_tool_index: None,
            emitted_tool_count: 0,
        }
    }

    pub fn create(ctx: ToolParserContext<'_>) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self::with_tokenizer(ctx.tokenizer.as_ref())))
    }

    /// Apply one parsed event to parser state and output.
    fn apply_event(&mut self, event: GraniteEvent, output: &mut ToolParserOutput) -> Result<()> {
        match event {
            GraniteEvent::Text { len } => output.push_text_prefix(&self.buffer, len),
            GraniteEvent::ArrayStart => self.mode = Mode::ArrayStart,
            GraniteEvent::ArrayEnd => {
                self.active_tool_index = None;
                self.mode = Mode::Text;
            }
            GraniteEvent::CallStart => self.mode = Mode::FirstField,
            GraniteEvent::CallDelimiter => {
                self.active_tool_index = None;
                self.mode = Mode::NextCall;
            }
            GraniteEvent::NameFirst { function_name } => {
                let tool_index = self.emitted_tool_count;
                self.emitted_tool_count += 1;
                self.active_tool_index = Some(tool_index);
                self.mode = Mode::AfterName;
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: Some(function_name),
                    arguments: String::new(),
                });
            }
            GraniteEvent::ArgumentsKey => {
                self.mode = Mode::StreamArguments {
                    json_scan: JsonObjectScanState::default(),
                };
            }
            GraniteEvent::CallCloseDefaultArgs => {
                let Some(tool_index) = self.active_tool_index.take() else {
                    return Err(parsing_failed!(
                        "Granite arguments without an active tool call"
                    ));
                };
                self.mode = Mode::AfterCall;
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: None,
                    arguments: "{}".to_string(),
                });
            }
            GraniteEvent::ArgumentsFirst => {
                self.mode = Mode::BufferArguments {
                    json_scan: JsonObjectScanState::default(),
                    arguments: String::new(),
                };
            }
            GraniteEvent::ArgumentsDelta { len, complete } => match &mut self.mode {
                Mode::StreamArguments { .. } => {
                    let Some(tool_index) = self.active_tool_index else {
                        return Err(parsing_failed!(
                            "Granite arguments without an active tool call"
                        ));
                    };
                    output.push_call(ToolCallDelta {
                        tool_index,
                        name: None,
                        arguments: self.buffer.text[..len].to_string(),
                    });
                    if complete {
                        self.mode = Mode::CloseObject;
                    }
                }
                Mode::BufferArguments { arguments, .. } => {
                    arguments.push_str(&self.buffer.text[..len]);
                    if complete {
                        let arguments = std::mem::take(arguments);
                        self.mode = Mode::AfterBufferedArguments { arguments };
                    }
                }
                _ => {
                    return Err(parsing_failed!(
                        "Granite arguments delta outside arguments mode"
                    ));
                }
            },
            GraniteEvent::NameAfterArguments { function_name } => {
                let Mode::AfterBufferedArguments { arguments } =
                    std::mem::replace(&mut self.mode, Mode::CloseObject)
                else {
                    return Err(parsing_failed!(
                        "Granite name after arguments without buffered arguments"
                    ));
                };
                let tool_index = self.emitted_tool_count;
                self.emitted_tool_count += 1;
                self.active_tool_index = Some(tool_index);
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: Some(function_name),
                    arguments,
                });
            }
            GraniteEvent::CallClose => {
                self.active_tool_index = None;
                self.mode = Mode::AfterCall;
            }
        }
        Ok(())
    }
}

impl ToolParser for GraniteToolParser {
    fn preserve_special_tokens(&self) -> bool {
        self.preserve_special_tokens
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.append(chunk);

        while let Some((event, consumed_len)) = match &mut self.mode {
            Mode::Text => {
                parse_buffered_event_attributed(&self.buffer, &self.markers, parse_text_event)
            }
            Mode::ArrayStart => parse_buffered_event(&self.buffer.text, parse_array_start_event),
            Mode::NextCall => parse_buffered_event(&self.buffer.text, parse_next_call_event),
            Mode::FirstField => parse_buffered_event(&self.buffer.text, parse_first_field_event),
            Mode::AfterName => parse_buffered_event(&self.buffer.text, parse_after_name_event),
            Mode::StreamArguments { json_scan } | Mode::BufferArguments { json_scan, .. } => {
                parse_buffered_event(&self.buffer.text, |input| {
                    parse_arguments_delta_event(input, json_scan)
                })
            }
            Mode::AfterBufferedArguments { .. } => {
                parse_buffered_event(&self.buffer.text, parse_name_after_arguments_event)
            }
            Mode::CloseObject => parse_buffered_event(&self.buffer.text, parse_close_object_event),
            Mode::AfterCall => parse_buffered_event(&self.buffer.text, parse_after_call_event),
        }? {
            self.apply_event(event, output)?;
            self.buffer.discard_prefix(consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        match self.mode {
            Mode::Text => output.push_text(self.buffer.take()),
            Mode::ArrayStart
            | Mode::NextCall
            | Mode::FirstField
            | Mode::AfterName
            | Mode::StreamArguments { .. }
            | Mode::BufferArguments { .. }
            | Mode::AfterBufferedArguments { .. }
            | Mode::CloseObject
            | Mode::AfterCall => {
                return Err(ToolParserError::IncompleteToolCall { parser: "Granite" });
            }
        }
        let _ = self.reset();
        Ok(output)
    }

    fn reset(&mut self) -> DecodedText {
        self.mode = Mode::Text;
        self.active_tool_index = None;
        self.emitted_tool_count = 0;
        self.buffer.take()
    }
}

/// Parse a text-mode event up to or across a `<|tool_call|>` or `<tool_call>` marker.
fn parse_text_event(input: &mut Attributed<'_, [Marker; 2]>) -> ModalResult<GraniteEvent> {
    let start = input.offset();
    let markers = input.markers();
    let end = match scan_markers(input, markers, start)? {
        Scan::Found { at, index } if at == start => {
            return parse_after_marker(input, &markers[index]);
        }
        Scan::Found { at, .. } | Scan::Pending(at) | Scan::Clear(at) => at,
    };
    let len = end - start;
    if len == 0 {
        return incomplete();
    }
    input.next_slice(len);
    Ok(GraniteEvent::Text { len })
}

/// Parse a Granite start marker: it starts a tool-call array when `[` follows,
/// and stays text otherwise.
fn parse_after_marker(
    input: &mut Attributed<'_, [Marker; 2]>,
    mut marker: &Marker,
) -> ModalResult<GraniteEvent> {
    let start = input.offset();
    marker.parse_next(input)?;
    let len = input.offset() - start;
    Ok(match opt((ws0, literal("["))).parse_next(input)? {
        Some(_) => GraniteEvent::ArrayStart,
        None => GraniteEvent::Text { len },
    })
}

/// Parse the start of the first element or the closing `]` of an empty array.
fn parse_array_start_event(input: &mut JsonToolInput<'_>) -> ModalResult<GraniteEvent> {
    seq!(
        _: ws0,
        alt((
            literal("{").value(GraniteEvent::CallStart),
            literal("]").value(GraniteEvent::ArrayEnd),
        )),
    )
    .map(|(event,)| event)
    .context(StrContext::Label("Granite"))
    .parse_next(input)
}

/// Parse the opening `{` of a subsequent element after `,`.
fn parse_next_call_event(input: &mut JsonToolInput<'_>) -> ModalResult<GraniteEvent> {
    seq!(_: ws0, _: literal("{"))
        .value(GraniteEvent::CallStart)
        .context(StrContext::Label("Granite"))
        .parse_next(input)
}

/// Parse the first member of a call object (`"name"` or `"arguments"`).
fn parse_first_field_event(input: &mut JsonToolInput<'_>) -> ModalResult<GraniteEvent> {
    ws0.parse_next(input)?;
    let key_start = input.checkpoint();
    let key = json_str.parse_next(input)?;
    match key.as_str() {
        "name" => {
            let (function_name,) = seq!(_: ws0, _: literal(":"), _: ws0, json_str)
                .context(StrContext::Label("Granite"))
                .parse_next(input)?;
            Ok(GraniteEvent::NameFirst { function_name })
        }
        "arguments" => {
            seq!(_: ws0, _: literal(":"), _: ws0)
                .context(StrContext::Label("Granite"))
                .parse_next(input)?;
            Ok(GraniteEvent::ArgumentsFirst)
        }
        _ => {
            let error = ContextError::new()
                .add_context(input, &key_start, StrContext::Label("Granite"))
                .add_context(
                    input,
                    &key_start,
                    StrContext::Expected(StrContextValue::StringLiteral("name")),
                )
                .add_context(
                    input,
                    &key_start,
                    StrContext::Expected(StrContextValue::StringLiteral("arguments")),
                );
            Err(ErrMode::Cut(error))
        }
    }
}

/// Parse `, "arguments":` or closing `}` after `"name"`.
fn parse_after_name_event(input: &mut JsonToolInput<'_>) -> ModalResult<GraniteEvent> {
    ws0.parse_next(input)?;
    alt((
        literal("}").value(GraniteEvent::CallCloseDefaultArgs),
        seq!(
            _: literal(","),
            _: ws0,
            _: |input: &mut JsonToolInput<'_>| json_key(input, "arguments"),
            _: ws0,
            _: literal(":"),
            _: ws0,
        )
        .value(GraniteEvent::ArgumentsKey),
    ))
    .context(StrContext::Label("Granite"))
    .parse_next(input)
}

/// Parse one raw JSON arguments object delta.
fn parse_arguments_delta_event(
    input: &mut JsonToolInput<'_>,
    json_scan: &mut JsonObjectScanState,
) -> ModalResult<GraniteEvent> {
    let len = take_json_object(input, json_scan)?;
    Ok(GraniteEvent::ArgumentsDelta {
        len,
        complete: json_scan.complete(),
    })
}

/// Parse `, "name": "..."` after a buffered `"arguments"` object.
fn parse_name_after_arguments_event(input: &mut JsonToolInput<'_>) -> ModalResult<GraniteEvent> {
    let (function_name,) = seq!(
        _: ws0,
        _: literal(","),
        _: ws0,
        _: |input: &mut JsonToolInput<'_>| json_key(input, "name"),
        _: ws0,
        _: literal(":"),
        _: ws0,
        json_str,
    )
    .context(StrContext::Label("Granite"))
    .parse_next(input)?;
    Ok(GraniteEvent::NameAfterArguments { function_name })
}

/// Parse the closing `}` of a call object.
fn parse_close_object_event(input: &mut JsonToolInput<'_>) -> ModalResult<GraniteEvent> {
    seq!(_: ws0, _: literal("}"))
        .value(GraniteEvent::CallClose)
        .context(StrContext::Label("Granite"))
        .parse_next(input)
}

/// Parse `,` for the next array element or `]` to close the tool-call array.
fn parse_after_call_event(input: &mut JsonToolInput<'_>) -> ModalResult<GraniteEvent> {
    seq!(
        _: ws0,
        alt((
            literal("]").value(GraniteEvent::ArrayEnd),
            literal(",").value(GraniteEvent::CallDelimiter),
        )),
    )
    .map(|(event,)| event)
    .context(StrContext::Label("Granite"))
    .parse_next(input)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use expect_test::expect;
    use thiserror_ext::AsReport;
    use vllm_tokenizer::test_utils::TestTokenizer;
    use vllm_tokenizer::{DecodedText, Tokenizer};

    use super::{GraniteToolParser, TOOL_STRING, TOOL_TOKEN};
    use crate::tool::test_utils::{
        collect_attributed_stream, collect_stream, decode_ids, split_by_chars, test_tools,
    };
    use crate::tool::{ToolParser, ToolParserContext, ToolParserOutput, ToolParserTestExt as _};

    fn create_parser(tokenizer: Arc<TestTokenizer>) -> Box<dyn ToolParser> {
        GraniteToolParser::create(ToolParserContext {
            tools: &test_tools(),
            tokenizer,
        })
        .unwrap()
    }

    fn text_parser() -> GraniteToolParser {
        GraniteToolParser::with_tokenizer(&TestTokenizer::new())
    }

    fn special_tokenizer() -> Arc<TestTokenizer> {
        Arc::new(TestTokenizer::new().with_special_token(TOOL_TOKEN, 49154))
    }

    fn regular_tokenizer() -> Arc<TestTokenizer> {
        Arc::new(TestTokenizer::new().with_regular_token(TOOL_TOKEN, 49154))
    }

    #[test]
    fn granite_parse_complete_without_tool_call_keeps_text() {
        let mut parser = text_parser();
        let output = parser.parse_complete("Just a regular reply.").unwrap();

        assert_eq!(output.normal_text(), "Just a regular reply.");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn granite_preserves_special_tokens_only_when_marker_is_special() {
        assert!(
            !GraniteToolParser::with_tokenizer(&TestTokenizer::new()).preserve_special_tokens()
        );
        assert!(
            !GraniteToolParser::with_tokenizer(regular_tokenizer().as_ref())
                .preserve_special_tokens()
        );
        assert!(
            GraniteToolParser::with_tokenizer(special_tokenizer().as_ref())
                .preserve_special_tokens()
        );
    }

    #[test]
    fn granite_parses_both_markers_in_text_and_token_modes() {
        let cases = [
            (
                Arc::new(TestTokenizer::new()),
                format!(
                    r#"{TOOL_TOKEN} [{{"name": "get_weather", "arguments": {{"city": "SF"}}}}]"#
                ),
            ),
            (
                special_tokenizer(),
                format!(
                    r#"{TOOL_TOKEN} [{{"name": "get_weather", "arguments": {{"city": "SF"}}}}]"#
                ),
            ),
            (
                Arc::new(TestTokenizer::new()),
                format!(
                    r#"{TOOL_STRING} [{{"name": "get_weather", "arguments": {{"city": "SF"}}}}]"#
                ),
            ),
            (
                special_tokenizer(),
                format!(
                    r#"{TOOL_STRING} [{{"name": "get_weather", "arguments": {{"city": "SF"}}}}]"#
                ),
            ),
        ];

        for (tokenizer, input) in cases {
            for chunk_size in [1, 3, 7, input.len()] {
                let mut parser = create_parser(tokenizer.clone());
                let chunks = split_by_chars(&input, chunk_size);
                let output =
                    collect_attributed_stream(parser.as_mut(), tokenizer.as_ref(), &chunks);

                assert_eq!(output.normal_text(), "", "{input} by {chunk_size}");
                assert_eq!(output.calls().len(), 1, "{input} by {chunk_size}");
                assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
                assert_eq!(output.calls()[0].arguments, r#"{"city": "SF"}"#);
            }
        }
    }

    #[test]
    fn granite_token_marker_rejects_ordinary_spelling() {
        let tokenizer = special_tokenizer();
        let mut parser = create_parser(tokenizer.clone());
        let text =
            r#"Example: <|tool_call|> [{"name": "get_weather", "arguments": {"city": "Tokyo"}}]"#;
        let ids = tokenizer.encode_ordinary(text).unwrap();
        let mut output = ToolParserOutput::default();
        parser.parse_into(decode_ids(tokenizer.as_ref(), &ids), &mut output).unwrap();
        output.append(parser.finish().unwrap());

        assert_eq!(output.normal_text(), text);
        assert!(output.calls().is_empty());
    }

    #[test]
    fn granite_preserves_prose_before_and_after_tool_calls() {
        let tokenizer = special_tokenizer();
        let input = concat!(
            "Let me check the weather for you.\n",
            r#"<|tool_call|> [{"name": "get_weather", "arguments": {"city": "Tokyo"}}]"#,
            "\nI'll get that information.",
        );

        for chunk_size in [1, 4, input.len()] {
            let mut parser = create_parser(tokenizer.clone());
            let chunks = split_by_chars(input, chunk_size);
            let output = collect_attributed_stream(parser.as_mut(), tokenizer.as_ref(), &chunks);

            expect![[r#"
                ToolParserOutput {
                    events: [
                        Text(
                            DecodedText {
                                text: "Let me check the weather for you.\n\nI'll get that information.",
                                attributions: [],
                            },
                        ),
                        ToolCall(
                            ToolCallDelta {
                                tool_index: 0,
                                name: Some(
                                    "get_weather",
                                ),
                                arguments: "{\"city\": \"Tokyo\"}",
                            },
                        ),
                    ],
                }
            "#]]
            .assert_debug_eq(&ToolParserOutput {
                events: output
                    .events
                    .into_iter()
                    .map(|event| match event {
                        crate::tool::ToolParserEvent::Text(text) => {
                            crate::tool::ToolParserEvent::Text(DecodedText::unattributed(text.text))
                        }
                        other => other,
                    })
                    .collect(),
            });
        }
    }

    #[test]
    fn granite_handles_both_key_orders_and_pretty_tojson() {
        let input = concat!(
            "<|tool_call|>[\n",
            "    {\n",
            "        \"arguments\": {\n",
            "            \"city\": \"Dallas\",\n",
            "            \"state\": \"TX\"\n",
            "        },\n",
            "        \"name\": \"get_weather\"\n",
            "    },\n",
            "    {\n",
            "        \"name\": \"add\",\n",
            "        \"arguments\": {\"x\": 1, \"y\": 2}\n",
            "    }\n",
            "]",
        );

        for chunk_size in [1, 2, 5, 11, input.len()] {
            let mut parser = text_parser();
            let output = collect_stream(&mut parser, &split_by_chars(input, chunk_size));

            assert_eq!(output.normal_text(), "");
            assert_eq!(output.calls().len(), 2);
            assert_eq!(output.calls()[0].tool_index, 0);
            assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&output.calls()[0].arguments).unwrap(),
                serde_json::json!({"city": "Dallas", "state": "TX"})
            );
            assert_eq!(output.calls()[1].tool_index, 1);
            assert_eq!(output.calls()[1].name.as_deref(), Some("add"));
            assert_eq!(output.calls()[1].arguments, r#"{"x": 1, "y": 2}"#);
        }
    }

    #[test]
    fn granite_name_first_streams_name_and_argument_deltas_incrementally() {
        let mut parser = text_parser();
        let mut output = ToolParserOutput::default();

        // Name arrives before arguments key.
        parser
            .parse_into(
                DecodedText::unattributed(r#"<tool_call> [{"name": "get_weather""#),
                &mut output,
            )
            .unwrap();
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert!(output.calls()[0].arguments.is_empty());

        let mut observed_arguments = Vec::new();
        for chunk in [
            r#", "arguments": "#,
            r#"{"city": "#,
            r#""Beijing""#,
            r#"}"#,
            r#"}] suffix"#,
        ] {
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

        assert_eq!(observed_arguments, [r#"{"city": "#, r#""Beijing""#, r#"}"#]);
        assert_eq!(output.normal_text(), " suffix");
        assert_eq!(
            output.coalesce().calls()[0].arguments,
            r#"{"city": "Beijing"}"#
        );
    }

    #[test]
    fn granite_arguments_first_buffers_until_name_and_handles_batched_parallel_boundaries() {
        let input = concat!(
            r#"<|tool_call|> [{"arguments": {"city": "Tokyo"}, "name": "get_weather"}, "#,
            r#"{"arguments": {"timezone": "Asia/Tokyo"}, "name": "get_time"}]"#,
        );

        // Verify nothing is emitted while only arguments have arrived.
        let mut parser = text_parser();
        let partial =
            parser.parse_chunk(r#"<|tool_call|> [{"arguments": {"city": "Tokyo"}"#).unwrap();
        assert!(partial.calls().is_empty());
        let with_name = parser.parse_chunk(r#", "name": "get_weather""#).unwrap();
        assert_eq!(with_name.calls().len(), 1);
        assert_eq!(with_name.calls()[0].tool_index, 0);
        assert_eq!(with_name.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(with_name.calls()[0].arguments, r#"{"city": "Tokyo"}"#);

        // Chunk-size invariance across token/batched boundaries.
        let tokenizer = special_tokenizer();
        for chunk_size in [1, 2, 3, 4, 5, 11] {
            let mut parser = create_parser(tokenizer.clone());
            let chunks = split_by_chars(input, chunk_size);
            let output = collect_attributed_stream(parser.as_mut(), tokenizer.as_ref(), &chunks);

            assert_eq!(output.normal_text(), "", "chunk_size={chunk_size}");
            assert_eq!(output.calls().len(), 2, "chunk_size={chunk_size}");
            assert_eq!(output.calls()[0].tool_index, 0);
            assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
            assert_eq!(output.calls()[0].arguments, r#"{"city": "Tokyo"}"#);
            assert_eq!(output.calls()[1].tool_index, 1);
            assert_eq!(output.calls()[1].name.as_deref(), Some("get_time"));
            assert_eq!(output.calls()[1].arguments, r#"{"timezone": "Asia/Tokyo"}"#);
        }
    }

    #[test]
    fn granite_omitted_arguments_defaults_to_empty_object() {
        let mut parser = text_parser();
        let output = parser
            .parse_complete(r#"<|tool_call|> [{"name": "refresh"}, {"name": "ping"}]"#)
            .unwrap();

        assert_eq!(output.calls().len(), 2);
        assert_eq!(output.calls()[0].name.as_deref(), Some("refresh"));
        assert_eq!(output.calls()[0].arguments, "{}");
        assert_eq!(output.calls()[1].name.as_deref(), Some("ping"));
        assert_eq!(output.calls()[1].arguments, "{}");
    }

    #[test]
    fn granite_rejects_string_encoded_and_non_object_arguments() {
        // Matching `vllm/parser/granite.py` (`extract_json_member_object`):
        // `arguments` must be a JSON object, not a JSON-encoded string or other JSON value.
        for input in [
            r#"<|tool_call|> [{"name": "get_weather", "arguments": "{\"city\": \"Tokyo\"}"}]"#,
            r#"<|tool_call|> [{"arguments": "{\"city\": \"Tokyo\"}", "name": "get_weather"}]"#,
            r#"<tool_call> [{"name": "func", "arguments": "not a dict"}]"#,
            r#"<|tool_call|> [{"name": "func", "arguments": [1, 2]}]"#,
            r#"<|tool_call|> [{"name": "func", "arguments": 42}]"#,
            r#"<|tool_call|> [{"name": "func", "arguments": null}]"#,
        ] {
            let mut parser = text_parser();
            let error = parser.parse_complete(input).unwrap_err();
            assert!(
                error.to_report_string().contains("invalid JSON object argument"),
                "input={input}, err={}",
                error.to_report_string()
            );
        }
    }

    #[test]
    fn granite_handles_escaped_strings_nested_values_and_brackets_in_strings() {
        let arguments = r#"{
  "quoted": "He said \"hello\" and arr[0] = ]",
  "path": "C:\\Users\\file.txt",
  "newline": "line1\nline2",
  "unicode": "emoji: 🎉",
  "nested": {"items": [1, true, null, {}]}
}"#;
        let input =
            format!(r#"<tool_call> [{{"name": "test_function", "arguments": {arguments}}}]"#);

        for chunk_size in [1, 6, input.len()] {
            let mut parser = text_parser();
            let output = collect_stream(&mut parser, &split_by_chars(&input, chunk_size));
            assert_eq!(output.calls().len(), 1);
            assert_eq!(output.calls()[0].name.as_deref(), Some("test_function"));
            assert_eq!(output.calls()[0].arguments, arguments);
        }
    }

    #[test]
    fn granite_does_not_validate_or_normalize_arguments() {
        let mut parser = text_parser();
        let arguments = r#"{"city": "Tokyo",}"#;
        let output = parser
            .parse_complete(&format!(
                r#"<|tool_call|> [{{"name": "get_weather", "arguments": {arguments}}}]"#
            ))
            .unwrap();

        assert_eq!(output.calls()[0].arguments, arguments);
    }

    #[test]
    fn granite_marker_without_array_stays_text() {
        let tokenizer = special_tokenizer();
        for input in [
            r#"<|tool_call|> {"name": "func", "arguments": {}}"#,
            r#"<tool_call> {"name": "func", "arguments": {}}"#,
            r#"Respond with <|tool_call|> followed by JSON."#,
            r#"before <|tool_call|>"#,
            r#"before <|tool_call|>   "#,
            r#"before <tool_call>"#,
            r#"Some text [{"name": "func"}]"#,
        ] {
            for chunk_size in [1, 4, input.len()] {
                let mut parser = create_parser(tokenizer.clone());
                let output = collect_attributed_stream(
                    parser.as_mut(),
                    tokenizer.as_ref(),
                    &split_by_chars(input, chunk_size),
                );
                assert_eq!(output.normal_text(), input, "{input} by {chunk_size}");
                assert!(output.calls().is_empty(), "{input} by {chunk_size}");
            }
        }
    }

    #[test]
    fn granite_handles_empty_array_and_multiple_arrays() {
        let mut parser = text_parser();
        let empty = parser.parse_complete("hi <|tool_call|> [] bye").unwrap();
        assert_eq!(empty.normal_text(), "hi  bye");
        assert!(empty.calls().is_empty());

        let input = concat!(
            r#"first <|tool_call|> [{"name": "a", "arguments": {"x": 1}}] "#,
            r#"second <tool_call> [{"arguments": {"y": 2}, "name": "b"}] end"#,
        );
        let output = collect_stream(&mut parser, &split_by_chars(input, 3));
        assert_eq!(output.normal_text(), "first  second  end");
        assert_eq!(output.calls().len(), 2);
        assert_eq!(output.calls()[0].tool_index, 0);
        assert_eq!(output.calls()[0].name.as_deref(), Some("a"));
        assert_eq!(output.calls()[0].arguments, r#"{"x": 1}"#);
        assert_eq!(output.calls()[1].tool_index, 1);
        assert_eq!(output.calls()[1].name.as_deref(), Some("b"));
        assert_eq!(output.calls()[1].arguments, r#"{"y": 2}"#);
    }

    #[test]
    fn granite_rejects_missing_name_unknown_key_and_trailing_comma() {
        for input in [
            r#"<|tool_call|> [{"arguments": {"a": 1}}]"#,
            r#"<|tool_call|> [{"unknown": "x", "arguments": {}}]"#,
            r#"<|tool_call|> [{"name": "a", "wrong": {}}]"#,
            r#"<|tool_call|> [{"name": "a", "arguments": {}},]"#,
            r#"<|tool_call|> [{}]"#,
        ] {
            let mut parser = text_parser();
            assert!(parser.parse_complete(input).is_err(), "{input}");
        }
    }

    #[test]
    fn granite_finish_fails_incomplete_tool_call_and_reset_recovers() {
        for truncated in [
            r#"<|tool_call|> [{"name": "func", "arguments": {"a": 1"#,
            r#"<|tool_call|> [{"arguments": {"a": 1}"#,
            r#"<|tool_call|> [{"name": "func""#,
            r#"<|tool_call|> ["#,
        ] {
            let mut parser = text_parser();
            parser.parse_chunk(truncated).unwrap();
            let error = parser.finish().unwrap_err();
            expect!["incomplete Granite tool call"].assert_eq(&error.to_report_string());

            let _ = parser.reset();
            let recovered = parser
                .parse_complete(r#"<tool_call> [{"name": "ok", "arguments": {}}]"#)
                .unwrap();
            assert_eq!(recovered.calls().len(), 1);
            assert_eq!(recovered.calls()[0].tool_index, 0);
            assert_eq!(recovered.calls()[0].name.as_deref(), Some("ok"));
        }
    }
}
