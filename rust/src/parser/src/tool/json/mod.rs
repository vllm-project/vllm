// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Shared parser core for JSON tool calls wrapped by text markers.

pub use granite4::Granite4ToolParser;
pub use hermes::HermesToolParser;
pub use internlm2::Internlm2ToolParser;
pub use llama::Llama3JsonToolParser;
pub(crate) use mistral::MistralJsonArrayToolParser;
pub use qwen::Qwen3JsonToolParser;

mod granite4;
mod hermes;
mod internlm2;
mod llama;
mod mistral;
mod qwen;

use vllm_tokenizer::DecodedText;
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, opt, seq};
use winnow::error::{AddContext, ModalResult, StrContext, StrContextValue};
use winnow::prelude::*;
use winnow::stream::{Partial, Stream};
use winnow::token::literal;

use super::utils::{
    Attributed, AttributedExt, JsonObjectScanState, Marker, MarkerStream, Scan, incomplete,
    json_str, parse_buffered_event, parse_buffered_event_attributed, scan_markers,
    take_json_object,
};
use super::{Result, ToolCallDelta, ToolParserError, ToolParserOutput};

pub(crate) type JsonToolInput<'i> = Partial<&'i str>;

#[derive(Debug, Clone, Copy)]
pub(crate) struct JsonToolCallConfig {
    pub parser_name: &'static str,
    pub start_marker: &'static str,
    /// Start marker with its fixed preceding framing, matched alongside the
    /// bare start marker.
    pub framed_start_marker: Option<&'static str>,
    pub end_marker: &'static str,
    /// Whitespace inside the tool-call markers: after the start marker and
    /// before the end marker.
    pub marker_whitespace: JsonToolCallWhitespace,
    pub delimiter: Option<&'static str>,
    pub name_key: &'static str,
    /// Candidate JSON keys naming the arguments payload, tried in order.
    /// Most parsers use a single key like `["arguments"]`, but some accept
    /// multiple (e.g. InternLM2 accepts `parameters` or `arguments`).
    pub arguments_key: &'static [&'static str],
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum JsonToolCallWhitespace {
    Optional,
    Exact(&'static str),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum JsonToolCallMode {
    Text,
    Header,
    Arguments { json_scan: JsonObjectScanState },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum JsonToolCallEvent {
    Text { len: usize },
    ToolCallStart,
    ToolCallHeader { function_name: String },
    Arguments { len: usize },
    ToolCallDelimiter,
    ToolCallEnd,
}

/// Tool parser core for marker-wrapped JSON tool calls.
#[derive(Debug)]
struct JsonToolCallParser {
    config: JsonToolCallConfig,
    start_markers: Vec<Marker>,
    /// Required literal after a start marker and optional whitespace.
    start_marker_suffix: Option<&'static str>,
    trailing_id: bool,
    buffer: DecodedText,
    mode: JsonToolCallMode,
    active_tool_index: Option<usize>,
    emitted_tool_count: usize,
}

impl JsonToolCallParser {
    /// Create a marker-wrapped JSON tool-call parser.
    fn new(config: JsonToolCallConfig) -> Self {
        let start_markers = config
            .framed_start_marker
            .into_iter()
            .chain([config.start_marker])
            .map(|marker| match config.marker_whitespace {
                JsonToolCallWhitespace::Optional => Marker::text(marker),
                JsonToolCallWhitespace::Exact(whitespace) => {
                    Marker::text(marker).then_text(whitespace)
                }
            })
            .collect();
        Self {
            config,
            start_markers,
            start_marker_suffix: None,
            trailing_id: false,
            buffer: DecodedText::default(),
            mode: JsonToolCallMode::Text,
            active_tool_index: None,
            emitted_tool_count: 0,
        }
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.append(chunk);

        while let Some((event, consumed_len)) = match &mut self.mode {
            JsonToolCallMode::Text => {
                parse_buffered_event_attributed(&self.buffer, &self.start_markers, |input| {
                    parse_text_event(
                        input,
                        self.config.marker_whitespace,
                        self.start_marker_suffix,
                    )
                })
            }
            JsonToolCallMode::Header => parse_buffered_event(&self.buffer.text, |input| {
                tool_call_header_event(input, self.config)
            }),
            JsonToolCallMode::Arguments { json_scan } => {
                parse_buffered_event(&self.buffer.text, |input| {
                    parse_arguments_event(input, json_scan, self.config, self.trailing_id)
                })
            }
        }? {
            self.apply_event(event, output)?;
            let _ = self.buffer.drain_prefix(consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        match &self.mode {
            JsonToolCallMode::Text => output.push_text(&self.buffer.text),
            JsonToolCallMode::Header | JsonToolCallMode::Arguments { .. } => {
                return Err(ToolParserError::IncompleteToolCall {
                    parser: self.config.parser_name,
                });
            }
        }
        let _ = self.reset();
        Ok(output)
    }

    /// Apply one parsed JSON tool-call event to parser state and output.
    fn apply_event(
        &mut self,
        event: JsonToolCallEvent,
        output: &mut ToolParserOutput,
    ) -> Result<()> {
        match event {
            JsonToolCallEvent::Text { len: consumed_len } => {
                output.push_text(&self.buffer.text[..consumed_len]);
            }
            JsonToolCallEvent::ToolCallStart => self.mode = JsonToolCallMode::Header,
            JsonToolCallEvent::ToolCallHeader { function_name } => {
                let tool_index = self.emitted_tool_count;
                self.emitted_tool_count += 1;
                self.active_tool_index = Some(tool_index);
                self.mode = JsonToolCallMode::Arguments {
                    json_scan: JsonObjectScanState::default(),
                };
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: Some(function_name),
                    arguments: String::new(),
                });
            }
            JsonToolCallEvent::Arguments { len: consumed_len } => {
                let Some(tool_index) = self.active_tool_index else {
                    return Err(parsing_failed!(
                        "{} arguments without an active tool call",
                        self.config.parser_name
                    ));
                };
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: None,
                    arguments: self.buffer.text[..consumed_len].to_string(),
                });
            }
            JsonToolCallEvent::ToolCallDelimiter => {
                self.active_tool_index = None;
                self.mode = JsonToolCallMode::Header;
            }
            JsonToolCallEvent::ToolCallEnd => {
                self.active_tool_index = None;
                self.mode = JsonToolCallMode::Text;
            }
        }
        Ok(())
    }

    fn reset(&mut self) -> String {
        self.mode = JsonToolCallMode::Text;
        self.active_tool_index = None;
        self.emitted_tool_count = 0;
        self.buffer.take().text
    }
}

/// Parse a text-mode JSON tool-call event.
fn parse_text_event(
    input: &mut Attributed<'_, Vec<Marker>>,
    whitespace: JsonToolCallWhitespace,
    start_marker_suffix: Option<&str>,
) -> ModalResult<JsonToolCallEvent> {
    let start = input.offset();
    let markers = input.markers();
    let end = match scan_markers(input, markers, start)? {
        Scan::Found { at, index } if at == start => {
            let len = markers[index].as_str().len();
            input.next_slice(len);
            if let Some(suffix) = start_marker_suffix
                && opt((ws0, literal(suffix))).parse_next(input)?.is_none()
            {
                return Ok(JsonToolCallEvent::Text { len });
            }
            if matches!(whitespace, JsonToolCallWhitespace::Optional) {
                ws0.parse_next(input)?;
            }
            return Ok(JsonToolCallEvent::ToolCallStart);
        }
        Scan::Found { at, .. } | Scan::Pending(at) | Scan::Clear(at) => at,
    };
    let len = end - start;
    if len == 0 {
        return incomplete();
    }
    input.next_slice(len);
    Ok(JsonToolCallEvent::Text { len })
}

/// Parse a marker-wrapped JSON tool-call header before the raw arguments
/// payload.
pub(crate) fn tool_call_header_event(
    input: &mut JsonToolInput<'_>,
    config: JsonToolCallConfig,
) -> ModalResult<JsonToolCallEvent> {
    let (function_name,) = seq!(
        _: ws0,
        _: literal("{"),
        _: ws0,
        _: |input: &mut JsonToolInput<'_>| json_key(input, config.name_key),
        _: ws0,
        _: literal(":"),
        _: ws0,
        json_str,
        _: ws0,
        _: literal(","),
        _: ws0,
        _: |input: &mut JsonToolInput<'_>| json_arguments_key(input, config.arguments_key),
        _: ws0,
        _: literal(":"),
        _: ws0,
    )
    .context(StrContext::Label(config.parser_name))
    .parse_next(input)?;

    Ok(JsonToolCallEvent::ToolCallHeader { function_name })
}

/// Parse a configured JSON object key.
fn json_key(input: &mut JsonToolInput<'_>, key: &'static str) -> ModalResult<()> {
    seq!(
        _: literal("\""),
        _: literal(key).context(StrContext::Expected(StrContextValue::StringLiteral(key))),
        _: literal("\""),
    )
    .void()
    .parse_next(input)
}

/// Parse a JSON object key accepting any of `candidates`.
///
/// The full quoted key is consumed and compared against the candidate list,
/// so this works correctly under partial input regardless of key lengths.
///
/// On mismatch, each candidate is attached as its own `Expected` context so the
/// error enumerates every valid key ("expected `a`, expected `b`"). Because
/// `StrContextValue::StringLiteral` carries a single `&'static str`, the
/// contexts are added in a loop over `candidates` rather than through chained
/// `.context(...)` calls, which keeps the diagnostics complete for any number
/// of candidates.
fn json_arguments_key(
    input: &mut JsonToolInput<'_>,
    candidates: &'static [&'static str],
) -> ModalResult<()> {
    let start = input.checkpoint();
    json_str
        .verify(|key: &String| candidates.contains(&key.as_str()))
        .void()
        .parse_next(input)
        .map_err(|err| {
            err.map(|context_error| {
                candidates.iter().fold(context_error, |context_error, candidate| {
                    context_error.add_context(
                        &*input,
                        &start,
                        StrContext::Expected(StrContextValue::StringLiteral(candidate)),
                    )
                })
            })
        })
}

/// Parse one event inside a marker-wrapped JSON tool-call arguments payload.
fn parse_arguments_event(
    input: &mut JsonToolInput<'_>,
    json_scan: &mut JsonObjectScanState,
    config: JsonToolCallConfig,
    trailing_id: bool,
) -> ModalResult<JsonToolCallEvent> {
    if json_scan.complete() {
        tool_call_close_event(input, config, trailing_id)
    } else {
        argument_delta_event(input, json_scan)
    }
}

/// Parse a raw JSON arguments delta.
fn argument_delta_event(
    input: &mut JsonToolInput<'_>,
    json_scan: &mut JsonObjectScanState,
) -> ModalResult<JsonToolCallEvent> {
    take_json_object(input, json_scan).map(|len| JsonToolCallEvent::Arguments { len })
}

/// Parse a marker-wrapped JSON tool-call close marker.
fn tool_call_close_event(
    input: &mut JsonToolInput<'_>,
    config: JsonToolCallConfig,
    trailing_id: bool,
) -> ModalResult<JsonToolCallEvent> {
    ws0.parse_next(input)?;
    if trailing_id {
        // The legacy Mistral template may append an ID after the arguments.
        // The Python frontend assigns its own response ID in this format.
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
    }
    literal("}").parse_next(input)?;

    match config.delimiter {
        Some(delimiter) => alt((
            |input: &mut JsonToolInput<'_>| tool_call_end_event(input, config),
            |input: &mut JsonToolInput<'_>| tool_call_delimiter_event(input, delimiter),
        ))
        .parse_next(input),
        None => tool_call_end_event(input, config),
    }
}

/// Parse a marker-wrapped JSON tool-call end marker.
fn tool_call_end_event(
    input: &mut JsonToolInput<'_>,
    config: JsonToolCallConfig,
) -> ModalResult<JsonToolCallEvent> {
    seq!(
        _: |input: &mut JsonToolInput<'_>| marker_whitespace(input, config),
        _: literal(config.end_marker),
    )
    .value(JsonToolCallEvent::ToolCallEnd)
    .parse_next(input)
}

/// Parse a delimiter between JSON tool calls inside one marker block.
fn tool_call_delimiter_event(
    input: &mut JsonToolInput<'_>,
    delimiter: &'static str,
) -> ModalResult<JsonToolCallEvent> {
    seq!(
        _: ws0,
        _: literal(delimiter),
        _: ws0,
    )
    .value(JsonToolCallEvent::ToolCallDelimiter)
    .parse_next(input)
}

/// Parse configured whitespace around a marker-wrapped JSON tool call.
fn marker_whitespace(input: &mut JsonToolInput<'_>, config: JsonToolCallConfig) -> ModalResult<()> {
    match config.marker_whitespace {
        JsonToolCallWhitespace::Optional => ws0.void().parse_next(input),
        JsonToolCallWhitespace::Exact(whitespace) => literal(whitespace).void().parse_next(input),
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use vllm_tokenizer::DecodedText;

    use super::{JsonToolCallConfig, JsonToolCallParser, JsonToolCallWhitespace};
    use crate::tool::ToolParserOutput;

    const DELIMITED_CONFIG: JsonToolCallConfig = JsonToolCallConfig {
        parser_name: "Delimited JSON",
        start_marker: "<tool_calls>",
        framed_start_marker: None,
        end_marker: "</tool_calls>",
        marker_whitespace: JsonToolCallWhitespace::Optional,
        delimiter: Some("<"),
        name_key: "function",
        arguments_key: &["parameters"],
    };

    fn build_tool_call(function_name: &str, arguments: &str) -> String {
        format!(r#"{{"function":"{function_name}","parameters":{arguments}}}"#)
    }

    fn build_tool_calls(tool_calls: &[String]) -> String {
        format!("<tool_calls>{}</tool_calls>", tool_calls.join(" <\n"))
    }

    fn collect_chunks(parser: &mut JsonToolCallParser, chunks: &[&str]) -> ToolParserOutput {
        let mut output = ToolParserOutput::default();
        for chunk in chunks {
            parser.parse_into(DecodedText::unattributed(*chunk), &mut output).unwrap();
        }
        output.append(parser.finish().unwrap());
        output.coalesce()
    }

    #[test]
    fn json_tool_call_tolerates_whitespace_before_outer_brace() {
        // Pretty-printed JSON puts whitespace between the arguments object's `}`
        // and the outer object's `}`; it must still parse (json.loads parity).
        let mut whole = JsonToolCallParser::new(DELIMITED_CONFIG);
        let whole_output = collect_chunks(
            &mut whole,
            &[r#"<tool_calls>{"function":"f","parameters":{"x":1} }</tool_calls>"#],
        );
        assert_eq!(whole_output.calls().len(), 1);
        assert_eq!(whole_output.calls()[0].name.as_deref(), Some("f"));
        assert_eq!(whole_output.calls()[0].arguments, r#"{"x":1}"#);

        // Same input, but the whitespace before the outer `}` is split across a
        // chunk boundary (exercises `ws0` returning Incomplete on `Partial`).
        let mut chunked = JsonToolCallParser::new(DELIMITED_CONFIG);
        let chunked_output = collect_chunks(
            &mut chunked,
            &[
                r#"<tool_calls>{"function":"f","parameters":{"x":1}"#,
                " ",
                "}</tool_calls>",
            ],
        );
        assert_eq!(chunked_output.calls().len(), 1);
        assert_eq!(chunked_output.calls()[0].arguments, r#"{"x":1}"#);
    }

    #[test]
    fn json_tool_call_delimiter_extracts_multiple_calls_in_one_block() {
        let input = build_tool_calls(&[
            build_tool_call("get_weather", r#"{"location":"Shanghai"}"#),
            build_tool_call("add", r#"{"x":1,"y":2}"#),
        ]);
        let mut parser = JsonToolCallParser::new(DELIMITED_CONFIG);

        let output = collect_chunks(&mut parser, &[&input]);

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
    fn json_tool_call_delimiter_can_arrive_in_later_chunk() {
        let mut parser = JsonToolCallParser::new(DELIMITED_CONFIG);
        let chunks = [
            r#"<tool_calls>{"function":"get_weather","parameters":{"location":"Shanghai"}}"#,
            " <\n",
            r#"{"function":"add","parameters":{"x":1,"y":2}}"#,
            "</tool_calls>",
        ];

        let output = collect_chunks(&mut parser, &chunks);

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
    fn json_tool_call_end_marker_wins_over_delimiter_prefix() {
        let mut parser = JsonToolCallParser::new(DELIMITED_CONFIG);
        let chunks = [
            r#"<tool_calls>{"function":"get_weather","parameters":{"location":"Shanghai"}}"#,
            " ",
            "</tool_calls> trailing text",
        ];

        let output = collect_chunks(&mut parser, &chunks);

        expect![[r#"
            ToolParserOutput {
                events: [
                    Text(
                        " trailing text",
                    ),
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 0,
                            name: Some(
                                "get_weather",
                            ),
                            arguments: "{\"location\":\"Shanghai\"}",
                        },
                    ),
                ],
            }
        "#]]
        .assert_debug_eq(&output);
    }
}
