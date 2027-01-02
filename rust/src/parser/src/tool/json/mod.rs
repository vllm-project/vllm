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
use winnow::combinator::{alt, seq};
use winnow::error::{AddContext, ContextError, ErrMode, ModalResult, StrContext, StrContextValue};
use winnow::prelude::*;
use winnow::stream::{Partial, Stream};
use winnow::token::literal;

use super::utils::{
    JsonObjectScanState, decode_json_str, json_object_member, json_str, parse_buffered_event,
    safe_text_len, safe_text_len_mul, take_json_object,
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
    ArgumentsStart,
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
    buffer: DecodedText,
    mode: JsonToolCallMode,
    active_tool_index: Option<usize>,
    emitted_tool_count: usize,
}

impl JsonToolCallParser {
    /// Create a marker-wrapped JSON tool-call parser.
    fn new(config: JsonToolCallConfig) -> Self {
        Self {
            config,
            buffer: DecodedText::default(),
            mode: JsonToolCallMode::Text,
            active_tool_index: None,
            emitted_tool_count: 0,
        }
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.append(chunk);
        let config = self.config;

        while let Some((event, consumed_len)) = parse_buffered_event(&self.buffer.text, |input| {
            parse_next_json_tool_call_event(input, &mut self.mode, config)
        })? {
            if let Some(event) = event {
                self.apply_event(event, output)?;
            }
            self.buffer.discard_prefix(consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        match &self.mode {
            JsonToolCallMode::Text => output.push_text(self.buffer.take()),
            JsonToolCallMode::Header
            | JsonToolCallMode::ArgumentsStart
            | JsonToolCallMode::Arguments { .. } => {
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
                output.push_text_prefix(&self.buffer, consumed_len);
            }
            JsonToolCallEvent::ToolCallStart => self.mode = JsonToolCallMode::Header,
            JsonToolCallEvent::ToolCallHeader { function_name } => {
                let tool_index = self.emitted_tool_count;
                self.emitted_tool_count += 1;
                self.active_tool_index = Some(tool_index);
                self.mode = JsonToolCallMode::ArgumentsStart;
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

    fn reset(&mut self) -> DecodedText {
        self.mode = JsonToolCallMode::Text;
        self.active_tool_index = None;
        self.emitted_tool_count = 0;
        std::mem::take(&mut self.buffer)
    }
}

/// The separator before the arguments advances the parser without emitting a delta.
fn parse_next_json_tool_call_event(
    input: &mut JsonToolInput<'_>,
    mode: &mut JsonToolCallMode,
    config: JsonToolCallConfig,
) -> ModalResult<Option<JsonToolCallEvent>> {
    match mode {
        JsonToolCallMode::Text => parse_text_event(input, config),
        JsonToolCallMode::Header => tool_call_name(input, config)
            .map(|function_name| JsonToolCallEvent::ToolCallHeader { function_name }),
        JsonToolCallMode::ArgumentsStart => {
            tool_call_arguments_start(input, config)?;
            *mode = JsonToolCallMode::Arguments {
                json_scan: JsonObjectScanState::default(),
            };
            return Ok(None);
        }
        JsonToolCallMode::Arguments { json_scan } => {
            parse_arguments_event(input, json_scan, config)
        }
    }
    .map(Some)
}

/// Parse a text-mode JSON tool-call event.
fn parse_text_event(
    input: &mut JsonToolInput<'_>,
    config: JsonToolCallConfig,
) -> ModalResult<JsonToolCallEvent> {
    alt((
        |input: &mut JsonToolInput<'_>| tool_call_start_event(input, config),
        |input: &mut JsonToolInput<'_>| safe_text_event(input, config),
    ))
    .parse_next(input)
}

/// Parse a marker-wrapped JSON tool-call start marker.
fn tool_call_start_event(
    input: &mut JsonToolInput<'_>,
    config: JsonToolCallConfig,
) -> ModalResult<JsonToolCallEvent> {
    seq!(
        _: |input: &mut JsonToolInput<'_>| match config.framed_start_marker {
            Some(marker) => alt((literal(marker), literal(config.start_marker))).void().parse_next(input),
            None => literal(config.start_marker).void().parse_next(input),
        },
        _: |input: &mut JsonToolInput<'_>| marker_whitespace(input, config),
    )
    .value(JsonToolCallEvent::ToolCallStart)
    .parse_next(input)
}

/// Parse a marker-wrapped JSON tool-call header before the raw arguments
/// payload.
pub(crate) fn tool_call_header_event(
    input: &mut JsonToolInput<'_>,
    config: JsonToolCallConfig,
) -> ModalResult<JsonToolCallEvent> {
    let function_name = tool_call_name(input, config)?;
    tool_call_arguments_start(input, config)?;
    Ok(JsonToolCallEvent::ToolCallHeader { function_name })
}

/// Parse a complete function name without waiting for the arguments key.
fn tool_call_name(
    input: &mut JsonToolInput<'_>,
    config: JsonToolCallConfig,
) -> ModalResult<String> {
    let (function_name,) = seq!(
        _: ws0,
        _: literal("{"),
        _: ws0,
        _: |input: &mut JsonToolInput<'_>| json_key(input, config.name_key),
        _: ws0,
        _: literal(":"),
        _: ws0,
        json_str,
    )
    .context(StrContext::Label(config.parser_name))
    .parse_next(input)?;
    Ok(function_name)
}

/// Parse a complete tool-call wrapper with members in any order.
///
/// Extra members are ignored, missing arguments default to `{}`, and the
/// arguments are returned verbatim from the wrapper.
pub(crate) fn complete_tool_call(
    wrapper: &str,
    config: JsonToolCallConfig,
) -> ModalResult<(String, String)> {
    let name_raw =
        json_object_member(wrapper, config.name_key)?.ok_or_else(|| invalid_tool_call(config))?;
    let name = decode_json_str(name_raw).map_err(|_| invalid_tool_call(config))?;
    let mut arguments = None;
    for key in config.arguments_key {
        let Some(raw) = json_object_member(wrapper, key)? else {
            continue;
        };
        if !raw.starts_with('{') {
            return Err(invalid_tool_call(config));
        }
        arguments = Some(raw.to_string());
        break;
    }
    Ok((name, arguments.unwrap_or_else(|| "{}".to_string())))
}

fn invalid_tool_call(config: JsonToolCallConfig) -> ErrMode<ContextError> {
    let mut error = ContextError::new();
    error.push(StrContext::Label(config.parser_name));
    error.push(StrContext::Expected(StrContextValue::Description(
        "valid JSON tool-call wrapper",
    )));
    ErrMode::Cut(error)
}

/// Validate the separator and arguments key before streaming the value.
fn tool_call_arguments_start(
    input: &mut JsonToolInput<'_>,
    config: JsonToolCallConfig,
) -> ModalResult<()> {
    seq!(
        _: ws0,
        _: literal(","),
        _: ws0,
        _: |input: &mut JsonToolInput<'_>| json_arguments_key(input, config.arguments_key),
        _: ws0,
        _: literal(":"),
        _: ws0,
    )
    .void()
    .context(StrContext::Label(config.parser_name))
    .parse_next(input)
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
) -> ModalResult<JsonToolCallEvent> {
    if json_scan.complete() {
        tool_call_close_event(input, config)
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
) -> ModalResult<JsonToolCallEvent> {
    seq!(_: ws0, _: literal("}")).parse_next(input)?;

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

/// Parse a safe text run before the next marker-wrapped JSON tool call.
fn safe_text_event(
    input: &mut JsonToolInput<'_>,
    config: JsonToolCallConfig,
) -> ModalResult<JsonToolCallEvent> {
    // Stop only where a tool call can start: with exact whitespace, a bare
    // start marker without it is text.
    let with_whitespace = |marker: &str| match config.marker_whitespace {
        JsonToolCallWhitespace::Optional => marker.to_string(),
        JsonToolCallWhitespace::Exact(whitespace) => format!("{marker}{whitespace}"),
    };
    let start_marker = with_whitespace(config.start_marker);
    match config.framed_start_marker {
        Some(marker) => safe_text_len_mul(input, &[with_whitespace(marker), start_marker]),
        None => safe_text_len(input, start_marker),
    }
    .map(|len| JsonToolCallEvent::Text { len })
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use vllm_tokenizer::DecodedText;

    use super::{
        JsonToolCallConfig, JsonToolCallParser, JsonToolCallWhitespace, complete_tool_call,
    };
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
    fn complete_tool_call_accepts_any_member_order_and_preserves_arguments() {
        let (name, arguments) = complete_tool_call(
            r#"{"nested":{"parameters":{}},"parameters": { "location" : "Shanghai}" },"function":"get_weather"}"#,
            DELIMITED_CONFIG,
        )
        .unwrap();
        assert_eq!(name, "get_weather");
        assert_eq!(arguments, r#"{ "location" : "Shanghai}" }"#);
    }

    #[test]
    fn complete_tool_call_defaults_missing_arguments() {
        let (name, arguments) =
            complete_tool_call(r#"{"function":"get_weather"}"#, DELIMITED_CONFIG).unwrap();
        assert_eq!(name, "get_weather");
        assert_eq!(arguments, "{}");
    }

    #[test]
    fn complete_tool_call_rejects_non_object_arguments() {
        assert!(
            complete_tool_call(
                r#"{"function":"get_weather","parameters":[1]}"#,
                DELIMITED_CONFIG,
            )
            .is_err()
        );
    }

    #[test]
    fn tool_name_streams_before_arguments_header_without_waiting_for_lookahead() {
        let mut parser = JsonToolCallParser::new(DELIMITED_CONFIG);
        let mut output = ToolParserOutput::default();
        parser
            .parse_into(
                DecodedText::unattributed(r#"<tool_calls>{"function":"get_"#),
                &mut output,
            )
            .unwrap();
        assert!(output.calls().is_empty());
        parser.parse_into(DecodedText::unattributed("weather\""), &mut output).unwrap();
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert!(output.calls()[0].arguments.is_empty());
        parser.finish().unwrap_err();

        for chunk in [
            ",",
            "\"parameters\"",
            ":",
            "{",
            "\"city\":\"Paris\"",
            "}}",
            "</tool_calls>",
        ] {
            parser.parse_into(DecodedText::unattributed(chunk), &mut output).unwrap();
        }
        output.append(parser.finish().unwrap());
        let output = output.coalesce();
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].arguments, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn early_name_keeps_arguments_header_validation_and_reset() {
        for suffix in [
            r#";"parameters":{}"#,
            r#","wrong":{}"#,
            r#","parameters" {}"#,
        ] {
            let mut parser = JsonToolCallParser::new(DELIMITED_CONFIG);
            let mut output = ToolParserOutput::default();
            parser
                .parse_into(
                    DecodedText::unattributed(r#"<tool_calls>{"function":"f""#),
                    &mut output,
                )
                .unwrap();
            assert_eq!(output.calls().len(), 1);
            assert!(parser.parse_into(DecodedText::unattributed(suffix), &mut output).is_err());
            assert!(output.calls()[0].arguments.is_empty());
            parser.reset();
            let recovered = collect_chunks(
                &mut parser,
                &[r#"<tool_calls>{"function":"g","parameters":{}}</tool_calls>"#],
            );
            assert_eq!(recovered.calls()[0].tool_index, 0);
            assert_eq!(recovered.calls()[0].name.as_deref(), Some("g"));
        }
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
                        DecodedText {
                            text: " trailing text",
                            attributions: [],
                        },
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
