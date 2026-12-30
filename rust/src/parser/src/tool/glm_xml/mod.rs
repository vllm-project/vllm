// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::DecodedText;
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, eof, repeat, seq, terminated};
use winnow::prelude::*;
use winnow::stream::{Partial, Stream};
use winnow::token::{literal, rest, take_until, take_while};

use super::parameters::ToolSchemas;
use super::utils::{incomplete, parse_buffered_event, safe_text_len_mul};
use super::{JsonStyle, Result, ToolCallDelta, ToolParserError, ToolParserOutput};
use crate::tool::Tool;

mod glm45_moe;
mod glm47_moe;

pub use glm45_moe::Glm45MoeToolParser;
pub use glm47_moe::Glm47MoeToolParser;

const TOOL_CALL_START: &str = "<tool_call>";
const FRAMED_TOOL_CALL_START: &str = "\n<tool_call>";
const TOOL_CALL_END: &str = "</tool_call>";
const ARG_KEY_START: &str = "<arg_key>";
const ARG_KEY_END: &str = "</arg_key>";
const ARG_VALUE_START: &str = "<arg_value>";
const ARG_VALUE_END: &str = "</arg_value>";

type GlmInput<'i> = Partial<&'i str>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum GlmMode {
    Text,
    ToolCall { end_scan: ToolCallEndScan },
    AfterToolCall,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ToolCallEndScan {
    scan_start: usize,
    in_arg_value: bool,
}

impl ToolCallEndScan {
    fn reset(&mut self) {
        self.scan_start = 0;
        self.in_arg_value = false;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Separator {
    /// GLM-4.5/4.6 format: function name must end at a newline before
    /// arguments.
    Newline,
    /// GLM-4.7 format: function name may end at whitespace or directly before
    /// `<arg_key>`.
    Flexible,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GlmEvent {
    Text {
        len: usize,
    },
    ToolCallStart,
    ToolCall {
        name: String,
        raw_params: Vec<(String, String)>,
    },
    IgnoredRest,
}

/// Tool parser core for GLM XML-style tool calls.
struct GlmXmlToolParser {
    buffer: DecodedText,
    mode: GlmMode,
    emitted_tool_count: usize,
    tool_parameters: ToolSchemas,
    separator: Separator,
}

impl GlmXmlToolParser {
    /// Create a GLM XML tool parser with a function-name separator.
    fn new(tools: &[Tool], separator: Separator) -> Self {
        Self {
            buffer: DecodedText::default(),
            mode: GlmMode::Text,
            emitted_tool_count: 0,
            tool_parameters: ToolSchemas::from_tools(tools),
            separator,
        }
    }

    /// Apply one parsed GLM event to parser state and output.
    fn apply_event(&mut self, event: GlmEvent, output: &mut ToolParserOutput) -> Result<()> {
        match event {
            GlmEvent::Text { len: consumed_len } => {
                output.push_text_prefix(&self.buffer, consumed_len);
            }
            GlmEvent::ToolCallStart => {
                self.mode = GlmMode::ToolCall {
                    end_scan: ToolCallEndScan::default(),
                };
            }
            GlmEvent::ToolCall { name, raw_params } => {
                self.mode = GlmMode::AfterToolCall;
                let arguments = self.tool_parameters.convert_params_with_schema(&name, raw_params);
                // The template renders JSON values with Python separators.
                let arguments = JsonStyle::Spaced
                    .to_string(&arguments)
                    .map_err(|error| parsing_failed!("failed to serialize arguments: {}", error))?;

                output.push_call(ToolCallDelta {
                    tool_index: self.emitted_tool_count,
                    name: Some(name),
                    arguments,
                });
                self.emitted_tool_count += 1;
            }
            GlmEvent::IgnoredRest => {}
        }
        Ok(())
    }

    fn reset(&mut self) -> DecodedText {
        self.mode = GlmMode::Text;
        self.emitted_tool_count = 0;
        std::mem::take(&mut self.buffer)
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.append(chunk);

        while let Some((event, consumed_len)) = parse_buffered_event(&self.buffer.text, |input| {
            parse_next_glm_event(input, &mut self.mode, self.separator)
        })? {
            self.apply_event(event, output)?;
            self.buffer.discard_prefix(consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        if !self.buffer.text.is_empty() {
            match self.mode {
                GlmMode::Text => output.push_text(self.buffer.take()),
                GlmMode::ToolCall { .. } => {
                    return Err(ToolParserError::IncompleteToolCall { parser: "GLM MoE" });
                }
                GlmMode::AfterToolCall => {}
            }
        }
        let _ = self.reset();
        Ok(output)
    }
}

/// Parse a GLM event for the current parser mode.
fn parse_next_glm_event(
    input: &mut GlmInput<'_>,
    mode: &mut GlmMode,
    separator: Separator,
) -> ModalResult<GlmEvent> {
    match mode {
        GlmMode::Text => parse_text_event(input, separator),
        GlmMode::ToolCall { end_scan } => tool_call_event(input, separator, end_scan),
        GlmMode::AfterToolCall => after_tool_call_event(input),
    }
}

/// Parse a text-mode GLM event.
fn parse_text_event(input: &mut GlmInput<'_>, separator: Separator) -> ModalResult<GlmEvent> {
    let framed_start = match separator {
        Separator::Newline => FRAMED_TOOL_CALL_START,
        Separator::Flexible => TOOL_CALL_START,
    };
    alt((
        literal(framed_start).value(GlmEvent::ToolCallStart),
        tool_call_start_event,
        |input: &mut GlmInput<'_>| {
            safe_text_len_mul(input, &[framed_start, TOOL_CALL_START])
                .map(|len| GlmEvent::Text { len })
        },
    ))
    .parse_next(input)
}

/// Parse a GLM tool-call start marker.
fn tool_call_start_event(input: &mut GlmInput<'_>) -> ModalResult<GlmEvent> {
    literal(TOOL_CALL_START).value(GlmEvent::ToolCallStart).parse_next(input)
}

/// Parse text after a completed GLM tool call.
fn after_tool_call_event(input: &mut GlmInput<'_>) -> ModalResult<GlmEvent> {
    ws0.void().parse_next(input)?;
    alt((tool_call_start_event, ignored_rest_event)).parse_next(input)
}

/// Parse a trailing rest after GLM tool calls.
fn ignored_rest_event(input: &mut GlmInput<'_>) -> ModalResult<GlmEvent> {
    rest.value(GlmEvent::IgnoredRest).parse_next(input)
}

/// Parse a complete GLM tool call.
fn tool_call_event(
    input: &mut GlmInput<'_>,
    separator: Separator,
    end_scan: &mut ToolCallEndScan,
) -> ModalResult<GlmEvent> {
    let body = take_tool_call_body(input, end_scan)?;
    let _: &str = literal(TOOL_CALL_END).parse_next(input)?;

    parse_tool_call_body(body, separator)
}

/// Find the closing tool-call marker outside `<arg_value>` elements.
fn take_tool_call_body<'i>(
    input: &mut GlmInput<'i>,
    end_scan: &mut ToolCallEndScan,
) -> ModalResult<&'i str> {
    let text = **input;
    if text.is_empty() {
        return incomplete();
    }
    let body_len = scan_tool_call_end(text, end_scan)?;
    Ok(input.next_slice(body_len))
}

enum MarkerSearch {
    Found { at: usize, index: usize },
    Pending(usize),
    Clear,
}

/// Scan for the earliest marker, holding back a possible partial suffix.
fn find_marker(text: &str, from: usize, markers: &[&str]) -> MarkerSearch {
    let mut found = None;
    for (index, marker) in markers.iter().enumerate() {
        if let Some(offset) = text[from..].find(marker) {
            let at = from + offset;
            if found.is_none_or(|(best, _)| at < best) {
                found = Some((at, index));
            }
        }
    }
    if let Some((at, index)) = found {
        return MarkerSearch::Found { at, index };
    }

    let max_prefix = markers.iter().map(|marker| marker.len().saturating_sub(1)).max().unwrap_or(0);
    let mut start = from.max(text.len().saturating_sub(max_prefix));
    while !text.is_char_boundary(start) {
        start += 1;
    }
    for (offset, _) in text[start..].char_indices() {
        let suffix = &text[start + offset..];
        if markers
            .iter()
            .any(|marker| suffix.len() < marker.len() && marker.starts_with(suffix))
        {
            return MarkerSearch::Pending(start + offset);
        }
    }
    MarkerSearch::Clear
}

fn scan_tool_call_end(text: &str, end_scan: &mut ToolCallEndScan) -> ModalResult<usize> {
    loop {
        let from = end_scan.scan_start;
        if end_scan.in_arg_value {
            match find_marker(text, from, &[ARG_VALUE_END]) {
                MarkerSearch::Found { at, .. } => {
                    end_scan.scan_start = at + ARG_VALUE_END.len();
                    end_scan.in_arg_value = false;
                }
                MarkerSearch::Pending(at) => {
                    end_scan.scan_start = at;
                    return incomplete();
                }
                MarkerSearch::Clear => {
                    end_scan.scan_start = text.len();
                    return incomplete();
                }
            }
        } else {
            match find_marker(text, from, &[ARG_VALUE_START, TOOL_CALL_END]) {
                MarkerSearch::Found { at, index: 0 } => {
                    end_scan.scan_start = at + ARG_VALUE_START.len();
                    end_scan.in_arg_value = true;
                }
                MarkerSearch::Found { at, .. } => {
                    end_scan.reset();
                    return Ok(at);
                }
                MarkerSearch::Pending(at) => {
                    end_scan.scan_start = at;
                    return incomplete();
                }
                MarkerSearch::Clear => {
                    end_scan.scan_start = text.len();
                    return incomplete();
                }
            }
        }
    }
}

/// Parse a GLM tool-call body.
fn parse_tool_call_body(body: &str, separator: Separator) -> ModalResult<GlmEvent> {
    let mut input = body;
    let (name, raw_params) = match separator {
        Separator::Newline => seq!(
            _: ws0,
            parse_newline_separated_function_name,
            parse_parameters,
            _: ws0,
            _: eof,
        )
        .parse_next(&mut input)?,
        Separator::Flexible => seq!(
            _: ws0,
            parse_flexible_function_name,
            parse_parameters,
            _: ws0,
            _: eof,
        )
        .parse_next(&mut input)?,
    };

    Ok(GlmEvent::ToolCall {
        name: name.to_string(),
        raw_params,
    })
}

/// Parse a GLM-4.5 newline-separated function name.
fn parse_newline_separated_function_name<'i>(input: &mut &'i str) -> ModalResult<&'i str> {
    terminated(take_until(1.., "\n"), "\n").map(str::trim).parse_next(input)
}

/// Parse a GLM-4.7 whitespace-or-tag-separated function name.
fn parse_flexible_function_name<'i>(input: &mut &'i str) -> ModalResult<&'i str> {
    terminated(
        take_while(1.., |ch: char| !ch.is_whitespace() && ch != '<'),
        ws0,
    )
    .parse_next(input)
}

/// Parse GLM argument key-value pairs.
fn parse_parameters(input: &mut &str) -> ModalResult<Vec<(String, String)>> {
    repeat(0.., terminated(parse_parameter, ws0)).parse_next(input)
}

/// Parse a GLM argument key-value pair.
fn parse_parameter(input: &mut &str) -> ModalResult<(String, String)> {
    let (key, value) = seq!(
        _: literal(ARG_KEY_START),
        take_until(1.., ARG_KEY_END),
        _: literal(ARG_KEY_END),
        _: ws0,
        _: literal(ARG_VALUE_START),
        take_until(0.., ARG_VALUE_END).verify(|value: &str| !swallows_next_tool_call(value)),
        _: literal(ARG_VALUE_END),
    )
    .parse_next(input)?;

    Ok((key.trim().to_string(), value.to_string()))
}

/// Detect an argument value that ran past the end of its own tool call
/// into the next one, e.g. when the closing `</arg_value>` of a value is
/// missing and another call follows. Such a value contains `</tool_call>`
/// followed by the next call's `<arg_value>`. Parsing it would silently merge
/// the two calls (the second value would win the shared key), so reject it
/// and let the whole call fail to parse, as it did before argument values
/// were skipped while scanning for the call end.
fn swallows_next_tool_call(value: &str) -> bool {
    value
        .find(TOOL_CALL_END)
        .is_some_and(|at| value[at + TOOL_CALL_END.len()..].contains(ARG_VALUE_START))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use thiserror_ext::AsReport;

    use super::{Glm45MoeToolParser, Glm47MoeToolParser};
    use crate::tool::test_utils::{
        collect_stream, skipped_special_token, split_by_chars, test_tokenizer, test_tools,
    };
    use crate::tool::{
        Tool, ToolParser, ToolParserContext, ToolParserOutput, ToolParserTestExt as _,
    };

    fn write_file_tools() -> Vec<Tool> {
        vec![Tool {
            name: "write_file".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "text": { "type": "string" }
                }
            }),
            strict: None,
            defer_loading: None,
        }]
    }

    fn glm47_parser(tools: &[Tool]) -> Box<dyn ToolParser> {
        Glm47MoeToolParser::create(ToolParserContext {
            tools,
            tokenizer: test_tokenizer(),
        })
        .unwrap()
    }

    fn glm45_tool_call(function_name: &str, params: &[(&str, &str)]) -> String {
        let params = params
            .iter()
            .map(|(name, value)| {
                format!("<arg_key>{name}</arg_key>\n<arg_value>{value}</arg_value>")
            })
            .collect::<Vec<_>>()
            .join("\n");
        format!("<tool_call>{function_name}\n{params}\n</tool_call>")
    }

    #[test]
    fn glm45_parse_complete_without_tool_call_keeps_text() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let output = parser.parse_complete("Hello, world!").unwrap();

        assert_eq!(output.normal_text(), "Hello, world!");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn glm45_parse_complete_extracts_single_tool_call() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let output = format!(
            "Let me search for that.\n{}",
            glm45_tool_call(
                "get_weather",
                &[("city", "Beijing"), ("date", "2024-12-25")]
            )
        );

        let output = parser.parse_complete(&output).unwrap();

        assert_eq!(output.normal_text(), "Let me search for that.");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({"city": "Beijing", "date": "2024-12-25"})
        );
    }

    #[test]
    fn glm_parse_complete_preserves_string_whitespace() {
        let tools = test_tools();
        let text = glm45_tool_call("get_weather", &[("city", "  Paris \n"), ("days", " 2 ")]);
        for mut parser in [
            Glm45MoeToolParser::create(ToolParserContext {
                tools: &tools,
                tokenizer: test_tokenizer(),
            })
            .unwrap(),
            Glm47MoeToolParser::create(ToolParserContext {
                tools: &tools,
                tokenizer: test_tokenizer(),
            })
            .unwrap(),
        ] {
            let output = parser.parse_complete(&text).unwrap();
            assert_eq!(
                serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
                json!({"city": "  Paris \n", "days": 2})
            );
        }
    }

    #[test]
    fn glm_streaming_preserves_string_whitespace() {
        let tools = test_tools();
        let text = glm45_tool_call("get_weather", &[("city", "  Paris \n"), ("days", " 2 ")]);
        for mut parser in [
            Glm45MoeToolParser::create(ToolParserContext {
                tools: &tools,
                tokenizer: test_tokenizer(),
            })
            .unwrap(),
            Glm47MoeToolParser::create(ToolParserContext {
                tools: &tools,
                tokenizer: test_tokenizer(),
            })
            .unwrap(),
        ] {
            let output = collect_stream(&mut *parser, &split_by_chars(&text, 7));
            assert_eq!(
                serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
                json!({"city": "  Paris \n", "days": 2})
            );
        }
    }

    #[test]
    fn glm47_preserves_literal_tool_call_end_in_arg_value() {
        let tools = write_file_tools();
        let text = "<tool_call>write_file<arg_key>path</arg_key><arg_value>docs/tool_calling.md</arg_value><arg_key>text</arg_key><arg_value>Example: <tool_call>write_file</tool_call> end</arg_value></tool_call>";
        let expected = json!({
            "path": "docs/tool_calling.md",
            "text": "Example: <tool_call>write_file</tool_call> end",
        });

        let mut parser = glm47_parser(&tools);
        let output = parser.parse_complete(text).unwrap();
        assert_eq!(output.normal_text(), "");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("write_file"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            expected
        );

        let whole = text.chars().count();
        for chunk_size in [1, 3, 7, whole] {
            let mut parser = glm47_parser(&tools);
            let output = collect_stream(&mut *parser, &split_by_chars(text, chunk_size));
            assert_eq!(output.normal_text(), "");
            assert_eq!(output.calls().len(), 1);
            assert_eq!(output.calls()[0].name.as_deref(), Some("write_file"));
            assert_eq!(
                serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn glm47_preserves_literal_tool_call_end_in_parallel_calls() {
        let tools = write_file_tools();
        let first = "<tool_call>write_file<arg_key>path</arg_key><arg_value>docs/tool_calling.md</arg_value><arg_key>text</arg_key><arg_value>Example: <tool_call>write_file</tool_call> end</arg_value></tool_call>";
        let second = "<tool_call>write_file<arg_key>path</arg_key><arg_value>docs/second.md</arg_value><arg_key>text</arg_key><arg_value>plain</arg_value></tool_call>";
        let text = format!("{first}{second}");
        let expected = [
            json!({
                "path": "docs/tool_calling.md",
                "text": "Example: <tool_call>write_file</tool_call> end",
            }),
            json!({
                "path": "docs/second.md",
                "text": "plain",
            }),
        ];

        let mut parser = glm47_parser(&tools);
        let output = parser.parse_complete(&text).unwrap();
        assert_eq!(output.calls().len(), 2);
        for (call, expected) in output.calls().iter().zip(&expected) {
            assert_eq!(call.name.as_deref(), Some("write_file"));
            assert_eq!(
                serde_json::from_str::<Value>(&call.arguments).unwrap(),
                *expected
            );
        }

        let whole = text.chars().count();
        for chunk_size in [1, 3, 7, whole] {
            let mut parser = glm47_parser(&tools);
            let output = collect_stream(&mut *parser, &split_by_chars(&text, chunk_size));
            assert_eq!(output.calls().len(), 2);
            for (call, expected) in output.calls().iter().zip(&expected) {
                assert_eq!(call.name.as_deref(), Some("write_file"));
                assert_eq!(
                    serde_json::from_str::<Value>(&call.arguments).unwrap(),
                    *expected
                );
            }
        }
    }

    #[test]
    fn glm47_runaway_arg_value_fails_to_parse() {
        let tools = write_file_tools();
        // The first call is missing the end of its `text` value and is
        // followed by another call: the open value runs into the second
        // call. Merging them would report the second file's text with the
        // first file's path, so the parse must fail instead.
        let text = "<tool_call>write_file<arg_key>path</arg_key><arg_value>a.txt</arg_value><arg_key>text</arg_key><arg_value>one</tool_call><tool_call>write_file<arg_key>path</arg_key><arg_value>b.txt</arg_value><arg_key>text</arg_key><arg_value>hi</arg_value></tool_call>";

        let mut parser = glm47_parser(&tools);
        let error = parser.parse_complete(text).unwrap_err();
        assert!(error.as_report().to_string().contains("tool parser parsing failed"));

        let whole = text.chars().count();
        for chunk_size in [1, 3, 7, whole] {
            let mut parser = glm47_parser(&tools);
            let mut error = None;
            for chunk in split_by_chars(text, chunk_size) {
                match parser.parse_chunk(&chunk) {
                    Ok(_) => {}
                    Err(err) => {
                        error = Some(err);
                        break;
                    }
                }
            }
            let error = error.expect("streaming must fail on the run-away value");
            assert!(error.as_report().to_string().contains("tool parser parsing failed"));
        }
    }

    #[test]
    fn glm45_runaway_arg_value_fails_to_parse() {
        // The same unclosed value in the GLM-4.5 layout.
        let text = "<tool_call>write_file\n<arg_key>path</arg_key>\n<arg_value>a.txt</arg_value>\n<arg_key>text</arg_key>\n<arg_value>one</tool_call><tool_call>write_file\n<arg_key>path</arg_key>\n<arg_value>b.txt</arg_value>\n<arg_key>text</arg_key>\n<arg_value>hi</arg_value>\n</tool_call>";

        let mut parser = Glm45MoeToolParser::new(&write_file_tools());
        let error = parser.parse_complete(text).unwrap_err();
        assert!(error.as_report().to_string().contains("tool parser parsing failed"));

        let mut parser = Glm45MoeToolParser::new(&write_file_tools());
        let mut error = None;
        for chunk in split_by_chars(text, 9) {
            match parser.parse_chunk(&chunk) {
                Ok(_) => {}
                Err(err) => {
                    error = Some(err);
                    break;
                }
            }
        }
        let error = error.expect("streaming must fail on the run-away value");
        assert!(error.as_report().to_string().contains("tool parser parsing failed"));
    }

    #[test]
    fn glm45_streaming_extracts_multiple_tool_calls() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let output = format!(
            "{}\n{}",
            glm45_tool_call("get_weather", &[("city", "Shanghai")]),
            glm45_tool_call("add", &[("x", "1"), ("y", "2")])
        );

        let chunks = split_by_chars(&output, 11);
        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.normal_text(), "");
        assert_eq!(output.calls().len(), 2);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[1].name.as_deref(), Some("add"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[1].arguments).unwrap(),
            json!({"x": 1, "y": 2})
        );
    }

    #[test]
    fn glm45_parse_complete_preserves_raw_closing_tag_text_in_arg_value() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let output = parser
            .parse_complete(&glm45_tool_call(
                "get_weather",
                &[
                    ("city", "Paris &lt;/arg_value&gt;&lt;/tool_call&gt;"),
                    ("date", "2026-05-08"),
                ],
            ))
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "city": "Paris &lt;/arg_value&gt;&lt;/tool_call&gt;",
                "date": "2026-05-08",
            })
        );
    }

    #[test]
    fn glm45_streaming_without_tool_call_emits_text_incrementally() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let output = collect_stream(&mut parser, &["hello ", "world"]);

        assert_eq!(output.normal_text(), "hello world");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn glm45_streaming_preserves_prefix_text() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let output = collect_stream(
            &mut parser,
            &[
                "Prefix ",
                &glm45_tool_call("get_weather", &[("city", "Hangzhou")]),
            ],
        );

        assert_eq!(output.normal_text(), "Prefix ");
        assert_eq!(output.calls().len(), 1);
    }

    #[test]
    fn glm45_streaming_handles_start_token_split_across_chunks() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());
        let output = collect_stream(
            &mut parser,
            &[
                "hello <tool",
                "_call>get_weather\n",
                "<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            ],
        );

        assert_eq!(output.normal_text(), "hello ");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
    }

    #[test]
    fn glm45_streaming_does_not_emit_incomplete_tool_call() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let output = parser.parse_chunk("<tool_call>get_weather\n<arg_key>city</arg_key>").unwrap();

        assert_eq!(output.normal_text(), "");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn glm45_finish_fails_incomplete_tool_call() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        parser.parse_chunk("<tool_call>get_weather\n<arg_key>city</arg_key>").unwrap();
        let error = parser.finish().unwrap_err();

        assert!(error.as_report().to_string().contains("incomplete GLM MoE tool call"));
    }

    /// A token the decoder skips after the opener adds no text, so `finish`
    /// treats the stream as it does a bare opener.
    #[test]
    fn glm45_finish_ignores_a_skipped_special_token_after_the_opener() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        parser.parse_chunk("<tool_call>").unwrap();
        parser
            .parse_into(skipped_special_token(), &mut ToolParserOutput::default())
            .unwrap();
        let output = parser.finish().unwrap();

        assert_eq!(output.normal_text(), "");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn glm45_malformed_tool_call_fails_fast() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let error = parser.parse_chunk("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>").unwrap_err();

        assert!(error.as_report().to_string().contains("tool parser parsing failed"));
    }

    #[test]
    fn glm45_streaming_ignores_trailing_text_after_tool_calls() {
        let mut parser = Glm45MoeToolParser::new(&test_tools());

        let output = collect_stream(
            &mut parser,
            &[&format!(
                "{}<|endoftext|>",
                glm45_tool_call("get_weather", &[("city", "Paris")])
            )],
        );

        assert_eq!(output.normal_text(), "");
        assert_eq!(output.calls().len(), 1);
    }
}
