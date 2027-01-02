// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod structural_tag;

use vllm_tokenizer::DecodedText;
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, delimited, eof, repeat, seq, terminated};
use winnow::prelude::*;
use winnow::stream::{Partial, Stream};
use winnow::token::{literal, rest, take_until};
use xgrammar_structural_tag::format::Format;

use super::parameters::ToolSchemas;
use super::utils::{
    MarkerStream as _, Scan, incomplete, parse_buffered_event, safe_text_len, scan_markers,
};
use super::{JsonStyle, Result, ToolCallDelta, ToolParser, ToolParserError, ToolParserOutput};
use crate::output_grammar::{self, OutputGrammarContext};
use crate::tool::Tool;

/// Wire-level HY tool-call dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HyDialect {
    V3,
    V4,
}

impl HyDialect {
    fn separator(self) -> &'static str {
        match self {
            Self::V3 => "\n",
            Self::V4 => "",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::V3 => "HY3",
            Self::V4 => "HY4",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HyToolMarkers {
    tool_calls_start: String,
    tool_calls_end: String,
    tool_call_start: String,
    tool_call_end: String,
    tool_sep: Option<String>,
    arg_key_start: String,
    arg_key_end: String,
    arg_value_start: String,
    arg_value_end: String,
}

impl HyToolMarkers {
    pub(crate) fn new(suffix: &str, dialect: HyDialect) -> Self {
        Self {
            tool_calls_start: format!("<tool_calls{suffix}>"),
            tool_calls_end: format!("</tool_calls{suffix}>"),
            tool_call_start: format!("<tool_call{suffix}>"),
            tool_call_end: format!("</tool_call{suffix}>"),
            tool_sep: (dialect == HyDialect::V3).then(|| format!("<tool_sep{suffix}>")),
            arg_key_start: format!("<arg_key{suffix}>"),
            arg_key_end: format!("</arg_key{suffix}>"),
            arg_value_start: format!("<arg_value{suffix}>"),
            arg_value_end: format!("</arg_value{suffix}>"),
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &str> {
        [
            Some(self.tool_calls_start.as_str()),
            Some(self.tool_calls_end.as_str()),
            Some(self.tool_call_start.as_str()),
            Some(self.tool_call_end.as_str()),
            self.tool_sep.as_deref(),
            Some(self.arg_key_start.as_str()),
            Some(self.arg_key_end.as_str()),
            Some(self.arg_value_start.as_str()),
            Some(self.arg_value_end.as_str()),
        ]
        .into_iter()
        .flatten()
    }
}

type HyInput<'i> = Partial<&'i str>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum HyMode {
    Text,
    ToolBlock { end_scan: ToolCallEndScan },
    Done,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ToolCallEndScan {
    scan_start: usize,
    /// Offset within the current tool-call body immediately after an unclosed
    /// `<arg_value...>` start marker, if any.
    open_arg_value_at: Option<usize>,
}

impl ToolCallEndScan {
    fn reset(&mut self) {
        self.scan_start = 0;
        self.open_arg_value_at = None;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HyEvent {
    Text {
        len: usize,
    },
    ToolBlockStart,
    ToolCall {
        name: String,
        raw_params: Vec<(String, String)>,
    },
    ToolBlockEnd,
    IgnoredRest,
}

/// Tool parser for HY XML-style tool calls.
///
/// Example tool call content:
///
/// ```text
/// <tool_calls>
/// <tool_call>get_weather<tool_sep>
/// <arg_key>city</arg_key><arg_value>Beijing</arg_value>
/// </tool_call>
/// </tool_calls>
/// ```
///
/// Arguments are emitted only after a full `<tool_call>` block is parsed.
/// HY marker tokens are added-vocabulary tokens rather than tokenizer special
/// tokens, so the default `preserve_special_tokens() == false` is sufficient.
pub(crate) struct HyToolParser {
    buffer: DecodedText,
    mode: HyMode,
    emitted_tool_count: usize,
    tool_parameters: ToolSchemas,
    dialect: HyDialect,
    markers: HyToolMarkers,
}

impl HyToolParser {
    /// Create a HY tool parser for one wire dialect.
    pub(crate) fn new(tools: &[Tool], suffix: &str, dialect: HyDialect) -> Self {
        Self {
            buffer: DecodedText::default(),
            mode: HyMode::Text,
            emitted_tool_count: 0,
            tool_parameters: ToolSchemas::from_tools(tools),
            dialect,
            markers: HyToolMarkers::new(suffix, dialect),
        }
    }

    /// Apply one parsed HY event to parser state and output.
    fn apply_event(&mut self, event: HyEvent, output: &mut ToolParserOutput) -> Result<()> {
        match event {
            HyEvent::Text { len: consumed_len } => {
                output.push_text_prefix(&self.buffer, consumed_len);
            }
            HyEvent::ToolBlockStart => {
                self.mode = HyMode::ToolBlock {
                    end_scan: ToolCallEndScan::default(),
                };
            }
            HyEvent::ToolCall { name, raw_params } => {
                for (_, value) in &raw_params {
                    if has_unclosed_arg_value_call_bleed(value, &self.markers, self.dialect) {
                        return Err(parsing_failed!(
                            "unclosed {} bled into subsequent {}",
                            self.markers.arg_value_start,
                            self.markers.tool_call_start
                        ));
                    }
                }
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
            HyEvent::ToolBlockEnd => self.mode = HyMode::Done,
            HyEvent::IgnoredRest => {}
        }
        Ok(())
    }
}

// No `create`: suffix discovery belongs to the unified HY parser so its
// reasoning and tool delimiters always use the same tokenizer-derived value.
impl ToolParser for HyToolParser {
    fn build_call_format(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<Format>> {
        structural_tag::call_format(&self.markers, self.dialect, ctx)
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.append(chunk);

        while let Some((event, consumed_len)) = parse_buffered_event(&self.buffer.text, |input| {
            parse_next_hy_event(input, &mut self.mode, &self.markers, self.dialect)
        })? {
            self.apply_event(event, output)?;
            self.buffer.discard_prefix(consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        match &self.mode {
            HyMode::Text => output.push_text(self.buffer.take()),
            HyMode::ToolBlock { end_scan } => {
                if let Some(open_at) = end_scan.open_arg_value_at {
                    let unclosed_before_end = self
                        .buffer
                        .text
                        .trim_start_matches([' ', '\t', '\r', '\n'])
                        .strip_prefix(self.markers.tool_call_start.as_str())
                        .and_then(|body| body.get(open_at..))
                        .is_some_and(|rest| rest.contains(&self.markers.tool_call_end));
                    if unclosed_before_end {
                        return Err(parsing_failed!(
                            "unclosed {} before {}",
                            self.markers.arg_value_start,
                            self.markers.tool_call_end
                        ));
                    }
                }
                return Err(ToolParserError::IncompleteToolCall {
                    parser: self.dialect.label(),
                });
            }
            HyMode::Done => {}
        }
        let _ = self.reset();
        Ok(output)
    }

    fn reset(&mut self) -> DecodedText {
        self.mode = HyMode::Text;
        self.emitted_tool_count = 0;
        std::mem::take(&mut self.buffer)
    }
}

/// Parse a HY event for the current parser mode.
fn parse_next_hy_event(
    input: &mut HyInput<'_>,
    mode: &mut HyMode,
    markers: &HyToolMarkers,
    dialect: HyDialect,
) -> ModalResult<HyEvent> {
    match mode {
        HyMode::Text => parse_text_event(input, markers),
        HyMode::ToolBlock { end_scan } => parse_tool_block_event(input, end_scan, markers, dialect),
        HyMode::Done => ignored_rest_event(input),
    }
}

/// Parse a text-mode HY event.
fn parse_text_event(input: &mut HyInput<'_>, markers: &HyToolMarkers) -> ModalResult<HyEvent> {
    alt((
        |input: &mut HyInput<'_>| tool_block_start_event(input, markers),
        |input: &mut HyInput<'_>| safe_text_event(input, markers),
    ))
    .parse_next(input)
}

/// Parse a HY tool-block start marker.
fn tool_block_start_event(
    input: &mut HyInput<'_>,
    markers: &HyToolMarkers,
) -> ModalResult<HyEvent> {
    literal(markers.tool_calls_start.as_str())
        .value(HyEvent::ToolBlockStart)
        .parse_next(input)
}

/// Parse a safe text run before the next HY marker.
fn safe_text_event(input: &mut HyInput<'_>, markers: &HyToolMarkers) -> ModalResult<HyEvent> {
    safe_text_len(input, &markers.tool_calls_start).map(|len| HyEvent::Text { len })
}

/// Parse one event inside a HY tool block.
fn parse_tool_block_event(
    input: &mut HyInput<'_>,
    end_scan: &mut ToolCallEndScan,
    markers: &HyToolMarkers,
    dialect: HyDialect,
) -> ModalResult<HyEvent> {
    alt((
        |input: &mut HyInput<'_>| tool_block_end_event(input, markers),
        |input: &mut HyInput<'_>| tool_call_event(input, end_scan, markers, dialect),
    ))
    .parse_next(input)
}

/// Parse a HY tool-block end marker.
fn tool_block_end_event(input: &mut HyInput<'_>, markers: &HyToolMarkers) -> ModalResult<HyEvent> {
    (ws0, literal(markers.tool_calls_end.as_str()))
        .value(HyEvent::ToolBlockEnd)
        .parse_next(input)
}

/// Parse a complete HY tool-call block.
fn tool_call_event(
    input: &mut HyInput<'_>,
    end_scan: &mut ToolCallEndScan,
    markers: &HyToolMarkers,
    dialect: HyDialect,
) -> ModalResult<HyEvent> {
    let _: &str = ws0.parse_next(input)?;
    let _: &str = literal(markers.tool_call_start.as_str()).parse_next(input)?;
    let body = take_tool_call_body(input, end_scan, markers)?;
    let _: &str = literal(markers.tool_call_end.as_str()).parse_next(input)?;
    let mut body_input = body;
    let (name, params) = parse_tool_call_body(&mut body_input, markers, dialect)?;
    let raw_params = parse_tool_call_params(params, markers)?;

    Ok(HyEvent::ToolCall {
        name: name.trim().to_string(),
        raw_params,
    })
}

/// Take a HY tool-call body up to the first closing tool-call marker outside
/// any `<arg_value...>` element, resuming from the last scan checkpoint.
fn take_tool_call_body<'i>(
    input: &mut HyInput<'i>,
    end_scan: &mut ToolCallEndScan,
    markers: &HyToolMarkers,
) -> ModalResult<&'i str> {
    if input.eof_offset() == 0 {
        return incomplete();
    }

    let start = input.offset();
    loop {
        let from = start + end_scan.scan_start;
        if end_scan.open_arg_value_at.is_some() {
            match scan_markers(input, &[markers.arg_value_end.as_str()], from)? {
                Scan::Found { at, .. } => {
                    end_scan.scan_start = (at - start) + markers.arg_value_end.len();
                    end_scan.open_arg_value_at = None;
                }
                Scan::Pending(at) | Scan::Clear(at) => {
                    end_scan.scan_start = at - start;
                    return incomplete();
                }
            }
        } else {
            let search = [
                markers.arg_value_start.as_str(),
                markers.tool_call_end.as_str(),
            ];
            match scan_markers(input, &search, from)? {
                Scan::Found { at, index: 0 } => {
                    let body_offset = (at - start) + markers.arg_value_start.len();
                    end_scan.scan_start = body_offset;
                    end_scan.open_arg_value_at = Some(body_offset);
                }
                Scan::Found { at, .. } => {
                    end_scan.reset();
                    return Ok(input.next_slice(at - start));
                }
                Scan::Pending(at) | Scan::Clear(at) => {
                    end_scan.scan_start = at - start;
                    return incomplete();
                }
            }
        }
    }
}

/// Parse a complete HY tool-call body according to its dialect.
fn parse_tool_call_body<'i>(
    input: &mut &'i str,
    markers: &HyToolMarkers,
    dialect: HyDialect,
) -> ModalResult<(&'i str, &'i str)> {
    match dialect {
        HyDialect::V3 => {
            let tool_sep = markers.tool_sep.as_deref().expect("HY3 has a tool separator");
            terminated(
                seq!(
                    take_until(0.., tool_sep),
                    _: literal(tool_sep),
                    rest,
                ),
                eof,
            )
            .parse_next(input)
        }
        HyDialect::V4 => terminated(
            alt((
                seq!(take_until(0.., markers.arg_key_start.as_str()), rest,),
                rest.map(|name| (name, "")),
            )),
            eof,
        )
        .parse_next(input),
    }
}

/// Parse all parameter blocks inside a complete HY tool call.
fn parse_tool_call_params(
    tool_call_body: &str,
    markers: &HyToolMarkers,
) -> ModalResult<Vec<(String, String)>> {
    let mut input = tool_call_body;
    delimited(
        ws0,
        repeat(
            0..,
            terminated(|input: &mut &str| parameter(input, markers), ws0),
        ),
        eof,
    )
    .parse_next(&mut input)
}

/// Parse a HY argument key/value block.
fn parameter(input: &mut &str, markers: &HyToolMarkers) -> ModalResult<(String, String)> {
    let (name, value) = seq!(
        _: literal(markers.arg_key_start.as_str()),
        take_until(0.., markers.arg_key_end.as_str()),
        _: literal(markers.arg_key_end.as_str()),
        _: ws0,
        _: literal(markers.arg_value_start.as_str()),
        take_until(0.., markers.arg_value_end.as_str()),
        _: literal(markers.arg_value_end.as_str()),
    )
    .parse_next(input)?;

    // Argument names are exact schema keys, including surrounding whitespace.
    Ok((name.to_string(), value.to_string()))
}

/// Whether a parsed `<arg_value...>` text contains an unclosed-value bleed
/// across `</tool_call...>` into a subsequent `<tool_call...>` whose header
/// opens another `<arg_key...>...</arg_key...><arg_value...>`.
///
/// Only inspects values that contain `tool_call_end`, keeping the common path
/// O(1) and large values linear.
fn has_unclosed_arg_value_call_bleed(
    value: &str,
    markers: &HyToolMarkers,
    dialect: HyDialect,
) -> bool {
    let mut rest = value;
    while let Some(end_idx) = rest.find(&markers.tool_call_end) {
        let after_end = &rest[end_idx + markers.tool_call_end.len()..];
        let trimmed = after_end.trim_start_matches([' ', '\t', '\r', '\n']);
        if let Some(after_start) = trimmed.strip_prefix(&markers.tool_call_start)
            && starts_with_tool_call_param_prefix(after_start, markers, dialect)
        {
            return true;
        }
        rest = after_end;
    }
    false
}

/// Whether `text` (immediately after `<tool_call...>`) begins with a valid HY
/// tool-call header followed by `<arg_key...>...</arg_key...><arg_value...>`.
fn starts_with_tool_call_param_prefix(
    text: &str,
    markers: &HyToolMarkers,
    dialect: HyDialect,
) -> bool {
    let after_header = match dialect {
        HyDialect::V3 => {
            let tool_sep = markers.tool_sep.as_deref().expect("HY3 has a tool separator");
            let Some((name, after_sep)) = text.split_once(tool_sep) else {
                return false;
            };
            if name.trim().is_empty() || name.contains('<') {
                return false;
            }
            after_sep.trim_start_matches([' ', '\t', '\r', '\n'])
        }
        HyDialect::V4 => {
            let Some((name, _)) = text.split_once(&markers.arg_key_start) else {
                return false;
            };
            if name.trim().is_empty() || name.contains('<') {
                return false;
            }
            &text[name.len()..]
        }
    };

    let Some(after_key_start) = after_header.strip_prefix(&markers.arg_key_start) else {
        return false;
    };
    let Some((key, after_key_end)) = after_key_start.split_once(&markers.arg_key_end) else {
        return false;
    };
    if key.is_empty() || key.contains('<') {
        return false;
    }
    after_key_end
        .trim_start_matches([' ', '\t', '\r', '\n'])
        .starts_with(&markers.arg_value_start)
}

/// Parse ignored rest after the HY tool block ends.
fn ignored_rest_event(input: &mut HyInput<'_>) -> ModalResult<HyEvent> {
    rest.value(HyEvent::IgnoredRest).parse_next(input)
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::{Value, json};
    use thiserror_ext::AsReport;
    use vllm_tokenizer::DecodedText;

    use super::{HyDialect, HyToolParser, ToolParser};
    use crate::tool::test_utils::{collect_stream, split_by_chars, test_tools};
    use crate::tool::{Tool, ToolParserOutput, ToolParserTestExt as _};

    fn build_tool_call(function_name: &str, params: &[(&str, &str)]) -> String {
        let params = params
            .iter()
            .map(|(name, value)| format!("<arg_key>{name}</arg_key><arg_value>{value}</arg_value>"))
            .collect::<Vec<_>>()
            .join("\n");
        format!("<tool_call>{function_name}<tool_sep>{params}</tool_call>")
    }

    fn build_tool_calls(tool_calls: &[String]) -> String {
        format!("<tool_calls>\n{}\n</tool_calls>", tool_calls.join("\n"))
    }

    fn parsed_arguments(output: &ToolParserOutput, index: usize) -> Value {
        serde_json::from_str(&output.calls()[index].arguments).unwrap()
    }

    #[test]
    fn hy_v3_does_not_preserve_special_tokens() {
        let parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);

        assert!(!parser.preserve_special_tokens());
    }

    #[test]
    fn hy_v3_parse_complete_without_tool_call_keeps_text() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser.parse_complete("This is a plain response.").unwrap();

        assert_eq!(output.normal_text(), "This is a plain response.");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn hy_v3_parse_complete_extracts_zero_arg_inline_tool_call() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(
                "<tool_calls><tool_call>get_current_date<tool_sep></tool_call></tool_calls>",
            )
            .unwrap();

        assert_eq!(output.normal_text(), "");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_current_date"));
        assert_eq!(parsed_arguments(&output, 0), json!({}));
    }

    #[test]
    fn hy_v3_parse_complete_extracts_zero_arg_newline_tool_call() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(
                "<tool_calls>\n<tool_call>get_current_date<tool_sep>\n</tool_call>\n</tool_calls>",
            )
            .unwrap();

        assert_eq!(output.calls()[0].name.as_deref(), Some("get_current_date"));
        assert_eq!(parsed_arguments(&output, 0), json!({}));
    }

    #[test]
    fn hy_v3_parse_complete_extracts_arguments_on_same_line() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(
                "<tool_calls><tool_call>get_weather<tool_sep><arg_key>city</arg_key><arg_value>Beijing</arg_value><arg_key>date</arg_key><arg_value>2026-03-30</arg_value></tool_call></tool_calls>",
            )
            .unwrap();

        assert_eq!(
            parsed_arguments(&output, 0),
            json!({ "city": "Beijing", "date": "2026-03-30" })
        );
    }

    #[test]
    fn hy_v3_parse_complete_extracts_arguments_with_newlines() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(&build_tool_calls(&[build_tool_call(
                "get_weather",
                &[("city", "Beijing"), ("date", "2026-03-30")],
            )]))
            .unwrap();

        assert_eq!(
            parsed_arguments(&output, 0),
            json!({ "city": "Beijing", "date": "2026-03-30" })
        );
    }

    #[test]
    fn hy_v3_parse_complete_preserves_prefix_and_ignores_trailing_text() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(&format!(
                "Checking.{} trailing text",
                build_tool_calls(&[build_tool_call("get_current_date", &[])])
            ))
            .unwrap();

        assert_eq!(output.normal_text(), "Checking.");
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_current_date"));
    }

    #[test]
    fn hy_v3_parse_complete_extracts_multiple_tool_calls_in_one_block() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(&build_tool_calls(&[
                build_tool_call(
                    "get_weather",
                    &[("city", "Beijing"), ("date", "2026-03-30")],
                ),
                build_tool_call(
                    "get_weather",
                    &[("city", "Hangzhou"), ("date", "2026-03-30")],
                ),
            ]))
            .unwrap();

        expect![[r#"
            ToolParserOutput {
                events: [
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 0,
                            name: Some(
                                "get_weather",
                            ),
                            arguments: "{\"city\": \"Beijing\", \"date\": \"2026-03-30\"}",
                        },
                    ),
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 1,
                            name: Some(
                                "get_weather",
                            ),
                            arguments: "{\"city\": \"Hangzhou\", \"date\": \"2026-03-30\"}",
                        },
                    ),
                ],
            }
        "#]]
        .assert_debug_eq(&output);
    }

    #[test]
    fn hy_v3_parse_complete_converts_schema_types() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let output = parser
            .parse_complete(&build_tool_calls(&[build_tool_call(
                "convert",
                &[
                    ("whole", "5.3"),
                    ("flag", "true"),
                    ("payload", r#"{"k":1}"#),
                    ("items", "[1,2]"),
                ],
            )]))
            .unwrap();

        assert_eq!(
            parsed_arguments(&output, 0),
            json!({
                "whole": 5.3,
                "flag": true,
                "payload": { "k": 1 },
                "items": [1, 2]
            })
        );
    }

    #[test]
    fn hy_v4_parse_complete_converts_undeclared_keys_by_additional_properties() {
        let tools = [Tool {
            name: "tally".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "additionalProperties": { "type": "integer" }
            }),
            strict: None,
            defer_loading: None,
        }];
        let output = HyToolParser::new(&tools, "", HyDialect::V4)
            .parse_complete(
                "<tool_calls><tool_call>tally<arg_key>b-c</arg_key><arg_value>2</arg_value></tool_call></tool_calls>",
            )
            .unwrap();

        assert_eq!(parsed_arguments(&output, 0), json!({ "b-c": 2 }));
    }

    #[test]
    fn hy_v3_streaming_without_tool_call_emits_text_incrementally() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let mut output = ToolParserOutput::default();

        output.append(parser.parse_chunk("This is ").unwrap());
        output.append(parser.parse_chunk("a plain ").unwrap());
        output.append(parser.parse_chunk("response.").unwrap());
        output.append(parser.finish().unwrap());

        assert_eq!(output.normal_text(), "This is a plain response.");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn hy_v3_streaming_extracts_zero_arg_tool_call() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let chunks = [
            "<tool_calls>",
            "\n<tool_call>",
            "get_current_date",
            "<tool_sep>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ];

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_current_date"));
        assert_eq!(parsed_arguments(&output, 0), json!({}));
    }

    #[test]
    fn hy_v3_streaming_extracts_arguments() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let chunks = [
            "<tool_calls>",
            "\n<tool_call>",
            "get_weather",
            "<tool_sep>",
            "\n<arg_key>city</arg_key>",
            "\n<arg_value>Beijing</arg_value>",
            "\n<arg_key>date</arg_key>",
            "\n<arg_value>2026-03-30</arg_value>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ];

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            parsed_arguments(&output, 0),
            json!({ "city": "Beijing", "date": "2026-03-30" })
        );
    }

    #[test]
    fn hy_v3_streaming_preserves_prefix_text() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let chunks = [
            "Checking.",
            "<tool_calls>",
            "\n<tool_call>",
            "get_current_date",
            "<tool_sep>",
            "\n</tool_call>",
            "\n</tool_calls>",
        ];

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.normal_text(), "Checking.");
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_current_date"));
    }

    #[test]
    fn hy_v3_streaming_extracts_multiple_tool_calls_in_one_block() {
        let input = build_tool_calls(&[
            build_tool_call(
                "get_weather",
                &[("city", "Beijing"), ("date", "2026-03-30")],
            ),
            build_tool_call(
                "get_weather",
                &[("city", "Hangzhou"), ("date", "2026-03-30")],
            ),
        ]);
        let chunks = split_by_chars(&input, 9);
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.calls().len(), 2);
        assert_eq!(parsed_arguments(&output, 0)["city"], json!("Beijing"));
        assert_eq!(parsed_arguments(&output, 1)["city"], json!("Hangzhou"));
    }

    #[test]
    fn hy_v3_streaming_handles_start_marker_split_across_chunks() {
        let input = format!(
            "hello {}",
            build_tool_calls(&[build_tool_call("get_weather", &[("city", "Beijing")])])
        );
        let chunks = split_by_chars(&input, 5);
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.normal_text(), "hello ");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(parsed_arguments(&output, 0), json!({ "city": "Beijing" }));
    }

    #[test]
    fn hy_v3_streaming_does_not_emit_incomplete_tool_call() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let mut output = ToolParserOutput::default();

        parser
            .parse_into(
                DecodedText::unattributed(
                    "<tool_calls><tool_call>get_weather<tool_sep><arg_key>city</arg_key><arg_value>Bei",
                ),
                &mut output,
            )
            .unwrap();

        assert_eq!(output.normal_text(), "");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn hy_v3_finish_fails_incomplete_tool_call() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        parser.parse_chunk("<tool_calls><tool_call>get_weather<tool_sep>").unwrap();

        let error = parser.finish().unwrap_err();

        expect!["incomplete HY3 tool call"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn hy_v3_malformed_tool_call_fails_fast() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        let error = parser
            .parse_complete(
                "<tool_calls><tool_call>get_weather<tool_sep><arg_key>city</arg_key><arg_value>Beijing</tool_call></tool_calls>",
            )
            .unwrap_err();

        assert!(error.to_report_string().starts_with("tool parser parsing failed:"));
    }

    #[test]
    fn hy_v4_parse_complete_extracts_compact_calls_with_and_without_arguments() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V4);
        let output = parser
            .parse_complete(
                "<tool_calls><tool_call>get_weather<arg_key>city</arg_key><arg_value>Beijing</arg_value><arg_key>date</arg_key><arg_value>2026-03-30</arg_value></tool_call><tool_call>get_current_date</tool_call></tool_calls>",
            )
            .unwrap();

        expect![[r#"
            ToolParserOutput {
                events: [
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 0,
                            name: Some(
                                "get_weather",
                            ),
                            arguments: "{\"city\": \"Beijing\", \"date\": \"2026-03-30\"}",
                        },
                    ),
                    ToolCall(
                        ToolCallDelta {
                            tool_index: 1,
                            name: Some(
                                "get_current_date",
                            ),
                            arguments: "{}",
                        },
                    ),
                ],
            }
        "#]]
        .assert_debug_eq(&output);
    }

    #[test]
    fn hy_v4_streaming_handles_markers_split_across_chunks() {
        let input = "prefix<tool_calls><tool_call>get_weather<arg_key>city</arg_key><arg_value>上海</arg_value></tool_call><tool_call>get_current_date</tool_call></tool_calls>";
        let chunks = split_by_chars(input, 7);
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V4);

        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.normal_text(), "prefix");
        assert_eq!(output.calls().len(), 2);
        assert_eq!(parsed_arguments(&output, 0), json!({ "city": "上海" }));
        assert_eq!(output.calls()[1].name.as_deref(), Some("get_current_date"));
        assert_eq!(parsed_arguments(&output, 1), json!({}));
    }

    #[test]
    fn hy_v4_finish_reports_its_dialect_for_incomplete_calls() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V4);
        parser.parse_chunk("<tool_calls><tool_call>get_weather").unwrap();

        let error = parser.finish().unwrap_err();

        expect!["incomplete HY4 tool call"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn hy_v4_malformed_argument_pair_fails_fast() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V4);
        let error = parser
            .parse_complete(
                "<tool_calls><tool_call>get_weather<arg_key>city</arg_key>Beijing</tool_call></tool_calls>",
            )
            .unwrap_err();

        assert!(error.to_report_string().starts_with("tool parser parsing failed:"));
    }

    #[test]
    fn whitespace_distinguishes_argument_names() {
        let tools = [Tool {
            name: "record".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "count": { "type": "string" },
                    " count ": { "type": "integer" }
                }
            }),
            strict: None,
            defer_loading: None,
        }];
        let cases = [
            (
                HyDialect::V3,
                "<tool_calls>\n<tool_call>record<tool_sep>\n<arg_key>count</arg_key><arg_value>2</arg_value>\n<arg_key> count </arg_key><arg_value>7</arg_value>\n</tool_call>\n</tool_calls>",
            ),
            (
                HyDialect::V4,
                "<tool_calls><tool_call>record<arg_key>count</arg_key><arg_value>2</arg_value><arg_key> count </arg_key><arg_value>7</arg_value></tool_call></tool_calls>",
            ),
        ];

        for (dialect, input) in cases {
            let expected = json!({ "count": "2", " count ": 7 });

            let output = HyToolParser::new(&tools, "", dialect).parse_complete(input).unwrap();
            assert_eq!(
                parsed_arguments(&output, 0),
                expected,
                "{dialect:?} complete"
            );

            let mut parser = HyToolParser::new(&tools, "", dialect);
            let output = collect_stream(&mut parser, &split_by_chars(input, 1));
            assert_eq!(
                parsed_arguments(&output, 0),
                expected,
                "{dialect:?} streaming"
            );
        }
    }

    #[test]
    fn hy_v3_preserves_embedded_tool_call_end_in_arg_value() {
        let tools = [Tool {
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
        }];
        let expected = json!({
            "path": "notes.txt",
            "text": "The call ends with </tool_call:opensource> and then stops.",
        });
        let input = concat!(
            "<tool_calls:opensource>\n",
            "<tool_call:opensource>write_file<tool_sep:opensource>\n",
            "<arg_key:opensource>path</arg_key:opensource>\n",
            "<arg_value:opensource>notes.txt</arg_value:opensource>\n",
            "<arg_key:opensource>text</arg_key:opensource>\n",
            "<arg_value:opensource>The call ends with </tool_call:opensource> and then stops.</arg_value:opensource>\n",
            "</tool_call:opensource>\n",
            "</tool_calls:opensource>",
        );

        let mut parser = HyToolParser::new(&tools, ":opensource", HyDialect::V3);
        let output = parser.parse_complete(input).unwrap();
        assert_eq!(output.normal_text(), "");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("write_file"));
        assert_eq!(parsed_arguments(&output, 0), expected);

        let whole = input.chars().count();
        for chunk_size in [1, 3, 7, whole] {
            let mut parser = HyToolParser::new(&tools, ":opensource", HyDialect::V3);
            let output = collect_stream(&mut parser, &split_by_chars(input, chunk_size));
            assert_eq!(output.normal_text(), "");
            assert_eq!(output.calls().len(), 1);
            assert_eq!(output.calls()[0].name.as_deref(), Some("write_file"));
            assert_eq!(
                parsed_arguments(&output, 0),
                expected,
                "chunk_size={chunk_size}"
            );
        }
    }

    #[test]
    fn hy_v3_and_v4_preserve_embedded_tool_call_end_in_parallel_calls() {
        let tools = [Tool {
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
        }];
        let expected = [
            json!({
                "path": "docs.md",
                "text": "Example: <arg_value>nested</tool_call> end",
            }),
            json!({
                "path": "second.md",
                "text": "plain",
            }),
        ];
        let cases = [
            (
                HyDialect::V3,
                concat!(
                    "<tool_calls>\n",
                    "<tool_call>write_file<tool_sep>\n",
                    "<arg_key>path</arg_key><arg_value>docs.md</arg_value>\n",
                    "<arg_key>text</arg_key><arg_value>Example: <arg_value>nested</tool_call> end</arg_value>\n",
                    "</tool_call>\n",
                    "<tool_call>write_file<tool_sep>\n",
                    "<arg_key>path</arg_key><arg_value>second.md</arg_value>\n",
                    "<arg_key>text</arg_key><arg_value>plain</arg_value>\n",
                    "</tool_call>\n",
                    "</tool_calls>",
                ),
            ),
            (
                HyDialect::V4,
                concat!(
                    "<tool_calls>",
                    "<tool_call>write_file",
                    "<arg_key>path</arg_key><arg_value>docs.md</arg_value>",
                    "<arg_key>text</arg_key><arg_value>Example: <arg_value>nested</tool_call> end</arg_value>",
                    "</tool_call>",
                    "<tool_call>write_file",
                    "<arg_key>path</arg_key><arg_value>second.md</arg_value>",
                    "<arg_key>text</arg_key><arg_value>plain</arg_value>",
                    "</tool_call>",
                    "</tool_calls>",
                ),
            ),
        ];

        for (dialect, input) in cases {
            let output = HyToolParser::new(&tools, "", dialect).parse_complete(input).unwrap();
            assert_eq!(output.calls().len(), 2, "{dialect:?} complete");
            for (index, want) in expected.iter().enumerate() {
                assert_eq!(output.calls()[index].name.as_deref(), Some("write_file"));
                assert_eq!(
                    parsed_arguments(&output, index),
                    *want,
                    "{dialect:?} complete[{index}]"
                );
            }

            for chunk_size in [1, 5, 11] {
                let mut parser = HyToolParser::new(&tools, "", dialect);
                let output = collect_stream(&mut parser, &split_by_chars(input, chunk_size));
                assert_eq!(
                    output.calls().len(),
                    2,
                    "{dialect:?} chunk_size={chunk_size}"
                );
                for (index, want) in expected.iter().enumerate() {
                    assert_eq!(output.calls()[index].name.as_deref(), Some("write_file"));
                    assert_eq!(
                        parsed_arguments(&output, index),
                        *want,
                        "{dialect:?} chunk_size={chunk_size}[{index}]"
                    );
                }
            }
        }
    }

    #[test]
    fn hy_v3_truncated_arg_after_embedded_tool_call_end_is_incomplete() {
        let mut parser = HyToolParser::new(&test_tools(), "", HyDialect::V3);
        parser
            .parse_chunk(
                "<tool_calls><tool_call>get_weather<tool_sep>\
                 <arg_key>city</arg_key><arg_value>has </tool_call> text</arg_value>\
                 <arg_key>date</arg_key><arg_value>2026-",
            )
            .unwrap();

        let error = parser.finish().unwrap_err();
        expect!["incomplete HY3 tool call"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn hy_v3_and_v4_reject_unclosed_arg_value_bleeding_into_next_call() {
        let tools = [
            Tool {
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
            },
            Tool {
                name: "other_fn".to_string(),
                description: None,
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "foo": { "type": "string" },
                        "bar": { "type": "string" }
                    }
                }),
                strict: None,
                defer_loading: None,
            },
        ];

        let cases = [
            // Same tool and repeated parameter names (exact repro with :opensource suffix)
            (
                HyDialect::V3,
                ":opensource",
                concat!(
                    "<tool_calls:opensource>\n",
                    "<tool_call:opensource>write_file<tool_sep:opensource>\n",
                    "<arg_key:opensource>path</arg_key:opensource>\n",
                    "<arg_value:opensource>a.txt</arg_value:opensource>\n",
                    "<arg_key:opensource>text</arg_key:opensource>\n",
                    "<arg_value:opensource>hello\n",
                    "</tool_call:opensource>\n",
                    "<tool_call:opensource>write_file<tool_sep:opensource>\n",
                    "<arg_key:opensource>path</arg_key:opensource>\n",
                    "<arg_value:opensource>b.txt</arg_value:opensource>\n",
                    "<arg_key:opensource>text</arg_key:opensource>\n",
                    "<arg_value:opensource>world</arg_value:opensource>\n",
                    "</tool_call:opensource>\n",
                    "</tool_calls:opensource>",
                ),
            ),
            // Distinct tool and distinct parameter names (no duplicate key)
            (
                HyDialect::V3,
                "",
                concat!(
                    "<tool_calls>\n",
                    "<tool_call>write_file<tool_sep>\n",
                    "<arg_key>path</arg_key><arg_value>a.txt</arg_value>\n",
                    "<arg_key>text</arg_key><arg_value>hello\n",
                    "</tool_call>\n",
                    "<tool_call>other_fn<tool_sep>\n",
                    "<arg_key>foo</arg_key><arg_value>1</arg_value>\n",
                    "<arg_key>bar</arg_key><arg_value>2</arg_value>\n",
                    "</tool_call>\n",
                    "</tool_calls>",
                ),
            ),
            // HY4 dialect with distinct tool and parameter names
            (
                HyDialect::V4,
                "",
                concat!(
                    "<tool_calls>",
                    "<tool_call>write_file",
                    "<arg_key>path</arg_key><arg_value>a.txt</arg_value>",
                    "<arg_key>text</arg_key><arg_value>hello",
                    "</tool_call>",
                    "<tool_call>other_fn",
                    "<arg_key>foo</arg_key><arg_value>1</arg_value>",
                    "<arg_key>bar</arg_key><arg_value>2</arg_value>",
                    "</tool_call>",
                    "</tool_calls>",
                ),
            ),
        ];

        for (dialect, suffix, input) in cases {
            let err = HyToolParser::new(&tools, suffix, dialect).parse_complete(input).unwrap_err();
            assert!(
                matches!(err, super::ToolParserError::ParsingFailed { .. }),
                "{dialect:?} complete: unexpected error {err:?}"
            );

            for chunk_size in [1, 7, 23] {
                let mut parser = HyToolParser::new(&tools, suffix, dialect);
                let mut stream_err = None;
                for chunk in split_by_chars(input, chunk_size) {
                    if let Err(err) = parser.parse_chunk(chunk) {
                        stream_err = Some(err);
                        break;
                    }
                }
                let err = stream_err.unwrap_or_else(|| parser.finish().unwrap_err());
                assert!(
                    matches!(err, super::ToolParserError::ParsingFailed { .. }),
                    "{dialect:?} chunk_size={chunk_size}: unexpected error {err:?}"
                );
            }
        }
    }

    #[test]
    fn hy_v3_still_allows_non_bleed_tags_inside_arg_value() {
        let tools = [Tool {
            name: "write_file".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "text": { "type": "string" }
                }
            }),
            strict: None,
            defer_loading: None,
        }];
        let value = "tags </tool_call><tool_call> not a call, <arg_key>k</arg_key> and <arg_value>";
        let input = format!(
            "<tool_calls><tool_call>write_file<tool_sep><arg_key>text</arg_key><arg_value>{value}</arg_value></tool_call></tool_calls>"
        );
        let output = HyToolParser::new(&tools, "", HyDialect::V3).parse_complete(&input).unwrap();
        assert_eq!(output.calls().len(), 1);
        assert_eq!(parsed_arguments(&output, 0), json!({ "text": value }));
    }
}
