// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::ops::Range;

use vllm_tokenizer::{DecodedText, Tokenizer};
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, preceded, terminated};
use winnow::prelude::*;
use winnow::token::literal;
use xgrammar_structural_tag::Model;
use xgrammar_structural_tag::format::Format;

use super::parameters::ToolSchemas;
use super::utils::{
    Attributed, AttributedExt as _, Marker, MarkerScanState, MarkerToken,
    parse_buffered_event_attributed, safe_text_len_mul, take_until_marker_mul,
};
use super::{
    JsonStyle, OpenToolCall, Result, ToolParser, ToolParserContext, ToolParserError,
    ToolParserEvent, ToolParserOutput,
};
use crate::output_grammar::{self, OutputGrammarContext};
use crate::tool::{StructuralTagBuilder, Tool};

const TOOL_CALL_START: &str = "<tool_call>";
const TOOL_CALL_END: &str = "</tool_call>";
const FUNCTION_START: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAMETER_START: &str = "<parameter=";
const PARAMETER_END: &str = "</parameter>";

/// Model-specific configuration for the shared Qwen Coder grammar.
///
/// Models may vary the tool-call wrapper and parameter newline framing;
/// the inner `<function=...>` / `<parameter=...>` tags are byte-identical.
/// Seed-OSS, for example, wraps the same body in
/// `<seed:tool_call>` / `</seed:tool_call>`.
#[derive(Clone, Copy)]
pub(crate) struct QwenCoderConfig {
    /// Human-readable parser name used in error messages.
    pub(crate) parser_name: &'static str,
    /// Marker that opens a tool-call block.
    pub(crate) tool_call_start: &'static str,
    /// Template framing before the first call's start marker, consumed with it.
    pub(crate) first_tool_call_framing: &'static str,
    /// Template framing before each later call's start marker, consumed with it.
    pub(crate) next_tool_call_framing: &'static str,
    /// Marker that closes a tool-call block.
    pub(crate) tool_call_end: &'static str,
    /// Consume one template-inserted newline at each parameter value boundary.
    pub(crate) trim_parameter_newlines: bool,
    /// Builder of the model's tool-call grammar. Its declared marker tokens
    /// include both tool-call wrappers, so the grammar can force the wrapper
    /// tokens the parser matches.
    pub(crate) structural_tag_builder: Option<&'static (dyn StructuralTagBuilder + Sync)>,
}

const QWEN_CODER_CONFIG: QwenCoderConfig = QwenCoderConfig {
    parser_name: "Qwen Coder",
    tool_call_start: TOOL_CALL_START,
    first_tool_call_framing: "\n\n",
    next_tool_call_framing: "\n",
    tool_call_end: TOOL_CALL_END,
    trim_parameter_newlines: true,
    structural_tag_builder: Some(&Model::Qwen3Coder),
};

type QwenCoderInput<'i> = Attributed<'i, QwenCoderMarkers>;

/// Tool-call wrapper markers resolved against the tokenizer.
///
/// A wrapper the tokenizer has as a token is guarded on it; a tokenizer without
/// the token leaves that wrapper matched by spelling. The inner `<function=` /
/// `<parameter=` tags are plain text in the vocabulary and always match by
/// spelling.
#[derive(Debug)]
struct QwenCoderMarkers {
    start: Marker,
    /// `start` with the framing of the first call.
    first_start: Marker,
    /// `start` with the framing of each later call.
    next_start: Marker,
    end: Marker,
    tag_end: Marker,
    parameter_end: Marker,
    // Hold back a possible template newline until the next token identifies it.
    framed_parameter_end: Marker,
    framed_end: Marker,
}

impl QwenCoderMarkers {
    /// Resolve the wrapper markers of `config` against `tokenizer`.
    fn new(config: &QwenCoderConfig, tokenizer: &dyn Tokenizer) -> Self {
        let marker = |framing: &str, spelling: &str| match tokenizer.token_to_id(spelling) {
            Some(id) => Marker::text(framing).then_token(&MarkerToken {
                text: spelling.to_string(),
                id,
            }),
            None => Marker::text(format!("{framing}{spelling}")),
        };
        Self {
            start: marker("", config.tool_call_start),
            first_start: marker(config.first_tool_call_framing, config.tool_call_start),
            next_start: marker(config.next_tool_call_framing, config.tool_call_start),
            end: marker("", config.tool_call_end),
            tag_end: Marker::text(">"),
            parameter_end: Marker::text(PARAMETER_END),
            framed_parameter_end: Marker::text(format!("\n{PARAMETER_END}")),
            framed_end: marker("\n", config.tool_call_end),
        }
    }
}

#[derive(Debug)]
enum QwenCoderMode {
    Text,
    FunctionName {
        start: DecodedText,
        scan: MarkerScanState,
    },
    Parameter(MarkerScanState),
    StringValue {
        name: String,
        start: usize,
    },
    BufferedValue {
        name: String,
        scan: MarkerScanState,
    },
    ToolCallEnd,
}

#[derive(Debug, Clone)]
enum QwenCoderEvent {
    Text { len: usize },
    ToolCallStart,
    FunctionStart(String),
    ParameterStart(String),
    StringChunk(usize),
    StringEnd,
    BufferedValue(String),
    FunctionEnd,
    ToolCallEnd,
}

struct QwenCall {
    call: OpenToolCall,
    // The final message needs the original XML if the call fails to parse.
    source: String,
    // Keep ranges into the source instead of a second copy of long strings.
    parameters: Vec<(String, Range<usize>)>,
}

/// Tool parser for Qwen Coder XML-style tool calls.
///
/// Example tool call content:
///
/// ```text
/// <tool_call>
/// <function=get_weather>
/// <parameter=location>杭州</parameter>
/// </function>
/// </tool_call>
/// ```
///
/// String arguments stream as they arrive. Other values wait for the end of
/// the parameter so the schema can determine their JSON type.
///
/// Note: parallel calls are represented as repeated
/// `<tool_call>...</tool_call>` blocks, not as multiple calls inside one tag.
///
/// A tool-call wrapper counts only where its dedicated token produced it, so the
/// format spelled with ordinary tokens (the model quoting it) stays text.
pub struct Qwen3CoderToolParser {
    buffer: DecodedText,
    mode: QwenCoderMode,
    current: Option<QwenCall>,
    emitted_tool_count: usize,
    tool_parameters: ToolSchemas,
    config: QwenCoderConfig,
    markers: QwenCoderMarkers,
    /// The tokenizer marks a tool-call wrapper special, so decoding must keep
    /// special tokens or the wrapper never reaches the parser.
    preserve_special_tokens: bool,
    /// The tokenizer has every marker the grammar builder declares as a token,
    /// so the grammar forces those tokens rather than any spelling of them.
    token_marker_grammar: bool,
}

impl Qwen3CoderToolParser {
    /// Create a Qwen Coder tool parser.
    fn new(tools: &[Tool], tokenizer: &dyn Tokenizer) -> Self {
        Self::with_config(tools, QWEN_CODER_CONFIG, tokenizer)
    }

    /// Create a parser for a model that reuses the Qwen Coder grammar with a
    /// different tool-call wrapper (e.g. Seed-OSS).
    pub(crate) fn with_config(
        tools: &[Tool],
        config: QwenCoderConfig,
        tokenizer: &dyn Tokenizer,
    ) -> Self {
        let token_marker_grammar = config
            .structural_tag_builder
            .and_then(|builder| builder.marker_tokens())
            .is_some_and(|markers| {
                markers.iter().all(|marker| tokenizer.token_to_id(marker).is_some())
            });
        Self {
            buffer: DecodedText::default(),
            mode: QwenCoderMode::Text,
            current: None,
            emitted_tool_count: 0,
            tool_parameters: ToolSchemas::from_tools(tools),
            markers: QwenCoderMarkers::new(&config, tokenizer),
            preserve_special_tokens: [config.tool_call_start, config.tool_call_end]
                .into_iter()
                .filter_map(|marker| tokenizer.token_to_id(marker))
                .any(|id| tokenizer.is_special_id(id)),
            config,
            token_marker_grammar,
        }
    }

    /// Apply one parsed Qwen Coder event to parser state and output.
    fn apply_event(
        &mut self,
        event: QwenCoderEvent,
        consumed_len: usize,
        output: &mut ToolParserOutput,
    ) -> Result<()> {
        use QwenCoderEvent as Event;
        use QwenCoderMode as Mode;

        match (&mut self.mode, self.current.as_mut(), event) {
            (Mode::Text, None, Event::Text { len }) => {
                output.push_text_prefix(&self.buffer, len);
            }
            (Mode::Text, None, Event::ToolCallStart) => {
                self.mode = Mode::FunctionName {
                    start: self.buffer.prefix(consumed_len),
                    scan: MarkerScanState::default(),
                };
            }
            (Mode::FunctionName { start, .. }, None, Event::FunctionStart(name)) => {
                // The template renders JSON values with Python separators.
                let mut call = OpenToolCall::new(name, self.emitted_tool_count, JsonStyle::Spaced);
                call.arguments.allow_repeated_keys();
                self.current = Some(QwenCall {
                    call,
                    source: std::mem::take(&mut start.text),
                    parameters: Vec::new(),
                });
                self.mode = Mode::Parameter(MarkerScanState::default());
            }
            (Mode::Parameter(_), Some(current), Event::ParameterStart(name)) => {
                self.mode = if self.tool_parameters.is_verbatim_string(&current.call.name, &name) {
                    current.call.arguments.open_string(&name);
                    Mode::StringValue {
                        name,
                        start: current.source.len() + consumed_len,
                    }
                } else {
                    Mode::BufferedValue {
                        name,
                        scan: MarkerScanState::default(),
                    }
                };
            }
            (Mode::StringValue { start, .. }, Some(current), Event::StringChunk(len)) => {
                let mut text = &self.buffer.text[..len];
                if self.config.trim_parameter_newlines && current.source.len() == *start {
                    text = text.trim_prefix('\n');
                }
                current.call.arguments.push(text);
            }
            (Mode::StringValue { name, start }, Some(current), Event::StringEnd) => {
                current.call.arguments.close();
                let end = current.source.len() + consumed_len - PARAMETER_END.len();
                current.parameters.push((std::mem::take(name), *start..end));
                self.mode = Mode::Parameter(MarkerScanState::default());
            }
            (Mode::BufferedValue { name, .. }, Some(current), Event::BufferedValue(text)) => {
                let value =
                    self.tool_parameters.convert_param_with_schema(&current.call.name, name, text);
                current.call.arguments.write_value(name, &value);
                let start = current.source.len();
                let end = start + consumed_len - PARAMETER_END.len();
                current.parameters.push((std::mem::take(name), start..end));
                self.mode = Mode::Parameter(MarkerScanState::default());
            }
            (Mode::Parameter(_), Some(_), Event::FunctionEnd) => self.mode = Mode::ToolCallEnd,
            (Mode::ToolCallEnd, Some(_), Event::ToolCallEnd) => self.finish_call(output)?,
            _ => return Err(parsing_failed!("unexpected Qwen Coder event")),
        }
        if let Some(current) = &mut self.current {
            current.source.push_str(&self.buffer.text[..consumed_len]);
            if let Some(delta) = current.call.take_delta() {
                output.push_call(delta);
            }
        }
        Ok(())
    }

    fn finish_call(&mut self, output: &mut ToolParserOutput) -> Result<()> {
        let current = self
            .current
            .take()
            .ok_or_else(|| parsing_failed!("Qwen Coder call ended without a function"))?;
        // The stream can contain repeated keys. Only then does the final
        // message need a new object with the last value of each parameter.
        let arguments = if current.parameters.len() > current.call.arguments.key_count() {
            let params = current
                .parameters
                .into_iter()
                .map(|(name, range)| {
                    let mut text = &current.source[range];
                    if self.config.trim_parameter_newlines {
                        text = trim_one_wrapping_newline(text);
                    }
                    (name, text.to_owned())
                })
                .collect();
            let values =
                self.tool_parameters.convert_params_with_schema(&current.call.name, params);
            Some(
                JsonStyle::Spaced
                    .to_string(&values)
                    .map_err(|error| parsing_failed!("failed to serialize arguments: {}", error))?,
            )
        } else {
            None
        };
        output.push_call(current.call.finish());
        output.events.push(ToolParserEvent::ToolCallEnd {
            tool_index: self.emitted_tool_count,
            arguments,
        });
        self.emitted_tool_count += 1;
        self.mode = QwenCoderMode::Text;
        Ok(())
    }

    fn reset(&mut self) -> DecodedText {
        self.current = None;
        self.emitted_tool_count = 0;
        let mode = std::mem::replace(&mut self.mode, QwenCoderMode::Text);
        let tail = self.buffer.take();
        if let QwenCoderMode::FunctionName { mut start, .. } = mode {
            // No call has reached the client yet, so the wrapper is still text.
            start.append(tail);
            return start;
        }
        tail
    }

    pub fn create(ctx: ToolParserContext<'_>) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self::new(ctx.tools, ctx.tokenizer.as_ref())))
    }
}

impl ToolParser for Qwen3CoderToolParser {
    fn take_unfinished_tool_call(&mut self) -> Option<String> {
        self.current.take().map(|current| current.source)
    }

    fn preserve_special_tokens(&self) -> bool {
        self.preserve_special_tokens
    }

    fn structural_tag_builder(&self) -> Option<&dyn StructuralTagBuilder> {
        self.config
            .structural_tag_builder
            .map(|builder| builder as &dyn StructuralTagBuilder)
    }

    fn build_call_format(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<Format>> {
        output_grammar::visible_format_from_builder(
            self.structural_tag_builder(),
            ctx,
            self.token_marker_grammar,
        )
    }

    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.buffer.append(chunk);
        let config = self.config;

        while let Some((event, consumed_len)) =
            parse_buffered_event_attributed(&self.buffer, &self.markers, |input| {
                parse_next_qwen_coder_event(
                    input,
                    &mut self.mode,
                    config,
                    self.emitted_tool_count > 0,
                )
            })?
        {
            self.apply_event(event, consumed_len, output)?;
            self.buffer.discard_prefix(consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        match self.mode {
            QwenCoderMode::Text => output.push_text(self.buffer.take()),
            // A stop string can remove the wrapper after a complete function.
            QwenCoderMode::ToolCallEnd if self.buffer.text.trim().is_empty() => {
                self.finish_call(&mut output)?
            }
            _ => {
                return Err(ToolParserError::IncompleteToolCall {
                    parser: self.config.parser_name,
                });
            }
        }
        let _ = self.reset();
        Ok(output)
    }

    fn reset(&mut self) -> DecodedText {
        Qwen3CoderToolParser::reset(self)
    }
}

/// Parse a Qwen Coder event for the current parser mode.
fn parse_next_qwen_coder_event(
    input: &mut QwenCoderInput<'_>,
    mode: &mut QwenCoderMode,
    config: QwenCoderConfig,
    after_tool_call: bool,
) -> ModalResult<QwenCoderEvent> {
    match mode {
        QwenCoderMode::Text => parse_text_event(input, after_tool_call),
        QwenCoderMode::FunctionName { scan, .. } => {
            preceded((ws0, FUNCTION_START), |input: &mut QwenCoderInput<'_>| {
                parse_tag_name(input, scan)
            })
            .map(QwenCoderEvent::FunctionStart)
            .parse_next(input)
        }
        QwenCoderMode::Parameter(scan) => preceded(
            ws0,
            alt((
                literal(FUNCTION_END).value(QwenCoderEvent::FunctionEnd),
                preceded(PARAMETER_START, |input: &mut QwenCoderInput<'_>| {
                    parse_tag_name(input, scan)
                })
                .map(QwenCoderEvent::ParameterStart),
            )),
        )
        .parse_next(input),
        QwenCoderMode::StringValue { .. } => {
            parse_string_event(input, config.trim_parameter_newlines)
        }
        QwenCoderMode::BufferedValue { scan, .. } => {
            let markers = input.markers();
            let ends = [&markers.parameter_end, &markers.end];
            let value = terminated(take_until_marker_mul(&ends, scan), &markers.parameter_end)
                .parse_next(input)?;
            let value = if config.trim_parameter_newlines {
                trim_one_wrapping_newline(value)
            } else {
                value
            };
            Ok(QwenCoderEvent::BufferedValue(value.to_owned()))
        }
        QwenCoderMode::ToolCallEnd => preceded(ws0, &input.markers().end)
            .value(QwenCoderEvent::ToolCallEnd)
            .parse_next(input),
    }
}

/// Parse a nonempty name without consuming the wrapper as part of a broken tag.
fn parse_tag_name(
    input: &mut QwenCoderInput<'_>,
    scan: &mut MarkerScanState,
) -> ModalResult<String> {
    let markers = input.markers();
    let ends = [&markers.tag_end, &markers.end];
    terminated(
        take_until_marker_mul(&ends, scan).verify(|name: &str| !name.is_empty()),
        ">",
    )
    .map(str::to_owned)
    .parse_next(input)
}

/// Parse a string fragment or its end tag. The newline before a tag belongs
/// to the template only for formats with framed parameters.
fn parse_string_event(
    input: &mut QwenCoderInput<'_>,
    trim_newlines: bool,
) -> ModalResult<QwenCoderEvent> {
    let markers = input.markers();
    let ends = [
        &markers.parameter_end,
        &markers.end,
        &markers.framed_parameter_end,
        &markers.framed_end,
    ];
    let stops = if trim_newlines { &ends[..] } else { &ends[..2] };
    alt((
        |input: &mut QwenCoderInput<'_>| {
            safe_text_len_mul(input, stops).map(QwenCoderEvent::StringChunk)
        },
        (&markers.parameter_end).value(QwenCoderEvent::StringEnd),
        (&markers.framed_parameter_end).value(QwenCoderEvent::StringEnd),
    ))
    .parse_next(input)
}

/// Parse a text-mode Qwen Coder event.
fn parse_text_event(
    input: &mut QwenCoderInput<'_>,
    after_tool_call: bool,
) -> ModalResult<QwenCoderEvent> {
    let markers = input.markers();
    let framed_start = if after_tool_call {
        &markers.next_start
    } else {
        &markers.first_start
    };
    alt((
        alt((framed_start, &markers.start)).value(QwenCoderEvent::ToolCallStart),
        |input: &mut QwenCoderInput<'_>| {
            safe_text_len_mul(input, &[framed_start, &markers.start])
                .map(|len| QwenCoderEvent::Text { len })
        },
    ))
    .parse_next(input)
}

/// Trim a single leading and trailing newline from a parameter value.
fn trim_one_wrapping_newline(value: &str) -> &str {
    value.trim_prefix('\n').trim_suffix('\n')
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::{Value, json};
    use thiserror_ext::AsReport;

    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks};

    use super::{Qwen3CoderToolParser, TOOL_CALL_END, TOOL_CALL_START, Tool, ToolParser};
    use crate::tool::test_utils::{
        collect_attributed_stream, decode_ids, split_by_chars, test_tools,
    };
    use crate::tool::tests::assert_tool_framing_preserves_body_whitespace_with;
    use crate::tool::{Result, ToolParserContext, ToolParserOutput};

    #[test]
    fn preserves_special_tokens_only_for_special_wrappers() {
        let create = |tokenizer: TestTokenizer| {
            Qwen3CoderToolParser::create(ToolParserContext {
                tools: &test_tools(),
                tokenizer: std::sync::Arc::new(tokenizer),
            })
            .unwrap()
        };
        let special = TestTokenizer::new()
            .with_special_token(TOOL_CALL_START, 300)
            .with_special_token(TOOL_CALL_END, 301);
        assert!(create(special).preserve_special_tokens());
        assert!(!create(tokenizer()).preserve_special_tokens());
        assert!(!create(TestTokenizer::new()).preserve_special_tokens());
    }

    /// The Qwen3 tokenizers have the tool-call wrappers as added tokens.
    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new()
            .with_regular_token(TOOL_CALL_START, 256)
            .with_regular_token(TOOL_CALL_END, 257)
    }

    /// Encode with the added tokens, so tool-call wrappers are structural.
    fn dedicated(text: &str) -> Vec<u32> {
        tokenizer().encode(text, false).unwrap()
    }

    /// Encode as ordinary bytes only, so wrapper spellings are text.
    fn ordinary(text: &str) -> Vec<u32> {
        tokenizer().encode_ordinary(text).unwrap()
    }

    /// Run token IDs through the real incremental decoder.
    fn decode(ids: &[u32]) -> vllm_tokenizer::DecodedText {
        decode_ids(&tokenizer(), ids)
    }

    /// Stream the structural encoding of the concatenated `chunks`, split at
    /// the chunk boundaries, and coalesce the tool-call deltas.
    fn collect_stream<T: ToolParser + ?Sized>(parser: &mut T, chunks: &[&str]) -> ToolParserOutput {
        collect_attributed_stream(parser, &tokenizer(), chunks)
    }

    /// Stream `ids` decoded at once and coalesce the tool-call deltas.
    fn collect_ids(ids: &[u32]) -> ToolParserOutput {
        let mut parser = parser();
        let mut output = ToolParserOutput::default();
        parser.parse_into(decode(ids), &mut output).unwrap();
        output.append(parser.finish().unwrap());
        output.coalesce()
    }

    fn parser() -> Qwen3CoderToolParser {
        Qwen3CoderToolParser::new(&test_tools(), &tokenizer())
    }

    /// `ToolParserTestExt` over structurally encoded input.
    #[easy_ext::ext(QwenCoderParserTestExt)]
    impl<T: ToolParser + ?Sized> T {
        /// Feed one structurally encoded text delta.
        fn parse_chunk(&mut self, chunk: &str) -> Result<ToolParserOutput> {
            let mut output = ToolParserOutput::default();
            self.parse_into(decode(&dedicated(chunk)), &mut output)?;
            Ok(output)
        }

        /// Parse complete structurally encoded output.
        fn parse_complete(&mut self, text: &str) -> Result<ToolParserOutput> {
            let mut output = self.parse_chunk(text)?;
            output.append(self.finish()?);
            Ok(output.coalesce())
        }
    }

    fn build_tool_call(function_name: &str, params: &[(&str, &str)]) -> String {
        let params = params
            .iter()
            .map(|(name, value)| format!("<parameter={name}>{value}</parameter>"))
            .collect::<Vec<_>>()
            .join("\n");
        format!("<tool_call>\n<function={function_name}>\n{params}\n</function>\n</tool_call>")
    }

    #[test]
    fn qwen_coder_exposes_structural_tag_builder() {
        let parser = parser();

        assert!(parser.structural_tag_builder().is_some());
    }

    #[test]
    fn family_grammars_force_the_tool_call_tokens_the_tokenizer_has() {
        use std::sync::Arc;

        use xgrammar_structural_tag::ToolChoice;

        use crate::output_grammar::{OutputGrammarContext, ToolStrictLevel};
        use crate::tool::{MiMoToolParser, Step5ToolParser};

        let tools = test_tools();
        let ctx = OutputGrammarContext {
            tools: &tools[..1],
            tool_choice: &ToolChoice::required(),
            tool_strict_level: ToolStrictLevel::Auto,
            parallel_tool_calls: false,
            answer: None,
            commentary: None,
        };
        let with_think = tokenizer()
            .with_regular_token("<think>", 258)
            .with_regular_token("</think>", 259);

        type Create = fn(ToolParserContext<'_>) -> Result<Box<dyn ToolParser>>;
        let creators: [(&str, Create); 3] = [
            ("qwen3_coder", Qwen3CoderToolParser::create),
            ("mimo", MiMoToolParser::create),
            ("step5", Step5ToolParser::create),
        ];
        for (name, create) in creators {
            let grammar = |tokenizer: TestTokenizer| {
                let parser = create(ToolParserContext {
                    tools: &tools,
                    tokenizer: Arc::new(tokenizer),
                })
                .unwrap();
                serde_json::to_value(parser.build_call_format(&ctx).unwrap().unwrap()).unwrap()
            };
            let tag = &grammar(with_think.clone())["tags"][0];
            assert_eq!(
                tag["begin"],
                json!({"type": "token", "token": "<tool_call>"}),
                "{name}"
            );
            assert_eq!(
                tag["end"],
                json!({"type": "token", "token": "</tool_call>"}),
                "{name}"
            );
            // A token format naming a missing token does not compile, so a
            // tokenizer without `<think>` / `</think>` keeps the string grammar.
            let strings = grammar(tokenizer()).to_string();
            assert!(!strings.contains(r#""type":"token""#), "{name}");
        }
    }

    #[test]
    fn qwen_coder_parse_complete_without_tool_call_keeps_text() {
        let mut parser = parser();
        let output = parser.parse_complete("Hello, world!").unwrap();

        assert_eq!(output.normal_text(), "Hello, world!");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_parse_complete_extracts_single_tool_call() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "get_weather",
                &[("location", "SF"), ("date", "2026-04-29")],
            ))
            .unwrap();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "location": "SF",
                "date": "2026-04-29"
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_preserves_prefix_text() {
        let mut parser = parser();
        let output = format!(
            "Thinking... {}",
            build_tool_call("get_weather", &[("location", "NYC")])
        );
        let output = parser.parse_complete(&output).unwrap();

        assert_eq!(output.normal_text(), "Thinking... ");
        assert_eq!(output.calls().len(), 1);
    }

    #[test]
    fn qwen_coder_parse_complete_converts_schema_types() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "convert",
                &[
                    ("whole", "5.0"),
                    ("flag", "true"),
                    ("payload", r#"{"nested":true}"#),
                    ("items", "[1,2]"),
                    ("empty", "42"),
                ],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "whole": 5.0,
                "flag": true,
                "payload": { "nested": true },
                "items": [1, 2],
                "empty": "42",
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_extracts_empty_arguments() {
        let mut parser = parser();
        let output = parser.parse_complete(&build_tool_call("get_weather", &[])).unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({})
        );
    }

    #[test]
    fn qwen_coder_parse_complete_handles_upstream_multiline_typed_params() {
        let mut parser = parser();
        let output = parser
            .parse_complete(
                "<tool_call>\n\
                 <function=calculate_area>\n\
                 <parameter=shape>\n\
                 rectangle\n\
                 </parameter>\n\
                 <parameter=dimensions>\n\
                 {\"width\": 10,\n\
                  \"height\": 20}\n\
                 </parameter>\n\
                 <parameter=precision>\n\
                 2\n\
                 </parameter>\n\
                 </function>\n\
                 </tool_call>",
            )
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("calculate_area"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "shape": "rectangle",
                "dimensions": { "width": 10, "height": 20 },
                "precision": 2,
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_handles_nested_json_parameter() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "convert",
                &[(
                    "payload",
                    r#"{"nested":{"value":[1,2,3],"child":{"enabled":true}}}"#,
                )],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "payload": {
                    "nested": {
                        "value": [1, 2, 3],
                        "child": { "enabled": true },
                    },
                },
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_preserves_xml_like_parameter_values() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "process",
                &[
                    (
                        "html_content",
                        r#"<div class="test"><span>Hello</span></div>"#,
                    ),
                    ("xml_snippet", r#"<root><child attr="value"/></root>"#),
                ],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "html_content": r#"<div class="test"><span>Hello</span></div>"#,
                "xml_snippet": r#"<root><child attr="value"/></root>"#,
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_preserves_raw_closing_tag_text_in_parameter_value() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "get_weather",
                &[
                    (
                        "location",
                        "杭州 &lt;/parameter&gt;&lt;/function&gt;&lt;/tool_call&gt;",
                    ),
                    ("date", "2026-05-08"),
                ],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "location": "杭州 &lt;/parameter&gt;&lt;/function&gt;&lt;/tool_call&gt;",
                "date": "2026-05-08",
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_does_not_double_encode_anyof_object() {
        let mut parser = parser();
        let output = parser
            .parse_complete(&build_tool_call(
                "update_record",
                &[("data", r#"{"key":"value","count":42}"#)],
            ))
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({
                "data": { "key": "value", "count": 42 },
            })
        );
    }

    #[test]
    fn qwen_coder_parse_complete_resolves_schema_references() {
        let tools = [Tool {
            name: "plan_trip".to_string(),
            description: None,
            parameters: json!({
                "$defs": {
                    "Place": { "type": "object", "properties": { "city": { "type": "string" } } },
                    "Days": { "type": "integer" }
                },
                "type": "object",
                "properties": {
                    "place": { "$ref": "#/$defs/Place" },
                    "days": { "$ref": "#/$defs/Days" }
                }
            }),
            strict: None,
            defer_loading: None,
        }];
        let mut parser = Qwen3CoderToolParser::new(&tools, &tokenizer());
        let output = parser
            .parse_complete(&build_tool_call(
                "plan_trip",
                &[("place", "\n{\"city\": \"Paris\"}\n"), ("days", "\n3\n")],
            ))
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "place": { "city": "Paris" }, "days": 3 })
        );
    }

    #[test]
    fn qwen_coder_streaming_extracts_single_tool_call() {
        let mut parser = parser();
        let output = collect_stream(
            &mut parser,
            &[
                "<tool_call>\n",
                "<function=get_weather>\n",
                "<parameter=location>SF</parameter>\n",
                "</function>\n",
                "</tool_call>",
            ],
        );

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    #[test]
    fn qwen_coder_streaming_preserves_prefix_text() {
        let mut parser = parser();
        let output = collect_stream(
            &mut parser,
            &[
                "Thinking... ",
                "<tool_call>\n",
                "<function=get_weather>\n",
                "<parameter=location>SF</parameter>\n",
                "</function>\n",
                "</tool_call>",
            ],
        );

        assert_eq!(output.normal_text(), "Thinking... ");
        assert_eq!(output.calls().len(), 1);
    }

    #[test]
    fn qwen_coder_streaming_without_tool_call_emits_text_incrementally() {
        let mut parser = parser();
        let output = collect_stream(&mut parser, &["Hello, ", "world!"]);

        assert_eq!(output.normal_text(), "Hello, world!");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_streaming_extracts_multiple_tool_calls_in_order() {
        let text = format!(
            "{}\n{}",
            build_tool_call("get_weather", &[("location", "SF")]),
            build_tool_call("get_weather", &[("location", "NYC")])
        );
        let mut parser = parser();
        let output = collect_stream(&mut parser, &[&text]);

        assert_eq!(output.calls().len(), 2);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[1].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[0].tool_index, 0);
        assert_eq!(output.calls()[1].tool_index, 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[1].arguments).unwrap(),
            json!({ "location": "NYC" })
        );
    }

    #[test]
    fn qwen_coder_streaming_preserves_text_between_tool_calls() {
        let text = format!(
            "I'll check two cities.{}Between calls.{}Done.",
            build_tool_call("get_weather", &[("city", "Dallas"), ("state", "TX")]),
            build_tool_call("get_weather", &[("city", "Orlando"), ("state", "FL")])
        );
        let chunks = split_by_chars(&text, 5);
        let mut parser = parser();
        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(
            output.normal_text(),
            "I'll check two cities.Between calls.Done."
        );
        assert_eq!(output.calls().len(), 2);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "city": "Dallas", "state": "TX" })
        );
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[1].arguments).unwrap(),
            json!({ "city": "Orlando", "state": "FL" })
        );
    }

    #[test]
    fn qwen_coder_streaming_handles_start_token_split_across_chunks() {
        let text = build_tool_call("get_weather", &[("location", "SF")]);
        let chunks = split_by_chars(&text, 3);
        let mut parser = parser();
        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    #[test]
    fn qwen_coder_streaming_handles_end_token_split_across_chunks() {
        let mut parser = parser();
        let [head, tail] = decode_chunks(
            &tokenizer(),
            &[
                "<tool_call>\n\
                 <function=get_weather>\n\
                 <parameter=location>SF</parameter>\n\
                 </function>\n\
                 </tool",
                "_call>",
            ],
        )
        .try_into()
        .unwrap();
        let mut output = ToolParserOutput::default();
        parser.parse_into(head, &mut output).unwrap();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));

        parser.parse_into(tail, &mut output).unwrap();
        output.append(parser.finish().unwrap());
        let output = output.coalesce();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    #[test]
    fn qwen_coder_streaming_emits_string_before_parameter_end() {
        let long_location = format!("SF-{}", "x".repeat(8192));
        let mut parser = parser();
        let mut output = parser
            .parse_chunk("<tool_call>\n<function=get_weather>\n<parameter=location>")
            .unwrap();

        for chunk in split_by_chars(&long_location, 31) {
            let delta = parser.parse_chunk(chunk).unwrap();
            assert!(delta.calls().iter().all(|call| call.tool_index == 0));
            let arguments: String =
                delta.calls().iter().map(|call| call.arguments.as_str()).collect();
            assert_eq!(arguments, chunk);
            output.append(delta);
        }
        output.append(parser.parse_chunk("</parameter>\n</function>\n</tool_call>").unwrap());
        output.append(parser.finish().unwrap());
        let output = output.coalesce();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": long_location })
        );
    }

    #[test]
    fn qwen_coder_streaming_waits_for_typed_value_before_conversion() {
        let mut parser = parser();
        let mut output =
            parser.parse_chunk("<tool_call><function=get_weather><parameter=days>").unwrap();
        for chunk in ["1", "2"] {
            assert!(parser.parse_chunk(chunk).unwrap().calls().is_empty());
        }
        output.append(parser.parse_chunk("</parameter></function></tool_call>").unwrap());
        output.append(parser.finish().unwrap());
        assert_eq!(
            serde_json::from_str::<Value>(&output.coalesce().calls()[0].arguments).unwrap(),
            json!({"days": 12})
        );
    }

    #[test]
    fn qwen_coder_streaming_preserves_values_at_every_chunk_size() {
        let mut tools = test_tools();
        tools[0].parameters["$defs"] = json!({"text": {"type": "string"}});
        tools[0].parameters["properties"]["location"] = json!({"$ref": "#/$defs/text"});
        tools[0].parameters["properties"]["maybe"] = json!({"type": ["string", "null"]});
        let value = concat!(
            "\n\n杭州",
            r#"\""#,
            "\t\r\n</function><parameter=literal>&lt;tag&gt;\n\n"
        );
        let text = build_tool_call(
            "get_weather",
            &[
                ("location", value),
                ("days", "12"),
                ("maybe", "None"),
                ("unknown", "true"),
            ],
        );
        for size in 1..=text.chars().count() {
            let mut parser = Qwen3CoderToolParser::new(&tools, &tokenizer());
            let output = collect_stream(&mut parser, &split_by_chars(&text, size));
            assert_eq!(
                serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
                json!({
                    "location": concat!("\n杭州", r#"\""#, "\t\r\n</function><parameter=literal>&lt;tag&gt;\n"),
                    "days": 12, "maybe": null, "unknown": "true",
                }),
                "chunk size {size}",
            );
        }
    }

    #[test]
    fn qwen_coder_streaming_repeated_parameters_keep_last_value() {
        let text = build_tool_call(
            "get_weather",
            &[
                ("location", "SF"),
                ("days", "3"),
                ("location", "\n\n杭州\n\n"),
                ("days", "\nunknown\n"),
            ],
        );
        let mut parser = parser();
        let mut output = ToolParserOutput::default();
        for chunk in decode_chunks(&tokenizer(), &split_by_chars(&text, 1)) {
            parser.parse_into(chunk, &mut output).unwrap();
        }
        output.append(parser.finish().unwrap());
        let streamed: String = output.calls().iter().map(|call| call.arguments.as_str()).collect();
        assert_eq!(
            streamed,
            r#"{"location": "SF", "days": 3, "location": "\n杭州\n", "days": "unknown"}"#
        );
        let output = output.coalesce();
        assert_eq!(
            output.calls()[0].arguments,
            r#"{"location": "\n杭州\n", "days": "unknown"}"#
        );
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({"location": "\n杭州\n", "days": "unknown"}),
        );
    }

    #[test]
    fn qwen_coder_reset_recovers_uncommitted_value_after_malformed_close() {
        for (name, value, remaining) in [("days", "\n12\n", "\n12\n"), ("location", "\nSF\n", "\n")]
        {
            let mut parser = parser();
            parser
                .parse_chunk(&format!(
                    "<tool_call><function=get_weather><parameter={name}>"
                ))
                .unwrap();
            parser.parse_chunk(value).unwrap();
            parser.parse_chunk("</tool_call>").unwrap_err();
            let original =
                format!("<tool_call><function=get_weather><parameter={name}>{value}</tool_call>");
            let prefix = parser.take_unfinished_tool_call().unwrap();
            let tail = parser.reset().text;
            assert_eq!(tail, format!("{remaining}</tool_call>"));
            assert_eq!(prefix + &tail, original);
            assert_eq!(parser.take_unfinished_tool_call(), None);
            let output = parser.parse_complete(&build_tool_call("get_weather", &[])).unwrap();
            assert_eq!(output.calls()[0].tool_index, 0);
            assert_eq!(output.calls()[0].arguments, "{}");
        }
    }

    #[test]
    fn qwen_coder_finishes_complete_function_without_outer_marker() {
        for params in [vec![], vec![("location", "SF")]] {
            let complete = build_tool_call("get_weather", &params);
            let text = complete.strip_suffix("</tool_call>").unwrap();
            for chunk_size in 1..=text.len() {
                let mut parser = parser();
                let output = collect_stream(&mut parser, &split_by_chars(text, chunk_size));
                assert!(output.normal_text().is_empty());
                assert_eq!(output.calls().len(), 1);
                assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
                assert_eq!(
                    serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
                    if params.is_empty() {
                        json!({})
                    } else {
                        json!({"location": "SF"})
                    },
                );
            }
        }
    }

    #[test]
    fn qwen_coder_finish_fails_incomplete_tool_call() {
        let mut parser = parser();
        let output = parser
            .parse_chunk("<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>")
            .unwrap();

        assert!(output.normal_text().is_empty());
        assert_eq!(
            output.coalesce().calls()[0].arguments,
            r#"{"location": "SF""#
        );
        parser.finish().unwrap_err();
    }

    #[test]
    fn qwen_coder_malformed_tool_call_fails_fast() {
        let mut parser = parser();
        let text = "<tool_call>\n<bad>\n</tool_call>";
        let error = parser.parse_chunk(text).unwrap_err();
        assert_eq!(parser.reset(), decode(&dedicated(text)));

        expect![[r#"tool parser parsing failed: near "\n<bad>\n</tool_call>": "#]]
            .assert_eq(&error.to_report_string());
    }

    #[test]
    fn wrapper_cannot_close_an_unfinished_name() {
        for prefix in [
            "<tool_call><function=get_wea",
            "<tool_call><function=get_weather><parameter=ci",
        ] {
            let mut parser = parser();
            parser.parse_chunk(prefix).unwrap();
            parser.parse_chunk(TOOL_CALL_END).unwrap_err();
        }
    }

    #[test]
    fn qwen_coder_missing_parameter_end_fails_fast_after_function_end() {
        let mut parser = parser();
        let error = parser
            .parse_chunk(
                "<tool_call>\n<function=get_weather>\n<parameter=location>SF</function>\n</tool_call>",
            )
            .unwrap_err();

        expect![[r#"tool parser parsing failed: near "\n</tool_call>": "#]]
            .assert_eq(&error.to_report_string());
    }

    #[test]
    fn qwen_coder_parse_function_body_trims_one_wrapping_newline() {
        let mut parser = parser();
        let output = parser
            .parse_complete(
                "<tool_call>\n<function=get_weather>\n<parameter=location>\nHangzhou\n</parameter>\n</function>\n</tool_call>",
            )
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "Hangzhou" })
        );
    }

    #[test]
    fn qwen_coder_ordinary_tool_call_spelling_stays_content() {
        let call = build_tool_call("get_weather", &[("location", "SF")]);
        let ids = [dedicated("Write\n\n"), ordinary(&call), dedicated(" here.")].concat();

        let output = collect_ids(&ids);

        assert_eq!(output.normal_text(), format!("Write\n\n{call} here."));
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_ordinary_start_in_prose_stays_content() {
        let text = "Wrap calls in a <tool_call> tag. Done.";

        let output = collect_ids(&ordinary(text));

        assert_eq!(output.normal_text(), text);
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_dedicated_call_after_ordinary_spelling_is_parsed() {
        let quoted = build_tool_call("get_weather", &[("location", "SF")]);
        let call = build_tool_call("get_weather", &[("location", "NYC")]);
        let ids = [ordinary(&quoted), dedicated(&format!(" then{call}"))].concat();

        let output = collect_ids(&ids);

        assert_eq!(output.normal_text(), format!("{quoted} then"));
        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "NYC" })
        );
    }

    #[test]
    fn qwen_coder_ordinary_end_spelling_inside_parameter_stays_value() {
        let ids = [
            dedicated("<tool_call>\n<function=get_weather>\n<parameter=location>"),
            ordinary("a</tool_call>b"),
            dedicated("</parameter>\n</function>\n</tool_call>"),
        ]
        .concat();

        let output = collect_ids(&ids);

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "a</tool_call>b" })
        );
    }

    #[test]
    fn qwen_coder_ordinary_partial_start_streams_without_waiting() {
        let mut parser = parser();
        let mut output = ToolParserOutput::default();

        parser.parse_into(decode(&ordinary("Hi <tool_c")), &mut output).unwrap();

        assert_eq!(output.normal_text(), "Hi <tool_c");
    }

    #[test]
    fn qwen_coder_without_wrapper_tokens_matches_by_spelling() {
        let tokenizer = TestTokenizer::new();
        let mut parser = Qwen3CoderToolParser::new(&test_tools(), &tokenizer);
        let text = format!(
            "Hi{}",
            build_tool_call("get_weather", &[("location", "SF")])
        );
        let chunks = decode_chunks(&tokenizer, &split_by_chars(&text, 3));

        let mut output = ToolParserOutput::default();
        for chunk in chunks {
            parser.parse_into(chunk, &mut output).unwrap();
        }
        output.append(parser.finish().unwrap());
        let output = output.coalesce();

        assert_eq!(output.normal_text(), "Hi");
        assert_eq!(output.calls().len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "location": "SF" })
        );
    }

    #[test]
    fn tool_framing_preserves_body_whitespace_across_chunk_boundaries() {
        assert_tool_framing_preserves_body_whitespace_with(
            Qwen3CoderToolParser::create,
            tokenizer(),
            "\n\n",
            "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
        );
    }
}
