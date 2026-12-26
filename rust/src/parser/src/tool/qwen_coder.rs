// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde_json::Value;
use vllm_tokenizer::{DecodedText, Tokenizer};
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, delimited, eof, repeat, seq, terminated};
use winnow::error::{ContextError, ErrMode, StrContext};
use winnow::prelude::*;
use winnow::token::{literal, take_until};
use xgrammar_structural_tag::Model;
use xgrammar_structural_tag::format::Format;

use super::parameters::ToolSchemas;
use super::utils::{
    Attributed, AttributedExt as _, Marker, MarkerScanState, MarkerToken,
    parse_buffered_event_attributed, safe_text_len_mul, take_until_marker,
};
use super::{
    JsonStyle, Result, ToolCallDelta, ToolParser, ToolParserContext, ToolParserError,
    ToolParserOutput,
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
    /// Accept a hermes-style JSON body (`{"name": ..., "arguments": ...}`)
    /// inside the tool-call block. Qwen3 base models emit this instead of the
    /// Qwen3-Coder XML parameter format; the other Qwen Coder dialects do not.
    pub(crate) allow_json_tool_body: bool,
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
    allow_json_tool_body: true,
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
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum QwenCoderMode {
    Text,
    ToolCall { end_marker_scan: MarkerScanState },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum QwenCoderEvent {
    Text {
        len: usize,
    },
    ToolCallStart,
    ToolCall {
        name: String,
        raw_params: Vec<(String, String)>,
    },
    JsonToolCall {
        name: String,
        arguments: String,
    },
    /// An empty `<tool_call>` block: emit nothing and return to text mode.
    EmptyToolCall,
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
/// Arguments are emitted only after a full `tool_call` block is parsed.
///
/// Qwen3 base models instead put a hermes-style JSON body inside the block:
///
/// ```text
/// <tool_call>
/// {"name": "get_weather", "arguments": {"location": "Tokyo"}}
/// </tool_call>
/// ```
///
/// Both bodies are recognized when [`QwenCoderConfig::allow_json_tool_body`]
/// is set. The JSON body is parsed exactly once, so its top-level `name`
/// always wins over a `name` nested inside `arguments`.
///
/// TODO: `Model::Qwen3Coder`'s structural tag still constrains the body to the
/// XML format, so JSON bodies are only reachable when that grammar is inactive.
///
/// Note: parallel calls are represented as repeated
/// `<tool_call>...</tool_call>` blocks, not as multiple calls inside one tag.
///
/// A tool-call wrapper counts only where its dedicated token produced it, so the
/// format spelled with ordinary tokens (the model quoting it) stays text.
pub struct Qwen3CoderToolParser {
    buffer: DecodedText,
    mode: QwenCoderMode,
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
    fn apply_event(&mut self, event: QwenCoderEvent, output: &mut ToolParserOutput) -> Result<()> {
        match event {
            QwenCoderEvent::Text { len: consumed_len } => {
                output.push_text_prefix(&self.buffer, consumed_len);
            }
            QwenCoderEvent::ToolCallStart => {
                self.mode = QwenCoderMode::ToolCall {
                    end_marker_scan: MarkerScanState::default(),
                };
            }
            QwenCoderEvent::ToolCall { name, raw_params } => {
                self.mode = QwenCoderMode::Text;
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
            QwenCoderEvent::JsonToolCall { name, arguments } => {
                self.mode = QwenCoderMode::Text;
                output.push_call(ToolCallDelta {
                    tool_index: self.emitted_tool_count,
                    name: Some(name),
                    arguments,
                });
                self.emitted_tool_count += 1;
            }
            QwenCoderEvent::EmptyToolCall => {
                self.mode = QwenCoderMode::Text;
            }
        }
        Ok(())
    }

    fn reset(&mut self) -> DecodedText {
        self.mode = QwenCoderMode::Text;
        self.emitted_tool_count = 0;
        std::mem::take(&mut self.buffer)
    }

    pub fn create(ctx: ToolParserContext<'_>) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self::new(ctx.tools, ctx.tokenizer.as_ref())))
    }
}

impl ToolParser for Qwen3CoderToolParser {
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
            self.apply_event(event, output)?;
            self.buffer.discard_prefix(consumed_len);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        if !self.buffer.text.is_empty() {
            if matches!(self.mode, QwenCoderMode::ToolCall { .. })
                || self.buffer.text.starts_with(self.config.tool_call_start)
            {
                return Err(ToolParserError::IncompleteToolCall {
                    parser: self.config.parser_name,
                });
            }
            output.push_text(self.buffer.take());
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
        QwenCoderMode::ToolCall { end_marker_scan } => {
            tool_call_event(input, end_marker_scan, config)
        }
    }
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

/// Parse a complete Qwen Coder tool call.
fn tool_call_event(
    input: &mut QwenCoderInput<'_>,
    end_marker_scan: &mut MarkerScanState,
    config: QwenCoderConfig,
) -> ModalResult<QwenCoderEvent> {
    let markers = input.markers();
    let (body,) = seq!(
        _: ws0,
        take_until_marker(&markers.end, end_marker_scan),
        _: &markers.end,
    )
    .parse_next(input)?;

    parse_tool_call_body(body, config)
}

/// Parse a Qwen Coder function block.
fn function_event(input: &mut &str, trim_parameter_newlines: bool) -> ModalResult<QwenCoderEvent> {
    let (name, raw_params) = seq!(
        _: literal(FUNCTION_START),
        take_until(1.., ">"),
        _: ">",
        _: ws0,
        repeat(0.., terminated(|input: &mut &str| parameter(input, trim_parameter_newlines), ws0)),
        _: literal(FUNCTION_END),
    )
    .parse_next(input)?;

    Ok(QwenCoderEvent::ToolCall {
        name: name.to_string(),
        raw_params,
    })
}

/// Parse a Qwen Coder parameter block.
fn parameter(input: &mut &str, trim_newlines: bool) -> ModalResult<(String, String)> {
    let (name, value) = seq!(
        _: literal(PARAMETER_START),
        take_until(1.., ">"),
        _: ">",
        take_until(0.., PARAMETER_END),
        _: literal(PARAMETER_END),
    )
    .parse_next(input)?;

    let value = if trim_newlines {
        trim_one_wrapping_newline(value)
    } else {
        value
    };
    Ok((name.to_string(), value.to_string()))
}

/// Parse a Qwen Coder tool-call body.
fn parse_tool_call_body(body: &str, config: QwenCoderConfig) -> ModalResult<QwenCoderEvent> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Ok(QwenCoderEvent::EmptyToolCall);
    }
    if config.allow_json_tool_body && trimmed.starts_with('{') {
        return parse_json_tool_body(trimmed);
    }
    let mut input = body;
    delimited(
        ws0,
        |input: &mut &str| function_event(input, config.trim_parameter_newlines),
        (ws0, eof),
    )
    .parse_next(&mut input)
}

/// Parse a hermes-style JSON tool body.
///
/// Qwen3 base models emit `{"name": ..., "arguments": ...}` instead of the
/// Qwen3-Coder XML parameter format. The body is only complete once
/// `</tool_call>` arrives, so this parses the object exactly once: the
/// top-level `name` wins over a `name` nested inside `arguments`, and growing
/// bodies are never reparsed per chunk.
fn parse_json_tool_body(body: &str) -> ModalResult<QwenCoderEvent> {
    let value: Value = serde_json::from_str(body).map_err(|_| json_body_error())?;
    let Some(object) = value.as_object() else {
        return Err(json_body_error());
    };
    let Some(name) = object.get("name").and_then(Value::as_str) else {
        return Err(json_body_error());
    };
    let arguments = object
        .get("arguments")
        .or_else(|| object.get("parameters"))
        .cloned()
        .unwrap_or_else(|| {
            let mut rest = object.clone();
            rest.remove("name");
            Value::Object(rest)
        });
    let arguments = match arguments.as_str() {
        Some(text) => text.to_owned(),
        None => JsonStyle::Spaced.to_string(&arguments).map_err(|_| json_body_error())?,
    };
    Ok(QwenCoderEvent::JsonToolCall {
        name: name.to_owned(),
        arguments,
    })
}

/// Fail a malformed JSON tool body as a cut error, like malformed XML bodies.
fn json_body_error() -> ErrMode<ContextError> {
    let mut error = ContextError::new();
    error.push(StrContext::Label("Qwen3 JSON tool body"));
    ErrMode::Cut(error)
}

/// Trim a single leading and trailing newline from a parameter value.
fn trim_one_wrapping_newline(value: &str) -> &str {
    let value = value.strip_prefix('\n').unwrap_or(value);
    value.strip_suffix('\n').unwrap_or(value)
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::{Value, json};
    use thiserror_ext::AsReport;

    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks};

    use super::{
        QWEN_CODER_CONFIG, Qwen3CoderToolParser, QwenCoderConfig, TOOL_CALL_END, TOOL_CALL_START,
        Tool, ToolParser,
    };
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
        assert!(output.calls().is_empty());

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
    fn qwen_coder_streaming_buffers_long_body_until_end_marker() {
        let long_location = format!("SF-{}", "x".repeat(8192));
        let text = build_tool_call("get_weather", &[("location", &long_location)]);
        let split_at = text.len() - "_call>".len();
        let (body_with_partial_end, end_suffix) = text.split_at(split_at);
        let mut chunks = split_by_chars(body_with_partial_end, 31);
        chunks.push(end_suffix);
        let mut chunks = decode_chunks(&tokenizer(), &chunks);
        let end_suffix_chunk = chunks.pop().unwrap();
        let mut parser = parser();
        let mut output = ToolParserOutput::default();

        assert_eq!(end_suffix, "_call>");

        for chunk in chunks {
            let mut chunk_output = ToolParserOutput::default();
            parser.parse_into(chunk, &mut chunk_output).unwrap();
            assert!(chunk_output.normal_text().is_empty());
            assert!(chunk_output.calls().is_empty());
            output.append(chunk_output);
        }

        parser.parse_into(end_suffix_chunk, &mut output).unwrap();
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
    fn qwen_coder_streaming_does_not_emit_incomplete_tool_call() {
        let mut parser = parser();
        let output = parser
            .parse_chunk("<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>")
            .unwrap();

        assert!(output.normal_text().is_empty());
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_finish_fails_incomplete_tool_call() {
        let mut parser = parser();
        parser
            .parse_chunk("<tool_call>\n<function=get_weather>\n<parameter=location>SF</parameter>")
            .unwrap();

        assert!(parser.finish().is_err());
    }

    #[test]
    fn qwen_coder_malformed_tool_call_fails_fast() {
        let mut parser = parser();
        let error = parser.parse_chunk("<tool_call>\n<bad>\n</tool_call>").unwrap_err();

        expect![[r#"tool parser parsing failed: near "\n<bad>\n</tool_call>": "#]]
            .assert_eq(&error.to_report_string());
    }

    #[test]
    fn qwen_coder_missing_parameter_end_fails_fast_after_function_end() {
        let mut parser = parser();
        let error = parser
            .parse_chunk(
                "<tool_call>\n<function=get_weather>\n<parameter=location>SF</function>\n</tool_call>",
            )
            .unwrap_err();

        expect![[r#"tool parser parsing failed: near "\n<function=get_weather>\n<parameter=location>SF</function>\n</tool_call>": "#]].assert_eq(&error.to_report_string());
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

    /// Qwen3 base models emit a hermes-style JSON body instead of XML params.
    const JSON_BODY: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Dallas\", \"state\": \"TX\"}}\n</tool_call>";

    #[test]
    fn qwen_coder_json_body_extracts_tool_call() {
        let mut parser = parser();
        let output = parser.parse_complete(JSON_BODY).unwrap();

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(output.calls()[0].tool_index, 0);
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "city": "Dallas", "state": "TX" })
        );
    }

    #[test]
    fn qwen_coder_json_body_does_not_convert_schema_types() {
        let mut parser = parser();
        let output = parser
            .parse_complete(
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"days\": \"3\", \"unit\": \"C\"}}\n</tool_call>",
            )
            .unwrap();

        // The JSON body bypasses `convert_params_with_schema`, like the Python
        // frontend's JSON-body branch: string values stay strings.
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "days": "3", "unit": "C" })
        );
    }

    #[test]
    fn qwen_coder_json_body_preserves_prefix_text() {
        let mut parser = parser();
        let output = parser.parse_complete(&format!("Checking the weather.\n{JSON_BODY}")).unwrap();

        assert_eq!(output.normal_text(), "Checking the weather.\n");
        assert_eq!(output.calls().len(), 1);
    }

    #[test]
    fn qwen_coder_json_body_extracts_multiple_calls_in_order() {
        let mut parser = parser();
        let output = parser.parse_complete(&format!("{JSON_BODY}\n{JSON_BODY}")).unwrap();

        assert_eq!(output.calls().len(), 2);
        assert_eq!(output.calls()[0].tool_index, 0);
        assert_eq!(output.calls()[1].tool_index, 1);
        for call in output.calls() {
            assert_eq!(call.name.as_deref(), Some("get_weather"));
        }
    }

    #[test]
    fn qwen_coder_json_body_empty_call_is_dropped() {
        let mut parser = parser();
        let output = parser.parse_complete("<tool_call>\n</tool_call>").unwrap();

        assert!(output.normal_text().is_empty());
        assert!(output.calls().is_empty());
    }

    #[test]
    fn qwen_coder_json_body_top_level_name_wins() {
        let mut parser = parser();
        let output = parser
            .parse_complete(
                "<tool_call>\n{\"arguments\": {\"name\": \"not_a_tool\", \"city\": \"Dallas\"}, \"name\": \"get_weather\"}\n</tool_call>",
            )
            .unwrap();

        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "name": "not_a_tool", "city": "Dallas" })
        );
    }

    #[test]
    fn qwen_coder_json_body_accepts_parameters_alias() {
        let mut parser = parser();
        let output = parser
            .parse_complete(
                "<tool_call>\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}\n</tool_call>",
            )
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "city": "Paris" })
        );
    }

    #[test]
    fn qwen_coder_json_body_without_arguments_uses_remaining_fields() {
        let mut parser = parser();
        let output = parser
            .parse_complete(
                "<tool_call>\n{\"name\": \"get_weather\", \"city\": \"Paris\"}\n</tool_call>",
            )
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "city": "Paris" })
        );
    }

    #[test]
    fn qwen_coder_json_body_string_arguments_are_passed_through() {
        let mut parser = parser();
        let output = parser
            .parse_complete(
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"Paris\\\"}\"}\n</tool_call>",
            )
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "city": "Paris" })
        );
    }

    #[test]
    fn qwen_coder_json_body_keeps_unicode_and_escapes() {
        let mut parser = parser();
        let output = parser
            .parse_complete(
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"杭州\", \"note\": \"a\\\"b\"}}\n</tool_call>",
            )
            .unwrap();

        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "city": "杭州", "note": "a\"b" })
        );
    }

    #[test]
    fn qwen_coder_json_body_streaming_extracts_call() {
        let mut parser = parser();
        let chunks = split_by_chars(JSON_BODY, 1);
        let output = collect_stream(&mut parser, &chunks);

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "city": "Dallas", "state": "TX" })
        );
    }

    #[test]
    fn qwen_coder_json_body_streaming_preserves_text_between_calls() {
        let mut parser = parser();
        let input = format!("{JSON_BODY}\nBetween the calls.\n{JSON_BODY}");
        let chunks = split_by_chars(&input, 3);
        let output = collect_stream(&mut parser, &chunks);

        assert_eq!(output.calls().len(), 2);
        assert_eq!(output.normal_text(), "\nBetween the calls.");
    }

    #[test]
    fn qwen_coder_json_body_finish_fails_incomplete_call() {
        let mut parser = parser();
        parser
            .parse_chunk(
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}",
            )
            .unwrap();

        assert!(parser.finish().is_err());
    }

    #[test]
    fn qwen_coder_json_body_emits_nothing_before_end_marker() {
        // A complete JSON object inside a still-open tool-call block must not
        // be emitted early: the body is parsed exactly once, when
        // `</tool_call>` arrives. This keeps streamed and final arguments in
        // agreement and avoids reparsing the growing body per chunk.
        let mut parser = parser();
        let prefix =
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}";
        let mut rest = decode(&dedicated(prefix));
        let mut output = ToolParserOutput::default();
        for chunk in split_by_chars(prefix, 1) {
            parser.parse_into(rest.drain_prefix(chunk.len()), &mut output).unwrap();
        }

        assert!(output.normal_text().is_empty());
        assert!(output.calls().is_empty());

        output.append(parser.parse_chunk("\n</tool_call>").unwrap());
        let output = output.coalesce();
        assert_eq!(output.calls().len(), 1);
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
        assert_eq!(
            serde_json::from_str::<Value>(&output.calls()[0].arguments).unwrap(),
            json!({ "city": "Paris" })
        );
    }

    #[test]
    fn qwen_coder_json_body_malformed_json_fails_fast() {
        let mut parser = parser();
        let error = parser
            .parse_complete("<tool_call>\n{\"name\": \"get_weather\", \"arguments\":\n</tool_call>")
            .unwrap_err();

        assert!(error.to_report_string().contains("parsing failed"));
    }

    #[test]
    fn qwen_coder_json_body_is_gated_by_config() {
        let config = QwenCoderConfig {
            allow_json_tool_body: false,
            ..QWEN_CODER_CONFIG
        };
        let mut parser = Qwen3CoderToolParser::with_config(&test_tools(), config, &tokenizer());

        // Step-5 and Seed-OSS reuse this state machine with the gate off; a
        // JSON body must not become a tool call for those dialects.
        assert!(parser.parse_complete(JSON_BODY).is_err());
    }
}
