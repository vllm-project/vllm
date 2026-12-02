// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Unified parser for the Ergo chat format.
//!
//! An Ergo assistant turn is framed by dedicated CONTROL tokens:
//!
//! ```text
//! Assistant<ctrl0><ctrl1>reasoning<ctrl2>text<ctrl3>{"name":"f","arguments":{..}}<ctrl4>text<ctrl100>
//! ```
//!
//! The generation prompt ends with `<ctrl1>` when thinking is on, so the output
//! starts inside reasoning; every other prompt shape (thinking off, a continued
//! assistant message, no generation prompt) leaves the output in content.
//! After reasoning, text and calls interleave until `<ctrl100>` or `<eos>` ends
//! the turn; output after the turn end is dropped.
//!
//! Framing pieces are recognized by token identity only, so the parser needs
//! token-attributed input: text spelling `<ctrl3>` with ordinary tokens is
//! content. In content, `<ctrl1>` reopens reasoning, as unconstrained models do
//! even after a thinking-off prompt closed it; output grammars still exclude
//! it there. Any other framing token the current channel does not expect stays
//! text of that channel, except inside a call, where it makes the call
//! malformed.
//!
//! A call body is one JSON object, `{"name":..,"arguments":{..}}`. The name is
//! emitted as soon as its string closes, and the `arguments` object streams
//! through as the model wrote it, like the other JSON tool-call parsers. The
//! chat template writes it compactly ([`JsonStyle::Compact`](crate::tool::JsonStyle)),
//! so a rendered call parses back to the same text. The `arguments` scan is
//! lexical: it finds the object's end without validating the JSON inside, so
//! balanced malformed text such as `{oops}` passes through. Call JSON that does
//! not match this shape, or a call the turn end interrupts, fails parsing;
//! output that stops inside a call is an incomplete call.

#[cfg(test)]
mod tests;

use serde_json::Value;
use vllm_tokenizer::{DecodedText, DynTokenizer, Tokenizer};
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, seq};
use winnow::error::{ContextError, ErrMode, ModalResult, StrContext};
use winnow::prelude::*;
use winnow::stream::{Partial, Stream};
use winnow::token::{literal, rest};
use xgrammar_structural_tag::NormalizedToolChoice;
use xgrammar_structural_tag::format::{
    AnyTokensFormat, Format, TagFormat, TokenBoundary, TokenTriggeredTagsFormat, TokenValue,
};
use xgrammar_structural_tag::tool::{BuilderToolChoice, FunctionToolParam};

use super::{Result, UnifiedParser, UnifiedParserError, UnifiedParserOutput, special_token};
use crate::output_grammar::{
    self, BuiltOutputGrammar, OutputGrammarContext, ToolStrictLevel, normalize_tool_choice,
};
use crate::schema::{JsonType, narrow};
use crate::tool::{Tool, ToolCallDelta};
use crate::utils::{
    Attributed, AttributedExt as _, JsonObjectScanState, Marker, MarkerStream, Scan, SpecialToken,
    json_str, parse_buffered_event_attributed, safe_text_len_mul, scan_markers, take_json_object,
};

const INTERACTION_START: &str = "<ctrl0>";
const REASONING_START: &str = "<ctrl1>";
const REASONING_END: &str = "<ctrl2>";
const FUNCTION_START: &str = "<ctrl3>";
const FUNCTION_END: &str = "<ctrl4>";
const INTERACTION_END: &str = "<ctrl100>";
const EOS: &str = "<eos>";

type ErgoInput<'i> = Attributed<'i, Markers>;

/// The Ergo framing tokens, resolved once from the active tokenizer.
#[derive(Debug)]
struct ControlTokens {
    interaction_start: SpecialToken,
    reasoning_start: SpecialToken,
    reasoning_end: SpecialToken,
    function_start: SpecialToken,
    function_end: SpecialToken,
    interaction_end: SpecialToken,
    eos: SpecialToken,
}

impl ControlTokens {
    fn new(tokenizer: &dyn Tokenizer) -> Result<Self> {
        Ok(Self {
            interaction_start: special_token(tokenizer, INTERACTION_START)?,
            reasoning_start: special_token(tokenizer, REASONING_START)?,
            reasoning_end: special_token(tokenizer, REASONING_END)?,
            function_start: special_token(tokenizer, FUNCTION_START)?,
            function_end: special_token(tokenizer, FUNCTION_END)?,
            interaction_end: special_token(tokenizer, INTERACTION_END)?,
            eos: special_token(tokenizer, EOS)?,
        })
    }
}

/// Markers over the framing tokens, guarded by their token IDs.
#[derive(Debug)]
struct Markers {
    reasoning_start: Marker,
    reasoning_end: Marker,
    function_start: Marker,
    function_end: Marker,
    interaction_end: Marker,
    eos: Marker,
    /// Every framing token; none of them is call text.
    framing: Vec<Marker>,
}

impl Markers {
    fn new(tokens: &ControlTokens) -> Self {
        Self {
            reasoning_start: Marker::special(&tokens.reasoning_start),
            reasoning_end: Marker::special(&tokens.reasoning_end),
            function_start: Marker::special(&tokens.function_start),
            function_end: Marker::special(&tokens.function_end),
            interaction_end: Marker::special(&tokens.interaction_end),
            eos: Marker::special(&tokens.eos),
            framing: [
                &tokens.interaction_start,
                &tokens.reasoning_start,
                &tokens.reasoning_end,
                &tokens.function_start,
                &tokens.function_end,
                &tokens.interaction_end,
                &tokens.eos,
            ]
            .map(Marker::special)
            .into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ErgoEvent {
    Reasoning,
    Text,
    ReasoningStart,
    ReasoningEnd,
    CallStart,
    CallName {
        name: String,
    },
    /// The key of the `arguments` value of call `tool_index`.
    ArgumentsStart {
        tool_index: usize,
    },
    /// The drained text continues the `arguments` object of call
    /// `tool_index`; `complete` tells whether it closed the object.
    Arguments {
        tool_index: usize,
        complete: bool,
    },
    CallEnd,
    TurnEnd,
    /// Output after the turn ended, dropped.
    Skip,
}

#[derive(Debug, Default)]
enum ErgoMode {
    /// Inside a reasoning block, which the prompt or `<ctrl1>` in content
    /// opened.
    Reasoning,
    /// Text around calls.
    #[default]
    Content,
    /// After `<ctrl3>`, before the call's name.
    CallName,
    /// After the name of call `tool_index`, before its `arguments` value.
    CallArgumentsKey { tool_index: usize },
    /// Inside the `arguments` object of call `tool_index`.
    CallArguments {
        tool_index: usize,
        scan: JsonObjectScanState,
    },
    /// After the `arguments` object, before the call JSON's `}` and `<ctrl4>`.
    CallEnd,
    /// After `<ctrl100>` or `<eos>` ended the turn.
    Done,
}

/// Unified parser for Ergo reasoning, text, and JSON tool calls.
pub struct ErgoUnifiedParser {
    buffer: DecodedText,
    mode: ErgoMode,
    tokens: ControlTokens,
    markers: Markers,
    /// Every special token ID of the tokenizer, sorted.
    special_ids: Vec<u32>,
    /// Number of calls emitted in the current response.
    call_count: usize,
}

impl ErgoUnifiedParser {
    /// Create an Ergo parser expecting token-attributed input.
    pub fn new(_tools: &[Tool], tokenizer: DynTokenizer) -> Result<Self> {
        let tokens = ControlTokens::new(tokenizer.as_ref())?;
        let mut special_ids: Vec<u32> = tokenizer
            .added_vocab()
            .iter()
            .map(|&(_, id)| id)
            .filter(|&id| tokenizer.is_special_id(id))
            .collect();
        special_ids.sort_unstable();
        special_ids.dedup();
        Ok(Self {
            buffer: DecodedText::default(),
            mode: ErgoMode::default(),
            markers: Markers::new(&tokens),
            tokens,
            special_ids,
            call_count: 0,
        })
    }

    fn apply_event(
        &mut self,
        event: ErgoEvent,
        piece: DecodedText,
        output: &mut UnifiedParserOutput,
    ) {
        match event {
            ErgoEvent::Reasoning => output.push_reasoning(piece),
            ErgoEvent::Text => output.push_text(piece.text),
            // Framing tokens and call syntax are drained and dropped.
            ErgoEvent::ReasoningStart => self.mode = ErgoMode::Reasoning,
            ErgoEvent::ReasoningEnd | ErgoEvent::CallEnd => self.mode = ErgoMode::Content,
            ErgoEvent::CallStart => self.mode = ErgoMode::CallName,
            ErgoEvent::CallName { name } => {
                let tool_index = self.call_count;
                self.call_count += 1;
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: Some(name),
                    arguments: String::new(),
                });
                self.mode = ErgoMode::CallArgumentsKey { tool_index };
            }
            ErgoEvent::ArgumentsStart { tool_index } => {
                self.mode = ErgoMode::CallArguments {
                    tool_index,
                    scan: JsonObjectScanState::default(),
                };
            }
            ErgoEvent::Arguments {
                tool_index,
                complete,
            } => {
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: None,
                    arguments: piece.text,
                });
                if complete {
                    self.mode = ErgoMode::CallEnd;
                }
            }
            ErgoEvent::TurnEnd => self.mode = ErgoMode::Done,
            ErgoEvent::Skip => {}
        }
    }

    fn reset_state(&mut self) -> String {
        self.mode = ErgoMode::default();
        self.call_count = 0;
        self.buffer.take().text
    }

    /// Text and calls under the normalized tool choice. Free text surrounds
    /// calls only where the model may answer instead (`auto`), and the
    /// request's answer constraint, if any, replaces that text.
    fn calls(
        &self,
        NormalizedToolChoice {
            function_tools,
            choice,
            ..
        }: NormalizedToolChoice,
        ctx: &OutputGrammarContext<'_>,
    ) -> Format {
        // An allowed-tools choice may leave no tool to call.
        if function_tools.is_empty() {
            return ctx.answer.cloned().unwrap_or_else(|| {
                Format::AnyTokens(AnyTokensFormat {
                    exclude_tokens: self.special_tokens_except(&[]),
                    ..Default::default()
                })
            });
        }
        let single_call = choice.is_forced() || !ctx.parallel_tool_calls;
        let tags = function_tools.iter().map(|tool| self.call_tag(tool)).collect();
        match (choice, ctx.answer) {
            (BuilderToolChoice::Auto, None) => {
                Format::TokenTriggeredTags(TokenTriggeredTagsFormat {
                    trigger_tokens: vec![token(&self.tokens.function_start)],
                    tags,
                    exclude_tokens: self.special_tokens_except(&[&self.tokens.function_start]),
                    at_least_one: false,
                    // Like the structural-tag builders, a single call ends the output.
                    stop_after_first: single_call,
                })
            }
            (BuilderToolChoice::Auto, Some(answer)) => Format::or(vec![
                answer.clone(),
                Format::tags_with_separator(tags, "", true, single_call),
            ]),
            (BuilderToolChoice::Required | BuilderToolChoice::Forced, _) => {
                Format::tags_with_separator(tags, "", true, single_call)
            }
        }
    }

    /// `<ctrl3>{"name":NAME,"arguments":ARGUMENTS}<ctrl4>`, with the arguments
    /// under the tool's schema when the tool or the strict level pins it.
    fn call_tag(&self, tool: &FunctionToolParam) -> TagFormat {
        let name = serde_json::to_string(&tool.function.name).expect("a string serializes");
        // The parser requires an object, which the renderer always writes; a
        // strict schema keeps its constraints under an object root.
        let arguments = match (&tool.function.parameters, tool.function.strict) {
            (Some(Value::Object(schema)), Some(true)) => {
                Value::Object(narrow(schema, JsonType::Object).into_owned())
            }
            _ => JsonType::Object.any_schema(),
        };
        TagFormat::new(
            TokenBoundary::new(token(&self.tokens.function_start)),
            Format::sequence(vec![
                Format::const_string(format!("{{\"name\":{name},\"arguments\":")),
                // Properties follow the schema order (no `any_order`), like the
                // structural-tag builders.
                Format::json_schema(arguments),
                Format::const_string("}"),
            ]),
            TokenBoundary::new(token(&self.tokens.function_end)),
        )
    }

    /// The rest of the reasoning block the prompt opened, through `<ctrl2>`.
    fn reasoning(&self) -> Format {
        Format::Tag(TagFormat::new(
            "",
            Format::AnyTokens(AnyTokensFormat {
                exclude_tokens: self.special_tokens_except(&[&self.tokens.reasoning_end]),
                ..Default::default()
            }),
            TokenBoundary::new(token(&self.tokens.reasoning_end)),
        ))
    }

    /// The special tokens that free text excludes: all but the channel's
    /// `boundaries` and the stop tokens.
    fn special_tokens_except(&self, boundaries: &[&SpecialToken]) -> Vec<TokenValue> {
        let allowed = [&self.tokens.interaction_end, &self.tokens.eos];
        self.special_ids
            .iter()
            .copied()
            .filter(|&id| !boundaries.iter().chain(&allowed).any(|token| token.id == id))
            .map(|id| TokenValue::Id(id.into()))
            .collect()
    }
}

/// A special token by ID.
fn token(token: &SpecialToken) -> TokenValue {
    TokenValue::Id(token.id.into())
}

impl UnifiedParser for ErgoUnifiedParser {
    fn create(tools: &[Tool], tokenizer: DynTokenizer) -> Result<Box<dyn UnifiedParser>>
    where
        Self: Sized + 'static,
    {
        Self::new(tools, tokenizer).map(|parser| Box::new(parser) as Box<dyn UnifiedParser>)
    }

    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.reset_state();
        // Only the thinking generation prompt ends with an open reasoning block.
        if prompt_token_ids.last() == Some(&self.tokens.reasoning_start.id) {
            self.mode = ErgoMode::Reasoning;
        }
        Ok(())
    }

    fn preserve_special_tokens(&self) -> bool {
        true
    }

    /// Constrain the call envelope of `auto` requests by default, as
    /// documented for `ergo`.
    fn default_tool_strict_level(&self) -> ToolStrictLevel {
        ToolStrictLevel::Function
    }

    /// The grammar of the whole output: the rest of the reasoning block the
    /// prompt opened, if any, then text and calls, or the answer constraint
    /// when the request asks for no tool grammar.
    fn build_output_grammar(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
        let visible = match (normalize_tool_choice(ctx)?, ctx.answer) {
            (Some(normalized), _) => self.calls(normalized, ctx),
            (None, Some(answer)) => answer.clone(),
            (None, None) => return Ok(None),
        };
        let format = match self.mode {
            ErgoMode::Reasoning => Format::sequence(vec![self.reasoning(), visible]),
            ErgoMode::Content => visible,
            ErgoMode::CallName
            | ErgoMode::CallArgumentsKey { .. }
            | ErgoMode::CallArguments { .. }
            | ErgoMode::CallEnd
            | ErgoMode::Done => {
                unreachable!("initialization leaves the parser in reasoning or content")
            }
        };
        Ok(Some(BuiltOutputGrammar::from_token_zero(format)))
    }

    fn parse_into(&mut self, delta: DecodedText, output: &mut UnifiedParserOutput) -> Result<()> {
        self.buffer.append(delta);

        while let Some((event, consumed_len)) =
            parse_buffered_event_attributed(&self.buffer, &self.markers, |input| {
                parse_next_ergo_event(input, &mut self.mode)
            })?
        {
            let piece = self.buffer.drain_prefix(consumed_len);
            self.apply_event(event, piece, output);
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        let mut output = UnifiedParserOutput::default();
        match self.mode {
            ErgoMode::Reasoning => output.push_reasoning(self.buffer.take()),
            ErgoMode::Content => output.push_text(self.buffer.take().text),
            ErgoMode::CallName
            | ErgoMode::CallArgumentsKey { .. }
            | ErgoMode::CallArguments { .. }
            | ErgoMode::CallEnd => {
                return Err(UnifiedParserError::IncompleteToolCall { parser: "Ergo" });
            }
            ErgoMode::Done => {}
        }
        self.reset_state();
        Ok(output)
    }

    fn reset(&mut self) -> String {
        self.reset_state()
    }
}

/// Parse one Ergo event from buffered streaming input.
fn parse_next_ergo_event(input: &mut ErgoInput<'_>, mode: &mut ErgoMode) -> ModalResult<ErgoEvent> {
    match mode {
        ErgoMode::Reasoning => parse_reasoning_event(input),
        ErgoMode::Content => parse_content_event(input),
        ErgoMode::CallName => call_text(input, call_name_event),
        &mut ErgoMode::CallArgumentsKey { tool_index } => {
            call_text(input, |text| arguments_key_event(text, tool_index))
        }
        ErgoMode::CallArguments { tool_index, scan } => {
            let tool_index = *tool_index;
            call_text(input, |text| arguments_event(text, tool_index, scan))
        }
        ErgoMode::CallEnd => call_end_event(input),
        ErgoMode::Done => rest.value(ErgoEvent::Skip).parse_next(input),
    }
}

/// Parse an event inside the reasoning block.
fn parse_reasoning_event(input: &mut ErgoInput<'_>) -> ModalResult<ErgoEvent> {
    let markers = input.markers();
    alt((
        markers.reasoning_end.value(ErgoEvent::ReasoningEnd),
        turn_end_event,
        safe_reasoning_event,
    ))
    .parse_next(input)
}

/// Parse an event in content, around calls.
fn parse_content_event(input: &mut ErgoInput<'_>) -> ModalResult<ErgoEvent> {
    let markers = input.markers();
    alt((
        markers.function_start.value(ErgoEvent::CallStart),
        markers.reasoning_start.value(ErgoEvent::ReasoningStart),
        turn_end_event,
        safe_text_event,
    ))
    .parse_next(input)
}

/// Parse a `<ctrl100>` or `<eos>` that ends the turn.
fn turn_end_event(input: &mut ErgoInput<'_>) -> ModalResult<ErgoEvent> {
    let markers = input.markers();
    alt((&markers.interaction_end, &markers.eos))
        .value(ErgoEvent::TurnEnd)
        .parse_next(input)
}

/// Parse safe reasoning before the reasoning end or the turn end.
fn safe_reasoning_event(input: &mut ErgoInput<'_>) -> ModalResult<ErgoEvent> {
    let markers = input.markers();
    safe_text_len_mul(
        input,
        &[
            &markers.reasoning_end,
            &markers.interaction_end,
            &markers.eos,
        ],
    )
    .map(|_| ErgoEvent::Reasoning)
}

/// Parse safe text before the next call, reasoning block, or the turn end.
fn safe_text_event(input: &mut ErgoInput<'_>) -> ModalResult<ErgoEvent> {
    let markers = input.markers();
    safe_text_len_mul(
        input,
        &[
            &markers.function_start,
            &markers.reasoning_start,
            &markers.interaction_end,
            &markers.eos,
        ],
    )
    .map(|_| ErgoEvent::Text)
}

/// Run `parse` over the call text before the next framing token.
///
/// A framing token is never call text, so call JSON that one cuts off is
/// malformed rather than incomplete.
fn call_text(
    input: &mut ErgoInput<'_>,
    parse: impl FnOnce(&mut Partial<&str>) -> ModalResult<ErgoEvent>,
) -> ModalResult<ErgoEvent> {
    let markers = input.markers();
    let start = input.offset();
    let (end, cut_off) = match scan_markers(input, &markers.framing, start)? {
        Scan::Found { at, .. } => (at, true),
        Scan::Pending(at) | Scan::Clear(at) => (at, false),
    };
    let mut text = Partial::new(&input.remaining()[..end - start]);
    match parse(&mut text) {
        Ok(event) => {
            input.next_slice(end - start - text.eof_offset());
            Ok(event)
        }
        Err(ErrMode::Incomplete(_)) if cut_off => {
            let mut error = ContextError::new();
            error.push(StrContext::Label("Ergo call JSON before a framing token"));
            Err(ErrMode::Cut(error))
        }
        Err(error) => Err(error),
    }
}

/// Parse the call JSON through its name, `{"name":NAME`.
fn call_name_event(text: &mut Partial<&str>) -> ModalResult<ErgoEvent> {
    seq!(
        _: ws0,
        _: literal("{"),
        _: ws0,
        _: literal(r#""name""#),
        _: ws0,
        _: literal(":"),
        _: ws0,
        json_str,
    )
    .map(|(name,)| ErgoEvent::CallName { name })
    .parse_next(text)
}

/// Parse the key of the `arguments` value, `,"arguments":`.
fn arguments_key_event(text: &mut Partial<&str>, tool_index: usize) -> ModalResult<ErgoEvent> {
    seq!(
        _: ws0,
        _: literal(","),
        _: ws0,
        _: literal(r#""arguments""#),
        _: ws0,
        _: literal(":"),
        _: ws0,
    )
    .value(ErgoEvent::ArgumentsStart { tool_index })
    .parse_next(text)
}

/// Parse raw `arguments` object text, through the object's end at most.
fn arguments_event(
    text: &mut Partial<&str>,
    tool_index: usize,
    scan: &mut JsonObjectScanState,
) -> ModalResult<ErgoEvent> {
    take_json_object(text, scan)?;
    Ok(ErgoEvent::Arguments {
        tool_index,
        complete: scan.complete(),
    })
}

/// Parse the end of the call JSON and the `<ctrl4>` that closes the call.
fn call_end_event(input: &mut ErgoInput<'_>) -> ModalResult<ErgoEvent> {
    let markers = input.markers();
    seq!(
        _: ws0,
        _: literal("}"),
        _: ws0,
        _: &markers.function_end,
    )
    .value(ErgoEvent::CallEnd)
    .parse_next(input)
}
