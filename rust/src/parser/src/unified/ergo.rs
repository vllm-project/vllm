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
//! the turn; output after the turn end is dropped unless EOS is ignored.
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

mod grammar;
#[cfg(test)]
mod tests;

use vllm_tokenizer::{DecodedText, DynTokenizer, Tokenizer};
use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, seq};
use winnow::error::{ContextError, ErrMode, ModalResult, StrContext};
use winnow::prelude::*;
use winnow::stream::{Partial, Stream};
use winnow::token::{literal, rest};

use super::{
    Result, UnifiedParser, UnifiedParserContext, UnifiedParserError, UnifiedParserOutput,
    marker_token,
};
use crate::output_grammar::{self, BuiltOutputGrammar, OutputGrammarContext, ToolStrictLevel};
use crate::tool::{Tool, ToolCallDelta};
use crate::utils::{
    Attributed, AttributedExt as _, JsonObjectScanState, Marker, MarkerLike as _, MarkerStream,
    Scan, json_str, parse_buffered_event_attributed, safe_text_len_mul, scan_markers,
    take_json_object,
};

const INTERACTION_START: &str = "<ctrl0>";
const REASONING_START: &str = "<ctrl1>";
const REASONING_END: &str = "<ctrl2>";
const FUNCTION_START: &str = "<ctrl3>";
const FUNCTION_END: &str = "<ctrl4>";
const INTERACTION_END: &str = "<ctrl100>";
const EOS: &str = "<eos>";

type ErgoInput<'i> = Attributed<'i, Markers>;

/// The Ergo framing tokens, resolved once from the active tokenizer and
/// guarded by their token IDs.
#[derive(Debug)]
struct Markers {
    interaction_start: Marker,
    reasoning_start: Marker,
    reasoning_end: Marker,
    function_start: Marker,
    function_end: Marker,
    interaction_end: Marker,
    eos: Marker,
}

impl Markers {
    fn new(tokenizer: &dyn Tokenizer) -> Result<Self> {
        let marker = |text| marker_token(tokenizer, text).map(|token| Marker::token(&token));
        Ok(Self {
            interaction_start: marker(INTERACTION_START)?,
            reasoning_start: marker(REASONING_START)?,
            reasoning_end: marker(REASONING_END)?,
            function_start: marker(FUNCTION_START)?,
            function_end: marker(FUNCTION_END)?,
            interaction_end: marker(INTERACTION_END)?,
            eos: marker(EOS)?,
        })
    }

    /// Every framing token; none of them is call text.
    fn framing(&self) -> [&Marker; 7] {
        [
            &self.interaction_start,
            &self.reasoning_start,
            &self.reasoning_end,
            &self.function_start,
            &self.function_end,
            &self.interaction_end,
            &self.eos,
        ]
    }
}

/// The token ID of a framing marker, which is one special token.
fn token_id(marker: &Marker) -> u32 {
    marker.as_marker().first_token_id().expect("framing markers are special tokens")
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
    /// Inside a call, between `<ctrl3>` and `<ctrl4>`.
    Call(CallState),
    /// After `<ctrl100>` or `<eos>` ended the turn.
    Done,
}

/// Where a call's JSON body has got to.
#[derive(Debug)]
enum CallState {
    /// Before the call's name.
    Name,
    /// After the name of call `tool_index`, before its `arguments` value.
    ArgumentsKey { tool_index: usize },
    /// Inside the `arguments` object of call `tool_index`.
    Arguments {
        tool_index: usize,
        scan: JsonObjectScanState,
    },
    /// After the `arguments` object, before the call JSON's `}` and `<ctrl4>`.
    End,
}

/// Unified parser for Ergo reasoning, text, and JSON tool calls.
pub struct ErgoUnifiedParser {
    ignore_eos: bool,
    buffer: DecodedText,
    mode: ErgoMode,
    markers: Markers,
    /// Every special token ID of the tokenizer, sorted.
    special_ids: Vec<u32>,
    /// Number of calls emitted in the current response.
    call_count: usize,
}

impl ErgoUnifiedParser {
    /// Create an Ergo parser expecting token-attributed input.
    pub fn new(_tools: &[Tool], tokenizer: DynTokenizer) -> Result<Self> {
        let markers = Markers::new(tokenizer.as_ref())?;
        let mut special_ids: Vec<u32> = tokenizer
            .added_vocab()
            .iter()
            .map(|&(_, id)| id)
            .filter(|&id| tokenizer.is_special_id(id))
            .collect();
        special_ids.sort_unstable();
        special_ids.dedup();
        Ok(Self {
            ignore_eos: false,
            buffer: DecodedText::default(),
            mode: ErgoMode::default(),
            markers,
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
            ErgoEvent::Text => output.push_text(piece),
            // Framing tokens and call syntax are drained and dropped.
            ErgoEvent::ReasoningStart => self.mode = ErgoMode::Reasoning,
            ErgoEvent::ReasoningEnd | ErgoEvent::CallEnd => self.mode = ErgoMode::Content,
            ErgoEvent::CallStart => self.mode = ErgoMode::Call(CallState::Name),
            ErgoEvent::CallName { name } => {
                let tool_index = self.call_count;
                self.call_count += 1;
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: Some(name),
                    arguments: String::new(),
                });
                self.mode = ErgoMode::Call(CallState::ArgumentsKey { tool_index });
            }
            ErgoEvent::ArgumentsStart { tool_index } => {
                self.mode = ErgoMode::Call(CallState::Arguments {
                    tool_index,
                    scan: JsonObjectScanState::default(),
                });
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
                    self.mode = ErgoMode::Call(CallState::End);
                }
            }
            ErgoEvent::TurnEnd => {
                self.mode = if self.ignore_eos {
                    ErgoMode::Content
                } else {
                    ErgoMode::Done
                };
            }
            ErgoEvent::Skip => {}
        }
    }

    fn reset_state(&mut self) -> DecodedText {
        self.mode = ErgoMode::default();
        self.call_count = 0;
        self.buffer.take()
    }

    pub fn create(ctx: UnifiedParserContext<'_>) -> Result<Box<dyn UnifiedParser>> {
        let mut parser = Self::new(ctx.tools, ctx.tokenizer)?;
        parser.ignore_eos = ctx.ignore_eos;
        Ok(Box::new(parser))
    }
}

impl UnifiedParser for ErgoUnifiedParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.reset_state();
        // Only the thinking generation prompt ends with an open reasoning block.
        if prompt_token_ids.last() == Some(&token_id(&self.markers.reasoning_start)) {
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

    fn build_output_grammar(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
        grammar::build_output_grammar(&self.mode, &self.markers, &self.special_ids, ctx)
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
            ErgoMode::Content => output.push_text(self.buffer.take()),
            ErgoMode::Call(_) => {
                return Err(UnifiedParserError::IncompleteToolCall { parser: "Ergo" });
            }
            ErgoMode::Done => {}
        }
        self.reset_state();
        Ok(output)
    }

    fn reset(&mut self) -> DecodedText {
        self.reset_state()
    }
}

/// Parse one Ergo event from buffered streaming input.
fn parse_next_ergo_event(input: &mut ErgoInput<'_>, mode: &mut ErgoMode) -> ModalResult<ErgoEvent> {
    match mode {
        ErgoMode::Reasoning => parse_reasoning_event(input),
        ErgoMode::Content => parse_content_event(input),
        ErgoMode::Call(CallState::Name) => call_text(input, call_name_event),
        &mut ErgoMode::Call(CallState::ArgumentsKey { tool_index }) => {
            call_text(input, |text| arguments_key_event(text, tool_index))
        }
        ErgoMode::Call(CallState::Arguments { tool_index, scan }) => {
            let tool_index = *tool_index;
            call_text(input, |text| arguments_event(text, tool_index, scan))
        }
        ErgoMode::Call(CallState::End) => call_end_event(input),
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
    let (end, cut_off) = match scan_markers(input, &markers.framing(), start)? {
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
