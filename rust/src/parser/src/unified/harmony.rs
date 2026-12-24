// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Unified parser for the Harmony chat format of gpt-oss.
//!
//! Original Python implementation: `vllm/parser/harmony.py` (`HarmonyParser`),
//! which drives oss-harmony's `StreamableParser`.
//!
//! The generation prompt ends with `<|start|>assistant`; the completion is a
//! sequence of messages forming one assistant turn:
//!
//! ```text
//! <|channel|>analysis<|message|>REASONING<|end|>
//! <|start|>assistant<|channel|>commentary<|message|>PREAMBLE<|end|>
//! <|start|>assistant<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>ARGUMENTS<|call|>
//! ```
//!
//! or, for an answer, `<|channel|>final<|message|>ANSWER<|return|>`. The header
//! before `<|message|>` routes the message by its channel and recipient, as
//! Python does: a function recipient (`to=functions.NAME`, or a bare
//! `to=NAME` that names no built-in tool) makes a tool call whatever the
//! channel, `analysis` is reasoning, and `final` or `commentary` without a
//! recipient is visible text; anything else (a built-in tool call, a message
//! without a channel) is dropped. Visible text carries the phase its channel
//! names, `commentary` or `final`. Consecutive reasoning messages, and visible
//! messages of one phase with nothing emitted between them, are joined with
//! `\n`. Tool-call arguments stream as the model writes them.
//!
//! Like Python, the content tokens of `analysis` messages and of `commentary`
//! messages with a recipient count as reasoning tokens, tool calls included;
//! the tokens of a message that is not reasoning text
//! reach the count as an empty reasoning piece at the end of the message.
//!
//! Structure is recognized by token identity: `<|start|>`, `<|message|>`, and
//! the message ends `<|end|>`, `<|call|>`, and `<|return|>` delimit messages
//! only when their special tokens produced them, so the parser expects
//! token-attributed input from the incremental detokenizer. Inside a header,
//! `<|channel|>` and `<|constrain|>` are parsed by spelling, like
//! `StreamableParser` does on the decoded header.
//!
//! The model writes the header in two orders, channel first
//! (`<|channel|>commentary to=functions.NAME <|constrain|>json`) or recipient
//! first (`to=functions.NAME<|channel|>commentary json`), and in long
//! multi-turn conversations it also writes malformed headers. The header
//! parser ports `StreamableParser`'s recovery: repeated `<|channel|>` markers
//! after the first are dropped, and `<|constrain|>` glued to the recipient is
//! split off. A message whose header still cannot be parsed, or that a
//! non-assistant role writes, is dropped with its content, as Python drops it,
//! and parsing resumes at the next `<|start|>`; malformed output never fails
//! the request. The end of the stream ends the open message like a message
//! end, and a first header still open there (output that never wrote
//! `<|message|>`) is returned as visible text, as Python's recovery does.
//!
//! Three narrow recoveries go beyond Python, each where it is implemented: a
//! header cut short by `<|end|>` ([`HarmonyUnifiedParser::drop_cut_header`]), a
//! repeated `to=` recipient ([`drop_repeated_recipient`]), and a later header
//! truncated by the end of the stream
//! ([`HarmonyUnifiedParser::drop_truncated_header`]).

mod grammar;

use vllm_tokenizer::{DecodedText, DynTokenizer, TokenAnchor, TokenAttribution, Tokenizer};
use winnow::combinator::{alt, seq};
use winnow::error::ModalResult;
use winnow::prelude::*;

use super::{
    Phase, Result, UnifiedParser, UnifiedParserContext, UnifiedParserEvent, UnifiedParserOutput,
    marker_token,
};
use crate::output_grammar::{self, BuiltOutputGrammar, OutputGrammarContext};
use crate::tool::{Tool, ToolCallDelta};
use crate::utils::{
    Attributed, AttributedExt as _, Marker, MarkerScanState, parse_buffered_event_attributed,
    safe_text_len, safe_text_len_mul, take_until_marker_mul,
};

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const END: &str = "<|end|>";
const CALL: &str = "<|call|>";
const RETURN: &str = "<|return|>";
const CHANNEL: &str = "<|channel|>";
const CONSTRAIN: &str = "<|constrain|>";

const ASSISTANT: &str = "assistant";
const RECIPIENT_PREFIX: &str = "to=";
const FUNCTIONS_PREFIX: &str = "functions.";
/// Recipients of the built-in tools, which are not function calls, as in
/// Python's `BUILTIN_TOOL_TO_MCP_SERVER_LABEL`.
const BUILTIN_TOOLS: &[&str] = &["python", "browser", "container"];

type HarmonyInput<'i> = Attributed<'i, Markers>;

/// The Harmony structural markers, with their tokens guarded by the
/// active tokenizer's IDs.
#[derive(Debug)]
struct Markers {
    start: Marker,
    /// IDs of `<|start|>` and of the message ends, which tell where a prompt
    /// leaves off.
    start_id: u32,
    message_end_ids: [u32; 3],
    /// `<|end|>`, `<|call|>`, and `<|return|>`, each of which ends a message.
    message_ends: [Marker; 3],
    /// Markers that end a header: `<|message|>` completes it, and `<|end|>`
    /// cuts it short.
    header_ends: [Marker; 2],
}

impl Markers {
    fn new(tokenizer: &dyn Tokenizer) -> Result<Self> {
        let start = marker_token(tokenizer, START)?;
        let message = marker_token(tokenizer, MESSAGE)?;
        let ends = [
            marker_token(tokenizer, END)?,
            marker_token(tokenizer, CALL)?,
            marker_token(tokenizer, RETURN)?,
        ];

        Ok(Self {
            header_ends: [Marker::token(&message), Marker::token(&ends[0])],
            start: Marker::token(&start),
            start_id: start.id,
            message_end_ids: ends.each_ref().map(|end| end.id),
            message_ends: ends.each_ref().map(Marker::token),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HarmonyEvent {
    /// Content of the open message.
    Content,
    /// Text between messages, which is dropped.
    Skip,
    /// A header completed by `<|message|>`.
    Header { header: String },
    /// `<|end|>` inside a header.
    HeaderCut { header: String },
    /// A message end after content.
    MessageEnd,
    /// `<|start|>` between messages.
    MessageStart,
}

#[derive(Debug)]
enum HarmonyMode {
    /// Reading a message header up to `<|message|>`.
    Header {
        /// Whether the role was written by the prompt rather than the model.
        role_prefilled: bool,
        scan: MarkerScanState,
    },
    /// Inside the content of a message.
    Content(Segment),
    /// After a message: everything up to the next `<|start|>` is dropped.
    BetweenMessages,
}

impl HarmonyMode {
    /// The header of the first message, whose `<|start|>assistant` the
    /// generation prompt wrote.
    fn prefilled_header() -> Self {
        Self::Header {
            role_prefilled: true,
            scan: MarkerScanState::default(),
        }
    }

    /// The header after a `<|start|>` the model wrote.
    fn written_header() -> Self {
        Self::Header {
            role_prefilled: false,
            scan: MarkerScanState::default(),
        }
    }
}

/// How the content of one message is emitted.
#[derive(Debug)]
enum Segment {
    /// Visible text of `phase`; `started` once the message emitted text.
    Text { phase: Phase, started: bool },
    /// Reasoning text; `started` once the message emitted text.
    Reasoning { started: bool },
    /// Arguments of the tool call `index`.
    ToolCall {
        index: usize,
        reasoning_tokens: Option<DecodedText>,
    },
    /// Content that is dropped.
    Ignored {
        reasoning_tokens: Option<DecodedText>,
    },
}

/// Unified parser for Harmony messages.
pub struct HarmonyUnifiedParser {
    buffer: DecodedText,
    mode: HarmonyMode,
    markers: Markers,
    /// Number of calls emitted in the current response.
    emitted_call_count: usize,
    /// Whether an earlier message emitted reasoning text.
    reasoning_emitted: bool,
    /// The phase of the visible text emitted last, unless another event
    /// followed it: the next visible message of that phase joins it.
    text_phase: Option<Phase>,
}

impl HarmonyUnifiedParser {
    /// Create a Harmony parser expecting token-attributed input.
    pub fn new(_tools: &[Tool], tokenizer: DynTokenizer) -> Result<Self> {
        Ok(Self {
            buffer: DecodedText::default(),
            mode: HarmonyMode::prefilled_header(),
            markers: Markers::new(tokenizer.as_ref())?,
            emitted_call_count: 0,
            reasoning_emitted: false,
            text_phase: None,
        })
    }

    fn apply_event(
        &mut self,
        event: HarmonyEvent,
        piece: DecodedText,
        output: &mut UnifiedParserOutput,
    ) {
        match event {
            HarmonyEvent::Content => self.push_content(piece, output),
            HarmonyEvent::Skip => {}
            HarmonyEvent::Header { header } => {
                let HarmonyMode::Header { role_prefilled, .. } = self.mode else {
                    unreachable!("headers are parsed in header mode");
                };
                let segment = match parse_header(&header, role_prefilled) {
                    Some(header) => self.open_segment(header, output),
                    None => {
                        tracing::warn!(
                            ?header,
                            "dropping a message with a malformed Harmony header"
                        );
                        Segment::Ignored {
                            reasoning_tokens: None,
                        }
                    }
                };
                self.mode = HarmonyMode::Content(segment);
            }
            HarmonyEvent::HeaderCut { header } => self.drop_cut_header(&header),
            HarmonyEvent::MessageEnd => self.end_message(output),
            HarmonyEvent::MessageStart => self.mode = HarmonyMode::written_header(),
        }
    }

    /// Drop a message whose header `<|end|>` cut short, so that the message
    /// after it still parses.
    ///
    /// In long multi-turn conversations the model sometimes writes reasoning
    /// into a header and closes the message, such as
    /// `<|channel|>commentary to=functions.echo<|constrain|>2.0? Actually we
    /// need to write content. Use echo.<|end|>`, then writes the intended
    /// message (oss-harmony commit `c16672a`, from SWE-bench Verified with
    /// gpt-oss-120b). `StreamableParser` keeps `<|end|>` and everything up to
    /// the next `<|message|>` as header text, fails to parse that header, and
    /// Python drops the intended message as well.
    fn drop_cut_header(&mut self, header: &str) {
        tracing::warn!(
            ?header,
            "dropping a Harmony message whose header `<|end|>` cut short"
        );
        self.mode = HarmonyMode::BetweenMessages;
    }

    /// Drop a header that the end of the stream cut short after the model
    /// started another message with `<|start|>`.
    ///
    /// The output was Harmony, so the open header is truncated markup, not
    /// text; Python's `HarmonyParser.flush` returns its decoded tokens,
    /// `<|start|>` included, as `final` content.
    fn drop_truncated_header(&mut self) {
        self.buffer.clear();
    }

    /// Route a message by its parsed header, emitting the start of a tool
    /// call.
    fn open_segment(&mut self, header: Header, output: &mut UnifiedParserOutput) -> Segment {
        // Python's `HarmonyParser._is_reasoning_token`.
        let counts_as_reasoning = match header.channel.as_deref() {
            Some("analysis") => true,
            Some("commentary") => header.recipient.is_some(),
            _ => false,
        };
        let reasoning_tokens = counts_as_reasoning.then(DecodedText::default);

        // Python's `_SegmentType.from_channel_and_recipient`.
        if let Some(name) = header.recipient.as_deref().and_then(function_name) {
            let index = self.emitted_call_count;
            self.emitted_call_count += 1;
            output.push_call(ToolCallDelta {
                tool_index: index,
                name: Some(name.to_string()),
                arguments: String::new(),
            });
            return Segment::ToolCall {
                index,
                reasoning_tokens,
            };
        }
        match (header.channel.as_deref(), header.recipient) {
            (Some("analysis"), _) => Segment::Reasoning { started: false },
            (Some("final"), _) => Segment::Text {
                phase: Phase::FinalAnswer,
                started: false,
            },
            (Some("commentary"), None) => Segment::Text {
                phase: Phase::Commentary,
                started: false,
            },
            _ => Segment::Ignored { reasoning_tokens },
        }
    }

    /// Emit one piece of the open message's content.
    fn push_content(&mut self, piece: DecodedText, output: &mut UnifiedParserOutput) {
        let HarmonyMode::Content(segment) = &mut self.mode else {
            unreachable!("content is parsed in content mode");
        };
        match segment {
            Segment::Text { phase, started } => {
                let first = !piece.text.is_empty() && !std::mem::replace(started, true);
                if first && last_text_phase(output, self.text_phase) == Some(*phase) {
                    output.push_phased_text(DecodedText::unattributed("\n"), *phase);
                }
                output.push_phased_text(piece, *phase);
            }
            Segment::Reasoning { started } => {
                let first = !piece.text.is_empty() && !std::mem::replace(started, true);
                if first && std::mem::replace(&mut self.reasoning_emitted, true) {
                    output.push_reasoning(DecodedText::unattributed("\n"));
                }
                output.push_reasoning(piece);
            }
            Segment::ToolCall {
                index,
                reasoning_tokens,
            } => {
                let arguments = count_tokens(reasoning_tokens, piece);
                if !arguments.is_empty() {
                    output.push_call(ToolCallDelta {
                        tool_index: *index,
                        name: None,
                        arguments,
                    });
                }
            }
            Segment::Ignored { reasoning_tokens } => {
                count_tokens(reasoning_tokens, piece);
            }
        }
    }

    /// End the open message, if any.
    fn end_message(&mut self, output: &mut UnifiedParserOutput) {
        let mode = std::mem::replace(&mut self.mode, HarmonyMode::BetweenMessages);
        if let HarmonyMode::Content(
            Segment::ToolCall {
                reasoning_tokens: Some(tokens),
                ..
            }
            | Segment::Ignored {
                reasoning_tokens: Some(tokens),
            },
        ) = mode
        {
            // Pushed after the call's last delta, since a reasoning event
            // closes the open call for the consumer.
            output.push_reasoning(tokens);
        }
    }

    fn reset_state(&mut self) -> DecodedText {
        self.mode = HarmonyMode::prefilled_header();
        self.emitted_call_count = 0;
        self.reasoning_emitted = false;
        self.text_phase = None;
        self.buffer.take()
    }

    pub fn create(ctx: UnifiedParserContext<'_>) -> Result<Box<dyn UnifiedParser>> {
        Ok(Box::new(Self::new(ctx.tools, ctx.tokenizer)?))
    }
}

impl UnifiedParser for HarmonyUnifiedParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        // The generation prompt ends with `<|start|>assistant`, so the
        // completion starts with the header of the first message, like
        // Python's `StreamableParser` created with the assistant role. A prompt
        // without it ends after a message, and the model opens its own with
        // `<|start|>`.
        self.reset_state();
        let markers = &self.markers;
        let last_boundary = prompt_token_ids
            .iter()
            .rfind(|&&id| id == markers.start_id || markers.message_end_ids.contains(&id));
        if last_boundary.is_some_and(|&id| id != markers.start_id) {
            self.mode = HarmonyMode::BetweenMessages;
        }
        Ok(())
    }

    fn preserve_special_tokens(&self) -> bool {
        true
    }

    fn build_output_grammar(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
        let prompt_ended_message = matches!(self.mode, HarmonyMode::BetweenMessages);
        grammar::build_output_grammar(ctx, prompt_ended_message)
    }

    fn parse_into(&mut self, delta: DecodedText, output: &mut UnifiedParserOutput) -> Result<()> {
        self.buffer.append(delta);

        while let Some((event, consumed_len)) =
            parse_buffered_event_attributed(&self.buffer, &self.markers, |input| {
                parse_next_event(input, &mut self.mode)
            })?
        {
            let piece = self.buffer.drain_prefix(consumed_len);
            self.apply_event(event, piece, output);
        }
        self.text_phase = last_text_phase(output, self.text_phase);

        Ok(())
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        let mut output = UnifiedParserOutput::default();
        match &self.mode {
            // Output that never completed a header, recovered as visible text
            // like Python's `HarmonyParser.flush`.
            HarmonyMode::Header {
                role_prefilled: true,
                ..
            } => output.push_text(self.buffer.take()),
            HarmonyMode::Header {
                role_prefilled: false,
                ..
            } => self.drop_truncated_header(),
            // The end of the stream ends the message, like `<|end|>`.
            HarmonyMode::Content(_) => {
                let rest = self.buffer.take();
                self.push_content(rest, &mut output);
                self.end_message(&mut output);
            }
            HarmonyMode::BetweenMessages => self.buffer.clear(),
        }
        self.reset_state();
        Ok(output)
    }

    fn reset(&mut self) -> DecodedText {
        self.reset_state()
    }
}

/// The phase of the visible text emitted last, unless another event followed
/// it, given `earlier` for the events before `output`.
fn last_text_phase(output: &UnifiedParserOutput, earlier: Option<Phase>) -> Option<Phase> {
    match output.events.last() {
        Some(UnifiedParserEvent::Text { phase, .. }) => *phase,
        Some(_) => None,
        None => earlier,
    }
}

/// Add the tokens of `piece` to the reasoning count of its message, if it
/// counts, and return the text of `piece`.
fn count_tokens(reasoning_tokens: &mut Option<DecodedText>, piece: DecodedText) -> String {
    if let Some(tokens) = reasoning_tokens {
        // Zero-width tokens count without adding reasoning text.
        tokens.attributions.extend(piece.attributions.into_iter().map(|attribution| {
            TokenAttribution {
                anchor: TokenAnchor::ZeroWidth { byte_offset: 0 },
                ..attribution
            }
        }));
    }
    piece.text
}

/// Parse one event from buffered streaming input.
fn parse_next_event(
    input: &mut HarmonyInput<'_>,
    mode: &mut HarmonyMode,
) -> ModalResult<HarmonyEvent> {
    match mode {
        HarmonyMode::Header { scan, .. } => header_event(input, scan),
        HarmonyMode::Content(_) => content_event(input),
        HarmonyMode::BetweenMessages => between_messages_event(input),
    }
}

/// Parse a message header through the marker that ends it.
fn header_event(
    input: &mut HarmonyInput<'_>,
    scan: &mut MarkerScanState,
) -> ModalResult<HarmonyEvent> {
    let markers = input.markers();
    let [message, end] = &markers.header_ends;
    let (header, completed) = seq!(
        take_until_marker_mul(markers.header_ends.as_slice(), scan).map(str::to_string),
        alt((message.value(true), end.value(false))),
    )
    .parse_next(input)?;

    Ok(if completed {
        HarmonyEvent::Header { header }
    } else {
        HarmonyEvent::HeaderCut { header }
    })
}

/// Parse an event inside message content.
fn content_event(input: &mut HarmonyInput<'_>) -> ModalResult<HarmonyEvent> {
    let markers = input.markers();
    let [end, call, return_] = &markers.message_ends;
    alt((
        alt((end, call, return_)).value(HarmonyEvent::MessageEnd),
        |input: &mut HarmonyInput<'_>| {
            safe_text_len_mul(input, markers.message_ends.as_slice()).map(|_| HarmonyEvent::Content)
        },
    ))
    .parse_next(input)
}

/// Parse an event between messages, dropping anything before `<|start|>`.
fn between_messages_event(input: &mut HarmonyInput<'_>) -> ModalResult<HarmonyEvent> {
    let markers = input.markers();
    alt((
        markers.start.value(HarmonyEvent::MessageStart),
        |input: &mut HarmonyInput<'_>| {
            safe_text_len(input, &markers.start).map(|_| HarmonyEvent::Skip)
        },
    ))
    .parse_next(input)
}

/// Where a message is routed, from its header.
#[derive(Debug)]
struct Header {
    channel: Option<String>,
    recipient: Option<String>,
}

/// Parse a message header, the text before `<|message|>`, or return `None` if
/// it is malformed or a role other than the assistant writes the message.
///
/// A line-by-line port of oss-harmony's
/// `StreamableParser::parse_header_from_string` (fork commit `76e8494`) for an
/// assistant message, with two deviations: [`is_answer_content_type`] reads
/// `<|channel|>final json` as an answer, and [`drop_repeated_recipient`]
/// accepts a header that repeats its `to=` recipient.
///
/// `role_prefilled` tells that the prompt wrote the role, so the model's
/// header starts after it; otherwise the header starts with the role.
fn parse_header(header: &str, role_prefilled: bool) -> Option<Header> {
    let mut header = header.to_string();

    let mut channel = None;
    if let Some(index) = header.find(CHANNEL) {
        let (value, rest) = split_channel_value(&header[index + CHANNEL.len()..]);
        if value.is_empty() {
            return None;
        }
        channel = Some(value.to_string());
        header = format!("{}{rest}", &header[..index]);

        // Trim extraneous channel markers, which are sometimes emitted with
        // smaller models in multi-turn conversations.
        while let Some(index) = header.find(CHANNEL) {
            let (_, rest) = split_channel_value(&header[index + CHANNEL.len()..]);
            header = format!("{}{rest}", &header[..index]);
        }
    }

    // If the constrained format marker is present but not preceded by
    // whitespace (e.g. "to=foo<|constrain|>json"), insert a space before the
    // marker so that splitting on whitespace treats the content type as a
    // separate token.
    let header = header.replace(CONSTRAIN, &format!(" {CONSTRAIN}"));
    let mut parts: Vec<&str> = header.split_ascii_whitespace().collect();

    if parts.first() == Some(&ASSISTANT) {
        parts.remove(0);
    } else if !role_prefilled {
        return None;
    }

    let recipient_part = match parts.pop() {
        None => None,
        Some(last) if last.starts_with(RECIPIENT_PREFIX) => Some(last),
        // A lone part is a standalone recipient.
        Some(last) if parts.is_empty() => {
            (!is_answer_content_type(channel.as_deref(), last)).then_some(last)
        }
        // The last part is the content type, after the recipient if any.
        Some(_) => parts.pop(),
    };
    drop_repeated_recipient(&mut parts, recipient_part);
    if !parts.is_empty() {
        return None;
    }
    // A recipient starting with `<|constrain|>` is a content type, as
    // Python's `HarmonyParser._normalize_recipient` has it.
    let recipient = recipient_part
        .map(|part| part.strip_prefix(RECIPIENT_PREFIX).unwrap_or(part))
        .filter(|recipient| !recipient.is_empty() && !recipient.starts_with(CONSTRAIN))
        .map(str::to_string);

    Some(Header { channel, recipient })
}

/// Whether `part`, alone after the `final` channel, is the JSON content type of
/// an answer rather than a standalone recipient.
///
/// Python's output grammar lets an answer to a JSON `response_format` write
/// `<|channel|>final json`; `StreamableParser` reads the lone `json` as a
/// recipient, and Python returns that answer as a call to a function named
/// `json`.
fn is_answer_content_type(channel: Option<&str>, part: &str) -> bool {
    channel == Some("final") && part == "json"
}

/// Drop the parts of a header that repeat its `to=` recipient part.
///
/// The model sometimes writes the recipient in both header orders, as in
/// `to=functions.bash<|channel|>commentary to=functions.bash <|constrain|>json`
/// (oss-harmony commit `c16672a` counts 24 `unexpected tokens remaining in
/// message header: Some("to=functions.bash")` errors in SWE-bench Verified
/// with gpt-oss-120b). `StreamableParser` fails such a header, and Python
/// drops the message.
fn drop_repeated_recipient(parts: &mut Vec<&str>, recipient_part: Option<&str>) {
    if let Some(recipient_part) = recipient_part.filter(|part| part.starts_with(RECIPIENT_PREFIX)) {
        parts.retain(|part| *part != recipient_part);
    }
}

/// Split the text after a `<|channel|>` marker into the channel value, which
/// ends at whitespace or `<`, and the rest.
fn split_channel_value(text: &str) -> (&str, &str) {
    let end = text
        .find(|char: char| char.is_whitespace() || char == '<')
        .unwrap_or(text.len());
    text.split_at(end)
}

/// The function a recipient calls, or `None` if it is not a function call.
///
/// Python's `is_function_recipient` and `extract_function_from_recipient`: a
/// recipient outside the `functions.` namespace still calls a function of
/// that name, unless it is the assistant or a built-in tool.
fn function_name(recipient: &str) -> Option<&str> {
    if recipient.starts_with("<|") {
        return None;
    }
    if let Some(name) = recipient.strip_prefix(FUNCTIONS_PREFIX) {
        return (!name.is_empty()).then_some(name);
    }
    let namespace = recipient.split_once('.').map_or(recipient, |(namespace, _)| namespace);
    if recipient == ASSISTANT || BUILTIN_TOOLS.contains(&namespace) {
        return None;
    }
    Some(recipient)
}

#[cfg(test)]
mod tests;
