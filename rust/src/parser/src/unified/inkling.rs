// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use winnow::ascii::multispace0 as ws0;
use winnow::combinator::{alt, seq};
use winnow::error::ModalResult;
use winnow::prelude::*;
use winnow::stream::Partial;
use winnow::token::literal;

use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::ToolChoice;
use xgrammar_structural_tag::format::{Format, TokenFormat, TokenValue};
use xgrammar_structural_tag::tool::{AllowedToolsMode, ToolChoiceValue};

use super::{
    Result, UnifiedParser, UnifiedParserContext, UnifiedParserError, UnifiedParserOutput, token_id,
};
use crate::output_grammar::{self, BuiltOutputGrammar, OutputGrammarContext, OutputGrammarError};
use crate::tool::json::{
    JsonToolCallConfig, JsonToolCallEvent, JsonToolCallWhitespace, JsonToolInput,
    complete_tool_call, tool_call_header_event,
};
use crate::tool::{Tool, ToolCallDelta};
use crate::unified::parsing_failed;
use crate::utils::{
    JsonObjectScanState, incomplete, parse_buffered_event, safe_text_len_mul, take_json_object,
};

const CONTENT_TEXT: &str = "<|content_text|>";
const CONTENT_THINKING: &str = "<|content_thinking|>";
const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
const CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
const CONTENT_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";
const CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
const CONTENT_XML: &str = "<|content_xml|>";
const CONTENT_AUDIO_INPUT: &str = "<|content_audio_input|>";
const MESSAGE_MODEL: &str = "<|message_model|>";
const END_MESSAGE: &str = "<|end_message|>";

const IDLE_MARKERS: &[&str] = &[
    MESSAGE_MODEL,
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_TOOL_ERROR,
    END_MESSAGE,
];
/// Markers recognized while scanning reasoning text.
const REASONING_MARKERS: &[&str] = &[
    CONTENT_THINKING,
    CONTENT_INVOKE_TOOL_JSON,
    END_MESSAGE,
    CONTENT_MODEL_END_SAMPLING,
];
/// Framing spellings that free thinking text in an output grammar excludes.
const CONTROL_MARKERS: &[&str] = &[
    "<|endoftext|>",
    "<|message_user|>",
    MESSAGE_MODEL,
    "<|message_system|>",
    "<|message_tool|>",
    CONTENT_TEXT,
    "<|content_image|>",
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_THINKING,
    END_MESSAGE,
    CONTENT_TOOL_ERROR,
    CONTENT_XML,
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
];

const INKLING_TOOL_CONFIG: JsonToolCallConfig = JsonToolCallConfig {
    parser_name: "Inkling",
    start_marker: CONTENT_INVOKE_TOOL_JSON,
    framed_start_marker: None,
    end_marker: END_MESSAGE,
    marker_whitespace: JsonToolCallWhitespace::Optional,
    delimiter: None,
    name_key: "name",
    arguments_key: &["args"],
};

type InklingInput<'i> = Partial<&'i str>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum InklingEvent {
    Text,
    Reasoning,
    TextStart,
    ReasoningStart,
    MessageStart,
    Header,
    ToolJsonStart,
    ToolJsonHeader { name: String },
    ToolJsonComplete { name: String, arguments: String },
    ToolJsonArgs { complete: bool },
    BlockEnd,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum InklingMode {
    #[default]
    Idle,
    MessageHeader {
        pending: DecodedText,
    },
    Text,
    Reasoning,
    ToolJsonHeader,
    ToolJsonArgs {
        json_scan: JsonObjectScanState,
    },
    ToolJsonClose,
}

/// Unified parser for Inkling typed content blocks.
pub struct InklingUnifiedParser {
    buffer: DecodedText,
    mode: InklingMode,
    emitted_tool_count: usize,
    active_tool_index: Option<usize>,
    tokenizer: DynTokenizer,
    message_model_token_id: u32,
    content_text_token_id: u32,
    content_thinking_token_id: u32,
    end_message_token_id: u32,
    /// Inkling2 prompts end between messages and support JSON answers.
    inkling2: bool,
    /// The prompt continues a text block that already has content.
    nonempty_text_prefix: bool,
}

impl InklingUnifiedParser {
    /// Create a Inkling parser.
    pub fn new(_tools: &[Tool], tokenizer: DynTokenizer) -> Result<Self> {
        let message_model_token_id = token_id(tokenizer.as_ref(), MESSAGE_MODEL)?;
        let content_text_token_id = token_id(tokenizer.as_ref(), CONTENT_TEXT)?;
        let content_thinking_token_id = token_id(tokenizer.as_ref(), CONTENT_THINKING)?;
        let end_message_token_id = token_id(tokenizer.as_ref(), END_MESSAGE)?;
        // Inkling2 spells `<|content_xml|>` natively and has no audio tokens.
        let inkling2 = tokenizer.token_to_id(CONTENT_XML).is_some()
            && tokenizer.token_to_id(CONTENT_AUDIO_INPUT).is_none();

        Ok(Self {
            buffer: DecodedText::default(),
            mode: InklingMode::Idle,
            emitted_tool_count: 0,
            active_tool_index: None,
            tokenizer,
            message_model_token_id,
            content_text_token_id,
            content_thinking_token_id,
            end_message_token_id,
            inkling2,
            nonempty_text_prefix: false,
        })
    }

    fn initialize_mode(&mut self, prompt_token_ids: &[u32]) {
        self.mode = InklingMode::Idle;
        self.nonempty_text_prefix = false;
        for (index, token_id) in prompt_token_ids.iter().rev().copied().enumerate() {
            if token_id == self.message_model_token_id {
                self.mode = InklingMode::MessageHeader {
                    pending: DecodedText::default(),
                };
                return;
            }
            if token_id == self.content_thinking_token_id {
                self.mode = InklingMode::Reasoning;
                return;
            }
            if token_id == self.content_text_token_id {
                self.mode = InklingMode::Text;
                self.nonempty_text_prefix = index > 0;
                return;
            }
            if self.tokenizer.is_special_id(token_id) {
                return;
            }
        }
    }

    fn apply_event(
        &mut self,
        event: InklingEvent,
        piece: DecodedText,
        output: &mut UnifiedParserOutput,
    ) -> Result<()> {
        match event {
            InklingEvent::Text => output.push_text(piece),
            InklingEvent::Reasoning => output.push_reasoning(piece),
            InklingEvent::MessageStart => {
                self.mode = InklingMode::MessageHeader {
                    pending: DecodedText::default(),
                };
            }
            InklingEvent::Header => {
                let InklingMode::MessageHeader { pending } = &mut self.mode else {
                    return Err(parsing_failed!(
                        "Inkling header text outside a message header"
                    ));
                };
                pending.append(piece);
            }
            InklingEvent::TextStart => self.mode = InklingMode::Text,
            InklingEvent::ReasoningStart => self.mode = InklingMode::Reasoning,
            InklingEvent::ToolJsonStart => self.mode = InklingMode::ToolJsonHeader,
            InklingEvent::ToolJsonHeader { name } => {
                let tool_index = self.emitted_tool_count;
                self.emitted_tool_count += 1;
                self.active_tool_index = Some(tool_index);
                self.mode = InklingMode::ToolJsonArgs {
                    json_scan: JsonObjectScanState::default(),
                };
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: Some(name),
                    arguments: String::new(),
                });
            }
            InklingEvent::ToolJsonComplete { name, arguments } => {
                let tool_index = self.emitted_tool_count;
                self.emitted_tool_count += 1;
                self.active_tool_index = None;
                self.mode = InklingMode::Idle;
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: Some(name),
                    arguments,
                });
            }
            InklingEvent::ToolJsonArgs { complete } => {
                let Some(tool_index) = self.active_tool_index else {
                    return Err(parsing_failed!(
                        "Inkling arguments without an active tool call"
                    ));
                };
                output.push_call(ToolCallDelta {
                    tool_index,
                    name: None,
                    arguments: piece.text,
                });
                if complete {
                    self.mode = InklingMode::ToolJsonClose;
                }
            }
            InklingEvent::BlockEnd => {
                let mode = std::mem::take(&mut self.mode);
                if let InklingMode::MessageHeader { pending } = mode {
                    output.push_text(pending);
                }
                self.active_tool_index = None;
            }
        }
        Ok(())
    }

    fn reset(&mut self) -> DecodedText {
        let mut uncommitted = match std::mem::take(&mut self.mode) {
            InklingMode::MessageHeader { pending } => pending,
            _ => DecodedText::default(),
        };
        self.active_tool_index = None;
        self.emitted_tool_count = 0;
        uncommitted.append(self.buffer.take());
        uncommitted
    }

    pub fn create(ctx: UnifiedParserContext<'_>) -> Result<Box<dyn UnifiedParser>> {
        Ok(Box::new(Self::new(ctx.tools, ctx.tokenizer)?))
    }
}

impl UnifiedParser for InklingUnifiedParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.buffer.clear();
        self.emitted_tool_count = 0;
        self.active_tool_index = None;
        self.initialize_mode(prompt_token_ids);
        Ok(())
    }

    fn preserve_special_tokens(&self) -> bool {
        true
    }

    /// Frame an Inkling2 JSON answer constraint (a `response_format`) with the
    /// block grammar: any number of free thinking blocks, then a final text
    /// block whose payload alone matches the constraint. As in the reference,
    /// the framed answer excludes calls under an optional tool choice; any
    /// other answer that must be composed with calls is refused, since the
    /// parser builds no tool-call grammar.
    // TODO: constrain required and named tool choices to tool-call blocks.
    fn build_output_grammar(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
        let framed_choice = ctx.tools.is_empty()
            || match ctx.tool_choice {
                ToolChoice::Value(ToolChoiceValue::Auto | ToolChoiceValue::None) => true,
                ToolChoice::AllowedTools(choice) => {
                    choice.allowed_tools.mode == AllowedToolsMode::Auto
                }
                _ => false,
            };
        let Some(answer) = ctx.answer.filter(|answer| {
            self.inkling2 && matches!(answer, Format::JsonSchema(_)) && framed_choice
        }) else {
            output_grammar::refuse_answer_without_tool_grammar(ctx)?;
            return Ok(None);
        };
        let token = |id: u32| {
            Format::Token(TokenFormat {
                token: TokenValue::Id(id.into()),
            })
        };
        let model = token(self.message_model_token_id);
        let end = token(self.end_message_token_id);
        let format = match self.mode {
            InklingMode::Idle => {
                let thinking = Format::sequence(vec![
                    model.clone(),
                    token(self.content_thinking_token_id),
                    Format::any_text_excluding(CONTROL_MARKERS),
                    end.clone(),
                ]);
                Format::sequence(vec![
                    Format::star(thinking),
                    model,
                    token(self.content_text_token_id),
                    answer.clone(),
                    end,
                ])
            }
            InklingMode::Text if self.nonempty_text_prefix => {
                return Err(OutputGrammarError::UnsupportedRequest(
                    "Inkling JSON response formats cannot continue a nonempty \
                     assistant message",
                ));
            }
            // A continued empty text answer.
            InklingMode::Text => Format::sequence(vec![answer.clone(), end]),
            _ => return Ok(None),
        };
        Ok(Some(BuiltOutputGrammar::from_token_zero(format)))
    }

    fn parse_into(&mut self, delta: DecodedText, output: &mut UnifiedParserOutput) -> Result<()> {
        self.buffer.append(delta);

        while let Some((event, consumed_len)) = parse_buffered_event(&self.buffer.text, |input| {
            parse_next_inkling_event(input, &mut self.mode)
        })? {
            let piece = self.buffer.drain_prefix(consumed_len);
            self.apply_event(event, piece, output)?;
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        let mut output = UnifiedParserOutput::default();

        match &mut self.mode {
            InklingMode::Idle | InklingMode::Text => output.push_text(self.buffer.take()),
            InklingMode::MessageHeader { pending } => {
                pending.append(self.buffer.take());
                output.push_text(std::mem::take(pending));
            }
            InklingMode::Reasoning => output.push_reasoning(self.buffer.take()),
            InklingMode::ToolJsonHeader
            | InklingMode::ToolJsonArgs { .. }
            | InklingMode::ToolJsonClose => {
                return Err(UnifiedParserError::IncompleteToolCall { parser: "Inkling" });
            }
        }

        let _ = self.reset();
        Ok(output)
    }

    fn reset(&mut self) -> DecodedText {
        InklingUnifiedParser::reset(self)
    }
}

/// Parse one Inkling event from buffered streaming input.
fn parse_next_inkling_event(
    input: &mut InklingInput<'_>,
    mode: &mut InklingMode,
) -> ModalResult<InklingEvent> {
    match mode {
        InklingMode::Idle => parse_idle_event(input),
        InklingMode::MessageHeader { .. } => parse_message_header_event(input),
        InklingMode::Text => parse_text_event(input),
        InklingMode::Reasoning => parse_reasoning_event(input),
        InklingMode::ToolJsonHeader => parse_tool_json_header_event(input),
        InklingMode::ToolJsonArgs { json_scan } => parse_tool_json_args_event(input, json_scan),
        InklingMode::ToolJsonClose => parse_tool_json_close_event(input),
    }
}

/// Parse an event while waiting for a Inkling content kind.
fn parse_idle_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    alt((
        message_start_event,
        reasoning_start_event,
        text_start_event,
        tool_json_start_event,
        raw_text_start_event,
        block_end_event,
        safe_idle_text_event,
    ))
    .parse_next(input)
}

/// Parse a Inkling model-authored message start marker.
fn message_start_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    literal(MESSAGE_MODEL).value(InklingEvent::MessageStart).parse_next(input)
}

/// Parse an event while waiting for an Inkling message content kind.
fn parse_message_header_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    alt((
        message_start_event,
        reasoning_start_event,
        text_start_event,
        tool_json_start_event,
        raw_text_start_event,
        block_end_event,
        safe_header_event,
    ))
    .parse_next(input)
}

/// Parse an event inside an Inkling text block.
fn parse_text_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    // Block openers implicitly close unterminated text.
    alt((
        block_end_event,
        message_start_event,
        reasoning_start_event,
        text_start_event,
        tool_json_start_event,
        raw_text_start_event,
        safe_text_event,
    ))
    .parse_next(input)
}

/// Parse an event inside an Inkling reasoning block.
fn parse_reasoning_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    alt((
        block_end_event,
        reasoning_start_event,
        tool_json_start_event,
        safe_reasoning_event,
    ))
    .parse_next(input)
}

/// Parse a Inkling text start marker.
fn text_start_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    literal(CONTENT_TEXT).value(InklingEvent::TextStart).parse_next(input)
}

/// Parse a Inkling reasoning start marker.
fn reasoning_start_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    literal(CONTENT_THINKING).value(InklingEvent::ReasoningStart).parse_next(input)
}

/// Parse a Inkling JSON tool-call start marker.
fn tool_json_start_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    literal(CONTENT_INVOKE_TOOL_JSON)
        .value(InklingEvent::ToolJsonStart)
        .parse_next(input)
}

/// Parse a Inkling content kind treated as visible text.
fn raw_text_start_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    alt((
        literal(CONTENT_INVOKE_TOOL_TEXT),
        literal(CONTENT_TOOL_ERROR),
    ))
    .value(InklingEvent::TextStart)
    .parse_next(input)
}

/// Parse a Inkling block end marker.
fn block_end_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    alt((literal(END_MESSAGE), literal(CONTENT_MODEL_END_SAMPLING)))
        .value(InklingEvent::BlockEnd)
        .parse_next(input)
}

/// Parse safe text while waiting for the next Inkling marker.
fn safe_idle_text_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    safe_text_len_mul(input, IDLE_MARKERS).map(|_| InklingEvent::Text)
}

/// Parse safe header text before the next Inkling marker.
fn safe_header_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    safe_text_len_mul(input, IDLE_MARKERS).map(|_| InklingEvent::Header)
}

/// Parse safe text before the next Inkling marker.
fn safe_text_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    // A block opener can follow visible text in the same block, so every handled
    // marker ends the scan.
    safe_text_len_mul(input, IDLE_MARKERS).map(|_| InklingEvent::Text)
}

/// Parse safe reasoning before the next reasoning marker.
fn safe_reasoning_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    safe_text_len_mul(input, REASONING_MARKERS).map(|_| InklingEvent::Reasoning)
}

/// Parse an Inkling JSON tool-call header.
fn parse_tool_json_header_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    // Noncanonical member order, extra members before `args`, and omitted args
    // need the complete wrapper before the name can be emitted.
    alt((
        parse_streaming_tool_json_header,
        parse_tool_json_complete_event,
    ))
    .parse_next(input)
}

/// Parse the canonical name-first tool-call header so its name streams early.
fn parse_streaming_tool_json_header(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    tool_call_header_event(input, INKLING_TOOL_CONFIG).map(|event| match event {
        JsonToolCallEvent::ToolCallHeader { function_name } => InklingEvent::ToolJsonHeader {
            name: function_name,
        },
        _ => unreachable!("tool_call_header_event only emits ToolCallHeader"),
    })
}

/// Parse a complete tool-call wrapper object followed by its block end marker.
fn parse_tool_json_complete_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    ws0.parse_next(input)?;
    let wrapper = **input;
    let mut scan = JsonObjectScanState::default();
    let len = take_json_object(input, &mut scan)?;
    if !scan.complete() {
        return incomplete();
    }
    seq!(_: ws0, _: block_end_event).parse_next(input)?;
    let (name, arguments) = complete_tool_call(&wrapper[..len], INKLING_TOOL_CONFIG)?;
    Ok(InklingEvent::ToolJsonComplete { name, arguments })
}

/// Parse raw Inkling JSON tool-call argument bytes.
fn parse_tool_json_args_event(
    input: &mut JsonToolInput<'_>,
    json_scan: &mut JsonObjectScanState,
) -> ModalResult<InklingEvent> {
    take_json_object(input, json_scan)?;
    Ok(InklingEvent::ToolJsonArgs {
        complete: json_scan.complete(),
    })
}

/// Parse the close of an Inkling JSON tool-call block.
fn parse_tool_json_close_event(input: &mut InklingInput<'_>) -> ModalResult<InklingEvent> {
    // Close the wrapper, skipping any extra members after `args`.
    let text = **input;
    let mut depth = 1usize;
    let mut in_string = false;
    let mut escape = false;
    for (index, byte) in text.bytes().enumerate() {
        if in_string {
            if escape {
                escape = false;
            } else if byte == b'\\' {
                escape = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    input.next_slice(index + 1);
                    seq!(_: ws0, _: block_end_event).parse_next(input)?;
                    return Ok(InklingEvent::BlockEnd);
                }
            }
            _ => {}
        }
    }
    incomplete()
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::sync::Arc;

    use super::{CONTENT_TEXT, CONTENT_THINKING, END_MESSAGE, InklingUnifiedParser, MESSAGE_MODEL};
    use crate::tool::Tool;
    use crate::unified::{UnifiedParser, UnifiedParserEvent, UnifiedParserOutput};
    use thiserror_ext::AsReport;
    use vllm_tokenizer::{AddedTokens, DecodedText, TokenAnchor, TokenAttribution, Tokenizer};

    /// One token per character; `inkling2` adds Inkling2's native
    /// `<|content_xml|>` spelling.
    struct FakeTokenizer {
        inkling2: bool,
    }

    impl Tokenizer for FakeTokenizer {
        fn encode_with(
            &self,
            text: &str,
            _add_special_tokens: bool,
            _added_tokens: AddedTokens,
        ) -> vllm_tokenizer::Result<Vec<u32>> {
            Ok(text.chars().map(u32::from).collect())
        }

        fn decode(
            &self,
            token_ids: &[u32],
            _skip_special_tokens: bool,
        ) -> vllm_tokenizer::Result<String> {
            Ok(token_ids
                .iter()
                .map(|token_id| char::from_u32(*token_id).unwrap_or('\u{FFFD}'))
                .collect())
        }

        fn token_to_id(&self, token: &str) -> Option<u32> {
            match token {
                MESSAGE_MODEL => Some(200001),
                "<|content_text|>" => Some(200004),
                "<|content_model_end_sampling|>" => Some(200006),
                "<|content_thinking|>" => Some(200008),
                "<|end_message|>" => Some(200010),
                "<|content_tool_error|>" => Some(200022),
                "<|content_xml|>" if self.inkling2 => Some(200024),
                "<|content_invoke_tool_json|>" => Some(200049),
                "<|content_invoke_tool_text|>" => Some(200057),
                _ => None,
            }
        }

        fn id_to_token(&self, id: u32) -> Option<String> {
            let token = match id {
                200001 => MESSAGE_MODEL,
                200004 => "<|content_text|>",
                200006 => "<|content_model_end_sampling|>",
                200008 => "<|content_thinking|>",
                200010 => "<|end_message|>",
                200022 => "<|content_tool_error|>",
                200049 => "<|content_invoke_tool_json|>",
                200057 => "<|content_invoke_tool_text|>",
                _ => return None,
            };
            Some(token.to_string())
        }

        fn is_special_id(&self, token_id: u32) -> bool {
            (199999..=200057).contains(&token_id)
        }
    }

    trait UnifiedParserTestExt {
        fn parse_chunk(&mut self, chunk: &str) -> super::Result<UnifiedParserOutput>;
        fn parse_complete(&mut self, text: &str) -> super::Result<UnifiedParserOutput>;
    }

    impl<T: UnifiedParser + ?Sized> UnifiedParserTestExt for T {
        fn parse_chunk(&mut self, chunk: &str) -> super::Result<UnifiedParserOutput> {
            let mut output = UnifiedParserOutput::default();
            self.parse_into(DecodedText::unattributed(chunk), &mut output)?;
            Ok(output)
        }

        fn parse_complete(&mut self, text: &str) -> super::Result<UnifiedParserOutput> {
            let mut output = self.parse_chunk(text)?;
            output.append(self.finish()?);
            Ok(output)
        }
    }

    trait UnifiedParserOutputTestExt {
        fn normal_text(&self) -> String;
        fn reasoning_text(&self) -> String;
        fn calls(&self) -> Vec<crate::tool::ToolCallDelta>;
    }

    impl UnifiedParserOutputTestExt for UnifiedParserOutput {
        fn normal_text(&self) -> String {
            self.events
                .iter()
                .filter_map(|event| match event {
                    UnifiedParserEvent::Text { text: piece, .. } => Some(piece.text.as_str()),
                    _ => None,
                })
                .collect()
        }

        fn reasoning_text(&self) -> String {
            self.events
                .iter()
                .filter_map(|event| match event {
                    UnifiedParserEvent::Reasoning(piece) => Some(piece.text.as_str()),
                    _ => None,
                })
                .collect()
        }

        fn calls(&self) -> Vec<crate::tool::ToolCallDelta> {
            self.events
                .iter()
                .filter_map(|event| match event {
                    UnifiedParserEvent::ToolCall(call) => Some(call.clone()),
                    _ => None,
                })
                .collect()
        }
    }

    fn test_tools() -> Vec<Tool> {
        vec![Tool {
            name: "get_weather".to_string(),
            description: Some("Get weather".to_string()),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"}
                },
            }),
            strict: None,
            defer_loading: None,
        }]
    }

    fn test_parser() -> InklingUnifiedParser {
        InklingUnifiedParser::new(&test_tools(), Arc::new(FakeTokenizer { inkling2: false }))
            .unwrap()
    }

    fn test_inkling2_parser() -> InklingUnifiedParser {
        InklingUnifiedParser::new(&test_tools(), Arc::new(FakeTokenizer { inkling2: true }))
            .unwrap()
    }

    fn collect_stream(chunks: &[&str]) -> UnifiedParserOutput {
        let mut parser = test_parser();
        let mut output = UnifiedParserOutput::default();
        for chunk in chunks {
            output.append(parser.parse_chunk(chunk).unwrap());
        }
        output.append(parser.finish().unwrap());
        output
    }

    #[test]
    fn inkling_streaming_emits_reasoning_then_text() {
        let output = collect_stream(&[concat!(
            "<|content_thinking|>reason<|end_message|>",
            "<|message_model|><|content_text|>answer<|end_message|>",
            "<|content_model_end_sampling|>"
        )]);

        assert_eq!(output.reasoning_text(), "reason");
        assert_eq!(output.normal_text(), "answer");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn inkling_reasoning_events_conserve_token_attributions() {
        let chunk = |token_id: u32, text: &str| DecodedText {
            text: text.to_string(),
            attributions: [TokenAttribution {
                token_id,
                position: 0,
                anchor: TokenAnchor::Visible { byte_offset: 0 },
            }]
            .into_iter()
            .collect(),
        };

        let mut parser = test_parser();
        let mut output = UnifiedParserOutput::default();
        for (token_id, text) in [
            (1, CONTENT_THINKING),
            (2, "reason"),
            (3, END_MESSAGE),
            (4, MESSAGE_MODEL),
            (5, CONTENT_TEXT),
            (6, "answer"),
            (7, END_MESSAGE),
        ] {
            parser.parse_into(chunk(token_id, text), &mut output).unwrap();
        }
        output.append(parser.finish().unwrap());

        // The reasoning tokens keep their attributions; marker tokens
        // (1, 3, 4, 5, 7) are dropped with their spans, and text pieces
        // carry no attributions.
        let reasoning_ids: Vec<u32> = output
            .events
            .iter()
            .filter_map(|event| match event {
                UnifiedParserEvent::Reasoning(piece) => Some(piece),
                _ => None,
            })
            .flat_map(|piece| piece.attributions.iter().map(|attr| attr.token_id))
            .collect();
        assert_eq!(reasoning_ids, [2]);
        assert_eq!(output.reasoning_text(), "reason");
        assert_eq!(output.normal_text(), "answer");
    }

    #[test]
    fn inkling_streaming_holds_split_markers() {
        let output = collect_stream(&[
            "<|content_thin",
            "king|>rea",
            "son<|end_mes",
            "sage|><|message_",
            "model|><|content_text|>answer",
            "<|end_message|>",
        ]);

        assert_eq!(output.reasoning_text(), "reason");
        assert_eq!(output.normal_text(), "answer");
    }

    #[test]
    fn inkling_streaming_accepts_content_blocks_without_message_start() {
        let output = collect_stream(&[concat!(
            "<|content_thinking|>reason<|end_message|>",
            "<|content_text|>answer<|end_message|>",
        )]);

        assert_eq!(output.reasoning_text(), "reason");
        assert_eq!(output.normal_text(), "answer");
    }

    #[test]
    fn inkling_tool_json_streams_name_then_argument_deltas() {
        let mut parser = test_parser();
        let chunks = [
            "<|message_model|><|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":",
            "{\"city\":",
            "\"SF\"",
            "}}<|end_message|>",
        ];

        let mut output = UnifiedParserOutput::default();
        let mut observed_args = Vec::new();
        for chunk in chunks {
            let next = parser.parse_chunk(chunk).unwrap();
            observed_args.extend(
                next.calls()
                    .into_iter()
                    .filter(|call| call.name.is_none())
                    .map(|call| call.arguments),
            );
            output.append(next);
        }
        output.append(parser.finish().unwrap());

        let calls = output.calls();
        assert_eq!(calls[0].name.as_deref(), Some("get_weather"));
        assert_eq!(observed_args, ["{\"city\":", "\"SF\"", "}"]);
        assert_eq!(
            calls.iter().map(|call| call.arguments.as_str()).collect::<String>(),
            "{\"city\":\"SF\"}"
        );
        assert!(output.normal_text().is_empty());
    }

    #[test]
    fn inkling_discards_tool_name_from_message_header() {
        let output = collect_stream(&[concat!(
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{}}<|end_message|>"
        )]);

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
    }

    #[test]
    fn inkling_streaming_handles_multiple_tool_blocks() {
        let output = collect_stream(&[concat!(
            "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"}}<|end_message|>",
            "<|message_model|><|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"NYC\"}}<|end_message|>"
        )]);

        let calls = output.calls();
        assert_eq!(calls.iter().filter(|call| call.name.is_some()).count(), 2);
        assert_eq!(calls[0].tool_index, 0);
        assert_eq!(calls[2].tool_index, 1);
    }

    #[test]
    fn inkling_initialize_open_text_prompt_starts_in_text() {
        let mut parser = test_parser();
        parser.initialize(&[200004]).unwrap();

        let output = parser.parse_complete("answer<|end_message|>").unwrap();

        assert_eq!(output.normal_text(), "answer");
        assert!(output.reasoning_text().is_empty());
    }

    #[test]
    fn inkling_initialize_open_reasoning_prompt_starts_in_reasoning() {
        let mut parser = test_parser();
        parser.initialize(&[200008]).unwrap();

        let output = parser.parse_complete("reason<|end_message|>").unwrap();

        assert_eq!(output.reasoning_text(), "reason");
        assert!(output.normal_text().is_empty());
    }

    #[test]
    fn inkling_initialize_model_opener_starts_in_message_header() {
        let mut parser = test_parser();
        parser.initialize(&[200001]).unwrap();

        let mut output = parser.parse_chunk("get_").unwrap();
        output.append(
            parser
                .parse_complete(concat!(
                    "weather<|content_invoke_tool_json|>",
                    "{\"name\":\"get_weather\",\"args\":{}}<|end_message|>"
                ))
                .unwrap(),
        );

        assert!(output.normal_text().is_empty());
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
    }

    #[test]
    fn inkling_initialize_model_opener_flushes_bare_text_at_finish() {
        let mut parser = test_parser();
        parser.initialize(&[200001]).unwrap();

        let mut output = parser.parse_chunk("plain ").unwrap();
        output.append(parser.parse_chunk("answer").unwrap());
        assert!(output.normal_text().is_empty());

        output.append(parser.finish().unwrap());

        assert_eq!(output.normal_text(), "plain answer");
    }

    #[test]
    fn inkling_initialize_model_opener_flushes_bare_text_before_end_marker() {
        let mut parser = test_parser();
        parser.initialize(&[200001]).unwrap();

        let output = parser
            .parse_complete(concat!(
                "plain answer",
                "<|end_message|>",
                "<|content_model_end_sampling|>"
            ))
            .unwrap();

        assert_eq!(output.normal_text(), "plain answer");
    }

    #[test]
    fn inkling_reset_returns_pending_message_header() {
        let mut parser = test_parser();
        parser.initialize(&[200001]).unwrap();
        parser.parse_chunk("plain ").unwrap();
        parser.parse_chunk("answer").unwrap();

        assert_eq!(parser.reset().text, "plain answer");
    }

    #[test]
    fn inkling_plain_text_falls_through_as_text() {
        let output = collect_stream(&["plain ", "answer"]);

        assert_eq!(output.normal_text(), "plain answer");
        assert!(output.reasoning_text().is_empty());
    }

    #[test]
    fn inkling_raw_tool_text_and_tool_error_are_visible_text() {
        let output = collect_stream(&[concat!(
            "<|content_invoke_tool_text|>search SF<|end_message|>",
            "<|content_tool_error|>failed<|end_message|>"
        )]);

        assert_eq!(output.normal_text(), "search SFfailed");
        assert!(output.calls().is_empty());
    }

    #[test]
    fn inkling_finish_fails_incomplete_tool_call() {
        let mut parser = test_parser();
        parser
            .parse_chunk("<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\"")
            .unwrap();

        let error = parser.finish().unwrap_err();

        assert!(error.as_report().to_string().contains("incomplete Inkling tool call"));
    }

    #[test]
    fn inkling_rejects_non_object_args() {
        let mut parser = test_parser();
        let error = parser
            .parse_chunk("<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":42")
            .unwrap_err();

        assert!(error.as_report().to_string().contains("JSON object argument"));
    }

    #[test]
    fn inkling_missing_token_fails_create() {
        struct MissingTokenizer;

        impl Tokenizer for MissingTokenizer {
            fn encode_with(
                &self,
                _text: &str,
                _add_special_tokens: bool,
                _added_tokens: AddedTokens,
            ) -> vllm_tokenizer::Result<Vec<u32>> {
                Ok(vec![])
            }

            fn decode(
                &self,
                _token_ids: &[u32],
                _skip_special_tokens: bool,
            ) -> vllm_tokenizer::Result<String> {
                Ok(String::new())
            }

            fn token_to_id(&self, token: &str) -> Option<u32> {
                match token {
                    MESSAGE_MODEL => Some(200001),
                    CONTENT_TEXT => Some(200004),
                    _ => None,
                }
            }

            fn id_to_token(&self, id: u32) -> Option<String> {
                match id {
                    200001 => Some(MESSAGE_MODEL.to_string()),
                    200004 => Some(CONTENT_TEXT.to_string()),
                    _ => None,
                }
            }
        }

        let error = match InklingUnifiedParser::new(&[], Arc::new(MissingTokenizer)) {
            Ok(_) => panic!("expected parser creation to fail"),
            Err(error) => error,
        };

        assert!(error.as_report().to_string().contains(CONTENT_THINKING));
    }

    /// An Inkling2 prompt: it ends between messages (no generation prefix).
    const INKLING2_PROMPT: &[u32] = &[200002, 200004, 101, 200010, 200000, 200004, 113, 200010];

    #[test]
    fn inkling2_prompt_parses_model_framed_blocks() {
        let mut parser = test_inkling2_parser();
        parser.initialize(INKLING2_PROMPT).unwrap();
        let mut output = UnifiedParserOutput::default();
        for chunk in [
            "<|message_model|><|content_thinking|>plan<|end_message|>",
            "<|message_model|><|content_text|>Checking.<|end_message|>",
            "<|message_model|><|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"}}<|end_message|>",
            "<|message_model|><|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"NYC\"}}<|end_message|>",
        ] {
            output.append(parser.parse_chunk(chunk).unwrap());
        }
        output.append(parser.finish().unwrap());

        assert_eq!(output.reasoning_text(), "plan");
        assert_eq!(output.normal_text(), "Checking.");
        let calls = output.calls();
        let names = calls.iter().filter_map(|call| call.name.as_deref()).collect::<Vec<_>>();
        assert_eq!(names, ["get_weather", "get_weather"]);
        let args = |index| {
            calls
                .iter()
                .filter(|call| call.tool_index == index)
                .map(|call| call.arguments.as_str())
                .collect::<String>()
        };
        assert_eq!(args(0), "{\"city\":\"SF\"}");
        assert_eq!(args(1), "{\"city\":\"NYC\"}");
    }

    #[test]
    fn inkling2_answer_grammar_frames_the_final_text_block() {
        use expect_test::expect;
        use serde_json::json;
        use xgrammar_structural_tag::ToolChoice;
        use xgrammar_structural_tag::format::Format;
        use xgrammar_structural_tag::tool::ToolChoiceValue;

        use crate::output_grammar::test_utils::outline;
        use crate::output_grammar::{GrammarCoverage, OutputGrammarContext, OutputGrammarError};

        let tools = test_tools();
        let answer = Format::json_schema(json!({"type": "object"}));
        let grammar = |mut parser: InklingUnifiedParser,
                       prompt: &[u32],
                       choice: ToolChoiceValue,
                       answer: Option<&Format>| {
            parser.initialize(prompt).unwrap();
            let built = parser.build_output_grammar(&OutputGrammarContext {
                tools: &tools,
                tool_choice: &ToolChoice::Value(choice),
                tool_strict_level: Default::default(),
                parallel_tool_calls: true,
                answer,
                commentary: None,
            });
            built.map(|built| {
                built.map(|built| {
                    assert_eq!(built.coverage, GrammarCoverage::FromTokenZero);
                    outline(&built.format)
                })
            })
        };

        let auto = ToolChoiceValue::Auto;
        assert_eq!(
            grammar(test_inkling2_parser(), INKLING2_PROMPT, auto, None).unwrap(),
            None
        );
        // Only JSON answers are framed; any other answer would exclude the
        // calls `auto` allows, and the parser builds no tool-call grammar.
        assert_matches!(
            grammar(
                test_inkling2_parser(),
                INKLING2_PROMPT,
                auto,
                Some(&Format::regex("a+"))
            ),
            Err(OutputGrammarError::UnsupportedRequest(_))
        );
        // Nor can a forced call be composed with the answer.
        assert_matches!(
            grammar(
                test_inkling2_parser(),
                INKLING2_PROMPT,
                ToolChoiceValue::Required,
                Some(&answer)
            ),
            Err(OutputGrammarError::UnsupportedRequest(_))
        );
        // Inkling leaves the answer constraint unframed.
        assert_eq!(
            grammar(
                test_parser(),
                &[200010, 200001],
                ToolChoiceValue::None,
                Some(&answer)
            )
            .unwrap(),
            None
        );
        // Tool calls never replace the JSON answer.
        expect![[r#"
            sequence
              star
                sequence
                  token 200001
                  token 200008
                  text excluding [`<|endoftext|>`, `<|message_user|>`, `<|message_model|>`, `<|message_system|>`, `<|message_tool|>`, `<|content_text|>`, `<|content_image|>`, `<|content_model_end_sampling|>`, `<|content_thinking|>`, `<|end_message|>`, `<|content_tool_error|>`, `<|content_xml|>`, `<|content_invoke_tool_json|>`, `<|content_invoke_tool_text|>`]
                  token 200010
              token 200001
              token 200004
              json(object)
              token 200010
        "#]]
        .assert_eq(
            &grammar(test_inkling2_parser(), INKLING2_PROMPT, auto, Some(&answer))
                .unwrap()
                .unwrap(),
        );
        // `allowed_tools` in `auto` mode leaves calls optional like `auto`, so
        // the answer is framed the same.
        let framed = |tool_choice: &ToolChoice| {
            let mut parser = test_inkling2_parser();
            parser.initialize(INKLING2_PROMPT).unwrap();
            parser
                .build_output_grammar(&OutputGrammarContext {
                    tools: &tools,
                    tool_choice,
                    tool_strict_level: Default::default(),
                    parallel_tool_calls: true,
                    answer: Some(&answer),
                    commentary: None,
                })
                .unwrap()
        };
        let allowed_auto: ToolChoice = serde_json::from_value(json!({
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": "auto",
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            },
        }))
        .unwrap();
        assert_eq!(framed(&allowed_auto), framed(&ToolChoice::auto()));
        // A continued text answer.
        expect![[r#"
            sequence
              json(object)
              token 200010
        "#]]
        .assert_eq(
            &grammar(
                test_inkling2_parser(),
                &[200001, 200004],
                auto,
                Some(&answer),
            )
            .unwrap()
            .unwrap(),
        );
    }

    #[test]
    fn inkling2_answer_grammar_rejects_nonempty_text_prefix() {
        use serde_json::json;
        use xgrammar_structural_tag::ToolChoice;
        use xgrammar_structural_tag::format::Format;
        use xgrammar_structural_tag::tool::ToolChoiceValue;

        use crate::output_grammar::{OutputGrammarContext, OutputGrammarError};

        let mut parser = test_inkling2_parser();
        parser.initialize(&[200001, 200004, 104, 105]).unwrap();
        let answer = Format::json_schema(json!({"type": "object"}));
        let result = parser.build_output_grammar(&OutputGrammarContext {
            tools: &[],
            tool_choice: &ToolChoice::Value(ToolChoiceValue::Auto),
            tool_strict_level: Default::default(),
            parallel_tool_calls: true,
            answer: Some(&answer),
            commentary: None,
        });
        assert_matches!(result, Err(OutputGrammarError::UnsupportedRequest(_)));
    }

    fn collected_call(output: &UnifiedParserOutput) -> (Vec<String>, String) {
        let calls = output.calls();
        let names = calls.iter().filter_map(|call| call.name.clone()).collect::<Vec<_>>();
        let arguments = calls.iter().map(|call| call.arguments.as_str()).collect::<String>();
        (names, arguments)
    }

    #[test]
    fn inkling_tool_call_without_args_defaults_empty_object() {
        let output = collect_stream(&[
            "<|message_model|>get_weather<|content_",
            "invoke_tool_json|>{\"name\":\"get_weather\"}",
            "<|content_model_end_sampling|>",
        ]);
        assert_eq!(output.normal_text(), "");
        let (names, arguments) = collected_call(&output);
        assert_eq!(names, ["get_weather"]);
        assert_eq!(arguments, "{}");
    }

    #[test]
    fn inkling_tool_call_arguments_before_name() {
        let output = collect_stream(&[
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            "{\"args\":{\"city\":\"SF\"},\"name\":\"get_weather\"}",
            "<|end_message|>",
        ]);
        assert_eq!(output.normal_text(), "");
        let (names, arguments) = collected_call(&output);
        assert_eq!(names, ["get_weather"]);
        assert_eq!(arguments, "{\"city\":\"SF\"}");
    }

    #[test]
    fn inkling_tool_call_preserves_raw_arguments_and_extra_member() {
        let output = collect_stream(&[concat!(
            "<|content_invoke_tool_json|>",
            "{\"note\":{\"args\":{\"city\":\"Seattle\"}},",
            "\"args\": { \"city\" : \"SF\" } ,\"name\":\"get_weather\"}",
            "<|end_message|>",
        )]);
        let (names, arguments) = collected_call(&output);
        assert_eq!(names, ["get_weather"]);
        assert_eq!(arguments, "{ \"city\" : \"SF\" }");
    }

    #[test]
    fn inkling_tool_call_with_extra_member_after_args() {
        let output = collect_stream(&[
            "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"},",
            "\"note\":\"x\"}",
            "<|end_message|>",
        ]);
        let (names, arguments) = collected_call(&output);
        assert_eq!(names, ["get_weather"]);
        assert_eq!(arguments, "{\"city\":\"SF\"}");
    }

    #[test]
    fn inkling_tool_call_end_sampling_closes_canonical_call() {
        let output = collect_stream(&[concat!(
            "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"}}",
            "<|content_model_end_sampling|>",
        )]);
        let (names, arguments) = collected_call(&output);
        assert_eq!(names, ["get_weather"]);
        assert_eq!(arguments, "{\"city\":\"SF\"}");
    }

    #[test]
    fn inkling_tool_call_rejects_non_object_args_after_name() {
        let mut parser = test_parser();
        let error = parser
            .parse_chunk(
                "<|content_invoke_tool_json|>{\"args\":42,\"name\":\"get_weather\"}<|end_message|>",
            )
            .unwrap_err();
        assert!(error.as_report().to_string().contains("valid JSON tool-call wrapper"));
    }

    #[test]
    fn inkling_tool_call_after_unclosed_text_opener() {
        let output = collect_stream(&[
            "<|message_model|><|content_text|><|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{}}<|end_message|>",
        ]);
        assert_eq!(output.normal_text(), "");
        let (names, arguments) = collected_call(&output);
        assert_eq!(names, ["get_weather"]);
        assert_eq!(arguments, "{}");
    }

    #[test]
    fn inkling_tool_call_after_text_before_marker() {
        let output = collect_stream(&[concat!(
            "<|message_model|><|content_text|>prefix",
            "<|content_invoke_tool_json|>{\"name\":\"get_weather\",",
            "\"args\":{\"city\":\"SF\"}}",
            "<|end_message|>",
        )]);
        assert_eq!(output.normal_text(), "prefix");
        let (names, arguments) = collected_call(&output);
        assert_eq!(names, ["get_weather"]);
        assert_eq!(arguments, "{\"city\":\"SF\"}");
    }

    #[test]
    fn inkling_tool_call_after_reasoning_text_before_marker() {
        let output = collect_stream(&[concat!(
            "<|content_thinking|>thinking text",
            "<|content_invoke_tool_json|>{\"name\":\"get_weather\",",
            "\"args\":{\"city\":\"SF\"}}",
            "<|end_message|>",
        )]);
        assert_eq!(output.reasoning_text(), "thinking text");
        assert!(output.normal_text().is_empty());
        let (names, arguments) = collected_call(&output);
        assert_eq!(names, ["get_weather"]);
        assert_eq!(arguments, "{\"city\":\"SF\"}");
    }
}
