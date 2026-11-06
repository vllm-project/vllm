// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Unified parser interface for reasoning and tool-call deltas.

mod beam;
mod combined;
mod ergo;
mod gemma4;
mod harmony;
mod hf;
mod hy;
mod inkling;
mod kimi_k3;
mod muse;

use std::sync::Arc;

use auto_impl::auto_impl;
pub use beam::BeamUnifiedParser;
pub use combined::CombinedParser;
pub use ergo::ErgoUnifiedParser;
pub use gemma4::Gemma4UnifiedParser;
pub use harmony::HarmonyUnifiedParser;
pub use hf::{HfPosition, HfTemplateError, HfUnifiedParser, ResponseTemplate};
pub use hy::{HyV3UnifiedParser, HyV4UnifiedParser};
pub use inkling::InklingUnifiedParser;
pub use kimi_k3::KimiK3UnifiedParser;
pub use muse::MuseUnifiedParser;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use thiserror_ext::Macro;
use vllm_tokenizer::{DecodedText, DynTokenizer};

use crate::output_grammar::{self, BuiltOutputGrammar, OutputGrammarContext, ToolStrictLevel};
use crate::reasoning::ReasoningError;
use crate::tool::{Tool, ToolCallDelta, ToolParserError, ToolParserEvent, ToolParserOutput};
use crate::utils::MarkerToken;

/// Result alias for unified parser operations.
pub type Result<T> = std::result::Result<T, UnifiedParserError>;

/// The kind of a visible message, for chat formats whose message header names
/// it, such as Harmony's `commentary` and `final` channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Text that is not the answer, such as a short update before a tool call.
    Commentary,
    /// The answer that ends the turn.
    FinalAnswer,
}

/// One parsed event emitted by a unified parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnifiedParserEvent {
    /// Normal assistant-visible text, with the attributions of the generated
    /// tokens that produced it.
    Text {
        text: DecodedText,
        /// The kind of message the text belongs to; `None` for formats that
        /// tell visible text apart only by its position.
        phase: Option<Phase>,
    },
    /// Reasoning text hidden from the normal content stream.
    ///
    /// Carries the attributions of the generated tokens that produced it, so
    /// downstream consumers can count reasoning tokens exactly. Marker spans
    /// are dropped by the parsers, keeping marker tokens out of any count.
    Reasoning(DecodedText),
    /// A tool-call update extracted from visible assistant text.
    ToolCall(ToolCallDelta),
    /// The parser saw the end of a complete call.
    ToolCallEnd {
        tool_index: usize,
        /// Replace the accumulated arguments when a parameter occurred twice.
        arguments: Option<String>,
    },
}

#[cfg(test)]
impl UnifiedParserEvent {
    /// Visible text with no phase, as formats that tell it apart by position
    /// emit it.
    pub(crate) fn text(text: DecodedText) -> Self {
        Self::Text { text, phase: None }
    }
}

/// Result of advancing unified parsing with one assistant-text input.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnifiedParserOutput {
    /// Ordered parser events committed by this input.
    pub events: Vec<UnifiedParserEvent>,
}

impl UnifiedParserOutput {
    /// Append one visible text event, with no phase, if its text is non-empty.
    pub fn push_text(&mut self, delta: DecodedText) {
        self.push_visible(delta, None);
    }

    /// Append the visible text of a message whose header names its `phase`,
    /// if the text is non-empty.
    pub fn push_phased_text(&mut self, delta: DecodedText, phase: Phase) {
        self.push_visible(delta, Some(phase));
    }

    /// Append one visible text event if its text is non-empty, joining it to
    /// the last one when that has the same phase.
    fn push_visible(&mut self, delta: DecodedText, phase: Option<Phase>) {
        if delta.text.is_empty() {
            return;
        }
        if let Some(UnifiedParserEvent::Text {
            text,
            phase: last_phase,
        }) = self.events.last_mut()
            && *last_phase == phase
        {
            text.append(delta);
            return;
        }
        self.events.push(UnifiedParserEvent::Text { text: delta, phase });
    }

    /// Append one reasoning text event if `delta` is non-empty.
    ///
    /// A piece with empty text but non-empty attributions (zero-width tokens
    /// only) is still kept: the tokens count as reasoning.
    pub fn push_reasoning(&mut self, delta: DecodedText) {
        if delta.is_fully_empty() {
            return;
        }
        if let Some(UnifiedParserEvent::Reasoning(last_text)) = self.events.last_mut() {
            last_text.append(delta);
            return;
        }
        self.events.push(UnifiedParserEvent::Reasoning(delta));
    }

    /// Append one tool-call event.
    pub fn push_call(&mut self, call: ToolCallDelta) {
        self.events.push(UnifiedParserEvent::ToolCall(call));
    }

    /// Append parsed tool parser output as unified events.
    pub fn append_tool_output(&mut self, output: ToolParserOutput) {
        for event in output.events {
            match event {
                ToolParserEvent::Text(text) => self.push_text(text),
                ToolParserEvent::ToolCall(call) => self.push_call(call),
                ToolParserEvent::ToolCallEnd {
                    tool_index,
                    arguments,
                } => {
                    self.events.push(UnifiedParserEvent::ToolCallEnd {
                        tool_index,
                        arguments,
                    });
                }
            }
        }
    }

    /// Append another parser output onto this one.
    pub fn append(&mut self, other: Self) {
        for event in other.events {
            match event {
                UnifiedParserEvent::Text { text, phase } => self.push_visible(text, phase),
                UnifiedParserEvent::Reasoning(reasoning) => self.push_reasoning(reasoning),
                UnifiedParserEvent::ToolCall(call) => self.push_call(call),
                event @ UnifiedParserEvent::ToolCallEnd { .. } => self.events.push(event),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use vllm_tokenizer::{DecodedText, TokenAnchor, TokenAttribution};

    use super::{UnifiedParserEvent, UnifiedParserOutput};
    use crate::tool::ToolCallDelta;

    #[test]
    fn unified_parser_output_coalesces_adjacent_text_events() {
        let mut output = UnifiedParserOutput::default();
        output.push_text(DecodedText::unattributed("hello"));
        output.push_text(DecodedText::unattributed(" "));
        output.push_text(DecodedText::unattributed("world"));
        output.push_reasoning(DecodedText::unattributed("think"));
        output.push_reasoning(DecodedText::unattributed("ing"));
        output.push_call(ToolCallDelta {
            tool_index: 0,
            name: Some("lookup".to_string()),
            arguments: "{}".to_string(),
        });
        output.push_text(DecodedText::unattributed("!"));

        assert_eq!(
            output.events,
            vec![
                UnifiedParserEvent::text(DecodedText::unattributed("hello world")),
                UnifiedParserEvent::Reasoning(DecodedText::unattributed("thinking")),
                UnifiedParserEvent::ToolCall(ToolCallDelta {
                    tool_index: 0,
                    name: Some("lookup".to_string()),
                    arguments: "{}".to_string(),
                }),
                UnifiedParserEvent::text(DecodedText::unattributed("!")),
            ]
        );
    }

    #[test]
    fn unified_parser_output_append_coalesces_adjacent_events() {
        let mut output = UnifiedParserOutput::default();
        output.push_text(DecodedText::unattributed("hello"));

        let mut other = UnifiedParserOutput::default();
        other.push_text(DecodedText::unattributed(" "));
        other.push_text(DecodedText::unattributed("world"));
        other.push_reasoning(DecodedText::unattributed("think"));
        output.append(other);

        let mut after_reasoning = UnifiedParserOutput::default();
        after_reasoning.push_reasoning(DecodedText::unattributed("ing"));
        after_reasoning.push_text(DecodedText::unattributed("!"));
        output.append(after_reasoning);

        assert_eq!(
            output.events,
            vec![
                UnifiedParserEvent::text(DecodedText::unattributed("hello world")),
                UnifiedParserEvent::Reasoning(DecodedText::unattributed("thinking")),
                UnifiedParserEvent::text(DecodedText::unattributed("!")),
            ]
        );
    }

    #[test]
    fn unified_parser_output_reasoning_coalescing_rebases_attributions() {
        let mut output = UnifiedParserOutput::default();
        output.push_reasoning(DecodedText {
            text: "think".to_string(),
            attributions: [TokenAttribution {
                token_id: 1,
                position: 0,
                anchor: TokenAnchor::Visible { byte_offset: 0 },
            }]
            .into_iter()
            .collect(),
        });
        output.push_reasoning(DecodedText {
            text: "ing".to_string(),
            attributions: [TokenAttribution {
                token_id: 2,
                position: 0,
                anchor: TokenAnchor::Visible { byte_offset: 0 },
            }]
            .into_iter()
            .collect(),
        });
        // A zero-width-token-only piece is kept: the tokens count as reasoning.
        output.push_reasoning(DecodedText {
            text: String::new(),
            attributions: [TokenAttribution {
                token_id: 3,
                position: 0,
                anchor: TokenAnchor::ZeroWidth { byte_offset: 0 },
            }]
            .into_iter()
            .collect(),
        });

        assert_eq!(
            output.events,
            vec![UnifiedParserEvent::Reasoning(DecodedText {
                text: "thinking".to_string(),
                attributions: [
                    TokenAttribution {
                        token_id: 1,
                        position: 0,
                        anchor: TokenAnchor::Visible { byte_offset: 0 },
                    },
                    TokenAttribution {
                        token_id: 2,
                        position: 0,
                        anchor: TokenAnchor::Visible { byte_offset: 5 },
                    },
                    TokenAttribution {
                        token_id: 3,
                        position: 0,
                        anchor: TokenAnchor::ZeroWidth { byte_offset: 8 },
                    },
                ]
                .into_iter()
                .collect(),
            })]
        );
    }
}

/// Inputs for building one request's unified parser. Built per request:
/// tools and the response template are borrowed, the tokenizer is an `Arc`.
///
/// A registry builds each registered parser from this, once per request
/// stream, with the `create` function it was registered with: by
/// convention the parser type's inherent
/// `create(ctx) -> Result<Box<dyn UnifiedParser>>`.
/// [`UnifiedParser`] has only the per-stream methods, so parsers assembled
/// from other parts need not be constructible from a context.
pub struct UnifiedParserContext<'a> {
    /// The request's tools.
    pub tools: &'a [Tool],
    /// The model's tokenizer.
    pub tokenizer: DynTokenizer,
    /// The checkpoint's `response_template`, or why it is unavailable.
    pub response_template: &'a std::result::Result<Arc<ResponseTemplate>, HfTemplateError>,
}

/// Incremental parser that extracts reasoning and tool-call events from assistant output.
#[auto_impl(Box)]
pub trait UnifiedParser: Send {
    /// Take the source of a call that emitted deltas but never completed.
    /// On failure the final message can recover this prefix before the unconsumed
    /// text from `Self::reset`. Parsers that commit calls immediately return `None`.
    fn take_unfinished_tool_call(&mut self) -> Option<String> {
        None
    }

    /// Initialize parser state from prompt token IDs before output deltas arrive.
    fn initialize(&mut self, _prompt_token_ids: &[u32]) -> Result<()> {
        Ok(())
    }

    /// Return whether decoded output must preserve tokenizer special tokens.
    fn preserve_special_tokens(&self) -> bool {
        false
    }

    /// Return the tool strict level applied when the operator leaves
    /// `--tool-strict-level` unset.
    fn default_tool_strict_level(&self) -> ToolStrictLevel {
        ToolStrictLevel::Auto
    }

    /// Build the request output grammar after prompt-based initialization.
    ///
    /// Under an answer constraint ([`OutputGrammarContext::answer`]), the
    /// grammar keeps the visible-text contract:
    ///
    /// - Visible text, which the parser returns as content, matches the answer
    ///   format or is absent.
    /// - Only commentary the route labels apart from the answer, such as
    ///   Responses messages with a `phase`, is free: it takes the format of
    ///   [`OutputGrammarContext::commentary`] instead.
    /// - On routes that cannot label it, a format whose message headers name
    ///   commentary, such as Harmony's `commentary` channel, admits at most one
    ///   commentary message, in the answer format, before the calls, and a call
    ///   must follow it. None comes before the final answer.
    /// - A tool choice that obliges a call obeys the answer constraint too.
    ///
    /// The default builds none, so the request's own constraint applies
    /// unchanged, and refuses an answer constraint that would have to be
    /// composed with tool calls.
    fn build_output_grammar(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
        output_grammar::refuse_answer_without_tool_grammar(ctx)?;
        Ok(None)
    }

    /// Return the ID a tool call must carry, by index: one the model emitted,
    /// or one the parser assigned because its chat format accepts no other
    /// form. `None` leaves the ID to the caller.
    fn tool_call_id(&self, _tool_index: usize) -> Option<&str> {
        None
    }

    /// Feed one decoded text delta into the parser, appending committed output into `output`.
    fn parse_into(&mut self, delta: DecodedText, output: &mut UnifiedParserOutput) -> Result<()>;

    /// Flush any buffered parser state at end of stream.
    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        Ok(UnifiedParserOutput::default())
    }

    /// Clear parser state and return currently uncommitted buffered text.
    fn reset(&mut self) -> DecodedText {
        DecodedText::default()
    }
}

/// Errors produced while creating or running unified parsers.
#[derive(Debug, Error, Macro)]
#[thiserror_ext(macro(path = "crate::unified", mangle))]
pub enum UnifiedParserError {
    /// The checkpoint's `response_template` cannot drive the parser.
    #[error(transparent)]
    ResponseTemplate(#[from] HfTemplateError),
    #[error("tokenizer is missing unified parser token `{token}`")]
    MissingToken { token: String },
    #[error("unified parser parsing failed: {message}")]
    ParsingFailed { message: String },
    /// The output ended inside a tool call, e.g. at `max_tokens` or a stop
    /// string: the call's markup is truncated rather than malformed.
    #[error("incomplete {parser} tool call")]
    IncompleteToolCall { parser: &'static str },
    #[error(transparent)]
    Reasoning(#[from] ReasoningError),
    #[error(transparent)]
    Tool(#[from] ToolParserError),
}

impl UnifiedParserError {
    /// Whether the output ended inside a tool call, from this parser or the
    /// tool parser it drives.
    pub fn is_incomplete_tool_call(&self) -> bool {
        matches!(
            self,
            Self::IncompleteToolCall { .. }
                | Self::Tool(ToolParserError::IncompleteToolCall { .. })
        )
    }
}

/// Returns the ID for the given token, or an error if it's not found.
fn token_id(tokenizer: &dyn vllm_tokenizer::Tokenizer, token: &str) -> Result<u32> {
    tokenizer.token_to_id(token).ok_or_else(|| UnifiedParserError::MissingToken {
        token: token.to_string(),
    })
}

/// Resolves `token` to a [`MarkerToken`], or an error if it's not found.
fn marker_token(tokenizer: &dyn vllm_tokenizer::Tokenizer, token: &str) -> Result<MarkerToken> {
    Ok(MarkerToken {
        id: token_id(tokenizer, token)?,
        text: token.to_string(),
    })
}
