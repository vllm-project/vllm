// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer, Tokenizer};
use winnow::Parser;
use winnow::combinator::{alt, fail, peek};
use winnow::error::ErrMode;
use winnow::stream::StreamIsPartial;
use xgrammar_structural_tag::format::Format;

use super::{ReasoningDelta, ReasoningError, Result};
use crate::utils::{Marker, MarkerToken, attributed_with_markers, safe_text_len_mul};

/// Build a delimited reasoning parser with fixed text at each boundary.
pub(crate) struct DelimitedReasoningParserBuilder {
    tokenizer: DynTokenizer,
    start_token: String,
    end_token: String,
    before_start: &'static str,
    after_start: &'static str,
    before_end: &'static str,
    after_end: &'static str,
    implicit_end: Option<String>,
}

impl DelimitedReasoningParserBuilder {
    /// Configure the tokenizer and reasoning delimiters.
    pub(crate) fn new(
        tokenizer: DynTokenizer,
        start_token: impl Into<String>,
        end_token: impl Into<String>,
    ) -> Self {
        Self {
            tokenizer,
            start_token: start_token.into(),
            end_token: end_token.into(),
            before_start: "",
            after_start: "",
            before_end: "",
            after_end: "",
            implicit_end: None,
        }
    }

    /// Include a fixed prefix when it immediately precedes the start marker.
    pub(crate) fn with_before_start(mut self, before_start: &'static str) -> Self {
        self.before_start = before_start;
        self
    }

    /// Consume fixed text immediately after the start marker.
    pub(crate) fn with_after_start(mut self, after_start: &'static str) -> Self {
        self.after_start = after_start;
        self
    }

    /// Include a fixed prefix when it immediately precedes the end marker.
    pub(crate) fn with_before_end(mut self, before_end: &'static str) -> Self {
        self.before_end = before_end;
        self
    }

    /// Consume fixed text immediately after the end marker.
    pub(crate) fn with_after_end(mut self, after_end: &'static str) -> Self {
        self.after_end = after_end;
        self
    }

    /// Also end reasoning before `token`, which stays in the content, for a
    /// model that may start that section (such as a tool call) without the
    /// end marker. The output grammar still leaves reasoning only through the
    /// end marker.
    pub(crate) fn with_implicit_end(mut self, token: impl Into<String>) -> Self {
        self.implicit_end = Some(token.into());
        self
    }

    /// Create one delimited parser state machine.
    pub(crate) fn build(self) -> Result<DelimitedReasoningParser> {
        let start_token_id = self.tokenizer.token_to_id(&self.start_token).ok_or_else(|| {
            ReasoningError::MissingToken {
                token: self.start_token.clone(),
            }
        })?;
        let end_token_id = self.tokenizer.token_to_id(&self.end_token).ok_or_else(|| {
            ReasoningError::MissingToken {
                token: self.end_token.clone(),
            }
        })?;

        let delimiter = |token: String, id: u32, before: &str| {
            let token = MarkerToken { text: token, id };
            (
                Marker::token(&token),
                Marker::text(before).then_token(&token),
            )
        };
        let (start, framed_start) = delimiter(self.start_token, start_token_id, self.before_start);
        let (end, framed_end) = delimiter(self.end_token, end_token_id, self.before_end);
        let preserve_special_tokens = self.tokenizer.is_special_id(start_token_id)
            || self.tokenizer.is_special_id(end_token_id);
        let implicit_end = self
            .implicit_end
            .map(|token| match self.tokenizer.token_to_id(&token) {
                Some(id) => Ok(Marker::token(&MarkerToken { text: token, id })),
                None => Err(ReasoningError::MissingToken { token }),
            })
            .transpose()?;

        Ok(DelimitedReasoningParser {
            tokenizer: self.tokenizer,
            start,
            framed_start,
            end,
            framed_end,
            implicit_end,
            start_token_id,
            end_token_id,
            before_start: self.before_start,
            after_start: self.after_start,
            after_end: self.after_end,
            preserve_special_tokens,
            current_in_reasoning: false,
            prompt_closed_reasoning: false,
            buffer: DecodedText::default(),
            pending_after: "",
        })
    }
}

/// Shared incremental state machine for tag-delimited reasoning protocols.
///
/// This helper is intentionally not a public parser type. Model-family parser
/// wrappers own one `DelimitedReasoningParser` internally and expose the
/// request-facing [`super::ReasoningParser`] trait.
///
/// The shared state machine stays generic by deriving its initial
/// `current_in_reasoning` state from the prompt token boundary instead of
/// hardcoding model-family conventions. That means families with the same
/// delimiters can often reuse this implementation even if their chat templates
/// prefill different prompts.
///
/// A delimiter counts only where its dedicated token produced it: the same
/// bytes spelled by ordinary tokens (the model quoting `</think>`) stay body
/// text, as in the Python parsers' streaming path. The parser therefore needs
/// attributed input; fed unattributed text, it never crosses a delimiter.
pub(crate) struct DelimitedReasoningParser {
    tokenizer: DynTokenizer,
    start: Marker,
    framed_start: Marker,
    end: Marker,
    framed_end: Marker,
    /// Ends reasoning without being consumed; see
    /// [`DelimitedReasoningParserBuilder::with_implicit_end`].
    implicit_end: Option<Marker>,
    start_token_id: u32,
    end_token_id: u32,
    before_start: &'static str,
    after_start: &'static str,
    after_end: &'static str,
    /// The tokenizer marks a delimiter special, so decoding must keep special
    /// tokens or the delimiter never reaches the parser.
    preserve_special_tokens: bool,

    // Mutable state.
    current_in_reasoning: bool,
    /// The prompt's last reasoning boundary is an end marker.
    prompt_closed_reasoning: bool,
    buffer: DecodedText,
    pending_after: &'static str,
}

impl DelimitedReasoningParser {
    /// Whether decoding must keep special tokens for the delimiters to arrive.
    pub(crate) fn preserve_special_tokens(&self) -> bool {
        self.preserve_special_tokens
    }

    /// Initialize the starting state and remaining framing from prompt tokens.
    pub(crate) fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.buffer = DecodedText::default();
        self.current_in_reasoning = false;
        self.prompt_closed_reasoning = false;
        self.pending_after = "";
        if let Some((index, in_reasoning)) = last_reasoning_boundary_position(
            prompt_token_ids,
            self.start_token_id,
            self.end_token_id,
            self.tokenizer.as_ref(),
        ) {
            self.current_in_reasoning = in_reasoning;
            self.prompt_closed_reasoning = !in_reasoning;
            self.pending_after = if in_reasoning {
                self.after_start
            } else {
                self.after_end
            };
            if !self.pending_after.is_empty() && index + 1 < prompt_token_ids.len() {
                let tail = self.tokenizer.decode(&prompt_token_ids[index + 1..], false)?;
                self.pending_after = self.pending_after.strip_prefix(&tail).unwrap_or("");
            }
        }
        Ok(())
    }

    /// Return whether the parser is currently inside a reasoning section.
    pub(crate) fn in_reasoning(&self) -> bool {
        self.current_in_reasoning
    }

    /// The end delimiter, guarded by its token.
    pub(crate) fn end_marker(&self) -> &Marker {
        &self.end
    }

    /// Wrap visible output from the initialized reasoning and framing state.
    pub(crate) fn wrap_visible_format(&self, visible: &Format) -> Format {
        // A prompt that closed reasoning (e.g. thinking disabled in the chat
        // template) leaves only its unconsumed separator before visible output,
        // as Python constrains it from the first generated token.
        if self.prompt_closed_reasoning {
            if self.pending_after.is_empty() {
                return visible.clone();
            }
            return Format::sequence(vec![
                Format::const_string(self.pending_after),
                visible.clone(),
            ]);
        }

        Format::sequence(vec![self.reasoning_format(), visible.clone()])
    }

    /// The reasoning block before visible output, matched by marker tokens as
    /// the parser matches it.
    ///
    /// The parser opens reasoning only on the start token and leaves it only on
    /// the end token, so a delimiter spelled by ordinary tokens never opens or
    /// closes reasoning. The body excludes the end token, which is therefore
    /// the only way out of reasoning.
    fn reasoning_format(&self) -> Format {
        let mut elements = Vec::new();
        if !self.current_in_reasoning {
            if !self.before_start.is_empty() {
                elements.push(Format::const_string(self.before_start));
            }
            elements.push(Format::token(self.start.as_str()));
        }
        elements.push(Format::any_tokens_excluding(&[self.end.as_str()]));
        elements.push(Format::token(self.end.as_str()));
        if !self.after_end.is_empty() {
            elements.push(Format::const_string(self.after_end));
        }

        let reasoning = Format::sequence(elements);
        if self.current_in_reasoning {
            reasoning
        } else {
            Format::optional(reasoning)
        }
    }

    /// Parse one decoded text delta and return its reasoning/content split.
    pub(crate) fn push(&mut self, delta: DecodedText) -> ReasoningDelta {
        self.buffer.append(delta);
        self.parse_buffer(false)
    }

    /// Flush partial framing and delimiters as body text at end of stream.
    pub(crate) fn finish(&mut self) -> ReasoningDelta {
        self.parse_buffer(true)
    }

    /// Reasoning and content pieces keep the attributions of the tokens that
    /// produced them; delimiter marker spans are drained and dropped, keeping
    /// marker tokens out of any count.
    fn parse_buffer(&mut self, finishing: bool) -> ReasoningDelta {
        let mut delta = ReasoningDelta::default();
        loop {
            if !self.pending_after.is_empty() {
                if self.buffer.text.starts_with(self.pending_after) {
                    let _ = self.buffer.drain_prefix(self.pending_after.len());
                } else if !finishing && self.pending_after.starts_with(&self.buffer.text) {
                    break;
                }
                // A mismatch preserves the candidate as body text.
                self.pending_after = "";
            }

            let (marker, framed_marker) = if self.current_in_reasoning {
                (&self.end, &self.framed_end)
            } else {
                (&self.start, &self.framed_start)
            };
            let implicit_end = self.implicit_end.as_ref().filter(|_| self.current_in_reasoning);
            let mut input = attributed_with_markers(&self.buffer, &());
            if finishing {
                // Partial delimiters at the end of the stream are body text.
                let _ = input.complete();
            }
            // The length of a delimiter to consume, or `None` at an implicit end.
            let boundary = alt((
                alt((framed_marker, marker)).map(|delimiter: &str| Some(delimiter.len())),
                |input: &mut _| match implicit_end {
                    Some(implicit_end) => peek(implicit_end).value(None).parse_next(input),
                    None => fail.parse_next(input),
                },
            ))
            .parse_next(&mut input);
            let body_len = match boundary {
                Ok(boundary_len) => {
                    // Zero-width tokens before the delimiter stay in the current state.
                    let body = self.buffer.drain_prefix(0);
                    self.push_body(&mut delta, body);
                    let _ = self.buffer.drain_prefix(boundary_len.unwrap_or(0));
                    self.current_in_reasoning = !self.current_in_reasoning;
                    self.pending_after = match boundary_len {
                        None => "",
                        Some(_) if self.current_in_reasoning => self.after_start,
                        Some(_) => self.after_end,
                    };
                    continue;
                }
                // A delimiter may start here once more input arrives.
                Err(ErrMode::Incomplete(_)) => None,
                // Body text runs up to the next delimiter that may start; the
                // rest is held back. Fails only on an empty input.
                Err(_) => match implicit_end {
                    Some(implicit_end) => {
                        safe_text_len_mul(&mut input, &[framed_marker, marker, implicit_end])
                    }
                    None => safe_text_len_mul(&mut input, &[framed_marker, marker]),
                }
                .ok(),
            };
            let body = self.buffer.drain_prefix(body_len.unwrap_or(0));
            self.push_body(&mut delta, body);
            if body_len.is_none() {
                break;
            }
        }
        delta
    }

    fn push_body(&self, delta: &mut ReasoningDelta, body: DecodedText) {
        if self.current_in_reasoning {
            delta.push_reasoning(body);
        } else {
            delta.push_content(body);
        }
    }
}

/// Determine the reasoning state implied by the last prompt boundary, if any.
pub(crate) fn last_reasoning_boundary(
    prompt_token_ids: &[u32],
    start_token_id: u32,
    end_token_id: u32,
    tokenizer: &dyn Tokenizer,
) -> Option<bool> {
    last_reasoning_boundary_position(prompt_token_ids, start_token_id, end_token_id, tokenizer)
        .map(|(_, in_reasoning)| in_reasoning)
}

fn last_reasoning_boundary_position(
    prompt_token_ids: &[u32],
    start_token_id: u32,
    end_token_id: u32,
    tokenizer: &dyn Tokenizer,
) -> Option<(usize, bool)> {
    for (index, &token_id) in prompt_token_ids.iter().enumerate().rev() {
        if token_id == start_token_id {
            return Some((index, true));
        }
        if token_id == end_token_id {
            return Some((index, false));
        }
        if tokenizer.is_special_id(token_id) {
            return None;
        }
    }

    None
}
