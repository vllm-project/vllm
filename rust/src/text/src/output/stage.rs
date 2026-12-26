// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Processing that runs inside the decoding stream, one engine update at a
//! time, so that it can end the request.

use vllm_tokenizer::{DecodedText, TokenAnchor};

use super::decoded::{TextDecodeOptions, matches_stop_string};
use super::logprobs::DecodedLogprobs;

/// Processes one request's decoded text in the step that decodes it.
///
/// The decoding stream emits [`Self::Output`] in place of the text. When a stage
/// reports a [`StopMatch`], the stream cuts the tokens after it, finishes the
/// request, and aborts it in the engine, as for a stop string it matches itself.
pub trait TextStage: Send + 'static {
    /// What the stage turns one update's text into.
    type Output: Send;

    /// Process the text and logprob rows one update releases. `finished` tells
    /// whether the update is the last one.
    fn process(
        &mut self,
        decoded: DecodedText,
        logprobs: Option<&DecodedLogprobs>,
        finished: bool,
    ) -> (Self::Output, Option<StopMatch>);
}

/// Stage that passes the decoded text on.
pub(crate) struct PlainText;

impl TextStage for PlainText {
    type Output = DecodedText;

    fn process(
        &mut self,
        decoded: DecodedText,
        _logprobs: Option<&DecodedLogprobs>,
        _finished: bool,
    ) -> (DecodedText, Option<StopMatch>) {
        (decoded, None)
    }
}

/// A stop string found by a [`TextStage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopMatch {
    pub stop_string: String,
    /// Position of the output token that completed the stop string, or `None`
    /// when no token is attributed to the text.
    pub token_position: Option<u32>,
}

/// Matches a request's stop strings on text that arrives in pieces.
#[derive(Debug, Clone)]
pub struct StopStringMatcher {
    stop_strings: Vec<String>,
    include_in_output: bool,
    min_tokens: u32,
    /// Bytes to hold back, which may begin a stop string.
    min_bytes_to_buffer: usize,
    /// Text pushed since the last [`Self::flush`].
    text: String,
    /// The end of `text` that is not released yet.
    held: DecodedText,
}

impl StopStringMatcher {
    /// Create a matcher for the stop strings of `options`, if it has any.
    pub fn new(options: &TextDecodeOptions) -> Option<Self> {
        let stop_strings = options.stop_strings.clone().filter(|stops| !stops.is_empty())?;
        Some(Self {
            stop_strings,
            include_in_output: options.include_stop_str_in_output,
            min_tokens: options.min_tokens,
            min_bytes_to_buffer: options.min_bytes_to_buffer(),
            text: String::new(),
            held: DecodedText::default(),
        })
    }

    /// Append `piece` and return the text that is ready. If a stop string
    /// matched, the text ends there and the rest is dropped.
    pub fn push(&mut self, piece: DecodedText) -> (DecodedText, Option<StopMatch>) {
        let mut new_bytes = piece.text.len();
        self.text.push_str(&piece.text);
        self.held.append(piece);
        let released = self.text.len() - self.held.text.len();

        while let Some((index, start)) =
            matches_stop_string(&self.stop_strings, &self.text, new_bytes)
        {
            let end = start + self.stop_strings[index].len();
            let token_position = self.last_token_before(end - released);
            if token_position.is_some_and(|position| position < self.min_tokens) {
                new_bytes = self.text.len() - end;
                continue;
            }
            let cut = if self.include_in_output { end } else { start };
            let stop = StopMatch {
                stop_string: self.stop_strings.swap_remove(index),
                token_position,
            };
            let ready = self.held.drain_prefix(cut - released);
            self.flush();
            return (ready, Some(stop));
        }

        let ready = self.held.text.len().saturating_sub(self.min_bytes_to_buffer);
        let ready = self.held.text.floor_char_boundary(ready);
        (self.held.drain_prefix(ready), None)
    }

    /// Release the held text. A stop string does not match across the flush.
    pub fn flush(&mut self) -> DecodedText {
        self.text.clear();
        self.held.take()
    }

    /// Position of the last token with text before `end` in the held text.
    fn last_token_before(&self, end: usize) -> Option<u32> {
        self.held
            .attributions
            .iter()
            .rfind(|attribution| {
                matches!(attribution.anchor, TokenAnchor::Visible { byte_offset }
                    if (byte_offset as usize) < end)
            })
            .map(|attribution| attribution.position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matcher(stop: &str) -> StopStringMatcher {
        StopStringMatcher::new(&TextDecodeOptions {
            stop_strings: Some(vec![stop.to_string()]),
            ..Default::default()
        })
        .unwrap()
    }

    #[test]
    fn a_stop_string_does_not_match_across_a_flush() {
        let mut matcher = matcher("STOP");

        let (text, stop) = matcher.push(DecodedText::unattributed("one ST"));
        assert_eq!((text.text.as_str(), stop), ("one", None));
        assert_eq!(matcher.flush().text, " ST");
        let (text, stop) = matcher.push(DecodedText::unattributed("OP two"));

        assert_eq!((text.text.as_str(), stop), ("OP ", None));
        assert_eq!(matcher.flush().text, "two");
    }

    #[test]
    fn a_match_in_unattributed_text_has_no_token() {
        let mut matcher = matcher("STOP");

        let (text, stop) = matcher.push(DecodedText::unattributed("one STOP two"));

        assert_eq!(text.text, "one ");
        assert_eq!(
            stop,
            Some(StopMatch {
                stop_string: "STOP".to_string(),
                token_position: None,
            })
        );
        assert_eq!(matcher.flush().text, "");
    }
}
