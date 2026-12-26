// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer};
use winnow::error::ErrMode;

use super::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta, ReasoningParser,
    ReasoningParserContext, ReasoningTokenBoundaries, Result,
};
use crate::utils::{MarkerLike as _, attributed_with_markers};

const M3_THINK_START: &str = "<mm:think>";
const M3_THINK_END: &str = "</mm:think>";

/// Reasoning parser for MiniMax M3 style outputs.
///
/// MiniMax M3 uses `<mm:think>...</mm:think>` delimiters. Its chat template may
/// prefill either delimiter depending on the requested thinking mode, so the
/// shared delimited parser derives the starting state from the rendered prompt.
pub struct MiniMaxM3ReasoningParser {
    inner: DelimitedReasoningParser,
    /// True until the first response text is classified. Only this position may
    /// drop a stray `</mm:think>` emitted at the start of a response.
    at_response_start: bool,
    /// Holds an initial suffix like `</mm` while it may still complete into the
    /// leading closer on a later chunk.
    leading_end_buffer: DecodedText,
}

impl MiniMaxM3ReasoningParser {
    /// Create a MiniMax M3 parser backed by the shared delimited state machine.
    pub fn new(tokenizer: DynTokenizer) -> Result<Self> {
        Ok(Self {
            inner: DelimitedReasoningParserBuilder::new(tokenizer, M3_THINK_START, M3_THINK_END)
                .build()?,
            at_response_start: true,
            leading_end_buffer: DecodedText::default(),
        })
    }

    /// Drop a response-leading dedicated `</mm:think>` while preserving later
    /// unmatched closers as ordinary content.
    fn push_inner(&mut self, delta: DecodedText) -> ReasoningDelta {
        if self.at_response_start && !self.inner.in_reasoning() {
            self.leading_end_buffer.append(delta);
            let mut buffered = self.leading_end_buffer.take();

            let leading_end = self
                .inner
                .end_marker()
                .as_marker()
                .parse_next(&mut attributed_with_markers(&buffered, &()))
                .map(str::len);
            match leading_end {
                Ok(end_len) => {
                    self.at_response_start = false;
                    // The dropped marker span keeps its tokens out of any count.
                    buffered.discard_prefix(end_len);
                    return self.inner.push(buffered);
                }
                // The dedicated closer may still be arriving.
                Err(ErrMode::Incomplete(_)) => {
                    self.leading_end_buffer = buffered;
                    return ReasoningDelta::default();
                }
                Err(_) => {
                    self.at_response_start = false;
                    return self.inner.push(buffered);
                }
            }
        }

        self.inner.push(delta)
    }
}

fn append_delta(target: &mut ReasoningDelta, delta: ReasoningDelta) {
    if let Some(reasoning) = delta.reasoning {
        target.push_reasoning(reasoning);
    }
    if let Some(content) = delta.content {
        target.push_content(content);
    }
}

impl MiniMaxM3ReasoningParser {
    pub fn create(ctx: ReasoningParserContext) -> Result<Box<dyn ReasoningParser>> {
        Ok(Box::new(Self::new(ctx.tokenizer)?))
    }
}

impl ReasoningParser for MiniMaxM3ReasoningParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.inner.initialize(prompt_token_ids)?;
        self.at_response_start = true;
        self.leading_end_buffer.clear();
        Ok(())
    }

    fn reasoning_token_boundaries(&self) -> Option<ReasoningTokenBoundaries> {
        Some(self.inner.token_boundaries())
    }

    fn push(&mut self, delta: DecodedText) -> Result<ReasoningDelta> {
        Ok(self.push_inner(delta))
    }

    fn finish(&mut self) -> Result<ReasoningDelta> {
        let mut delta = ReasoningDelta::default();
        if !self.leading_end_buffer.is_fully_empty() {
            let pending = self.leading_end_buffer.take();
            self.at_response_start = false;
            append_delta(&mut delta, self.inner.push(pending));
        }
        append_delta(&mut delta, self.inner.finish());
        Ok(delta)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::decode_ids;

    use super::MiniMaxM3ReasoningParser;
    use crate::reasoning::ReasoningParser;
    use crate::reasoning::tests::{
        MM_THINK_END_ID, MM_THINK_START_ID, content_str, decode, fake_tokenizer, push_str,
        reasoning_str,
    };

    #[test]
    fn minimax_m3_handles_explicit_think_delimiters() {
        let tokenizer = Arc::new(fake_tokenizer());
        let mut parser = MiniMaxM3ReasoningParser::new(tokenizer).unwrap();

        let delta = push_str(&mut parser, "<mm:think>reason</mm:think>answer");
        assert_eq!(reasoning_str(&delta), Some("reason"));
        assert_eq!(content_str(&delta), Some("answer"));
    }

    #[test]
    fn minimax_m3_drops_leading_end_marker() {
        let tokenizer = Arc::new(fake_tokenizer());
        let mut parser = MiniMaxM3ReasoningParser::new(tokenizer).unwrap();

        let delta = push_str(&mut parser, "</mm:think>answer");
        assert_eq!(delta.reasoning, None);
        assert_eq!(content_str(&delta), Some("answer"));
    }

    #[test]
    fn minimax_m3_keeps_ordinary_leading_end_marker() {
        let tokenizer = fake_tokenizer();
        let mut parser = MiniMaxM3ReasoningParser::new(Arc::new(fake_tokenizer())).unwrap();

        // Ordinary bytes spelling `</mm:think>` are content, and a partial one
        // is not held back.
        let ordinary =
            |text: &str| decode_ids(&tokenizer, &tokenizer.encode_ordinary(text).unwrap());
        let head = parser.push(ordinary("</mm")).unwrap();
        assert_eq!(content_str(&head), Some("</mm"));
        let rest = parser.push(ordinary(":think>answer")).unwrap();
        assert_eq!(content_str(&rest), Some(":think>answer"));
    }

    #[test]
    fn minimax_m3_preserves_non_leading_end_marker() {
        let tokenizer = Arc::new(fake_tokenizer());
        let mut parser = MiniMaxM3ReasoningParser::new(tokenizer).unwrap();

        let delta = push_str(&mut parser, "XXX</mm:think>YYY");
        assert_eq!(delta.reasoning, None);
        assert_eq!(content_str(&delta), Some("XXX</mm:think>YYY"));
    }

    #[test]
    fn minimax_m3_drops_split_leading_end_marker() {
        let tokenizer = Arc::new(fake_tokenizer());
        let mut parser = MiniMaxM3ReasoningParser::new(tokenizer).unwrap();

        let [head, rest] = decode(["</mm", ":think>answer"]);
        assert!(parser.push(head).unwrap().is_empty());
        let delta = parser.push(rest).unwrap();
        assert_eq!(delta.reasoning, None);
        assert_eq!(content_str(&delta), Some("answer"));
    }

    #[test]
    fn minimax_m3_uses_prompt_prefilled_start_marker() {
        let tokenizer = Arc::new(fake_tokenizer());
        let mut parser = MiniMaxM3ReasoningParser::new(tokenizer).unwrap();
        parser.initialize(&[MM_THINK_START_ID]).unwrap();

        let delta = push_str(&mut parser, "reason</mm:think>answer");
        assert_eq!(reasoning_str(&delta), Some("reason"));
        assert_eq!(content_str(&delta), Some("answer"));
    }

    #[test]
    fn minimax_m3_uses_prompt_prefilled_end_marker() {
        let tokenizer = Arc::new(fake_tokenizer());
        let mut parser = MiniMaxM3ReasoningParser::new(tokenizer).unwrap();
        parser.initialize(&[MM_THINK_END_ID]).unwrap();

        let delta = push_str(&mut parser, "answer");
        assert_eq!(delta.reasoning, None);
        assert_eq!(content_str(&delta), Some("answer"));
    }
}
