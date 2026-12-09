// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::DecodedText;
use xgrammar_structural_tag::format::Format;

use super::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta, ReasoningParser,
    ReasoningParserContext, Result,
};
use crate::output_grammar::{self, OutputGrammarContext};
use crate::tool::ZAYA_TOOL_CALL_START;

/// Reasoning parser for ZAYA1.
///
/// ZAYA1 frames reasoning as Qwen3 does (`<think>\n...\n</think>\n\n`), and a
/// `<zyphra_tool_call>` also ends reasoning when the model calls a tool without
/// closing it, as in Python `ZayaParser`.
pub struct ZayaReasoningParser {
    inner: DelimitedReasoningParser,
}

impl ZayaReasoningParser {
    pub fn create(ctx: ReasoningParserContext) -> Result<Box<dyn ReasoningParser>> {
        Ok(Box::new(Self {
            inner: DelimitedReasoningParserBuilder::new(ctx.tokenizer, "<think>", "</think>")
                .with_after_start("\n")
                .with_before_end("\n")
                .with_after_end("\n\n")
                .with_implicit_end(ZAYA_TOOL_CALL_START)
                .build()?,
        }))
    }
}

impl ReasoningParser for ZayaReasoningParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.inner.initialize(prompt_token_ids)
    }

    fn wrap_visible_format(
        &self,
        _ctx: &OutputGrammarContext<'_>,
        visible: &Format,
    ) -> output_grammar::Result<Option<Format>> {
        Ok(Some(self.inner.wrap_visible_format(visible)))
    }

    fn push(&mut self, delta: DecodedText) -> Result<ReasoningDelta> {
        Ok(self.inner.push(delta))
    }

    fn finish(&mut self) -> Result<ReasoningDelta> {
        Ok(self.inner.finish())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vllm_tokenizer::Tokenizer as _;
    use vllm_tokenizer::test_utils::{decode_chunks, decode_ids};

    use super::ZayaReasoningParser;
    use crate::reasoning::tests::{THINK_START_ID, collect_attributed, fake_tokenizer};
    use crate::reasoning::{ReasoningParser, ReasoningParserContext};

    const TOOL_CALL: &str =
        "<zyphra_tool_call>\n<function=get_weather>\n</function>\n</zyphra_tool_call>";

    /// Collect reasoning and content of `chunks` after the chat template's
    /// generation prompt opened reasoning.
    fn collect(chunks: Vec<vllm_tokenizer::DecodedText>) -> (String, String) {
        let mut parser = ZayaReasoningParser::create(ReasoningParserContext {
            tokenizer: Arc::new(fake_tokenizer()),
        })
        .unwrap();
        parser.initialize(&[THINK_START_ID]).unwrap();
        let collected = collect_attributed(parser.as_mut(), chunks);
        (collected.reasoning_text, collected.content_text)
    }

    /// A tool call ends reasoning with or without `</think>`, at every split of
    /// the stream, and reaches the content whole.
    #[test]
    fn tool_call_ends_reasoning_without_end_marker() {
        for (output, reasoning) in [
            (format!("\nCheck.\n</think>\n\n{TOOL_CALL}"), "Check."),
            (format!("\nCheck.\n{TOOL_CALL}"), "Check.\n"),
        ] {
            for (split, _) in output.char_indices() {
                let chunks =
                    decode_chunks(&fake_tokenizer(), &[&output[..split], &output[split..]]);
                assert_eq!(
                    collect(chunks),
                    (reasoning.to_string(), TOOL_CALL.to_string()),
                    "{output:?} split {split}"
                );
            }
        }
    }

    /// The wrapper spelled with ordinary tokens (the model quoting it) stays
    /// reasoning, and a wrapper after reasoning ended stays content.
    #[test]
    fn only_the_wrapper_token_in_reasoning_ends_it() {
        let tokenizer = fake_tokenizer();
        let quoted = "Use <zyphra_tool_call> later.";
        let ids = tokenizer.encode_ordinary(quoted).unwrap();
        assert_eq!(
            collect(vec![decode_ids(&tokenizer, &ids)]),
            (quoted.to_string(), String::new())
        );

        let output = format!("\nCheck.\n</think>\n\nNow: {TOOL_CALL}");
        assert_eq!(
            collect(decode_chunks(&tokenizer, &[&output])),
            ("Check.".to_string(), format!("Now: {TOOL_CALL}"))
        );
    }
}
