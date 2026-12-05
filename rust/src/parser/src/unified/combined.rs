// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Adapter that combines reasoning and tool parsers.

use vllm_tokenizer::DecodedText;

use super::{Result, UnifiedParser, UnifiedParserOutput};
use crate::output_grammar::{self, BuiltOutputGrammar, OutputGrammarContext, ToolStrictLevel};
use crate::reasoning::ReasoningParser;
use crate::tool::{ToolParser, ToolParserOutput};

/// Unified parser that composes existing reasoning and tool parsers.
pub struct CombinedParser {
    reasoning: Option<Box<dyn ReasoningParser>>,
    tool: Option<Box<dyn ToolParser>>,
}

impl CombinedParser {
    /// Create a combined parser from optional reasoning and tool parsers.
    pub fn new(
        reasoning: Option<Box<dyn ReasoningParser>>,
        tool: Option<Box<dyn ToolParser>>,
    ) -> Self {
        Self { reasoning, tool }
    }

    /// Create a text-only combined parser.
    pub fn plain_text_only() -> Self {
        Self {
            reasoning: None,
            tool: None,
        }
    }

    fn parse_tool(&mut self, content: DecodedText, output: &mut UnifiedParserOutput) -> Result<()> {
        let Some(tool) = self.tool.as_mut() else {
            output.push_text(content.text);
            return Ok(());
        };

        // Preserve any tool output that was already produced before the error.
        let mut tool_output = ToolParserOutput::default();
        let result = tool.parse_into(content, &mut tool_output);
        output.append_tool_output(tool_output);
        result?;

        Ok(())
    }

    fn flush_tool(&mut self) -> Result<UnifiedParserOutput> {
        let Some(tool) = self.tool.as_mut() else {
            return Ok(UnifiedParserOutput::default());
        };

        let output = tool.finish()?;
        let mut unified = UnifiedParserOutput::default();
        unified.append_tool_output(output);
        Ok(unified)
    }
}

impl UnifiedParser for CombinedParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        if let Some(reasoning) = self.reasoning.as_mut() {
            reasoning.initialize(prompt_token_ids)?;
        }
        Ok(())
    }

    fn preserve_special_tokens(&self) -> bool {
        self.reasoning.as_ref().is_some_and(|parser| parser.preserve_special_tokens())
            || self.tool.as_ref().is_some_and(|parser| parser.preserve_special_tokens())
    }

    fn default_tool_strict_level(&self) -> ToolStrictLevel {
        self.tool.as_ref().map_or(ToolStrictLevel::Auto, |parser| {
            parser.default_tool_strict_level()
        })
    }

    fn build_output_grammar(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
        // Without an active reasoning or tool parser, the request's own
        // constraint applies unchanged.
        if self.reasoning.is_none() && self.tool.is_none() {
            return Ok(None);
        }

        // The tool parser composes the answer constraint into its calls where
        // it can; without a tool grammar, the answer is the visible language.
        let calls = match self.tool.as_ref() {
            Some(tool) => tool.build_visible_format(ctx)?,
            None => None,
        };
        let Some(visible) = calls.or_else(|| ctx.answer.cloned()) else {
            return Ok(None);
        };
        // The reasoning parser may wrap that language with the reasoning phase
        // implied by its initialized (prompt-derived) state. If it does, the
        // grammar describes the stream from the first generated token and the
        // engine can skip its own reasoning gate; if it declines, the grammar
        // covers only the final output and the engine gate stays in charge.
        let wrapped = match self.reasoning.as_ref() {
            Some(reasoning) => reasoning.wrap_visible_format(ctx, &visible)?,
            None => None,
        };
        Ok(Some(match wrapped {
            Some(full) => BuiltOutputGrammar::from_token_zero(full),
            None => BuiltOutputGrammar::final_output_only(visible),
        }))
    }

    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        self.tool.as_ref().and_then(|parser| parser.tool_call_id(tool_index))
    }

    fn parse_into(&mut self, delta: DecodedText, output: &mut UnifiedParserOutput) -> Result<()> {
        let Some(reasoning) = self.reasoning.as_mut() else {
            return self.parse_tool(delta, output);
        };

        let reasoning_delta = reasoning.push(delta)?;
        if let Some(reasoning) = reasoning_delta.reasoning {
            output.push_reasoning(reasoning);
        }
        if let Some(content) = reasoning_delta.content
            && !content.text.is_empty()
        {
            self.parse_tool(content, output)?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        let mut output = UnifiedParserOutput::default();
        if let Some(reasoning) = self.reasoning.as_mut() {
            let reasoning_delta = reasoning.finish()?;
            if let Some(reasoning) = reasoning_delta.reasoning {
                output.push_reasoning(reasoning);
            }
            if let Some(content) = reasoning_delta.content
                && !content.text.is_empty()
            {
                self.parse_tool(content, &mut output)?;
            }
        }
        output.append(self.flush_tool()?);
        Ok(output)
    }

    fn reset(&mut self) -> String {
        self.tool.as_mut().map_or_else(String::new, |parser| parser.reset())
    }
}

#[cfg(test)]
mod tests {
    use vllm_tokenizer::DecodedText;

    use super::CombinedParser;
    use crate::reasoning::{ReasoningDelta, ReasoningParser};
    use crate::tool::ToolParser;
    use crate::unified::{UnifiedParser, UnifiedParserEvent, UnifiedParserOutput};

    struct PreserveReasoningParser;

    impl ReasoningParser for PreserveReasoningParser {
        fn preserve_special_tokens(&self) -> bool {
            true
        }

        fn push(&mut self, delta: DecodedText) -> crate::reasoning::Result<ReasoningDelta> {
            Ok(ReasoningDelta {
                reasoning: None,
                content: Some(delta),
            })
        }
    }

    struct PreserveToolParser;

    impl ToolParser for PreserveToolParser {
        fn preserve_special_tokens(&self) -> bool {
            true
        }

        fn parse_into(
            &mut self,
            chunk: DecodedText,
            output: &mut crate::tool::ToolParserOutput,
        ) -> crate::tool::Result<()> {
            output.push_text(chunk.text);
            Ok(())
        }

        fn finish(&mut self) -> crate::tool::Result<crate::tool::ToolParserOutput> {
            Ok(crate::tool::ToolParserOutput::default())
        }

        fn reset(&mut self) -> String {
            String::new()
        }
    }

    struct PartialThenErrorToolParser;

    impl ToolParser for PartialThenErrorToolParser {
        fn parse_into(
            &mut self,
            _chunk: DecodedText,
            output: &mut crate::tool::ToolParserOutput,
        ) -> crate::tool::Result<()> {
            output.push_text("committed");
            Err(crate::tool::ToolParserError::ParsingFailed {
                message: "synthetic failure".to_string(),
            })
        }

        fn finish(&mut self) -> crate::tool::Result<crate::tool::ToolParserOutput> {
            Ok(crate::tool::ToolParserOutput::default())
        }

        fn reset(&mut self) -> String {
            String::new()
        }
    }

    #[test]
    fn combined_parser_preserves_tool_output_on_parse_error() {
        let mut parser = CombinedParser::new(None, Some(Box::new(PartialThenErrorToolParser)));
        let mut output = UnifiedParserOutput::default();

        let error = parser.parse_into(DecodedText::unattributed("bad"), &mut output).unwrap_err();

        assert!(matches!(error, crate::unified::UnifiedParserError::Tool(_)));
        assert_eq!(
            output.events,
            vec![UnifiedParserEvent::Text("committed".to_string())]
        );
    }

    #[test]
    fn combined_parser_preserves_special_tokens_when_either_inner_parser_needs_it() {
        let mut parser = CombinedParser::new(Some(Box::new(PreserveReasoningParser)), None);
        assert!(parser.preserve_special_tokens());

        parser = CombinedParser::new(None, Some(Box::new(PreserveToolParser)));
        assert!(parser.preserve_special_tokens());
    }
}
