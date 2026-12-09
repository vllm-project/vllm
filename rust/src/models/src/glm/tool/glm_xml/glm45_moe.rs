// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_parser::tool::{Result, Tool, ToolParser, ToolParserContext, ToolParserOutput};
use vllm_tokenizer::DecodedText;

use super::{GlmXmlToolParser, Separator};

/// Tool parser for GLM-4.5/4.6 MoE XML-style tool calls.
///
/// Example tool call content:
///
/// ```text
/// <tool_call>get_weather
/// <arg_key>city</arg_key>
/// <arg_value>Hangzhou</arg_value>
/// </tool_call>
/// ```
///
/// Arguments are emitted only after a full `tool_call` block is parsed.
pub struct Glm45MoeToolParser(GlmXmlToolParser);

impl Glm45MoeToolParser {
    /// Create a GLM-4.5/4.6 MoE tool parser.
    pub(super) fn new(tools: &[Tool]) -> Self {
        Self(GlmXmlToolParser::new(tools, Separator::Newline))
    }

    pub fn create(ctx: ToolParserContext<'_>) -> Result<Box<dyn ToolParser>> {
        Ok(Box::new(Self::new(ctx.tools)))
    }
}

impl ToolParser for Glm45MoeToolParser {
    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()> {
        self.0.parse_into(chunk, output)
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        self.0.finish()
    }

    fn reset(&mut self) -> String {
        self.0.reset()
    }
}

#[cfg(test)]
mod tests {
    use vllm_parser::tool::test_utils::assert_tool_framing_preserves_body_whitespace;

    use super::Glm45MoeToolParser;

    #[test]
    fn tool_framing_preserves_body_whitespace_across_chunk_boundaries() {
        assert_tool_framing_preserves_body_whitespace(
            Glm45MoeToolParser::create,
            "\n",
            "<tool_call>get_weather\n</tool_call>",
        );
    }
}
