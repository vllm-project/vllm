// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::{DecodedText, DynTokenizer};

use super::detect_hy_token_suffix;
use crate::output_grammar::{self, BuiltOutputGrammar, OutputGrammarContext};
use crate::reasoning::HyReasoningParser;
use crate::tool::{HyDialect, HyToolMarkers, HyToolParser, Tool};
use crate::unified::{
    CombinedParser, Result, UnifiedParser, UnifiedParserContext, UnifiedParserOutput, token_id,
};

/// Unified reasoning and tool parser for HY3 output.
pub struct HyV3UnifiedParser {
    inner: CombinedParser,
}

impl HyV3UnifiedParser {
    /// Create a HY3 parser using the suffix encoded in tokenizer added tokens.
    pub fn new(tools: &[Tool], tokenizer: DynTokenizer) -> Result<Self> {
        let suffix = detect_hy_token_suffix(tokenizer.as_ref());
        let markers = HyToolMarkers::new(&suffix, HyDialect::V3);
        for marker in markers.iter() {
            token_id(tokenizer.as_ref(), marker)?;
        }

        let reasoning = HyReasoningParser::new(tokenizer, &suffix)?;
        let tool = HyToolParser::new(tools, &suffix, HyDialect::V3);
        Ok(Self {
            inner: CombinedParser::new(Some(Box::new(reasoning)), Some(Box::new(tool))),
        })
    }

    pub fn create(ctx: UnifiedParserContext<'_>) -> Result<Box<dyn UnifiedParser>> {
        Ok(Box::new(Self::new(ctx.tools, ctx.tokenizer)?))
    }
}

impl UnifiedParser for HyV3UnifiedParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        self.inner.initialize(prompt_token_ids)
    }

    fn preserve_special_tokens(&self) -> bool {
        self.inner.preserve_special_tokens()
    }

    fn build_output_grammar(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
        self.inner.build_output_grammar(ctx)
    }

    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        self.inner.tool_call_id(tool_index)
    }

    fn parse_into(&mut self, delta: DecodedText, output: &mut UnifiedParserOutput) -> Result<()> {
        self.inner.parse_into(delta, output)
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        self.inner.finish()
    }

    fn reset(&mut self) -> DecodedText {
        self.inner.reset()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;
    use vllm_tokenizer::Tokenizer;
    use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks};
    use xgrammar_structural_tag::{StructuralTag, ToolChoice};

    use super::{HyV3UnifiedParser, UnifiedParser};
    use crate::output_grammar::{GrammarCoverage, OutputGrammarContext};
    use crate::tool::Tool;
    use crate::unified::{UnifiedParserEvent, UnifiedParserOutput};

    fn tokenizer() -> TestTokenizer {
        [
            "<think:opensource>",
            "</think:opensource>",
            "<tool_calls:opensource>",
            "</tool_calls:opensource>",
            "<tool_call:opensource>",
            "</tool_call:opensource>",
            "<tool_sep:opensource>",
            "<arg_key:opensource>",
            "</arg_key:opensource>",
            "<arg_value:opensource>",
            "</arg_value:opensource>",
        ]
        .into_iter()
        .enumerate()
        .fold(TestTokenizer::new(), |tokenizer, (index, token)| {
            tokenizer.with_regular_token(token, 1000 + index as u32)
        })
    }

    fn tools() -> Vec<Tool> {
        vec![Tool {
            name: "get_weather".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": { "city": { "type": "string" } },
            }),
            strict: None,
            defer_loading: None,
        }]
    }

    #[test]
    fn parses_suffixed_reasoning_and_tool_call_as_one_stream() {
        let tokenizer = Arc::new(tokenizer());
        let think_start_id = tokenizer.token_to_id("<think:opensource>").unwrap();
        let mut parser = HyV3UnifiedParser::new(&tools(), tokenizer.clone()).unwrap();
        parser.initialize(&[think_start_id]).unwrap();

        let chunks = [
            "reasoning</think:open",
            "source>answer<tool_calls:opensource><tool_call:opensource>get_weather",
            "<tool_sep:opensource><arg_key:opensource>city</arg_key:opensource>",
            "<arg_value:opensource>Beijing</arg_value:opensource>",
            "</tool_call:opensource></tool_calls:opensource>",
        ];
        let mut output = UnifiedParserOutput::default();
        for chunk in decode_chunks(tokenizer.as_ref(), &chunks) {
            parser.parse_into(chunk, &mut output).unwrap();
        }
        output.append(parser.finish().unwrap());

        let pieces = decode_chunks(
            tokenizer.as_ref(),
            &["reasoning", "</think:opensource>", "answer"],
        );
        assert_eq!(
            output.events,
            vec![
                UnifiedParserEvent::Reasoning(pieces[0].clone()),
                UnifiedParserEvent::text(pieces[2].clone()),
                UnifiedParserEvent::ToolCall(crate::tool::ToolCallDelta {
                    tool_index: 0,
                    name: Some("get_weather".to_string()),
                    arguments: r#"{"city": "Beijing"}"#.to_string(),
                }),
            ]
        );
    }

    #[test]
    fn structural_tag_uses_tokenizer_detected_suffix() {
        let tools = tools();
        let tokenizer = Arc::new(tokenizer());
        let mut parser = HyV3UnifiedParser::new(&tools, tokenizer.clone()).unwrap();
        let prompt = tokenizer.encode("<think:opensource>", false).unwrap();
        parser.initialize(&prompt).unwrap();
        let tag = parser
            .build_output_grammar(&OutputGrammarContext {
                tools: &tools,
                tool_strict_level: Default::default(),
                parallel_tool_calls: true,
                answer: None,
                tool_choice: &ToolChoice::required(),
                commentary: None,
            })
            .unwrap()
            .unwrap();
        assert_eq!(tag.coverage, GrammarCoverage::FromTokenZero);
        let tag = StructuralTag::new(tag.format).to_json_string().unwrap();

        assert!(tag.contains("</think:opensource>"));
        assert!(tag.contains("<tool_calls:opensource>"));
        assert!(tag.contains("<arg_value:opensource>"));
        assert!(!tag.contains("glm_xml"));
    }

    #[test]
    fn grammar_root_follows_prompt_reasoning_state() {
        let tools = tools();
        let tokenizer = Arc::new(tokenizer());
        let mut parser = HyV3UnifiedParser::new(&tools, tokenizer.clone()).unwrap();
        for (prompt, state) in [
            ("<think:opensource>", "inside"),
            ("</think:opensource>", "closed"),
            ("", "outside"),
        ] {
            parser.initialize(&tokenizer.encode(prompt, false).unwrap()).unwrap();
            let grammar = parser
                .build_output_grammar(&OutputGrammarContext {
                    tools: &tools,
                    tool_choice: &ToolChoice::required(),
                    tool_strict_level: Default::default(),
                    parallel_tool_calls: true,
                    answer: None,
                    commentary: None,
                })
                .unwrap()
                .unwrap();
            let value = serde_json::to_value(grammar.format).unwrap();
            let root = &value["elements"][0];
            match state {
                "inside" => {
                    assert_eq!(
                        root["elements"][0]["exclude_tokens"],
                        serde_json::json!(["</think:opensource>"])
                    );
                    assert_eq!(
                        root["elements"][1],
                        serde_json::json!({"type": "token", "token": "</think:opensource>"})
                    );
                }
                // A prompt that closed reasoning starts with the tool calls.
                "closed" => assert_eq!(root["value"], "<tool_calls:opensource>\n"),
                _ => {
                    assert_eq!(root["type"], "optional");
                    assert_eq!(
                        root["content"]["elements"][0],
                        serde_json::json!({"type": "token", "token": "<think:opensource>"})
                    );
                }
            }
        }
    }
}
