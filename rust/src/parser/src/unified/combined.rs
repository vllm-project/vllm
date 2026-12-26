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
            output.push_text(content);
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
        // it can; without a tool grammar, the answer is the visible language,
        // unless the request needs calls next to it.
        let calls = match self.tool.as_ref() {
            Some(tool) => {
                let calls = tool.build_visible_format(ctx)?;
                if calls.is_none() {
                    output_grammar::refuse_answer_without_tool_grammar(ctx)?;
                }
                calls
            }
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

    fn reset(&mut self) -> DecodedText {
        self.tool.as_mut().map_or_else(DecodedText::default, |parser| parser.reset())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks};
    use vllm_tokenizer::{DecodedText, DynTokenizer, TokenAnchor, TokenAttribution, Tokenizer};
    use xgrammar_structural_tag::ToolChoice;
    use xgrammar_structural_tag::builders::ReasoningMode;
    use xgrammar_structural_tag::format::{Format, TagBoundary};
    use xgrammar_structural_tag::tool::AllowedToolsMode;

    use super::CombinedParser;
    use crate::output_grammar::{
        BuiltOutputGrammar, GrammarCoverage, OutputGrammarContext, OutputGrammarError,
        full_format_from_builder_for_test,
    };
    use crate::reasoning::{
        DeepSeekR1ReasoningParser, DeepSeekV3ReasoningParser, DeepSeekV4ReasoningParser,
        Glm45ReasoningParser, Glm47ReasoningParser, KimiK2ReasoningParser,
        MiniMaxM2ReasoningParser, NemotronV3ReasoningParser, Qwen3ReasoningParser, ReasoningDelta,
        ReasoningParser, ReasoningParserContext, Step3ReasoningParser,
    };
    use crate::tool::{
        DeepSeekV3ToolParser, DeepSeekV4ToolParser, DeepSeekV31ToolParser, DeepSeekV32ToolParser,
        Glm47MoeToolParser, Internlm2ToolParser, KimiK2ToolParser, MinimaxM2ToolParser,
        Qwen3CoderToolParser, Qwen3JsonToolParser, Tool, ToolParser, ToolParserContext,
    };
    use crate::unified::{UnifiedParser, UnifiedParserEvent, UnifiedParserOutput};

    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new()
            .with_regular_token("<think>", 256)
            .with_regular_token("</think>", 257)
            .with_regular_token("｜DSML｜", 258)
            .with_regular_token("<tool_call>", 259)
    }

    fn test_tools() -> Vec<Tool> {
        vec![Tool {
            name: "get_weather".to_string(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "location": { "type": "string" }
                },
            }),
            strict: None,
            defer_loading: None,
        }]
    }

    fn collect(parser: &mut dyn UnifiedParser, chunks: &[&str]) -> UnifiedParserOutput {
        let mut output = UnifiedParserOutput::default();
        for chunk in decode_chunks(&tokenizer(), chunks) {
            parser.parse_into(chunk, &mut output).unwrap();
        }
        output.append(parser.finish().unwrap());
        output
    }

    fn assert_builder_parity(
        name: &str,
        create_reasoning: fn(
            ReasoningParserContext,
        ) -> crate::reasoning::Result<Box<dyn ReasoningParser>>,
        create_tool: fn(ToolParserContext<'_>) -> crate::tool::Result<Box<dyn ToolParser>>,
        implicit_ends: &[&str],
    ) {
        // All builders' reasoning=true forms begin inside a reasoning block.
        // Auto starts outside reasoning and allows a generated reasoning block.
        for (mode, prompt) in [
            (ReasoningMode::Enabled, &[256][..]),
            (ReasoningMode::Auto, &[][..]),
        ] {
            for tool_choice in [
                ToolChoice::required(),
                ToolChoice::function("get_weather"),
                ToolChoice::auto(),
            ] {
                let mut tools = test_tools();
                if tool_choice == ToolChoice::auto() {
                    tools[0].strict = Some(true);
                }
                let ctx = OutputGrammarContext {
                    tools: &tools,
                    tool_choice: &tool_choice,
                    tool_strict_level: Default::default(),
                    parallel_tool_calls: true,
                    answer: None,
                    commentary: None,
                };
                let tool = create_tool(ToolParserContext {
                    tools: &tools,
                    tokenizer: Arc::new(tokenizer()),
                })
                .unwrap();
                let expected = full_format_from_builder_for_test(
                    tool.structural_tag_builder().unwrap(),
                    &ctx,
                    mode,
                )
                .unwrap()
                .unwrap();
                let reasoning = create_reasoning(ReasoningParserContext {
                    tokenizer: Arc::new(tokenizer()) as DynTokenizer,
                })
                .unwrap();
                let mut parser = CombinedParser::new(Some(reasoning), Some(tool));
                parser.initialize(prompt).unwrap();
                let actual = parser.build_output_grammar(&ctx).unwrap().unwrap();

                assert_eq!(
                    actual.coverage,
                    GrammarCoverage::FromTokenZero,
                    "{name} {mode:?} {tool_choice:?}"
                );
                assert_eq!(
                    normalize_builder_parity(actual.format),
                    normalize_builder_parity(match_reasoning_by_tokens(expected, implicit_ends)),
                    "{name} {mode:?} {tool_choice:?}"
                );
            }
        }
    }

    /// The reasoning body, which leaves reasoning only through the end token:
    /// it excludes that token and the tokens of the family's implicit-end
    /// openers that the test tokenizer has.
    fn reasoning_body(implicit_ends: &[&str]) -> Format {
        let excluded: Vec<&str> =
            std::iter::once("</think>").chain(implicit_ends.iter().copied()).collect();
        Format::any_tokens_excluding(&excluded)
    }

    /// Rewrite a builder's `<think>` ... `</think>` reasoning tag into the
    /// token-matched block the delimited reasoning parsers build.
    fn match_reasoning_by_tokens(format: Format, implicit_ends: &[&str]) -> Format {
        match format {
            Format::Tag(tag) if tag.end == "</think>".into() => {
                let TagBoundary::Text(begin) = &tag.begin else {
                    panic!("builder reasoning begins with text");
                };
                let mut elements = Vec::new();
                if let Some(before) = begin.strip_suffix("<think>") {
                    if !before.is_empty() {
                        elements.push(Format::const_string(before));
                    }
                    elements.push(Format::token("<think>"));
                } else {
                    assert_eq!(begin, "", "unexpected builder reasoning begin");
                }
                elements.extend([reasoning_body(implicit_ends), Format::token("</think>")]);
                Format::sequence(elements)
            }
            Format::Optional(mut optional) => {
                optional.content =
                    Box::new(match_reasoning_by_tokens(*optional.content, implicit_ends));
                Format::Optional(optional)
            }
            Format::Sequence(mut sequence) => {
                sequence.elements = sequence
                    .elements
                    .into_iter()
                    .map(|element| match_reasoning_by_tokens(element, implicit_ends))
                    .collect();
                Format::Sequence(sequence)
            }
            format => format,
        }
    }

    fn normalize_builder_parity(format: Format) -> Format {
        match format {
            Format::AnyText(mut text) => {
                text.excludes.clear();
                Format::AnyText(text)
            }
            Format::Tag(mut tag) => {
                tag.content = Box::new(normalize_builder_parity(*tag.content));
                Format::Tag(tag)
            }
            Format::Optional(mut optional) => {
                optional.content = Box::new(normalize_builder_parity(*optional.content));
                Format::Optional(optional)
            }
            Format::Sequence(sequence) => {
                let mut elements = Vec::new();
                for element in sequence.elements {
                    match normalize_builder_parity(element) {
                        Format::Sequence(nested) => elements.extend(nested.elements),
                        element => elements.push(element),
                    }
                }
                Format::sequence(elements)
            }
            format => format,
        }
    }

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
            output.push_text(chunk);
            Ok(())
        }

        fn finish(&mut self) -> crate::tool::Result<crate::tool::ToolParserOutput> {
            Ok(crate::tool::ToolParserOutput::default())
        }

        fn reset(&mut self) -> DecodedText {
            DecodedText::default()
        }
    }

    struct PartialThenErrorToolParser;

    impl ToolParser for PartialThenErrorToolParser {
        fn parse_into(
            &mut self,
            _chunk: DecodedText,
            output: &mut crate::tool::ToolParserOutput,
        ) -> crate::tool::Result<()> {
            output.push_text(DecodedText::unattributed("committed"));
            Err(crate::tool::ToolParserError::ParsingFailed {
                message: "synthetic failure".to_string(),
            })
        }

        fn finish(&mut self) -> crate::tool::Result<crate::tool::ToolParserOutput> {
            Ok(crate::tool::ToolParserOutput::default())
        }

        fn reset(&mut self) -> DecodedText {
            DecodedText::default()
        }
    }

    #[test]
    fn qwen3_initial_reasoning_after_prompt_closed() {
        let text = "\n\n<think>\nwork\n</think>\n\nanswer";
        for split in 0..=text.len() {
            let mut parser = qwen3_parser(&[], false);
            parser.initialize(&[256, 257]).unwrap();
            let mut content = String::new();
            let mut reasoning = String::new();
            for event in collect(&mut parser, &[&text[..split], &text[split..]]).events {
                match event {
                    UnifiedParserEvent::Text(piece) => content.push_str(&piece.text),
                    UnifiedParserEvent::Reasoning(piece) => reasoning.push_str(&piece.text),
                    UnifiedParserEvent::ToolCall(_) => panic!("unexpected tool call"),
                }
            }
            assert_eq!(reasoning, "work", "split {split}");
            assert_eq!(content, "answer", "split {split}");
        }
    }

    #[test]
    fn qwen3_initial_reasoning_after_leading_whitespace() {
        let text = " \t\n<think>\nwork\n</think>\n\nanswer";
        for split in 0..=text.len() {
            let mut parser = qwen3_parser(&[], false);
            let mut content = String::new();
            let mut reasoning = String::new();
            for event in collect(&mut parser, &[&text[..split], &text[split..]]).events {
                match event {
                    UnifiedParserEvent::Text(piece) => content.push_str(&piece.text),
                    UnifiedParserEvent::Reasoning(piece) => reasoning.push_str(&piece.text),
                    UnifiedParserEvent::ToolCall(_) => panic!("unexpected tool call"),
                }
            }
            assert_eq!(reasoning, "work", "split {split}");
            assert_eq!(content, " \t\nanswer", "split {split}");
        }
    }

    #[test]
    fn qwen3_literal_second_start_after_generated_reasoning_ends() {
        let text = "<think>\nwork\n</think>\n\n<think> is literal";
        for split in 0..=text.len() {
            let mut parser = qwen3_parser(&[], false);
            let mut content = String::new();
            let mut reasoning = String::new();
            for event in collect(&mut parser, &[&text[..split], &text[split..]]).events {
                match event {
                    UnifiedParserEvent::Text(piece) => content.push_str(&piece.text),
                    UnifiedParserEvent::Reasoning(piece) => reasoning.push_str(&piece.text),
                    UnifiedParserEvent::ToolCall(_) => panic!("unexpected tool call"),
                }
            }
            assert_eq!(reasoning, "work", "split {split}");
            assert_eq!(content, "<think> is literal", "split {split}");
        }
    }

    #[test]
    fn qwen3_literal_think_after_visible_text() {
        for (prompt, prefix, expected_reasoning) in [
            (&[][..], "", ""),
            (&[256, 257][..], "", ""),
            (&[256][..], "work</think>", "work"),
            (&[][..], "<think>work</think>", "work"),
        ] {
            for split in [false, true] {
                let mut parser = qwen3_parser(&[], false);
                parser.initialize(prompt).unwrap();
                let text = format!("{prefix}The model writes <think> before its reasoning.");
                let chunks = if split {
                    vec![
                        prefix,
                        "The model writes ",
                        "<think>",
                        " before its reasoning.",
                    ]
                } else {
                    vec![text.as_str()]
                };
                let mut content = String::new();
                let mut reasoning = String::new();
                for event in collect(&mut parser, &chunks).events {
                    match event {
                        UnifiedParserEvent::Text(piece) => content.push_str(&piece.text),
                        UnifiedParserEvent::Reasoning(piece) => reasoning.push_str(&piece.text),
                        UnifiedParserEvent::ToolCall(_) => panic!("unexpected tool call"),
                    }
                }
                assert_eq!(reasoning, expected_reasoning);
                assert_eq!(content, "The model writes <think> before its reasoning.");
            }
        }
    }

    #[test]
    fn qwen3_literal_think_inside_tool_arguments() {
        let tools = test_tools();
        let call_start = r#"<tool_call>
{"name":"get_weather","arguments":{"location":"a "#;
        let call_end = r#" b"}}
</tool_call>"#;
        for (prompt, prefix, expected_reasoning) in [
            (&[][..], "", ""),
            (&[256, 257][..], "", ""),
            (&[256][..], "work", "work"),
            (&[][..], "<think>work</think>", "work"),
        ] {
            for split in [false, true] {
                let mut parser = qwen3_parser(&tools, true);
                parser.initialize(prompt).unwrap();
                let text = format!("{prefix}{call_start}<think>{call_end}");
                let chunks = if split {
                    vec![prefix, call_start, "<think>", call_end]
                } else {
                    vec![text.as_str()]
                };
                let mut name = None;
                let mut arguments = String::new();
                let mut reasoning = String::new();
                for event in collect(&mut parser, &chunks).events {
                    match event {
                        UnifiedParserEvent::ToolCall(call) => {
                            name = name.or(call.name);
                            arguments.push_str(&call.arguments);
                        }
                        UnifiedParserEvent::Reasoning(piece) => reasoning.push_str(&piece.text),
                        UnifiedParserEvent::Text(piece) => panic!("unexpected text {piece:?}"),
                    }
                }
                assert_eq!(name.as_deref(), Some("get_weather"));
                assert_eq!(reasoning, expected_reasoning);
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&arguments).unwrap(),
                    serde_json::json!({"location":"a <think> b"})
                );
            }
        }
    }

    #[test]
    fn combined_parser_emits_reasoning_and_text() {
        let tokenizer = Arc::new(tokenizer());
        let reasoning = Qwen3ReasoningParser::create(ReasoningParserContext {
            tokenizer: tokenizer.clone(),
        })
        .unwrap();
        let mut parser = CombinedParser::new(Some(reasoning), None);

        let output = collect(&mut parser, &["<think>work</think>answer"]);

        let pieces = decode_chunks(
            tokenizer.as_ref(),
            &["<think>", "work", "</think>", "answer"],
        );
        assert_eq!(
            output.events,
            vec![
                UnifiedParserEvent::Reasoning(pieces[1].clone()),
                UnifiedParserEvent::text(pieces[3].clone()),
            ]
        );
    }

    #[test]
    fn combined_parser_reasoning_events_carry_token_attributions() {
        let tokenizer = Arc::new(tokenizer());
        let reasoning = Qwen3ReasoningParser::create(ReasoningParserContext { tokenizer }).unwrap();
        let mut parser = CombinedParser::new(Some(reasoning), None);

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

        let mut output = UnifiedParserOutput::default();
        for (token_id, text) in [
            (256, "<think>"),
            (2, "reason"),
            (257, "</think>"),
            (4, "answer"),
        ] {
            parser.parse_into(chunk(token_id, text), &mut output).unwrap();
        }
        output.append(parser.finish().unwrap());

        // The reasoning and answer tokens keep their attributions through the
        // combined parser; marker tokens (256 and 257) are dropped with their
        // spans.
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
        assert_eq!(
            output.events,
            vec![
                UnifiedParserEvent::Reasoning(DecodedText {
                    text: "reason".to_string(),
                    attributions: [TokenAttribution {
                        token_id: 2,
                        position: 0,
                        anchor: TokenAnchor::Visible { byte_offset: 0 },
                    }]
                    .into_iter()
                    .collect(),
                }),
                UnifiedParserEvent::text(chunk(4, "answer")),
            ]
        );
    }

    #[test]
    fn combined_parser_emits_tool_calls_from_visible_content() {
        let tool = Qwen3JsonToolParser::create(ToolParserContext {
            tools: &test_tools(),
            tokenizer: Arc::new(tokenizer()),
        })
        .unwrap();
        let mut parser = CombinedParser::new(None, Some(tool));

        let output = collect(
            &mut parser,
            &[r#"<tool_call>
{"name":"get_weather","arguments":{"location":"Paris"}}
</tool_call>"#],
        );

        assert_eq!(
            output.events,
            vec![
                UnifiedParserEvent::ToolCall(crate::tool::ToolCallDelta {
                    tool_index: 0,
                    name: Some("get_weather".to_string()),
                    arguments: String::new(),
                }),
                UnifiedParserEvent::ToolCall(crate::tool::ToolCallDelta {
                    tool_index: 0,
                    name: None,
                    arguments: r#"{"location":"Paris"}"#.to_string(),
                }),
            ]
        );
    }

    #[test]
    fn combined_parser_emits_tool_calls_opened_inside_reasoning() {
        let reasoning = Glm47ReasoningParser::create(ReasoningParserContext {
            tokenizer: Arc::new(tokenizer()),
        })
        .unwrap();
        let tool = Glm47MoeToolParser::create(ToolParserContext {
            tools: &test_tools(),
            tokenizer: Arc::new(tokenizer()),
        })
        .unwrap();
        let mut parser = CombinedParser::new(Some(reasoning), Some(tool));
        // The prompt opens reasoning; the model starts a call without `</think>`.
        parser.initialize(&[256]).unwrap();

        let output = collect(
            &mut parser,
            &[
                "reason",
                "<tool_call>get_weather<arg_key>location</arg_key>",
                "<arg_value>Paris</arg_value></tool_call>",
            ],
        );

        let mut reasoning = String::new();
        let mut name = None;
        let mut arguments = String::new();
        for event in output.events {
            match event {
                UnifiedParserEvent::Reasoning(piece) => reasoning.push_str(&piece.text),
                UnifiedParserEvent::ToolCall(call) => {
                    name = name.or(call.name);
                    arguments.push_str(&call.arguments);
                }
                UnifiedParserEvent::Text { text, .. } => panic!("unexpected text {text:?}"),
            }
        }
        assert_eq!(reasoning, "reason");
        assert_eq!(name.as_deref(), Some("get_weather"));
        assert_eq!(arguments, r#"{"location": "Paris"}"#);
    }

    #[test]
    fn combined_parser_preserves_tool_output_on_parse_error() {
        let mut parser = CombinedParser::new(None, Some(Box::new(PartialThenErrorToolParser)));
        let mut output = UnifiedParserOutput::default();

        let error = parser.parse_into(DecodedText::unattributed("bad"), &mut output).unwrap_err();

        assert!(matches!(error, crate::unified::UnifiedParserError::Tool(_)));
        assert_eq!(
            output.events,
            vec![UnifiedParserEvent::text(DecodedText::unattributed(
                "committed"
            ))]
        );
    }

    #[test]
    fn combined_parser_preserves_special_tokens_when_either_inner_parser_needs_it() {
        let mut parser = CombinedParser::new(Some(Box::new(PreserveReasoningParser)), None);
        assert!(parser.preserve_special_tokens());

        parser = CombinedParser::new(None, Some(Box::new(PreserveToolParser)));
        assert!(parser.preserve_special_tokens());
    }

    #[test]
    fn split_parser_wrappers_match_builder_full_formats() {
        assert_builder_parity(
            "qwen3",
            Qwen3ReasoningParser::create,
            Qwen3JsonToolParser::create,
            &["<tool_call>"],
        );
        assert_builder_parity(
            "qwen3.5",
            Qwen3ReasoningParser::create,
            Qwen3CoderToolParser::create,
            &["<tool_call>"],
        );
        assert_builder_parity(
            "deepseek-r1",
            DeepSeekR1ReasoningParser::create,
            DeepSeekV3ToolParser::create,
            &[],
        );
        assert_builder_parity(
            "deepseek-v3.1",
            DeepSeekV3ReasoningParser::create,
            DeepSeekV31ToolParser::create,
            &[],
        );
        assert_builder_parity(
            "deepseek-v3.2",
            DeepSeekV3ReasoningParser::create,
            DeepSeekV32ToolParser::create,
            &[],
        );
        assert_builder_parity(
            "deepseek-v4",
            DeepSeekV4ReasoningParser::create,
            DeepSeekV4ToolParser::create,
            &[],
        );
        assert_builder_parity(
            "glm-4.7",
            Glm47ReasoningParser::create,
            Glm47MoeToolParser::create,
            &["<tool_call>"],
        );
        assert_builder_parity(
            "kimi-k2",
            KimiK2ReasoningParser::create,
            KimiK2ToolParser::create,
            &[],
        );
        assert_builder_parity(
            "minimax-m2",
            MiniMaxM2ReasoningParser::create,
            MinimaxM2ToolParser::create,
            &[],
        );
    }

    #[test]
    fn outside_reasoning_allows_optional_generated_reasoning() {
        let tools = test_tools();
        let tool_choice = ToolChoice::required();
        let ctx = OutputGrammarContext {
            tools: &tools,
            tool_choice: &tool_choice,
            tool_strict_level: Default::default(),
            parallel_tool_calls: true,
            answer: None,
            commentary: None,
        };
        let reasoning = Qwen3ReasoningParser::create(ReasoningParserContext {
            tokenizer: Arc::new(tokenizer()),
        })
        .unwrap();
        let tool = Qwen3JsonToolParser::create(ToolParserContext {
            tools: &tools,
            tokenizer: Arc::new(tokenizer()),
        })
        .unwrap();
        let visible = tool.build_visible_format(&ctx).unwrap().unwrap();
        let mut parser = CombinedParser::new(Some(reasoning), Some(tool));
        parser.initialize(&[]).unwrap();

        let actual = parser.build_output_grammar(&ctx).unwrap().unwrap();
        let expected = Format::sequence(vec![
            Format::optional(Format::sequence(vec![
                Format::token("<think>"),
                reasoning_body(&["<tool_call>"]),
                Format::token("</think>"),
                Format::const_string("\n\n"),
            ])),
            visible,
        ]);

        assert_eq!(actual.coverage, GrammarCoverage::FromTokenZero);
        assert_eq!(actual.format, expected);
    }

    #[test]
    fn glm45_wrapper_keeps_only_generated_start_framing() {
        let tools = test_tools();
        let tool_choice = ToolChoice::required();
        let ctx = OutputGrammarContext {
            tools: &tools,
            tool_choice: &tool_choice,
            tool_strict_level: Default::default(),
            parallel_tool_calls: true,
            answer: None,
            commentary: None,
        };
        let visible = Format::const_string("answer");

        // GLM-4.5/4.6 thinking prompts leave the whole reasoning opener to generation.
        for (prompt, begin) in [
            (
                vec![],
                vec![Format::const_string("\n"), Format::token("<think>")],
            ),
            (vec![256], vec![]),
        ] {
            let mut parser = Glm45ReasoningParser::new(Arc::new(tokenizer())).unwrap();
            parser.initialize(&prompt).unwrap();
            let mut reasoning = begin;
            reasoning.extend([
                reasoning_body(&["<tool_call>"]),
                Format::token("</think>"),
                Format::const_string("\n"),
            ]);
            let reasoning = Format::sequence(reasoning);
            let reasoning = if prompt.is_empty() {
                Format::optional(reasoning)
            } else {
                reasoning
            };
            assert_eq!(
                parser.wrap_visible_format(&ctx, &visible).unwrap(),
                Some(Format::sequence(vec![reasoning, visible.clone()])),
                "prompt {prompt:?}"
            );
        }
    }

    #[test]
    fn delimited_wrappers_use_model_specific_suffixes() {
        let tools = test_tools();
        let tool_choice = ToolChoice::required();
        let ctx = OutputGrammarContext {
            tools: &tools,
            tool_choice: &tool_choice,
            tool_strict_level: Default::default(),
            parallel_tool_calls: true,
            answer: None,
            commentary: None,
        };
        let visible = Format::const_string("visible");

        let mut nemotron = NemotronV3ReasoningParser::new(Arc::new(tokenizer())).unwrap();
        nemotron.initialize(&[256]).unwrap();
        assert_eq!(
            nemotron.wrap_visible_format(&ctx, &visible).unwrap(),
            Some(Format::sequence(vec![
                Format::sequence(vec![
                    reasoning_body(&[]),
                    Format::token("</think>"),
                    Format::const_string("\n"),
                ]),
                visible.clone(),
            ]))
        );

        let mut step3 = Step3ReasoningParser::new(Arc::new(tokenizer())).unwrap();
        step3.initialize(&[256]).unwrap();
        assert_eq!(
            step3.wrap_visible_format(&ctx, &visible).unwrap(),
            Some(Format::sequence(vec![
                Format::sequence(vec![reasoning_body(&[]), Format::token("</think>")]),
                visible,
            ]))
        );
    }

    #[test]
    fn prompt_closed_reasoning_keeps_only_unconsumed_separator() {
        let tools = test_tools();
        let tool_choice = ToolChoice::required();
        let ctx = OutputGrammarContext {
            tools: &tools,
            tool_choice: &tool_choice,
            tool_strict_level: Default::default(),
            parallel_tool_calls: true,
            answer: None,
            commentary: None,
        };
        let tokenizer = Arc::new(tokenizer());
        let reasoning = Qwen3ReasoningParser::create(ReasoningParserContext {
            tokenizer: tokenizer.clone(),
        })
        .unwrap();
        let tool = Qwen3JsonToolParser::create(ToolParserContext {
            tools: &tools,
            tokenizer: tokenizer.clone(),
        })
        .unwrap();
        let visible = tool.build_visible_format(&ctx).unwrap().unwrap();
        let mut parser = CombinedParser::new(Some(reasoning), Some(tool));

        for (prompt, remaining) in [
            ("</think>", "\n\n"),
            ("</think>\n", "\n"),
            ("</think>\n\n", ""),
        ] {
            parser.initialize(&tokenizer.encode(prompt, false).unwrap()).unwrap();
            let actual = parser.build_output_grammar(&ctx).unwrap().unwrap();
            let expected = if remaining.is_empty() {
                visible.clone()
            } else {
                Format::sequence(vec![Format::const_string(remaining), visible.clone()])
            };
            assert_eq!(actual.coverage, GrammarCoverage::FromTokenZero);
            assert_eq!(
                normalize_builder_parity(actual.format),
                normalize_builder_parity(expected),
                "{prompt:?}"
            );
        }
    }

    #[test]
    fn prompt_closed_reasoning_constrains_answer_from_token_zero() {
        // Templates with thinking disabled close reasoning in the prompt; the
        // answer must start right away instead of after a new reasoning block.
        let tools = test_tools();
        let auto = ToolChoice::auto();
        let answer = Format::json_schema(serde_json::json!({ "type": "object" }));
        let ctx = grammar_ctx(&tools, &auto, Some(&answer));
        let tokenizer = Arc::new(tokenizer());
        type Create =
            fn(ReasoningParserContext) -> crate::reasoning::Result<Box<dyn ReasoningParser>>;
        let cases: [(&str, Create); 4] = [
            ("</think>\n\n", Qwen3ReasoningParser::create),
            ("</think>", DeepSeekV3ReasoningParser::create),
            ("</think>\n", Glm45ReasoningParser::create),
            ("</think>\n", NemotronV3ReasoningParser::create),
        ];
        for (prompt, create) in cases {
            let reasoning = create(ReasoningParserContext {
                tokenizer: tokenizer.clone(),
            })
            .unwrap();
            let mut parser = CombinedParser::new(Some(reasoning), None);
            parser.initialize(&tokenizer.encode(prompt, false).unwrap()).unwrap();
            assert_eq!(
                parser.build_output_grammar(&ctx).unwrap(),
                Some(BuiltOutputGrammar::from_token_zero(answer.clone())),
                "{prompt:?}"
            );
        }
    }

    fn grammar_ctx<'a>(
        tools: &'a [Tool],
        tool_choice: &'a ToolChoice,
        answer: Option<&'a Format>,
    ) -> OutputGrammarContext<'a> {
        OutputGrammarContext {
            tools,
            tool_choice,
            tool_strict_level: Default::default(),
            parallel_tool_calls: true,
            answer,
            commentary: None,
        }
    }

    fn qwen3_parser(tools: &[Tool], with_tool: bool) -> CombinedParser {
        let reasoning = Qwen3ReasoningParser::create(ReasoningParserContext {
            tokenizer: Arc::new(tokenizer()),
        })
        .unwrap();
        let tool = with_tool.then(|| {
            Qwen3JsonToolParser::create(ToolParserContext {
                tools,
                tokenizer: Arc::new(tokenizer()),
            })
            .unwrap()
        });
        let mut parser = CombinedParser::new(Some(reasoning), tool);
        parser.initialize(&[]).unwrap();
        parser
    }

    #[test]
    fn answer_constraint_composes_with_the_tool_choice() {
        let tools = test_tools();
        let answer = Format::json_schema(serde_json::json!({ "type": "object" }));
        let reasoning = |visible| {
            Format::sequence(vec![
                Format::optional(Format::sequence(vec![
                    Format::token("<think>"),
                    reasoning_body(&["<tool_call>"]),
                    Format::token("</think>"),
                    Format::const_string("\n\n"),
                ])),
                visible,
            ])
        };
        let required = ToolChoice::required();
        let required_calls = Qwen3JsonToolParser::create(ToolParserContext {
            tools: &tools,
            tokenizer: Arc::new(tokenizer()),
        })
        .unwrap()
        .build_visible_format(&grammar_ctx(&tools, &required, None))
        .unwrap()
        .unwrap();

        // No callable tool: the answer alone, after the reasoning phase.
        for (tool_choice, with_tool) in [(ToolChoice::none(), true), (ToolChoice::auto(), false)] {
            let parser = qwen3_parser(&tools, with_tool);
            let ctx = grammar_ctx(&tools, &tool_choice, Some(&answer));
            let actual = parser.build_output_grammar(&ctx).unwrap().unwrap();
            assert_eq!(actual.coverage, GrammarCoverage::FromTokenZero);
            assert_eq!(actual.format, reasoning(answer.clone()), "{tool_choice:?}");
        }

        // `auto`, strict or not, keeps tool calls next to the answer.
        let parser = qwen3_parser(&tools, true);
        let auto = ToolChoice::auto();
        let actual = parser.build_output_grammar(&grammar_ctx(&tools, &auto, Some(&answer)));
        let expected = Format::or(vec![required_calls, answer.clone()]);
        assert_eq!(actual.unwrap().unwrap().format, reasoning(expected));

        // A choice that obliges a call admits only the calls.
        for tool_choice in [ToolChoice::required(), ToolChoice::function("get_weather")] {
            let with_answer = grammar_ctx(&tools, &tool_choice, Some(&answer));
            let without = grammar_ctx(&tools, &tool_choice, None);
            assert_eq!(
                parser.build_output_grammar(&with_answer).unwrap(),
                parser.build_output_grammar(&without).unwrap(),
                "{tool_choice:?}"
            );
        }
    }

    #[test]
    fn answer_with_calls_needs_a_tool_grammar() {
        let tools = test_tools();
        let answer = Format::json_schema(serde_json::json!({ "type": "object" }));
        // InternLM2's tool parser builds no tool-call grammar.
        let tool = Internlm2ToolParser::create(ToolParserContext {
            tools: &tools,
            tokenizer: Arc::new(tokenizer()),
        })
        .unwrap();
        let mut parser = CombinedParser::new(None, Some(tool));
        parser.initialize(&[]).unwrap();

        // The answer would have to sit next to calls, but the parser builds
        // no tool-call grammar: the answer alone would exclude every call.
        for tool_choice in [
            ToolChoice::auto(),
            ToolChoice::required(),
            ToolChoice::function("get_weather"),
        ] {
            let ctx = grammar_ctx(&tools, &tool_choice, Some(&answer));
            assert!(
                matches!(
                    parser.build_output_grammar(&ctx),
                    Err(OutputGrammarError::UnsupportedRequest(_))
                ),
                "{tool_choice:?}"
            );
        }

        // Without calls the answer alone applies (also when `allowed_tools`
        // lists no tool); without an answer there is nothing to compose.
        for tool_choice in [
            ToolChoice::none(),
            ToolChoice::allowed_tools(AllowedToolsMode::Auto, Vec::new()),
        ] {
            let ctx = grammar_ctx(&tools, &tool_choice, Some(&answer));
            assert_eq!(
                parser.build_output_grammar(&ctx).unwrap(),
                Some(BuiltOutputGrammar::final_output_only(answer.clone())),
                "{tool_choice:?}"
            );
        }
        for tool_choice in [ToolChoice::auto(), ToolChoice::required()] {
            let ctx = grammar_ctx(&tools, &tool_choice, None);
            assert_eq!(
                parser.build_output_grammar(&ctx).unwrap(),
                None,
                "{tool_choice:?}"
            );
        }
    }

    #[test]
    fn answer_without_a_reasoning_phase_covers_the_final_output() {
        let tools = test_tools();
        let answer = Format::regex("[a-z]+");
        let none = ToolChoice::none();
        let auto = ToolChoice::auto();

        // Without an active parser, the request keeps its own constraint.
        let parser = CombinedParser::new(None, None);
        let ctx = grammar_ctx(&tools, &auto, Some(&answer));
        assert!(parser.build_output_grammar(&ctx).unwrap().is_none());

        let parser = CombinedParser::new(
            None,
            Some(
                Qwen3JsonToolParser::create(ToolParserContext {
                    tools: &tools,
                    tokenizer: Arc::new(tokenizer()),
                })
                .unwrap(),
            ),
        );
        let ctx = grammar_ctx(&tools, &none, Some(&answer));
        let alone = parser.build_output_grammar(&ctx).unwrap().unwrap();
        assert_eq!(alone, BuiltOutputGrammar::final_output_only(answer.clone()));

        let ctx = grammar_ctx(&tools, &auto, Some(&answer));
        let composed = parser.build_output_grammar(&ctx).unwrap().unwrap();
        assert_eq!(composed.coverage, GrammarCoverage::FinalOutputOnly);
        assert!(matches!(composed.format, Format::Or(_)));
    }
}
