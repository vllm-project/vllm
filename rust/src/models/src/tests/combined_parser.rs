// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! [`CombinedParser`] over built-in reasoning and tool parsers: event
//! composition, and output grammars against the crate builders' full formats.

use std::sync::Arc;

use vllm_parser::output_grammar::test_utils::full_format_from_builder;
use vllm_parser::output_grammar::{BuiltOutputGrammar, GrammarCoverage, OutputGrammarContext};
use vllm_parser::tool::{Tool, ToolCallDelta};
use vllm_parser::unified::{
    CombinedParser, UnifiedParser, UnifiedParserEvent, UnifiedParserOutput,
};
use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks};
use vllm_tokenizer::{DecodedText, TokenAnchor, TokenAttribution, Tokenizer};
use xgrammar_structural_tag::ToolChoice;
use xgrammar_structural_tag::builders::ReasoningMode;
use xgrammar_structural_tag::format::{Format, TagBoundary};

use crate::test_utils::{reasoning_parser, tool_parser};

fn tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_regular_token("<think>", 256)
        .with_regular_token("</think>", 257)
        .with_regular_token("｜DSML｜", 258)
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

fn assert_builder_parity(reasoning_name: &str, tool_name: &str, name: &str) {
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
            };
            let tool = tool_parser(tool_name, &tools, Arc::new(tokenizer()));
            let expected =
                full_format_from_builder(tool.structural_tag_builder().unwrap(), &ctx, mode)
                    .unwrap()
                    .unwrap();
            let reasoning = reasoning_parser(reasoning_name, Arc::new(tokenizer()));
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
                normalize_builder_parity(match_reasoning_by_tokens(expected)),
                "{name} {mode:?} {tool_choice:?}"
            );
        }
    }
}

/// The reasoning body, which leaves reasoning only through the end token.
fn reasoning_body() -> Format {
    Format::any_tokens_excluding(&["</think>"])
}

/// Rewrite a builder's `<think>` ... `</think>` reasoning tag into the
/// token-matched block the delimited reasoning parsers build.
fn match_reasoning_by_tokens(format: Format) -> Format {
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
            elements.extend([reasoning_body(), Format::token("</think>")]);
            Format::sequence(elements)
        }
        Format::Optional(mut optional) => {
            optional.content = Box::new(match_reasoning_by_tokens(*optional.content));
            Format::Optional(optional)
        }
        Format::Sequence(mut sequence) => {
            sequence.elements =
                sequence.elements.into_iter().map(match_reasoning_by_tokens).collect();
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

#[test]
fn combined_parser_emits_reasoning_and_text() {
    let tokenizer = Arc::new(tokenizer());
    let reasoning = reasoning_parser("qwen3", tokenizer.clone());
    let mut parser = CombinedParser::new(Some(reasoning), None);

    let output = collect(&mut parser, &["<think>work</think>answer"]);

    assert_eq!(
        output.events,
        vec![
            UnifiedParserEvent::Reasoning(decode_chunks(tokenizer.as_ref(), &["work"]).remove(0)),
            UnifiedParserEvent::Text("answer".to_string()),
        ]
    );
}

#[test]
fn combined_parser_reasoning_events_carry_token_attributions() {
    let reasoning = reasoning_parser("qwen3", Arc::new(tokenizer()));
    let mut parser = CombinedParser::new(Some(reasoning), None);

    let chunk = |token_id: u32, text: &str| DecodedText {
        text: text.to_string(),
        attributions: [TokenAttribution {
            token_id,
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

    // The reasoning tokens keep their attributions through the combined
    // parser; marker tokens (256 and 257) are dropped with their spans.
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
                    anchor: TokenAnchor::Visible { byte_offset: 0 },
                }]
                .into_iter()
                .collect(),
            }),
            UnifiedParserEvent::Text("answer".to_string()),
        ]
    );
}

#[test]
fn combined_parser_emits_tool_calls_from_visible_content() {
    let tool = tool_parser("qwen3_json", &test_tools(), Arc::new(tokenizer()));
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
            UnifiedParserEvent::ToolCall(ToolCallDelta {
                tool_index: 0,
                name: Some("get_weather".to_string()),
                arguments: String::new(),
            }),
            UnifiedParserEvent::ToolCall(ToolCallDelta {
                tool_index: 0,
                name: None,
                arguments: r#"{"location":"Paris"}"#.to_string(),
            }),
        ]
    );
}

#[test]
fn split_parser_wrappers_match_builder_full_formats() {
    assert_builder_parity("qwen3", "qwen3_json", "qwen3");
    assert_builder_parity("qwen3", "qwen3_coder", "qwen3.5");
    assert_builder_parity("deepseek_r1", "deepseek_v3", "deepseek-r1");
    assert_builder_parity("deepseek_v3", "deepseek_v31", "deepseek-v3.1");
    assert_builder_parity("deepseek_v3", "deepseek_v32", "deepseek-v3.2");
    assert_builder_parity("deepseek_v3", "deepseek_v4", "deepseek-v4");
    assert_builder_parity("glm47", "glm47", "glm-4.7");
    assert_builder_parity("kimi_k2", "kimi_k2", "kimi-k2");
    assert_builder_parity("minimax_m2", "minimax_m2", "minimax-m2");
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
    };
    let reasoning = reasoning_parser("qwen3", Arc::new(tokenizer()));
    let tool = tool_parser("qwen3_json", &tools, Arc::new(tokenizer()));
    let visible = tool.build_visible_format(&ctx).unwrap().unwrap();
    let mut parser = CombinedParser::new(Some(reasoning), Some(tool));
    parser.initialize(&[]).unwrap();

    let actual = parser.build_output_grammar(&ctx).unwrap().unwrap();
    let expected = Format::sequence(vec![
        Format::optional(Format::sequence(vec![
            Format::token("<think>"),
            reasoning_body(),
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
        let mut parser = reasoning_parser("glm45", Arc::new(tokenizer()));
        parser.initialize(&prompt).unwrap();
        let mut reasoning = begin;
        reasoning.extend([
            reasoning_body(),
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
    };
    let visible = Format::const_string("visible");

    let mut nemotron = reasoning_parser("nemotron_v3", Arc::new(tokenizer()));
    nemotron.initialize(&[256]).unwrap();
    assert_eq!(
        nemotron.wrap_visible_format(&ctx, &visible).unwrap(),
        Some(Format::sequence(vec![
            Format::sequence(vec![
                reasoning_body(),
                Format::token("</think>"),
                Format::const_string("\n"),
            ]),
            visible.clone(),
        ]))
    );

    let mut step3 = reasoning_parser("step3", Arc::new(tokenizer()));
    step3.initialize(&[256]).unwrap();
    assert_eq!(
        step3.wrap_visible_format(&ctx, &visible).unwrap(),
        Some(Format::sequence(vec![
            Format::sequence(vec![reasoning_body(), Format::token("</think>")]),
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
    };
    let tokenizer = Arc::new(tokenizer());
    let reasoning = reasoning_parser("qwen3", tokenizer.clone());
    let tool = tool_parser("qwen3_json", &tools, tokenizer.clone());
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
    let cases = [
        ("</think>\n\n", "qwen3"),
        ("</think>", "deepseek_v3"),
        ("</think>\n", "glm45"),
        ("</think>\n", "nemotron_v3"),
    ];
    for (prompt, name) in cases {
        let reasoning = reasoning_parser(name, tokenizer.clone());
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
    }
}

fn qwen3_parser(tools: &[Tool], with_tool: bool) -> CombinedParser {
    let reasoning = reasoning_parser("qwen3", Arc::new(tokenizer()));
    let tool = with_tool.then(|| tool_parser("qwen3_json", tools, Arc::new(tokenizer())));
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
                reasoning_body(),
                Format::token("</think>"),
                Format::const_string("\n\n"),
            ])),
            visible,
        ])
    };
    let required = ToolChoice::required();
    let required_calls = tool_parser("qwen3_json", &tools, Arc::new(tokenizer()))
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

    // A required call ignores the answer constraint.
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
        Some(tool_parser("qwen3_json", &tools, Arc::new(tokenizer()))),
    );
    let ctx = grammar_ctx(&tools, &none, Some(&answer));
    let alone = parser.build_output_grammar(&ctx).unwrap().unwrap();
    assert_eq!(alone, BuiltOutputGrammar::final_output_only(answer.clone()));

    let ctx = grammar_ctx(&tools, &auto, Some(&answer));
    let composed = parser.build_output_grammar(&ctx).unwrap().unwrap();
    assert_eq!(composed.coverage, GrammarCoverage::FinalOutputOnly);
    assert!(matches!(composed.format, Format::Or(_)));
}
