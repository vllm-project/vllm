// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use expect_test::{Expect, expect};
use serde_json::json;
use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks};
use xgrammar_structural_tag::ToolChoice;
use xgrammar_structural_tag::format::{Format, TagBoundary};

use super::super::{CALL, CHANNEL, CONSTRAIN, END, HarmonyUnifiedParser, MESSAGE, RETURN, START};
use super::build_output_grammar;
use crate::output_grammar::test_utils::outline;
use crate::output_grammar::{GrammarCoverage, OutputGrammarContext, ToolStrictLevel};
use crate::tool::Tool;
use crate::unified::{UnifiedParser, UnifiedParserEvent, UnifiedParserOutput};

fn tool(name: &str) -> Tool {
    Tool {
        name: name.to_string(),
        description: None,
        parameters: json!({ "type": "object", "properties": { "city": { "type": "string" } } }),
        strict: None,
        defer_loading: None,
    }
}

fn build(
    tools: &[Tool],
    tool_choice: ToolChoice,
    tool_strict_level: ToolStrictLevel,
    answer: Option<&Format>,
) -> Option<Format> {
    let grammar = build_output_grammar(
        &OutputGrammarContext {
            tools,
            tool_choice: &tool_choice,
            tool_strict_level,
            parallel_tool_calls: true,
            answer,
            commentary: None,
        },
        false,
    )
    .unwrap()?;
    assert_eq!(grammar.coverage, GrammarCoverage::FromTokenZero);
    Some(grammar.format)
}

fn check(tool_choice: ToolChoice, answer: Option<&Format>, expected: Expect) {
    let format = build(
        &[tool("get_weather")],
        tool_choice,
        ToolStrictLevel::Parameter,
        answer,
    )
    .expect("grammar");
    expected.assert_eq(&outline(&format));
}

#[test]
fn no_grammar_without_tool_constraint_or_answer() {
    let tools = [tool("get_weather")];
    assert!(build(&tools, ToolChoice::auto(), ToolStrictLevel::Auto, None).is_none());
    assert!(build(&tools, ToolChoice::none(), ToolStrictLevel::Parameter, None).is_none());
    assert!(build(&[], ToolChoice::auto(), ToolStrictLevel::Parameter, None).is_none());
}

#[test]
fn auto_allows_a_call_or_a_free_answer() {
    check(
        ToolChoice::auto(),
        None,
        expect![[r#"
            sequence
              star
                or
                  sequence
                    tag `<|channel|>analysis<|message|>` text `<|end|>`
                    `<|start|>assistant`
                  sequence
                    tag `<|channel|>commentary<|message|>` text `<|end|>`
                    `<|start|>assistant`
              or
                tag ` to=functions.get_weather<|channel|>commentary json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag ` to=functions.get_weather<|channel|>analysis json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag ` to=functions.get_weather<|channel|>final json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag ` to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag ` to=functions.get_weather<|channel|>analysis <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag ` to=functions.get_weather<|channel|>final <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>commentary to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>analysis to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>final to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>analysis to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>final to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>final json<|message|>` text `<|end|>` | ``
                tag `<|channel|>final <|constrain|>json<|message|>` text `<|end|>` | ``
                tag `<|channel|>final<|message|>` text `<|end|>` | ``
        "#]],
    );
}

#[test]
fn required_and_named_demand_a_call() {
    check(
        ToolChoice::required(),
        None,
        expect![[r#"
        sequence
          star
            or
              sequence
                tag `<|channel|>analysis<|message|>` text `<|end|>`
                `<|start|>assistant`
              sequence
                tag `<|channel|>commentary<|message|>` text `<|end|>`
                `<|start|>assistant`
          or
            tag ` to=functions.get_weather<|channel|>commentary json<|message|>` json({ city?: string }) `<|end|>` | ``
            tag ` to=functions.get_weather<|channel|>analysis json<|message|>` json({ city?: string }) `<|end|>` | ``
            tag ` to=functions.get_weather<|channel|>final json<|message|>` json({ city?: string }) `<|end|>` | ``
            tag ` to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
            tag ` to=functions.get_weather<|channel|>analysis <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
            tag ` to=functions.get_weather<|channel|>final <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
            tag `<|channel|>commentary to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
            tag `<|channel|>analysis to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
            tag `<|channel|>final to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
            tag `<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
            tag `<|channel|>analysis to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
            tag `<|channel|>final to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
    "#]],
    );
    let format = build(
        &[tool("get_weather"), tool("add")],
        ToolChoice::function("add"),
        ToolStrictLevel::Auto,
        None,
    )
    .unwrap();
    expect![[r#"
        sequence
          star
            or
              sequence
                tag `<|channel|>analysis<|message|>` text `<|end|>`
                `<|start|>assistant`
              sequence
                tag `<|channel|>commentary<|message|>` text `<|end|>`
                `<|start|>assistant`
          or
            tag ` to=functions.add<|channel|>commentary json<|message|>` json(any) `<|end|>` | ``
            tag ` to=functions.add<|channel|>analysis json<|message|>` json(any) `<|end|>` | ``
            tag ` to=functions.add<|channel|>final json<|message|>` json(any) `<|end|>` | ``
            tag ` to=functions.add<|channel|>commentary <|constrain|>json<|message|>` json(any) `<|end|>` | ``
            tag ` to=functions.add<|channel|>analysis <|constrain|>json<|message|>` json(any) `<|end|>` | ``
            tag ` to=functions.add<|channel|>final <|constrain|>json<|message|>` json(any) `<|end|>` | ``
            tag `<|channel|>commentary to=functions.add json<|message|>` json(any) `<|end|>` | ``
            tag `<|channel|>analysis to=functions.add json<|message|>` json(any) `<|end|>` | ``
            tag `<|channel|>final to=functions.add json<|message|>` json(any) `<|end|>` | ``
            tag `<|channel|>commentary to=functions.add <|constrain|>json<|message|>` json(any) `<|end|>` | ``
            tag `<|channel|>analysis to=functions.add <|constrain|>json<|message|>` json(any) `<|end|>` | ``
            tag `<|channel|>final to=functions.add <|constrain|>json<|message|>` json(any) `<|end|>` | ``
    "#]].assert_eq(&outline(&format));
}

#[test]
fn answer_goes_into_the_final_channel() {
    let schema = Format::json_schema(json!({ "type": "object" }));
    let regex = Format::regex("[a-z]+");
    // Without a callable tool, no preamble.
    for (answer, expected) in [
        (
            &schema,
            expect![[r#"
            sequence
              star
                sequence
                  tag `<|channel|>analysis<|message|>` text `<|end|>`
                  `<|start|>assistant`
              or
                tag `<|channel|>final json<|message|>` json(object) `<|end|>` | ``
                tag `<|channel|>final <|constrain|>json<|message|>` json(object) `<|end|>` | ``
        "#]],
        ),
        (
            &regex,
            expect![[r#"
            sequence
              star
                sequence
                  tag `<|channel|>analysis<|message|>` text `<|end|>`
                  `<|start|>assistant`
              tag `<|channel|>final<|message|>` /[a-z]+/ `<|end|>` | ``
        "#]],
        ),
    ] {
        let format = build(&[], ToolChoice::none(), ToolStrictLevel::Auto, Some(answer)).unwrap();
        expected.assert_eq(&outline(&format));
    }
    // With `auto`, the answer is the alternative to a call. At most one
    // commentary preamble, holding the answer format, comes before a call,
    // and none before the answer.
    check(
        ToolChoice::auto(),
        Some(&schema),
        expect![[r#"
            or
              sequence
                star
                  sequence
                    tag `<|channel|>analysis<|message|>` text `<|end|>`
                    `<|start|>assistant`
                optional
                  sequence
                    sequence
                      tag `<|channel|>commentary<|message|>` json(object) `<|end|>`
                      `<|start|>assistant`
                    star
                      sequence
                        tag `<|channel|>analysis<|message|>` text `<|end|>`
                        `<|start|>assistant`
                or
                  tag ` to=functions.get_weather<|channel|>commentary json<|message|>` json({ city?: string }) `<|end|>` | ``
                  tag ` to=functions.get_weather<|channel|>analysis json<|message|>` json({ city?: string }) `<|end|>` | ``
                  tag ` to=functions.get_weather<|channel|>final json<|message|>` json({ city?: string }) `<|end|>` | ``
                  tag ` to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                  tag ` to=functions.get_weather<|channel|>analysis <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                  tag ` to=functions.get_weather<|channel|>final <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                  tag `<|channel|>commentary to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
                  tag `<|channel|>analysis to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
                  tag `<|channel|>final to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
                  tag `<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                  tag `<|channel|>analysis to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                  tag `<|channel|>final to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
              sequence
                star
                  sequence
                    tag `<|channel|>analysis<|message|>` text `<|end|>`
                    `<|start|>assistant`
                or
                  tag `<|channel|>final json<|message|>` json(object) `<|end|>` | ``
                  tag `<|channel|>final <|constrain|>json<|message|>` json(object) `<|end|>` | ``
        "#]],
    );
    // A choice that obliges a call keeps the answer constraint on its one
    // commentary preamble.
    check(
        ToolChoice::required(),
        Some(&schema),
        expect![[r#"
            sequence
              star
                sequence
                  tag `<|channel|>analysis<|message|>` text `<|end|>`
                  `<|start|>assistant`
              optional
                sequence
                  sequence
                    tag `<|channel|>commentary<|message|>` json(object) `<|end|>`
                    `<|start|>assistant`
                  star
                    sequence
                      tag `<|channel|>analysis<|message|>` text `<|end|>`
                      `<|start|>assistant`
              or
                tag ` to=functions.get_weather<|channel|>commentary json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag ` to=functions.get_weather<|channel|>analysis json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag ` to=functions.get_weather<|channel|>final json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag ` to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag ` to=functions.get_weather<|channel|>analysis <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag ` to=functions.get_weather<|channel|>final <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>commentary to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>analysis to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>final to=functions.get_weather json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>analysis to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
                tag `<|channel|>final to=functions.get_weather <|constrain|>json<|message|>` json({ city?: string }) `<|end|>` | ``
        "#]],
    );
}

#[test]
fn labeled_commentary_comes_before_a_constrained_answer_for_every_tool_choice() {
    // A route that labels commentary apart from the answer leaves it free.
    let schema = Format::json_schema(json!({ "type": "object" }));
    let commentary = Format::any_text();
    let tools = [tool("get_weather")];
    let build = |tools: &[Tool], tool_choice: ToolChoice| {
        let grammar = build_output_grammar(
            &OutputGrammarContext {
                tools,
                tool_choice: &tool_choice,
                tool_strict_level: ToolStrictLevel::Auto,
                parallel_tool_calls: true,
                answer: Some(&schema),
                commentary: Some(&commentary),
            },
            false,
        )
        .unwrap()
        .unwrap();
        let Format::Sequence(sequence) = grammar.format else {
            panic!("messages, then the final message");
        };
        sequence.elements
    };

    let answer_only = build(&[], ToolChoice::none());
    expect![[r#"
        sequence
          star
            or
              sequence
                tag `<|channel|>analysis<|message|>` text `<|end|>`
                `<|start|>assistant`
              sequence
                tag `<|channel|>commentary<|message|>` text `<|end|>`
                `<|start|>assistant`
          or
            tag `<|channel|>final json<|message|>` json(object) `<|end|>` | ``
            tag `<|channel|>final <|constrain|>json<|message|>` json(object) `<|end|>` | ``
    "#]]
    .assert_eq(&outline(&Format::sequence(answer_only.clone())));
    for tool_choice in [ToolChoice::auto(), ToolChoice::required()] {
        assert_eq!(build(&tools, tool_choice)[0], answer_only[0]);
    }
}

#[test]
fn prompt_without_generation_prompt_opens_the_first_message() {
    // With `add_generation_prompt: false` the prompt ends after a message, and
    // the model writes `<|start|>assistant` first.
    let tools = [tool("get_weather")];
    let ctx = OutputGrammarContext {
        tools: &tools,
        tool_choice: &ToolChoice::required(),
        tool_strict_level: ToolStrictLevel::Auto,
        parallel_tool_calls: true,
        answer: None,
        commentary: None,
    };
    let after_generation_prompt = build_output_grammar(&ctx, false).unwrap().unwrap();
    let after_message = build_output_grammar(&ctx, true).unwrap().unwrap();
    assert_eq!(
        after_message.format,
        Format::sequence(vec![
            Format::const_string("<|start|>assistant"),
            after_generation_prompt.format,
        ])
    );
}

/// The begin of every tag in `format`.
fn tag_begins(format: &Format, begins: &mut Vec<String>) {
    match format {
        Format::Sequence(format) => format.elements.iter().for_each(|f| tag_begins(f, begins)),
        Format::Or(format) => format.elements.iter().for_each(|f| tag_begins(f, begins)),
        Format::Optional(format) => tag_begins(&format.content, begins),
        Format::Star(format) => tag_begins(&format.content, begins),
        Format::Tag(tag) => {
            let TagBoundary::Text(begin) = &tag.begin else {
                panic!("token boundary");
            };
            begins.push(begin.clone());
            tag_begins(&tag.content, begins);
        }
        _ => {}
    }
}

#[test]
fn parser_routes_every_header_the_grammar_admits() {
    let tokenizer = TestTokenizer::new()
        .with_special_token(RETURN, 256)
        .with_special_token(CONSTRAIN, 257)
        .with_special_token(CHANNEL, 258)
        .with_special_token(START, 259)
        .with_special_token(END, 260)
        .with_special_token(MESSAGE, 261)
        .with_special_token(CALL, 262);
    let answer = Format::json_schema(json!({ "type": "object" }));
    let tools = [tool("get_weather"), tool("add")];
    let mut begins = Vec::new();
    for answer in [None, Some(&answer)] {
        let format = build(
            &tools,
            ToolChoice::auto(),
            ToolStrictLevel::Parameter,
            answer,
        )
        .unwrap();
        tag_begins(&format, &mut begins);
    }
    // Without an answer constraint: two kinds of preamble, 12 tags per call,
    // three free answers. With one: `analysis` around the single preamble
    // before a call and before the answer, the preamble, 12 tags per call,
    // two constrained answers.
    assert_eq!(begins.len(), (2 + 2 * 12 + 3) + (3 + 1 + 2 * 12 + 2));

    for begin in begins {
        let mut parser = HarmonyUnifiedParser::new(&[], Arc::new(tokenizer.clone())).unwrap();
        parser.initialize(&[]).unwrap();
        let mut output = UnifiedParserOutput::default();
        for piece in decode_chunks(&tokenizer, &[&begin, "{}", END]) {
            parser.parse_into(piece, &mut output).unwrap();
        }
        output.append(parser.finish().unwrap());

        let call = begin
            .split_once("to=functions.")
            .map(|(_, rest)| rest.split(['<', ' ']).next().unwrap());
        let expected = match call {
            Some(name) => format!("call {name}"),
            None if begin.contains("analysis") => "reasoning".to_string(),
            None => "text".to_string(),
        };
        let actual = match output.events.first() {
            Some(UnifiedParserEvent::ToolCallEnd { .. }) => "call end".to_string(),
            Some(UnifiedParserEvent::ToolCall(delta)) => {
                format!("call {}", delta.name.as_deref().unwrap())
            }
            Some(UnifiedParserEvent::Reasoning(_)) => "reasoning".to_string(),
            Some(UnifiedParserEvent::Text { .. }) => "text".to_string(),
            None => "dropped".to_string(),
        };
        assert_eq!(actual, expected, "{begin:?}");
    }
}
