// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Ports of `tests/parser/engine/test_ergo.py`, plus the stray-marker and
//! payload rules of the Python parser engine.

use std::sync::Arc;

use expect_test::expect;
use serde_json::json;
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{DecodedText, Tokenizer as _};
use xgrammar_structural_tag::ToolChoice;
use xgrammar_structural_tag::format::Format;

use super::{
    ErgoUnifiedParser, FUNCTION_END, FUNCTION_START, INTERACTION_END, INTERACTION_START,
    REASONING_END, REASONING_START,
};
use crate::output_grammar::{GrammarCoverage, OutputGrammarContext, ToolStrictLevel};
use crate::tool::{Tool, ToolCallDelta};
use crate::unified::{UnifiedParser, UnifiedParserError, UnifiedParserEvent, UnifiedParserOutput};

const C0: u32 = 256;
const C1: u32 = 257;
const C2: u32 = 258;
const C3: u32 = 259;
const C4: u32 = 260;
const C100: u32 = 261;
const EOS: u32 = 262;
const C5: u32 = 263;

fn tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_special_token(INTERACTION_START, C0)
        .with_special_token(REASONING_START, C1)
        .with_special_token(REASONING_END, C2)
        .with_special_token(FUNCTION_START, C3)
        .with_special_token(FUNCTION_END, C4)
        .with_special_token(INTERACTION_END, C100)
        .with_special_token("<eos>", EOS)
        .with_special_token("<ctrl5>", C5)
}

/// A parser initialized from a prompt ending in `prompt_tail`.
fn parser(prompt_tail: &[u32]) -> ErgoUnifiedParser {
    let mut parser = ErgoUnifiedParser::new(&[], Arc::new(tokenizer())).unwrap();
    parser.initialize(prompt_tail).unwrap();
    parser
}

/// Output token IDs: text encoded with the special tokens, so spelled markers
/// are structural.
fn structural(text: &str) -> Vec<u32> {
    tokenizer().encode(text, false).unwrap()
}

fn decode_ids(ids: &[u32]) -> DecodedText {
    vllm_tokenizer::test_utils::decode_ids(&tokenizer(), ids)
}

/// Stream `ids` in chunks of `size` characters, then finish.
fn stream(parser: &mut ErgoUnifiedParser, ids: &[u32], size: usize) -> UnifiedParserOutput {
    let mut rest = decode_ids(ids);
    let mut output = UnifiedParserOutput::default();
    while !rest.is_empty() {
        let len = rest.text.chars().take(size).map(char::len_utf8).sum::<usize>();
        let len = if len == 0 { rest.text.len() } else { len };
        parser.parse_into(rest.drain_prefix(len), &mut output).unwrap();
    }
    output.append(parser.finish().unwrap());
    output
}

fn reasoning(output: &UnifiedParserOutput) -> String {
    output
        .events
        .iter()
        .filter_map(|event| match event {
            UnifiedParserEvent::Reasoning(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect()
}

fn content(output: &UnifiedParserOutput) -> String {
    output
        .events
        .iter()
        .filter_map(|event| match event {
            UnifiedParserEvent::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

/// Tool calls with their argument deltas merged.
fn calls(output: &UnifiedParserOutput) -> Vec<ToolCallDelta> {
    let mut calls = Vec::<ToolCallDelta>::new();
    for event in &output.events {
        let UnifiedParserEvent::ToolCall(delta) = event else {
            continue;
        };
        match calls.iter_mut().find(|call| call.tool_index == delta.tool_index) {
            Some(call) => call.arguments.push_str(&delta.arguments),
            None => calls.push(delta.clone()),
        }
    }
    calls
}

fn call(index: usize, name: &str, arguments: &str) -> ToolCallDelta {
    ToolCallDelta {
        tool_index: index,
        name: Some(name.to_string()),
        arguments: arguments.to_string(),
    }
}

#[test]
fn reasoning_content_and_tool_call() {
    let ids = structural(r#"the quick<ctrl2>now<ctrl3>{"name":"f","arguments":{"x":1}}<ctrl4>"#);
    for size in [1, 3, usize::MAX] {
        let output = stream(&mut parser(&[C0, C1]), &ids, size);
        assert_eq!(reasoning(&output), "the quick");
        assert_eq!(content(&output), "now");
        // Arguments are re-serialized with JSON's default separators.
        assert_eq!(calls(&output), [call(0, "f", r#"{"x": 1}"#)]);
    }
}

/// The name streams once the payload spells it; the arguments follow when
/// the call closes.
#[test]
fn tool_call_name_streams_before_its_arguments() {
    let mut parser = parser(&[C0, C1, C2]);
    let mut output = UnifiedParserOutput::default();
    parser
        .parse_into(
            decode_ids(&structural(r#"<ctrl3>{"name":"f","#)),
            &mut output,
        )
        .unwrap();
    assert_eq!(calls(&output), [call(0, "f", "")]);
    parser
        .parse_into(
            decode_ids(&structural(r#""arguments":{}}<ctrl4>"#)),
            &mut output,
        )
        .unwrap();
    assert_eq!(calls(&output), [call(0, "f", "{}")]);
}

#[test]
fn initial_state_follows_the_prompt() {
    let ids = structural("brown");
    // Thinking off, and a continued final message.
    for prompt in [&[C0, C1, C2][..], &[C0, C1, C2, 98, 99]] {
        let output = stream(&mut parser(prompt), &ids, 2);
        assert_eq!(
            (reasoning(&output), content(&output)),
            (String::new(), "brown".into())
        );
    }
    // A cut-off reasoning block stays reasoning.
    for prompt in [&[C0, C1][..], &[]] {
        let output = stream(&mut parser(prompt), &ids, 2);
        assert_eq!(
            (reasoning(&output), content(&output)),
            ("brown".into(), String::new())
        );
    }
}

#[test]
fn stray_control_tokens_are_dropped() {
    let ids = structural(
        "a<ctrl3>b<ctrl4><ctrl1>c<ctrl5><ctrl2>d<ctrl2>e<ctrl4><ctrl0>f<eos><ctrl1>g<ctrl2>h<ctrl100>",
    );
    let output = stream(&mut parser(&[C0, C1]), &ids, 1);
    assert_eq!(reasoning(&output), "abcg");
    assert_eq!(content(&output), "defh");
    assert!(calls(&output).is_empty());
}

/// Markers count only as the special token: text spelling them stays text.
#[test]
fn spelled_markers_are_text() {
    let tokenizer = tokenizer();
    let ids = [
        tokenizer.encode_ordinary("x<ctrl2>y").unwrap(),
        vec![C2],
        tokenizer.encode_ordinary("<ctrl3>z").unwrap(),
    ]
    .concat();
    let output = stream(&mut parser(&[C0, C1]), &ids, 1);
    assert_eq!(reasoning(&output), "x<ctrl2>y");
    assert_eq!(content(&output), "<ctrl3>z");
}

/// Inside a call, the Python engine has no transition for the reasoning and
/// call-open markers, so their spelling joins the payload.
#[test]
fn markers_inside_a_call_join_the_payload() {
    let ids = structural(r#"<ctrl3>{"name":"f","arguments":{"s":"<ctrl1><eos>"}}<ctrl4>"#);
    let output = stream(&mut parser(&[C2]), &ids, 1);
    assert_eq!(calls(&output), [call(0, "f", r#"{"s": "<ctrl1>"}"#)]);
}

#[test]
fn payload_fallbacks_match_the_python_engine() {
    for (payload, expected) in [
        (r#"{"name":"f"}"#, Some(call(0, "f", "{}"))),
        // The wrapper's closing brace is missing.
        (
            r#"{"name":"f","arguments":{"x":[1, 2]}"#,
            Some(call(0, "f", r#"{"x": [1, 2]}"#)),
        ),
        (
            r#"{"name":"f","arguments":"raw"}"#,
            Some(call(0, "f", "raw")),
        ),
        (
            r#"{"name":"f","parameters":{"x":1}}"#,
            Some(call(0, "f", "{}")),
        ),
        (r#"{"name":"f","x":1}"#, Some(call(0, "f", "{}"))),
        (
            r#"{"name":"f","arguments":{"x":}}"#,
            Some(call(0, "f", r#"{"name":"f","arguments":{"x":}}"#)),
        ),
        // The name is read like the Python engine's pattern, up to the first quote.
        (
            r#"{"name":"f\"g","arguments":{}}"#,
            Some(call(0, "f\\", "{}")),
        ),
        (r#"{"arguments":{}}"#, None),
        ("", None),
    ] {
        let ids = structural(&format!("<ctrl3>{payload}<ctrl4>done"));
        let output = stream(&mut parser(&[C2]), &ids, usize::MAX);
        assert_eq!(calls(&output), Vec::from_iter(expected), "{payload}");
        assert_eq!(content(&output), "done", "{payload}");
    }
}

#[test]
fn unterminated_call_is_incomplete() {
    let mut parser = parser(&[C2]);
    let mut output = UnifiedParserOutput::default();
    parser
        .parse_into(
            decode_ids(&structural(r#"<ctrl3>{"name":"f","arguments":{"#)),
            &mut output,
        )
        .unwrap();
    assert_eq!(calls(&output), [call(0, "f", "")]);
    assert!(matches!(
        parser.finish(),
        Err(UnifiedParserError::IncompleteToolCall { parser: "Ergo" })
    ));
}

/// Arguments are corrected by the tool schema like the Python engine's
/// `_fix_arg_types`, in every chunking; values that match stay as written.
#[test]
fn arguments_follow_the_tool_schema() {
    let tools = [Tool {
        name: "f".to_string(),
        description: None,
        parameters: json!({
            "type": "object",
            "properties": {
                "s": {"type": "string"},
                "n": {"type": "integer"},
                "o": {"type": "object", "properties": {"b": {"type": "boolean"}}},
            },
        }),
        strict: None,
        defer_loading: None,
    }];
    for (payload, arguments) in [
        (
            r#"{"name":"f","arguments":{"s":1,"n":"2","o":{"b":"true"},"z":"3"}}"#,
            r#"{"s": "1", "n": 2, "o": {"b": true}, "z": "3"}"#,
        ),
        (
            r#"{"name":"f","arguments":{"s":"1","n":2}}"#,
            r#"{"s": "1", "n": 2}"#,
        ),
        // Another tool's arguments keep their types.
        (r#"{"name":"g","arguments":{"s":1}}"#, r#"{"s": 1}"#),
    ] {
        let ids = structural(&format!("<ctrl3>{payload}<ctrl4>"));
        for size in [1, usize::MAX] {
            let mut parser = ErgoUnifiedParser::new(&tools, Arc::new(tokenizer())).unwrap();
            parser.initialize(&[C2]).unwrap();
            let output = stream(&mut parser, &ids, size);
            let name = if payload.contains(r#""g""#) { "g" } else { "f" };
            assert_eq!(calls(&output), [call(0, name, arguments)], "{payload}");
        }
    }
}

fn tool(name: &str, strict: Option<bool>) -> Tool {
    Tool {
        name: name.to_string(),
        description: None,
        parameters: json!({"type": "object", "properties": {"x": {"type": "integer"}}}),
        strict,
        defer_loading: None,
    }
}

fn grammar(
    tools: &[Tool],
    tool_choice: ToolChoice,
    parallel_tool_calls: bool,
    answer: Option<&Format>,
) -> Option<Format> {
    let parser = parser(&[C0, C1]);
    assert_eq!(
        parser.default_tool_strict_level(),
        ToolStrictLevel::Function
    );
    let built = parser
        .build_output_grammar(&OutputGrammarContext {
            tools,
            tool_choice: &tool_choice,
            tool_strict_level: parser.default_tool_strict_level(),
            parallel_tool_calls,
            answer,
        })
        .unwrap()?;
    assert_eq!(built.coverage, GrammarCoverage::FinalOutputOnly);
    Some(built.format)
}

/// `auto` holds calls to the declared tools even without a strict tool; only
/// a strict tool also pins its arguments. Between calls, no special token but
/// a call open or a stop token.
#[test]
fn auto_grammar_holds_calls_to_declared_tools() {
    let format = grammar(
        &[tool("f", Some(true)), tool("g", None)],
        ToolChoice::auto(),
        true,
        None,
    )
    .unwrap();
    expect![[r#"
        {
          "type": "token_triggered_tags",
          "trigger_tokens": [
            259
          ],
          "tags": [
            {
              "type": "tag",
              "begin": {
                "type": "token",
                "token": 259
              },
              "content": {
                "type": "sequence",
                "elements": [
                  {
                    "type": "const_string",
                    "value": "{\"name\":\"f\",\"arguments\":"
                  },
                  {
                    "type": "json_schema",
                    "json_schema": {
                      "type": "object",
                      "properties": {
                        "x": {
                          "type": "integer"
                        }
                      }
                    },
                    "style": "json",
                    "any_order": true,
                    "max_whitespace_cnt": 4,
                    "excludes": []
                  },
                  {
                    "type": "const_string",
                    "value": "}"
                  }
                ]
              },
              "end": {
                "type": "token",
                "token": 260
              }
            },
            {
              "type": "tag",
              "begin": {
                "type": "token",
                "token": 259
              },
              "content": {
                "type": "sequence",
                "elements": [
                  {
                    "type": "const_string",
                    "value": "{\"name\":\"g\",\"arguments\":"
                  },
                  {
                    "type": "json_schema",
                    "json_schema": {
                      "type": "object"
                    },
                    "style": "json",
                    "any_order": true,
                    "max_whitespace_cnt": 4,
                    "excludes": []
                  },
                  {
                    "type": "const_string",
                    "value": "}"
                  }
                ]
              },
              "end": {
                "type": "token",
                "token": 260
              }
            }
          ],
          "exclude_tokens": [
            256,
            257,
            258,
            260,
            263
          ],
          "at_least_one": false,
          "stop_after_first": false
        }"#]]
    .assert_eq(&serde_json::to_string_pretty(&format).unwrap());
}

#[test]
fn grammar_tool_choice_and_answer() {
    let tools = [tool("f", None), tool("g", None)];
    let token_triggered = |format: &Format| match format {
        Format::TokenTriggeredTags(tags) => {
            (tags.tags.len(), tags.at_least_one, tags.stop_after_first)
        }
        format => panic!("unexpected format {format:?}"),
    };

    let required = grammar(&tools, ToolChoice::required(), true, None).unwrap();
    assert_eq!(token_triggered(&required), (2, true, false));
    let named = grammar(&tools, ToolChoice::function("g"), true, None).unwrap();
    assert_eq!(token_triggered(&named), (1, true, false));
    let single = grammar(&tools, ToolChoice::required(), false, None).unwrap();
    assert_eq!(token_triggered(&single), (2, true, true));
    assert!(grammar(&tools, ToolChoice::none(), true, None).is_none());
    assert!(grammar(&[], ToolChoice::auto(), true, None).is_none());

    // `auto` with an answer constraint: calls, at least one, or the answer.
    let answer = Format::json_schema(json!({"type": "object"}));
    let Format::Or(or) = grammar(&tools, ToolChoice::auto(), true, Some(&answer)).unwrap() else {
        panic!("expected calls or the answer");
    };
    assert_eq!(token_triggered(&or.elements[0]), (2, true, false));
    assert_eq!(or.elements[1], answer);
    // A required call ignores the answer constraint, as Python does.
    let required = grammar(&tools, ToolChoice::required(), true, Some(&answer)).unwrap();
    assert_eq!(token_triggered(&required), (2, true, false));
}
