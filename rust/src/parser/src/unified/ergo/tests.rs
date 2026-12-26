// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use expect_test::{Expect, expect};
use serde_json::{Value, json};
use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks, decode_ids};
use vllm_tokenizer::{DecodedText, TokenAnchor, Tokenizer as _};
use xgrammar_structural_tag::ToolChoice;
use xgrammar_structural_tag::format::Format;
use xgrammar_structural_tag::tool::AllowedToolsMode;

use super::{
    EOS, ErgoUnifiedParser, FUNCTION_END, FUNCTION_START, INTERACTION_END, INTERACTION_START,
    REASONING_END, REASONING_START,
};
use crate::output_grammar::test_utils::outline;
use crate::output_grammar::{GrammarCoverage, OutputGrammarContext, ToolStrictLevel};
use crate::tool::{Tool, ToolParserError};
use crate::unified::{UnifiedParser, UnifiedParserError, UnifiedParserEvent, UnifiedParserOutput};

/// The framing tokens, in the order of their test IDs from 256, which grammar
/// outlines show: `<ctrl0>` = 256 through `<ctrl4>` = 260.
const FRAMING: [&str; 7] = [
    INTERACTION_START,
    REASONING_START,
    REASONING_END,
    FUNCTION_START,
    FUNCTION_END,
    INTERACTION_END,
    EOS,
];

const HEADER: &str = "User<ctrl0>hi<ctrl100>\nAssistant<ctrl0>";

/// The framing tokens, plus an unused special token and a regular added
/// token, as the real tokenizer has (`<ctrl5>`, HTML tags).
fn tokenizer() -> TestTokenizer {
    FRAMING
        .into_iter()
        .zip(256..)
        .fold(TestTokenizer::new(), |tokenizer, (token, id)| {
            tokenizer.with_special_token(token, id)
        })
        .with_special_token("<ctrl5>", 263)
        .with_regular_token("<br>", 264)
}

/// Token IDs of `text`, with framing spellings as their special tokens.
fn structural(text: &str) -> Vec<u32> {
    tokenizer().encode(text, false).unwrap()
}

/// Token IDs of `text` spelled with ordinary tokens only.
fn ordinary(text: &str) -> Vec<u32> {
    tokenizer().encode_ordinary(text).unwrap()
}

/// A parser initialized from `prompt` token IDs.
fn parser(prompt: &[u32]) -> ErgoUnifiedParser {
    let mut parser = ErgoUnifiedParser::new(&[], Arc::new(tokenizer())).unwrap();
    parser.initialize(prompt).unwrap();
    parser
}

/// A parser after the default (thinking) generation prompt.
fn thinking() -> ErgoUnifiedParser {
    parser(&structural(&format!("{HEADER}<ctrl1>")))
}

/// A parser after the thinking-off generation prompt.
fn not_thinking() -> ErgoUnifiedParser {
    parser(&structural(&format!("{HEADER}<ctrl1><ctrl2>")))
}

/// `text` as one delta, with framing spellings as their special tokens.
fn whole(text: &str) -> Vec<DecodedText> {
    vec![decode_ids(&tokenizer(), &structural(text))]
}

/// Generated token `ids` as the detokenizer delivers them, `step` tokens per
/// delta.
fn token_deltas(ids: &[u32], step: usize) -> Vec<DecodedText> {
    let mut rest = decode_ids(&tokenizer(), ids);
    let starts = rest
        .attributions
        .iter()
        .map(|attribution| match attribution.anchor {
            TokenAnchor::Visible { byte_offset } | TokenAnchor::ZeroWidth { byte_offset } => {
                byte_offset as usize
            }
        })
        .collect::<Vec<_>>();
    let mut deltas = Vec::new();
    let mut consumed = 0;
    for start in starts.into_iter().step_by(step).skip(1) {
        deltas.push(rest.drain_prefix(start - consumed));
        consumed = start;
    }
    deltas.push(rest);
    deltas
}

/// Feed `deltas`, then finish, as the output processor does; the output
/// keeps the events committed before an error.
fn run(
    parser: &mut ErgoUnifiedParser,
    deltas: Vec<DecodedText>,
) -> (UnifiedParserOutput, super::Result<()>) {
    let mut output = UnifiedParserOutput::default();
    for delta in deltas {
        if let Err(error) = parser.parse_into(delta, &mut output) {
            return (output, Err(error));
        }
    }
    match parser.finish() {
        Ok(rest) => {
            output.append(rest);
            (output, Ok(()))
        }
        Err(error) => (output, Err(error)),
    }
}

/// Parse `deltas` to completion and render the events, each call merged.
fn parse(parser: &mut ErgoUnifiedParser, deltas: Vec<DecodedText>) -> String {
    let (output, result) = run(parser, deltas);
    result.unwrap();
    render(&merged(&output))
}

/// One line per event. A call delta shows its index, then its name and
/// arguments text when it carries them.
fn render(output: &UnifiedParserOutput) -> String {
    output
        .events
        .iter()
        .map(|event| match event {
            UnifiedParserEvent::Reasoning(reasoning) => format!("reasoning {:?}\n", reasoning.text),
            UnifiedParserEvent::Text { text: piece, .. } => format!("text {:?}\n", piece.text),
            UnifiedParserEvent::ToolCallEnd { tool_index, .. } => format!("end[{tool_index}]\n"),
            UnifiedParserEvent::ToolCall(call) => {
                let mut line = format!("call[{}]", call.tool_index);
                if let Some(name) = &call.name {
                    line.push_str(&format!(" name {name:?}"));
                }
                if !call.arguments.is_empty() {
                    line.push_str(&format!(" arguments {:?}", call.arguments));
                }
                line + "\n"
            }
        })
        .collect()
}

/// `output` with each call's deltas merged, so outputs streamed in different
/// deltas compare equal.
fn merged(output: &UnifiedParserOutput) -> UnifiedParserOutput {
    let mut merged = UnifiedParserOutput::default();
    for event in &output.events {
        match (merged.events.last_mut(), event) {
            (Some(UnifiedParserEvent::ToolCall(last)), UnifiedParserEvent::ToolCall(call))
                if last.tool_index == call.tool_index && call.name.is_none() =>
            {
                last.arguments.push_str(&call.arguments);
            }
            _ => merged.append(UnifiedParserOutput {
                events: vec![event.clone()],
            }),
        }
    }
    merged
}

/// A thinking turn with text before, between, and after two calls, with
/// multi-byte text in reasoning, content, and arguments.
const TURN: &str = concat!(
    "Paris, café?<ctrl2>Let me check.",
    r#"<ctrl3>{"name":"get_weather","arguments":{"city":"東京","days":[1,2.50],"opts":{"unit":"c"}}}<ctrl4>"#,
    " and ",
    r#"<ctrl3>{"name":"now","arguments":{}}<ctrl4>"#,
    " done.<ctrl100>",
);

#[test]
fn ergo_parses_reasoning_text_and_calls() {
    expect![[r#"
        reasoning "Paris, café?"
        text "Let me check."
        call[0] name "get_weather" arguments "{\"city\":\"東京\",\"days\":[1,2.50],\"opts\":{\"unit\":\"c\"}}"
        text " and "
        call[1] name "now" arguments "{}"
        text " done."
    "#]]
    .assert_eq(&parse(&mut thinking(), whole(TURN)));
}

#[test]
fn ergo_prompt_tail_sets_the_initial_channel() {
    let cases = [
        ("thinking", structural(&format!("{HEADER}<ctrl1>"))),
        (
            "thinking off",
            structural(&format!("{HEADER}<ctrl1><ctrl2>")),
        ),
        (
            "continued text",
            structural(&format!("{HEADER}<ctrl1>r<ctrl2>the quick")),
        ),
        (
            "continued after a call",
            structural(&format!(
                r#"{HEADER}<ctrl1>r<ctrl2><ctrl3>{{"name":"f","arguments":{{}}}}<ctrl4>"#
            )),
        ),
        ("no generation prompt", structural("User<ctrl0>hi<ctrl100>")),
        (
            "continued text spelling <ctrl1>",
            [
                structural(&format!("{HEADER}<ctrl1>r<ctrl2>")),
                ordinary("<ctrl1>"),
            ]
            .concat(),
        ),
    ];
    let rendered = cases
        .into_iter()
        .map(|(name, prompt)| {
            format!(
                "{name}:\n{}",
                parse(&mut parser(&prompt), whole("a<ctrl2>b"))
            )
        })
        .collect::<String>();
    expect![[r#"
        thinking:
        reasoning "a"
        text "b"
        thinking off:
        text "ab"
        continued text:
        text "ab"
        continued after a call:
        text "ab"
        no generation prompt:
        text "ab"
        continued text spelling <ctrl1>:
        text "ab"
    "#]]
    .assert_eq(&rendered);
}

#[test]
fn ergo_streams_the_name_before_the_arguments() {
    let mut parser = not_thinking();
    let mut output = UnifiedParserOutput::default();
    let mut streamed = String::new();
    let mut streamed_at_name = None;
    let ids = structural(r#"<ctrl3>{"name":"f","arguments":{"x":"ab"}}<ctrl4>"#);
    for delta in token_deltas(&ids, 1) {
        streamed.push_str(&delta.text);
        parser.parse_into(delta, &mut output).unwrap();
        if streamed_at_name.is_none() && !output.events.is_empty() {
            streamed_at_name = Some(streamed.clone());
        }
    }
    output.append(parser.finish().unwrap());

    // The name is out once its string closes, before the `arguments` key.
    assert_eq!(streamed_at_name.as_deref(), Some(r#"<ctrl3>{"name":"f""#));
    expect![[r#"
        call[0] name "f" arguments "{\"x\":\"ab\"}"
    "#]]
    .assert_eq(&render(&merged(&output)));
}

#[test]
fn ergo_token_steps_parse_like_one_delta() {
    let expected = merged(&run(&mut thinking(), whole(TURN)).0);
    for step in [1, 2, 3, 5] {
        let (output, result) = run(&mut thinking(), token_deltas(&structural(TURN), step));
        result.unwrap();
        assert_eq!(merged(&output), expected, "{step} tokens per delta");
    }
}

#[test]
fn ergo_split_markers_parse_like_one_delta() {
    let expected = merged(&run(&mut thinking(), whole(TURN)).0);
    for (split, _) in TURN.char_indices().skip(1) {
        let chunks = [&TURN[..split], &TURN[split..]];
        let (output, result) = run(&mut thinking(), decode_chunks(&tokenizer(), &chunks));
        result.unwrap();
        assert_eq!(merged(&output), expected, "split at {chunks:?}");
    }
}

#[test]
fn ergo_ordinary_marker_spellings_are_text() {
    let ids = [
        structural("a"),
        ordinary("<ctrl2>"),
        structural("b<ctrl2>c"),
        ordinary("<ctrl3>"),
        structural("d"),
        ordinary("<ctrl100>"),
        structural(r#"<ctrl3>{"name":"f","arguments":{"s":""#),
        ordinary("<ctrl4>"),
        structural(r#""}}<ctrl4>e"#),
    ]
    .concat();
    expect![[r#"
        reasoning "a<ctrl2>b"
        text "c<ctrl3>d<ctrl100>"
        call[0] name "f" arguments "{\"s\":\"<ctrl4>\"}"
        text "e"
    "#]]
    .assert_eq(&parse(&mut thinking(), token_deltas(&ids, 1)));
}

#[test]
fn ergo_unexpected_framing_tokens_stay_channel_text() {
    expect![[r#"
        reasoning "a<ctrl0><ctrl1><ctrl3>x<ctrl4>b"
        text "c<ctrl0><ctrl4>d"
    "#]]
    .assert_eq(&parse(
        &mut thinking(),
        whole("a<ctrl0><ctrl1><ctrl3>x<ctrl4>b<ctrl2>c<ctrl0><ctrl4>d"),
    ));
}

#[test]
fn ergo_reasoning_end_in_content_is_dropped() {
    let ids = [
        structural("a<ctrl2>b<ctrl2>c"),
        ordinary("<ctrl2>"),
        structural("d"),
    ]
    .concat();
    expect![[r#"
        reasoning "a"
        text "bc<ctrl2>d"
    "#]]
    .assert_eq(&parse(&mut thinking(), token_deltas(&ids, 1)));
}

#[test]
fn ergo_reasoning_start_in_content_reopens_reasoning() {
    const OUTPUT: &str = "a<ctrl1>b<ctrl2>c";
    let streams = [
        whole(OUTPUT),
        // `<ctrl1>` in its own delta, and split across two.
        decode_chunks(&tokenizer(), &["a", "<ctrl1>", "b<ctrl2>c"]),
        decode_chunks(&tokenizer(), &["a<ctrl", "1>b<ctrl2>c"]),
        token_deltas(&structural(OUTPUT), 1),
    ];
    for deltas in streams {
        expect![[r#"
            text "a"
            reasoning "b"
            text "c"
        "#]]
        .assert_eq(&parse(&mut not_thinking(), deltas));
    }

    let ids = [
        structural("a"),
        ordinary("<ctrl1>"),
        structural("b<ctrl2>c"),
    ]
    .concat();
    expect![[r#"
        text "a<ctrl1>bc"
    "#]]
    .assert_eq(&parse(&mut not_thinking(), token_deltas(&ids, 1)));
}

#[test]
fn ergo_turn_end_drops_later_output() {
    let cases = [
        (thinking(), "a<ctrl100>b<ctrl2>c"),
        (thinking(), "a<eos>b"),
        (not_thinking(), "a<eos>b<ctrl3>"),
        (
            not_thinking(),
            r#"<ctrl3>{"name":"f","arguments":{}}<ctrl4><ctrl100>
User<ctrl0>x"#,
        ),
    ];
    let rendered = cases
        .into_iter()
        .map(|(mut parser, output)| format!("{output:?}:\n{}", parse(&mut parser, whole(output))))
        .collect::<String>();
    expect![[r#"
        "a<ctrl100>b<ctrl2>c":
        reasoning "a"
        "a<eos>b":
        reasoning "a"
        "a<eos>b<ctrl3>":
        text "a"
        "<ctrl3>{\"name\":\"f\",\"arguments\":{}}<ctrl4><ctrl100>\nUser<ctrl0>x":
        call[0] name "f" arguments "{}"
    "#]]
    .assert_eq(&rendered);
}

/// Each malformed call fails parsing, keeping the events before it; the output
/// processor then streams the rest as text.
#[test]
fn ergo_malformed_calls_fail_parsing() {
    let cases = [
        ("empty call", structural("a<ctrl3><ctrl4>")),
        ("not an object", structural(r#"<ctrl3>["f"]<ctrl4>"#)),
        (
            "arguments before name",
            structural(r#"<ctrl3>{"arguments":{},"name":"f"}<ctrl4>"#),
        ),
        (
            "string arguments",
            structural(r#"<ctrl3>{"name":"f","arguments":"{}"}<ctrl4>"#),
        ),
        (
            "extra member",
            structural(r#"<ctrl3>{"name":"f","arguments":{},"id":"1"}<ctrl4>"#),
        ),
        (
            "turn end before the close",
            structural(r#"<ctrl3>{"name":"f","arguments":{}}<ctrl100>"#),
        ),
        (
            "close before the call JSON ends",
            structural(r#"<ctrl3>{"name":"f","arguments":{}<ctrl4>"#),
        ),
        (
            "close inside the arguments",
            structural(r#"<ctrl3>{"name":"f","arguments":{"x":"a<ctrl4>"}}<ctrl4>"#),
        ),
        (
            "close inside the name",
            structural(r#"<ctrl3>{"name":"f<ctrl4>"#),
        ),
        (
            "ordinary close spelling",
            [
                structural(r#"<ctrl3>{"name":"f","arguments":{}}"#),
                ordinary("<ctrl4>"),
            ]
            .concat(),
        ),
    ];
    let rendered = cases
        .into_iter()
        .map(|(name, ids)| {
            let (output, result) = run(&mut not_thinking(), token_deltas(&ids, 1));
            let error = result.unwrap_err();
            assert!(
                matches!(
                    error,
                    UnifiedParserError::Tool(ToolParserError::ParsingFailed { .. })
                ),
                "{name}: {error:?}"
            );
            format!("{name}:\n{}", render(&merged(&output)))
        })
        .collect::<String>();
    expect![[r#"
        empty call:
        text "a"
        not an object:
        arguments before name:
        string arguments:
        call[0] name "f"
        extra member:
        call[0] name "f" arguments "{}"
        turn end before the close:
        call[0] name "f" arguments "{}"
        close before the call JSON ends:
        call[0] name "f" arguments "{}"
        close inside the arguments:
        call[0] name "f" arguments "{\"x\":\"a"
        close inside the name:
        ordinary close spelling:
        call[0] name "f" arguments "{}"
    "#]]
    .assert_eq(&rendered);
}

#[test]
fn ergo_output_ending_inside_a_call_is_an_incomplete_call() {
    let cases = [
        "<ctrl3>",
        r#"<ctrl3>{"na"#,
        r#"<ctrl3>{"name":"f","#,
        r#"<ctrl3>{"name":"f","arguments":{"x":"#,
        r#"<ctrl3>{"name":"f","arguments":{}}"#,
    ];
    let rendered = cases
        .into_iter()
        .map(|output| {
            let (output_events, result) =
                run(&mut not_thinking(), token_deltas(&structural(output), 1));
            assert!(result.unwrap_err().is_incomplete_tool_call(), "{output}");
            format!("{output:?}:\n{}", render(&merged(&output_events)))
        })
        .collect::<String>();
    expect![[r#"
        "<ctrl3>":
        "<ctrl3>{\"na":
        "<ctrl3>{\"name\":\"f\",":
        call[0] name "f"
        "<ctrl3>{\"name\":\"f\",\"arguments\":{\"x\":":
        call[0] name "f" arguments "{\"x\":"
        "<ctrl3>{\"name\":\"f\",\"arguments\":{}}":
        call[0] name "f" arguments "{}"
    "#]]
    .assert_eq(&rendered);
}

#[test]
fn ergo_finish_flushes_unclosed_reasoning_and_text() {
    expect![[r#"
        reasoning "still thinking"
    "#]]
    .assert_eq(&parse(&mut thinking(), whole("still thinking")));
    expect![[r#"
        text "no close"
    "#]]
    .assert_eq(&parse(&mut not_thinking(), whole("no close")));
}

#[test]
fn ergo_reset_returns_uncommitted_text_and_restarts_calls() {
    let mut parser = not_thinking();
    let mut output = UnifiedParserOutput::default();
    for delta in whole(r#"a<ctrl3>{"na"#) {
        parser.parse_into(delta, &mut output).unwrap();
    }
    assert_eq!(parser.reset().text, r#"{"na"#);

    expect![[r#"
        call[0] name "g" arguments "{}"
    "#]]
    .assert_eq(&parse(
        &mut parser,
        whole(r#"<ctrl3>{"name":"g","arguments":{}}<ctrl4>"#),
    ));
}

#[test]
fn ergo_create_requires_every_framing_token() {
    for missing in FRAMING {
        let tokenizer = FRAMING
            .into_iter()
            .zip(256..)
            .filter(|(token, _)| *token != missing)
            .fold(TestTokenizer::new(), |tokenizer, (token, id)| {
                tokenizer.with_special_token(token, id)
            });
        let error = ErgoUnifiedParser::new(&[], Arc::new(tokenizer)).err().unwrap();
        assert!(
            matches!(&error, UnifiedParserError::MissingToken { token } if token == missing),
            "{error:?}"
        );
    }
}

fn tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "get_weather".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"],
            }),
            strict: None,
            defer_loading: None,
        },
        Tool {
            name: "now".to_string(),
            description: None,
            parameters: Value::Null,
            strict: None,
            defer_loading: None,
        },
    ]
}

/// Build the grammar of `parser` for `tools` and render its outline, or
/// `none`.
fn check_grammar(
    parser: &ErgoUnifiedParser,
    tools: &[Tool],
    tool_choice: ToolChoice,
    tool_strict_level: ToolStrictLevel,
    parallel_tool_calls: bool,
    answer: Option<&Format>,
    expected: Expect,
) {
    let grammar = parser
        .build_output_grammar(&OutputGrammarContext {
            tools,
            tool_choice: &tool_choice,
            tool_strict_level,
            parallel_tool_calls,
            answer,
            commentary: None,
        })
        .unwrap();
    let rendered = match grammar {
        Some(grammar) => {
            assert_eq!(grammar.coverage, GrammarCoverage::FromTokenZero);
            outline(&grammar.format)
        }
        None => "none\n".to_string(),
    };
    expected.assert_eq(&rendered);
}

#[test]
fn ergo_grammar_follows_tool_choice() {
    use ToolStrictLevel::{Auto, Function, Parameter};

    // `auto` with non-strict tools constrains nothing.
    check_grammar(
        &thinking(),
        &tools(),
        ToolChoice::auto(),
        Auto,
        true,
        None,
        expect![[r#"
            none
        "#]],
    );
    check_grammar(
        &thinking(),
        &tools(),
        ToolChoice::auto(),
        Function,
        true,
        None,
        expect![[r#"
            sequence
              tag `` tokens excluding [256, 257, 259, 260, 263] token 258
              token_triggered_tags [259] excluding [256, 257, 260, 263]
                tag token 259 .. token 260
                  sequence
                    `{"name":"get_weather","arguments":`
                    json({ ... })
                    `}`
                tag token 259 .. token 260
                  sequence
                    `{"name":"now","arguments":`
                    json({ ... })
                    `}`
        "#]],
    );
    check_grammar(
        &thinking(),
        &tools(),
        ToolChoice::required(),
        Parameter,
        true,
        None,
        expect![[r#"
            sequence
              tag `` tokens excluding [256, 257, 259, 260, 263] token 258
              tags_with_separator `` at_least_one
                tag token 259 .. token 260
                  sequence
                    `{"name":"get_weather","arguments":`
                    json({ city: string })
                    `}`
                tag token 259 .. token 260
                  sequence
                    `{"name":"now","arguments":`
                    json({})
                    `}`
        "#]],
    );
    check_grammar(
        &thinking(),
        &tools(),
        ToolChoice::function("now"),
        Auto,
        true,
        None,
        expect![[r#"
            sequence
              tag `` tokens excluding [256, 257, 259, 260, 263] token 258
              tags_with_separator `` at_least_one stop_after_first
                tag token 259 .. token 260
                  sequence
                    `{"name":"now","arguments":`
                    json({ ... })
                    `}`
        "#]],
    );
    // Thinking off: no reasoning block, and one call at most.
    check_grammar(
        &not_thinking(),
        &tools(),
        ToolChoice::auto(),
        Function,
        false,
        None,
        expect![[r#"
            token_triggered_tags [259] excluding [256, 257, 260, 263] stop_after_first
              tag token 259 .. token 260
                sequence
                  `{"name":"get_weather","arguments":`
                  json({ ... })
                  `}`
              tag token 259 .. token 260
                sequence
                  `{"name":"now","arguments":`
                  json({ ... })
                  `}`
        "#]],
    );
    // A strict schema without a root `type` still takes an object, as rendered.
    check_grammar(
        &not_thinking(),
        &[Tool {
            name: "open".to_string(),
            description: None,
            parameters: json!({ "description": "Open parameters" }),
            strict: Some(true),
            defer_loading: None,
        }],
        ToolChoice::required(),
        Auto,
        true,
        None,
        expect![[r#"
            tags_with_separator `` at_least_one
              tag token 259 .. token 260
                sequence
                  `{"name":"open","arguments":`
                  json(object)
                  `}`
        "#]],
    );
    // An allowed-tools choice that leaves no tool to call.
    check_grammar(
        &not_thinking(),
        &tools(),
        ToolChoice::allowed_tools(AllowedToolsMode::Auto, vec![]),
        Auto,
        true,
        None,
        expect![[r#"
            tokens excluding [256, 257, 259, 260, 263]
        "#]],
    );
}

#[test]
fn ergo_grammar_holds_the_answer_constraint() {
    use ToolStrictLevel::Auto;

    let answer = Format::json_schema(json!({ "type": "object" }));
    let answer = Some(&answer);
    // Without tools to call, the answer is the whole visible output.
    check_grammar(
        &thinking(),
        &[],
        ToolChoice::auto(),
        Auto,
        true,
        answer,
        expect![[r#"
            sequence
              tag `` tokens excluding [256, 257, 259, 260, 263] token 258
              json(object)
        "#]],
    );
    check_grammar(
        &not_thinking(),
        &tools(),
        ToolChoice::none(),
        Auto,
        true,
        answer,
        expect![[r#"
            json(object)
        "#]],
    );
    check_grammar(
        &not_thinking(),
        &tools(),
        ToolChoice::none(),
        Auto,
        true,
        None,
        expect![[r#"
            none
        "#]],
    );
    // With tools, the answer replaces the free text around calls.
    check_grammar(
        &not_thinking(),
        &tools(),
        ToolChoice::auto(),
        Auto,
        true,
        answer,
        expect![[r#"
            or
              json(object)
              tags_with_separator `` at_least_one
                tag token 259 .. token 260
                  sequence
                    `{"name":"get_weather","arguments":`
                    json({ ... })
                    `}`
                tag token 259 .. token 260
                  sequence
                    `{"name":"now","arguments":`
                    json({ ... })
                    `}`
        "#]],
    );
    check_grammar(
        &not_thinking(),
        &tools(),
        ToolChoice::required(),
        Auto,
        false,
        answer,
        expect![[r#"
            tags_with_separator `` at_least_one stop_after_first
              tag token 259 .. token 260
                sequence
                  `{"name":"get_weather","arguments":`
                  json({ ... })
                  `}`
              tag token 259 .. token 260
                sequence
                  `{"name":"now","arguments":`
                  json({ ... })
                  `}`
        "#]],
    );
}
