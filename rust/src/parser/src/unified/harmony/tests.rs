// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use expect_test::{Expect, expect};
use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks, decode_ids};
use vllm_tokenizer::{DecodedText, Tokenizer as _};

use super::{CALL, CHANNEL, CONSTRAIN, END, HarmonyUnifiedParser, MESSAGE, RETURN, START};
use crate::unified::{Phase, UnifiedParser, UnifiedParserEvent, UnifiedParserOutput};

fn tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_special_token(RETURN, 256)
        .with_special_token(CONSTRAIN, 257)
        .with_special_token(CHANNEL, 258)
        .with_special_token(START, 259)
        .with_special_token(END, 260)
        .with_special_token(MESSAGE, 261)
        .with_special_token(CALL, 262)
}

fn test_parser() -> HarmonyUnifiedParser {
    let mut parser = HarmonyUnifiedParser::new(&[], Arc::new(tokenizer())).unwrap();
    parser.initialize(&[]).unwrap();
    parser
}

/// What a request's response carries, merged over all events.
#[derive(Debug, Default, PartialEq, Eq)]
struct Parsed {
    reasoning: String,
    /// The visible text, one entry per text event with its phase.
    text: Vec<(Option<Phase>, String)>,
    /// `(index, name, arguments)` of each call.
    calls: Vec<(usize, String, String)>,
    reasoning_tokens: usize,
}

impl Parsed {
    fn of(output: &UnifiedParserOutput) -> Self {
        let mut parsed = Self::default();
        for event in &output.events {
            match event {
                UnifiedParserEvent::Text { text, phase } => {
                    parsed.text.push((*phase, text.text.clone()));
                }
                UnifiedParserEvent::Reasoning(piece) => {
                    parsed.reasoning.push_str(&piece.text);
                    parsed.reasoning_tokens += piece.attributions.len();
                }
                UnifiedParserEvent::ToolCallEnd { .. } => panic!("unexpected tool-call end"),
                UnifiedParserEvent::ToolCall(delta) => match &delta.name {
                    Some(name) => {
                        assert_eq!(delta.tool_index, parsed.calls.len());
                        parsed.calls.push((
                            delta.tool_index,
                            name.clone(),
                            delta.arguments.clone(),
                        ));
                    }
                    None => {
                        let call = parsed.calls.last_mut().expect("arguments after a call start");
                        assert_eq!(call.0, delta.tool_index);
                        call.2.push_str(&delta.arguments);
                    }
                },
            }
        }
        parsed
    }
}

/// Stream `pieces`, attributed as the detokenizer delivers the structural
/// encoding of their concatenation, each into its own output, then finish.
fn parse_pieces(
    parser: &mut HarmonyUnifiedParser,
    pieces: Vec<DecodedText>,
) -> UnifiedParserOutput {
    let mut output = UnifiedParserOutput::default();
    for piece in pieces {
        let mut piece_output = UnifiedParserOutput::default();
        parser.parse_into(piece, &mut piece_output).unwrap();
        output.append(piece_output);
    }
    output.append(parser.finish().unwrap());
    output
}

fn parse_chunks(chunks: &[&str]) -> Parsed {
    Parsed::of(&parse_pieces(
        &mut test_parser(),
        decode_chunks(&tokenizer(), chunks),
    ))
}

/// Parse `completion` in one chunk, check that every way of streaming it gives
/// the same result, and snapshot the result.
fn check(completion: &str, expected: Expect) {
    let parsed = parse_chunks(&[completion]);
    let tokens = tokenizer().encode(completion, false).unwrap();
    for size in [1, 2, 3] {
        // Token by token, as decoding delivers it.
        let pieces = tokens.chunks(size).map(|ids| decode_ids(&tokenizer(), ids)).collect();
        let streamed = Parsed::of(&parse_pieces(&mut test_parser(), pieces));
        assert_eq!(streamed, parsed, "streamed {size} tokens at a time");
    }
    for (index, _) in completion.char_indices().skip(1) {
        let (head, tail) = completion.split_at(index);
        assert_eq!(parse_chunks(&[head, tail]), parsed, "split at {index}");
    }
    expected.assert_debug_eq(&parsed);
}

fn message(header: &str, content: &str, end: &str) -> String {
    format!("{header}{MESSAGE}{content}{end}")
}

/// A message after the first: the model writes `<|start|>assistant`.
fn next(header: &str, content: &str, end: &str) -> String {
    format!("{START}assistant{}", message(header, content, end))
}

#[test]
fn harmony_create_requires_structural_tokens() {
    for missing in [START, MESSAGE, END, CALL, RETURN] {
        let tokenizer = [START, MESSAGE, END, CALL, RETURN]
            .into_iter()
            .filter(|token| *token != missing)
            .enumerate()
            .fold(TestTokenizer::new(), |tokenizer, (index, token)| {
                tokenizer.with_special_token(token, 256 + index as u32)
            });
        let error = HarmonyUnifiedParser::new(&[], Arc::new(tokenizer)).err().unwrap();
        assert_eq!(
            error.to_string(),
            format!("tokenizer is missing unified parser token `{missing}`")
        );
    }
}

#[test]
fn harmony_preserves_special_tokens() {
    assert!(test_parser().preserve_special_tokens());
}

#[test]
fn harmony_routes_analysis_and_final() {
    check(
        &[
            message("<|channel|>analysis", "Think.", END),
            next("<|channel|>final", "Hi!", RETURN),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "Think.",
                text: [
                    (
                        Some(
                            FinalAnswer,
                        ),
                        "Hi!",
                    ),
                ],
                calls: [],
                reasoning_tokens: 6,
            }
        "#]],
    );
}

#[test]
fn harmony_eos_ends_the_open_message() {
    // The detokenizer leaves out the stop token that ends generation.
    check(
        &message("<|channel|>final", "hello", ""),
        expect![[r#"
            Parsed {
                reasoning: "",
                text: [
                    (
                        Some(
                            FinalAnswer,
                        ),
                        "hello",
                    ),
                ],
                calls: [],
                reasoning_tokens: 0,
            }
        "#]],
    );
    check(
        &message("<|channel|>analysis", "think", ""),
        expect![[r#"
            Parsed {
                reasoning: "think",
                text: [],
                calls: [],
                reasoning_tokens: 5,
            }
        "#]],
    );
}

#[test]
fn harmony_commentary_preamble_is_visible_and_its_call_is_not() {
    check(
        &[
            message("<|channel|>commentary", "Let me check.", END),
            next(
                "<|channel|>commentary to=functions.get_weather <|constrain|>json",
                r#"{"city":"Paris"}"#,
                CALL,
            ),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "",
                text: [
                    (
                        Some(
                            Commentary,
                        ),
                        "Let me check.",
                    ),
                ],
                calls: [
                    (
                        0,
                        "get_weather",
                        "{\"city\":\"Paris\"}",
                    ),
                ],
                reasoning_tokens: 16,
            }
        "#]],
    );
}

#[test]
fn harmony_joins_consecutive_messages_with_newlines() {
    check(
        &[
            message("<|channel|>analysis", "first think", END),
            next("<|channel|>analysis", "second think", END),
            next("<|channel|>final", "first answer", END),
            // An empty message is not joined.
            next("<|channel|>final", "", END),
            next("<|channel|>final", "second answer", RETURN),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "first think\nsecond think",
                text: [
                    (
                        Some(
                            FinalAnswer,
                        ),
                        "first answer\nsecond answer",
                    ),
                ],
                calls: [],
                reasoning_tokens: 23,
            }
        "#]],
    );
}

#[test]
fn harmony_labels_visible_text_with_its_phase() {
    // Messages of one phase join until another phase or reasoning comes
    // between them.
    check(
        &[
            message("<|channel|>commentary", "One.", END),
            next("<|channel|>commentary", "Two.", END),
            next("<|channel|>analysis", "Think.", END),
            next("<|channel|>commentary", "Three.", END),
            next("<|channel|>final", "Done.", RETURN),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "Think.",
                text: [
                    (
                        Some(
                            Commentary,
                        ),
                        "One.\nTwo.",
                    ),
                    (
                        Some(
                            Commentary,
                        ),
                        "Three.",
                    ),
                    (
                        Some(
                            FinalAnswer,
                        ),
                        "Done.",
                    ),
                ],
                calls: [],
                reasoning_tokens: 6,
            }
        "#]],
    );
}

#[test]
fn harmony_counts_reasoning_tokens_like_python() {
    // Content of `analysis`, and of `commentary` with a recipient, counts; the
    // headers, markers, `final`, and a recipient-less preamble do not.
    check(
        &[
            message("<|channel|>analysis", "abc", END),
            next("<|channel|>commentary", "de", END),
            next("<|channel|>commentary to=functions.f json", "{}", CALL),
            next("<|channel|>analysis to=functions.g json", "{1}", CALL),
            next("<|channel|>final to=functions.h json", "{22}", CALL),
            next(
                "<|channel|>commentary to=browser.search json",
                "{333}",
                CALL,
            ),
            next("<|channel|>final", "fg", RETURN),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "abc",
                text: [
                    (
                        Some(
                            Commentary,
                        ),
                        "de",
                    ),
                    (
                        Some(
                            FinalAnswer,
                        ),
                        "fg",
                    ),
                ],
                calls: [
                    (
                        0,
                        "f",
                        "{}",
                    ),
                    (
                        1,
                        "g",
                        "{1}",
                    ),
                    (
                        2,
                        "h",
                        "{22}",
                    ),
                ],
                reasoning_tokens: 13,
            }
        "#]],
    );
}

#[test]
fn harmony_reasoning_tokens_of_a_call_follow_its_last_delta() {
    let output = parse_pieces(
        &mut test_parser(),
        decode_chunks(
            &tokenizer(),
            &[&message(
                "<|channel|>commentary to=functions.f json",
                "{}",
                CALL,
            )],
        ),
    );
    expect![[r#"
        [
            ToolCall(
                ToolCallDelta {
                    tool_index: 0,
                    name: Some(
                        "f",
                    ),
                    arguments: "",
                },
            ),
            ToolCall(
                ToolCallDelta {
                    tool_index: 0,
                    name: None,
                    arguments: "{}",
                },
            ),
            Reasoning(
                DecodedText {
                    text: "",
                    attributions: [
                        TokenAttribution {
                            token_id: 123,
                            position: 32,
                            anchor: ZeroWidth {
                                byte_offset: 0,
                            },
                        },
                        TokenAttribution {
                            token_id: 125,
                            position: 33,
                            anchor: ZeroWidth {
                                byte_offset: 0,
                            },
                        },
                    ],
                },
            ),
        ]
    "#]]
    .assert_debug_eq(&output.events);
}

#[test]
fn harmony_parses_both_header_orders_and_constrain_spellings() {
    for header in [
        "<|channel|>commentary to=functions.get_weather <|constrain|>json",
        "<|channel|>commentary to=functions.get_weather<|constrain|>json",
        "<|channel|>commentary to=functions.get_weather json",
        "<|channel|>commentary to=functions.get_weather",
        " to=functions.get_weather<|channel|>commentary json",
        " to=functions.get_weather<|channel|>commentary <|constrain|>json",
        " to=functions.get_weather<|channel|>commentary<|constrain|>json",
        "assistant to=functions.get_weather<|channel|>commentary json",
    ] {
        assert_eq!(
            parse_chunks(&[&message(header, "{}", CALL)]).calls,
            [(0, "get_weather".to_string(), "{}".to_string())],
            "{header:?}"
        );
    }
}

#[test]
fn harmony_streams_calls_on_every_channel() {
    check(
        &[
            message("<|channel|>analysis", "Need weather.", END),
            next(
                "<|channel|>analysis to=functions.get_weather <|constrain|>json",
                r#"{"city":"Paris"}"#,
                CALL,
            ),
            next(
                " to=functions.add<|channel|>commentary json",
                r#"{"x":1}"#,
                CALL,
            ),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "Need weather.",
                text: [],
                calls: [
                    (
                        0,
                        "get_weather",
                        "{\"city\":\"Paris\"}",
                    ),
                    (
                        1,
                        "add",
                        "{\"x\":1}",
                    ),
                ],
                reasoning_tokens: 36,
            }
        "#]],
    );
}

#[test]
fn harmony_routes_recipients_like_python() {
    let calls = |header: &str| {
        let parsed = parse_chunks(&[&message(header, "{}", CALL)]);
        (parsed.text, parsed.calls)
    };
    // A recipient outside `functions.` still names the function.
    assert_eq!(
        calls("<|channel|>commentary to=get_weather json"),
        (
            vec![],
            vec![(0, "get_weather".to_string(), "{}".to_string())]
        )
    );
    // Built-in tools, the assistant, and an empty function name are not calls.
    for header in [
        "<|channel|>commentary to=browser.search json",
        "<|channel|>commentary to=python",
        "<|channel|>commentary to=assistant",
        "<|channel|>commentary to=functions.",
        // A message without a channel is dropped.
        "",
    ] {
        assert_eq!(calls(header), (vec![], vec![]), "{header:?}");
    }
    // A lone content type is not a recipient: `final json` is an answer.
    for header in [
        "<|channel|>final json",
        "<|channel|>final <|constrain|>json",
    ] {
        let answer = vec![(Some(Phase::FinalAnswer), "{}".to_string())];
        assert_eq!(calls(header), (answer, vec![]), "{header:?}");
    }
}

#[test]
fn harmony_strips_repeated_channel_markers() {
    // The headers of oss-harmony's `parse_header_from_string` tests (fork
    // commit `5022f49`), which `StreamableParser` and Python also accept.
    check(
        &[
            message(
                "<|channel|>commentary to=functions.get_weather<|channel|>commentary <|constrain|>json",
                "{}",
                CALL,
            ),
            next(
                "<|channel|>commentary to=functions.get_weather<|channel|>analysis <|channel|>commentary <|channel|>final",
                "{}",
                CALL,
            ),
            next(
                "<|channel|>commentary to=foo<|channel|>analysis<|constrain|>json",
                "{}",
                CALL,
            ),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "",
                text: [],
                calls: [
                    (
                        0,
                        "get_weather",
                        "{}",
                    ),
                    (
                        1,
                        "get_weather",
                        "{}",
                    ),
                    (
                        2,
                        "foo",
                        "{}",
                    ),
                ],
                reasoning_tokens: 6,
            }
        "#]],
    );
}

#[test]
fn harmony_drops_a_header_cut_by_end() {
    // Malformed headers from SWE-bench Verified runs of gpt-oss-120b quoted in
    // oss-harmony commit `c16672a`: the first one verbatim, the others rebuilt
    // around the header remains its error log shows. Python drops the message
    // after each cut header as well.
    check(
        &[
            message("<|channel|>analysis", "Need echo.", END),
            format!(
                "{START}assistant<|channel|>commentary to=functions.echo<|constrain|>2.0? Actually we need to write content. Use echo.{END}"
            ),
            next(
                "<|channel|>commentary to=functions.echo<|constrain|>json",
                r#"{"content": "2.0000", "file_name": "result.txt"}"#,
                CALL,
            ),
            format!("{START}assistant<|channel|>commentary to=functions.bash as{END}"),
            next(
                "<|channel|>commentary to=functions.bash <|constrain|>json",
                r#"{"cmd": ["ls"]}"#,
                CALL,
            ),
            format!("{START}assistant<|channel|>commentary <|constrain|>control{END}"),
            next("<|channel|>final", "Done.", RETURN),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "Need echo.",
                text: [
                    (
                        Some(
                            FinalAnswer,
                        ),
                        "Done.",
                    ),
                ],
                calls: [
                    (
                        0,
                        "echo",
                        "{\"content\": \"2.0000\", \"file_name\": \"result.txt\"}",
                    ),
                    (
                        1,
                        "bash",
                        "{\"cmd\": [\"ls\"]}",
                    ),
                ],
                reasoning_tokens: 73,
            }
        "#]],
    );
}

#[test]
fn harmony_drops_a_repeated_recipient() {
    // The recipient in both header orders, as the 24 `unexpected tokens
    // remaining in message header: Some("to=functions.bash")` errors quoted in
    // oss-harmony commit `c16672a` show. Python drops the message.
    check(
        &message(
            " to=functions.bash<|channel|>commentary to=functions.bash <|constrain|>json",
            r#"{"cmd": ["ls"]}"#,
            CALL,
        ),
        expect![[r#"
            Parsed {
                reasoning: "",
                text: [],
                calls: [
                    (
                        0,
                        "bash",
                        "{\"cmd\": [\"ls\"]}",
                    ),
                ],
                reasoning_tokens: 15,
            }
        "#]],
    );
}

#[test]
fn harmony_recovers_no_broader_header_shapes() {
    // Each of these stays malformed or unrecovered, as in Python.
    check(
        &[
            // Two different recipients.
            message(
                "<|channel|>commentary to=functions.a to=functions.b json",
                "{}",
                CALL,
            ),
            // A repeated recipient without `to=`.
            next("<|channel|>commentary functions.c functions.c json", "{}", CALL),
            // `<|start|>` inside a header is header text: the content type
            // swallows the next header, and the call goes to `d`.
            next(
                &format!("<|channel|>commentary to=functions.d <|constrain|>x{START}assistant<|channel|>final"),
                "{}",
                CALL,
            ),
            // So is a stop token, which ends generation in practice.
            next(
                &format!("<|channel|>commentary to=functions.e x{CALL}<|channel|>final"),
                "{}",
                CALL,
            ),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "",
                text: [],
                calls: [
                    (
                        0,
                        "d",
                        "{}",
                    ),
                    (
                        1,
                        "e",
                        "{}",
                    ),
                ],
                reasoning_tokens: 4,
            }
        "#]],
    );
}

#[test]
fn harmony_drops_unparsable_and_foreign_messages() {
    check(
        &[
            // Left-over header parts.
            message(
                "<|channel|>commentary to=functions.a to=functions.b json",
                "{}",
                CALL,
            ),
            // A channel marker without a channel.
            next("<|channel|> to=functions.c", "{}", CALL),
            // A role other than the assistant.
            format!("{START}user{}", message("<|channel|>final", "hi", END)),
            format!(
                "{START}functions.d to=assistant{}",
                message("<|channel|>commentary", "{}", END)
            ),
            // A role-less header after `<|start|>`.
            format!("{START}{}", message("final", "x", END)),
            next("<|channel|>final", "kept", RETURN),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "",
                text: [
                    (
                        Some(
                            FinalAnswer,
                        ),
                        "kept",
                    ),
                ],
                calls: [],
                reasoning_tokens: 0,
            }
        "#]],
    );
}

#[test]
fn harmony_drops_text_between_messages() {
    check(
        &[
            message("<|channel|>analysis", "a", END),
            "\nnoise".to_string(),
            next("<|channel|>final", "b", RETURN),
            "trailing".to_string(),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "a",
                text: [
                    (
                        Some(
                            FinalAnswer,
                        ),
                        "b",
                    ),
                ],
                calls: [],
                reasoning_tokens: 1,
            }
        "#]],
    );
}

#[test]
fn harmony_recovers_an_open_header_as_text() {
    // Output that never wrote `<|message|>`, like Python's raw recovery.
    check(
        "Hello, plain text.",
        expect![[r#"
            Parsed {
                reasoning: "",
                text: [
                    (
                        None,
                        "Hello, plain text.",
                    ),
                ],
                calls: [],
                reasoning_tokens: 0,
            }
        "#]],
    );
}

#[test]
fn harmony_drops_a_truncated_later_header() {
    check(
        &[
            message("<|channel|>analysis", "a", END),
            format!("{START}assistant<|channel|>comment"),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "a",
                text: [],
                calls: [],
                reasoning_tokens: 1,
            }
        "#]],
    );
}

#[test]
fn harmony_ends_a_truncated_call_at_eos() {
    check(
        &message("<|channel|>commentary to=functions.f json", r#"{"a":"#, ""),
        expect![[r#"
            Parsed {
                reasoning: "",
                text: [],
                calls: [
                    (
                        0,
                        "f",
                        "{\"a\":",
                    ),
                ],
                reasoning_tokens: 5,
            }
        "#]],
    );
}

#[test]
fn harmony_markers_spelled_by_ordinary_tokens_are_content() {
    let tokenizer = tokenizer();
    let mut ids = tokenizer.encode("<|channel|>analysis<|message|>", false).unwrap();
    ids.extend(tokenizer.encode_ordinary("a<|end|><|start|>b").unwrap());
    ids.extend(tokenizer.encode("<|end|>", false).unwrap());
    let parsed = Parsed::of(&parse_pieces(
        &mut test_parser(),
        vec![decode_ids(&tokenizer, &ids)],
    ));
    assert_eq!(parsed.reasoning, "a<|end|><|start|>b");
}

#[test]
fn harmony_reads_the_prompt_suffix() {
    let parse = |prompt: &str, completion: &str| {
        let mut parser = HarmonyUnifiedParser::new(&[], Arc::new(tokenizer())).unwrap();
        parser.initialize(&tokenizer().encode(prompt, false).unwrap()).unwrap();
        Parsed::of(&parse_pieces(
            &mut parser,
            decode_chunks(&tokenizer(), &[completion]),
        ))
    };
    // With `add_generation_prompt: false` the prompt ends after a message, and
    // the model writes its own `<|start|>assistant`.
    let history = "<|start|>user<|message|>hi<|end|>";
    expect![[r#"
        [
            Parsed {
                reasoning: "t",
                text: [],
                calls: [
                    (
                        0,
                        "f",
                        "{}",
                    ),
                ],
                reasoning_tokens: 3,
            },
            Parsed {
                reasoning: "",
                text: [
                    (
                        Some(
                            FinalAnswer,
                        ),
                        "a",
                    ),
                ],
                calls: [],
                reasoning_tokens: 0,
            },
        ]
    "#]]
    .assert_debug_eq(&[
        parse(
            history,
            "<|start|>assistant<|channel|>analysis<|message|>t<|end|>\
             <|start|>assistant<|channel|>commentary to=functions.f json<|message|>{}<|call|>",
        ),
        // The generation prompt opens the first header.
        parse(
            &format!("{history}<|start|>assistant"),
            "<|channel|>final<|message|>a<|return|>",
        ),
    ]);
}

#[test]
fn harmony_reads_a_standalone_recipient() {
    // As in Python, a lone part after the channel is a recipient, except the
    // `json` content type of a `final` answer.
    check(
        &[
            message("<|channel|>commentary functions.f", "{}", CALL),
            next("<|channel|>final json", "{}", RETURN),
        ]
        .concat(),
        expect![[r#"
            Parsed {
                reasoning: "",
                text: [
                    (
                        Some(
                            FinalAnswer,
                        ),
                        "{}",
                    ),
                ],
                calls: [
                    (
                        0,
                        "f",
                        "{}",
                    ),
                ],
                reasoning_tokens: 2,
            }
        "#]],
    );
}

#[test]
fn harmony_initialize_resets_the_turn() {
    let mut parser = test_parser();
    let first = parse_pieces(
        &mut parser,
        decode_chunks(&tokenizer(), &[&message("<|channel|>final", "a", END)]),
    );
    assert_eq!(
        Parsed::of(&first).text,
        [(Some(Phase::FinalAnswer), "a".to_string())]
    );

    parser.initialize(&[]).unwrap();
    let second = parse_pieces(
        &mut parser,
        decode_chunks(
            &tokenizer(),
            &[&message("<|channel|>commentary to=functions.f", "{}", CALL)],
        ),
    );
    // No separator, and call indices restart.
    assert_eq!(
        Parsed::of(&second).calls,
        [(0, "f".to_string(), "{}".to_string())]
    );
}
