// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use vllm_tokenizer::test_utils::{TestTokenizer, decode_chunks, decode_ids};
use vllm_tokenizer::{DecodedText, TokenAnchor, TokenAttribution, Tokenizer as _};
use xgrammar_structural_tag::ToolChoice;
use xgrammar_structural_tag::format::{Format, TokenValue};

use super::{
    CohereCmdReasoningParser, DeepSeekR1ReasoningParser, DeepSeekV3ReasoningParser,
    DeepSeekV4ReasoningParser, DelimitedReasoningParser, DelimitedReasoningParserBuilder,
    Glm45ReasoningParser, Glm47ReasoningParser, KimiK2ReasoningParser, KimiReasoningParser,
    MiniMaxM2ReasoningParser, MiniMaxM3ReasoningParser, Qwen3ReasoningParser, ReasoningDelta,
    ReasoningParser, ReasoningParserContext, Result, SeedOssReasoningParser,
    Step3p5ReasoningParser,
};
use crate::output_grammar::OutputGrammarContext;

pub(crate) const THINK_START_ID: u32 = 256;
pub(crate) const THINK_END_ID: u32 = 257;
pub(crate) const START_THINKING_ID: u32 = 258;
pub(crate) const END_THINKING_ID: u32 = 259;
pub(crate) const MINIMAX_THINK_START_ID: u32 = 260;
pub(crate) const MINIMAX_THINK_END_ID: u32 = 261;
pub(crate) const SPECIAL_BOUNDARY_ID: u32 = 262;
pub(crate) const MM_THINK_START_ID: u32 = 263;
pub(crate) const MM_THINK_END_ID: u32 = 264;
pub(crate) const SEED_THINK_START_ID: u32 = 265;
pub(crate) const SEED_THINK_END_ID: u32 = 266;
pub(crate) const MISTRAL_THINK_START_ID: u32 = 267;
pub(crate) const MISTRAL_THINK_END_ID: u32 = 268;
pub(crate) const TOOL_CALL_ID: u32 = 269;
pub(crate) const MINIMAX_TOOL_CALL_ID: u32 = 270;
pub(crate) const DSML_ID: u32 = 271;
pub(crate) const TOOL_CALLS_SECTION_BEGIN_ID: u32 = 272;

pub(crate) fn fake_tokenizer() -> TestTokenizer {
    TestTokenizer::new()
        .with_regular_token("<think>", THINK_START_ID)
        .with_regular_token("</think>", THINK_END_ID)
        .with_regular_token("<|START_THINKING|>", START_THINKING_ID)
        .with_regular_token("<|END_THINKING|>", END_THINKING_ID)
        .with_regular_token("◁think▷", MINIMAX_THINK_START_ID)
        .with_regular_token("◁/think▷", MINIMAX_THINK_END_ID)
        .with_special_token("<special-boundary>", SPECIAL_BOUNDARY_ID)
        .with_regular_token("<mm:think>", MM_THINK_START_ID)
        .with_regular_token("</mm:think>", MM_THINK_END_ID)
        .with_regular_token("<seed:think>", SEED_THINK_START_ID)
        .with_regular_token("</seed:think>", SEED_THINK_END_ID)
        .with_regular_token("[THINK]", MISTRAL_THINK_START_ID)
        .with_regular_token("[/THINK]", MISTRAL_THINK_END_ID)
        .with_regular_token("<tool_call>", TOOL_CALL_ID)
        .with_regular_token("<minimax:tool_call>", MINIMAX_TOOL_CALL_ID)
        .with_regular_token("｜DSML｜", DSML_ID)
        .with_regular_token("<|tool_calls_section_begin|>", TOOL_CALLS_SECTION_BEGIN_ID)
}

/// Decode `chunks` with [`fake_tokenizer`] as the frontend streams them:
/// delimiters spelled in full are their dedicated tokens, and a delimiter split
/// across chunks keeps its token anchor.
pub(crate) fn decode<const N: usize>(chunks: [&str; N]) -> [DecodedText; N] {
    decode_chunks(&fake_tokenizer(), &chunks).try_into().unwrap()
}

/// Feed one text delta into a reasoning parser as the frontend delivers it.
pub(crate) fn push_str<P: ReasoningParser + ?Sized>(parser: &mut P, delta: &str) -> ReasoningDelta {
    let [delta] = decode([delta]);
    parser.push(delta).unwrap()
}

/// Return the reasoning text of a delta, if any.
pub(crate) fn reasoning_str(delta: &ReasoningDelta) -> Option<&str> {
    delta.reasoning.as_ref().map(|piece| piece.text.as_str())
}

/// Return the content text of a delta, if any.
pub(crate) fn content_str(delta: &ReasoningDelta) -> Option<&str> {
    delta.content.as_ref().map(|piece| piece.text.as_str())
}

#[test]
fn delimited_content_only_stream() {
    let tokenizer = Arc::new(fake_tokenizer());
    let mut parser = DelimitedReasoningParserBuilder::new(tokenizer, "<think>", "</think>")
        .build()
        .unwrap();

    let [delta] = decode(["plain content"]);
    let delta = parser.push(delta);
    assert_eq!(content_str(&delta), Some("plain content"));
}

#[test]
fn delimited_single_chunk_with_reasoning_and_content() {
    let tokenizer = Arc::new(fake_tokenizer());
    let mut parser = DelimitedReasoningParserBuilder::new(tokenizer, "<think>", "</think>")
        .build()
        .unwrap();

    let [delta] = decode(["<think>reason</think>answer"]);
    let delta = parser.push(delta);
    assert_eq!(reasoning_str(&delta), Some("reason"));
    assert_eq!(content_str(&delta), Some("answer"));
}

#[test]
fn delimited_partial_tokens_across_chunks() {
    let tokenizer = Arc::new(fake_tokenizer());
    let mut parser = DelimitedReasoningParserBuilder::new(tokenizer, "<think>", "</think>")
        .build()
        .unwrap();

    let [head, rest] = decode(["<thi", "nk>reason</think>answer"]);
    assert!(parser.push(head).is_empty());
    let delta = parser.push(rest);
    assert_eq!(reasoning_str(&delta), Some("reason"));
    assert_eq!(content_str(&delta), Some("answer"));
}

#[test]
fn delimited_finish_flushes_buffer() {
    let tokenizer = Arc::new(fake_tokenizer());
    let mut parser = DelimitedReasoningParserBuilder::new(tokenizer, "<think>", "</think>")
        .build()
        .unwrap();
    parser.initialize(&[THINK_START_ID]).unwrap();

    // The stream ends inside a `</think>` token that output holdback split.
    let [unfinished, _] = decode(["unfinished</thi", "nk>"]);
    let delta = parser.push(unfinished);
    assert_eq!(reasoning_str(&delta), Some("unfinished"));
    let final_delta = parser.finish();
    assert_eq!(reasoning_str(&final_delta), Some("</thi"));
}

#[test]
fn delimited_zero_width_only_piece_is_attributed_to_current_state() {
    let tokenizer = Arc::new(fake_tokenizer());
    let mut parser = DelimitedReasoningParserBuilder::new(tokenizer, "<think>", "</think>")
        .build()
        .unwrap();
    parser.initialize(&[THINK_START_ID]).unwrap();

    // A filtered special token produces a zero-width attribution with no text;
    // it must survive as a reasoning piece rather than being dropped.
    let delta = parser.push(DecodedText {
        text: String::new(),
        attributions: [TokenAttribution {
            token_id: 42,
            position: 0,
            anchor: TokenAnchor::ZeroWidth { byte_offset: 0 },
        }]
        .into_iter()
        .collect(),
    });
    assert_eq!(reasoning_str(&delta), Some(""));
    assert_eq!(
        delta
            .reasoning
            .as_ref()
            .unwrap()
            .attributions
            .iter()
            .map(|attr| attr.token_id)
            .collect::<Vec<_>>(),
        [42]
    );
}

#[test]
fn delimited_marker_tokens_are_dropped_from_attributions() {
    let tokenizer = Arc::new(fake_tokenizer());
    let mut parser = DelimitedReasoningParserBuilder::new(tokenizer, "<think>", "</think>")
        .build()
        .unwrap();

    let mut collected = CollectedAttributions::default();
    for chunk in attributed_chunks(&[
        Some("<think>"),
        Some("reason"),
        Some("</think>"),
        Some("answer"),
    ]) {
        collected.record(parser.push(chunk));
    }
    collected.record(parser.finish());

    assert_eq!(collected.reasoning_text, "reason");
    assert_eq!(collected.content_text, "answer");
    // The marker tokens (pieces 1 and 3) are dropped with their spans; only the
    // reasoning and content tokens remain attributed.
    assert_eq!(collected.reasoning_ids, [2]);
    assert_eq!(collected.content_ids, [4]);
}

/// One delimited reasoning family: name, constructor, start token ID, and end
/// delimiter in [`fake_tokenizer`].
type FamilyCase = (
    &'static str,
    fn(ReasoningParserContext) -> Result<Box<dyn ReasoningParser>>,
    u32,
    &'static str,
);

/// The reasoning families built on [`DelimitedReasoningParser`]. MiMo aliases
/// the DeepSeek V3 parser.
fn delimited_families() -> Vec<FamilyCase> {
    vec![
        (
            "qwen3",
            Qwen3ReasoningParser::create,
            THINK_START_ID,
            "</think>",
        ),
        (
            "deepseek_r1",
            DeepSeekR1ReasoningParser::create,
            THINK_START_ID,
            "</think>",
        ),
        (
            "deepseek_v3",
            DeepSeekV3ReasoningParser::create,
            THINK_START_ID,
            "</think>",
        ),
        (
            "glm45",
            Glm45ReasoningParser::create,
            THINK_START_ID,
            "</think>",
        ),
        (
            "glm47",
            Glm47ReasoningParser::create,
            THINK_START_ID,
            "</think>",
        ),
        (
            "deepseek_v4",
            DeepSeekV4ReasoningParser::create,
            THINK_START_ID,
            "</think>",
        ),
        (
            "minimax_m2",
            MiniMaxM2ReasoningParser::create,
            THINK_START_ID,
            "</think>",
        ),
        (
            "kimi_k2",
            KimiK2ReasoningParser::create,
            THINK_START_ID,
            "</think>",
        ),
        (
            "kimi",
            KimiReasoningParser::create,
            MINIMAX_THINK_START_ID,
            "◁/think▷",
        ),
        (
            "cohere_cmd",
            CohereCmdReasoningParser::create,
            START_THINKING_ID,
            "<|END_THINKING|>",
        ),
        (
            "seed_oss",
            SeedOssReasoningParser::create,
            SEED_THINK_START_ID,
            "</seed:think>",
        ),
        (
            "minimax_m3",
            MiniMaxM3ReasoningParser::create,
            MM_THINK_START_ID,
            "</mm:think>",
        ),
        (
            "step3p5",
            Step3p5ReasoningParser::create,
            THINK_START_ID,
            "</think>",
        ),
    ]
}

#[test]
fn deepseek_v3_preserves_special_tokens_only_for_special_delimiters() {
    let create = |tokenizer: TestTokenizer| {
        DeepSeekV3ReasoningParser::create(ReasoningParserContext {
            tokenizer: Arc::new(tokenizer),
        })
        .unwrap()
    };
    let special = TestTokenizer::new()
        .with_regular_token("<think>", 300)
        .with_special_token("</think>", 301);

    assert!(!create(fake_tokenizer()).preserve_special_tokens());
    assert!(create(special).preserve_special_tokens());
}

#[test]
fn reasoning_parsers_conserve_token_attributions() {
    for (name, create, think_start_id, end_marker) in delimited_families() {
        let mut parser = create(ReasoningParserContext {
            tokenizer: Arc::new(fake_tokenizer()),
        })
        .unwrap();
        // Prompt prefills the start marker, opening reasoning before the stream.
        parser.initialize(&[think_start_id]).unwrap();

        // Script: reasoning text (1), a zero-width token inside reasoning (2),
        // the end marker token, then visible content (4). The zero-width token
        // is attributed to reasoning, matching Python's current-state rule;
        // the marker token is dropped with its span.
        let chunks = attributed_chunks(&[Some("reason"), None, Some(end_marker), Some("answer")]);

        let collected = collect_attributed(parser.as_mut(), chunks);

        assert_eq!(collected.reasoning_text, "reason", "{name}");
        assert_eq!(collected.content_text, "answer", "{name}");
        assert_eq!(collected.reasoning_ids, [1, 2], "{name}");
        assert_eq!(collected.content_ids, [4], "{name}");
    }
}

#[test]
fn delimited_families_end_reasoning_only_at_the_dedicated_end_token() {
    let tokenizer = fake_tokenizer();
    let dedicated = |text: &str| tokenizer.encode(text, false).unwrap();
    for (name, create, think_start_id, end_marker) in delimited_families() {
        let mut parser = create(ReasoningParserContext {
            tokenizer: Arc::new(fake_tokenizer()),
        })
        .unwrap();
        parser.initialize(&[think_start_id]).unwrap();

        // The model quotes the end delimiter with ordinary tokens, then ends
        // reasoning with the dedicated token.
        let ids = [
            dedicated("quote "),
            tokenizer.encode_ordinary(end_marker).unwrap(),
            dedicated(" then"),
            dedicated(end_marker),
            dedicated("answer"),
        ]
        .concat();
        let collected = collect_attributed(parser.as_mut(), vec![decode_ids(&tokenizer, &ids)]);

        assert_eq!(
            collected.reasoning_text,
            format!("quote {end_marker} then"),
            "{name}"
        );
        assert_eq!(collected.content_text, "answer", "{name}");
    }
}

/// One family whose tool-call opener ends reasoning without `</think>`: name,
/// constructor, the opener in [`fake_tokenizer`], and the token the opener
/// begins with, if any.
type ImplicitEndCase = (
    &'static str,
    fn(ReasoningParserContext) -> Result<Box<dyn ReasoningParser>>,
    &'static str,
    Option<&'static str>,
);

fn implicit_end_families() -> Vec<ImplicitEndCase> {
    vec![
        (
            "qwen3",
            Qwen3ReasoningParser::create,
            "<tool_call>",
            Some("<tool_call>"),
        ),
        (
            "glm45",
            Glm45ReasoningParser::create,
            "<tool_call>",
            Some("<tool_call>"),
        ),
        (
            "glm47",
            Glm47ReasoningParser::create,
            "<tool_call>",
            Some("<tool_call>"),
        ),
        (
            "minimax_m2",
            MiniMaxM2ReasoningParser::create,
            "<minimax:tool_call>",
            Some("<minimax:tool_call>"),
        ),
        (
            "deepseek_v4",
            DeepSeekV4ReasoningParser::create,
            "<｜DSML｜tool_calls>",
            None,
        ),
        (
            "kimi_k2",
            KimiK2ReasoningParser::create,
            "<|tool_calls_section_begin|>",
            Some("<|tool_calls_section_begin|>"),
        ),
    ]
}

#[test]
fn tool_call_opener_ends_reasoning_and_stays_content() {
    for (name, create, opener, _) in implicit_end_families() {
        let wire = format!("reason{opener}call");
        // Every split, including inside the opener, as the frontend streams it.
        for split in 0..=wire.len() {
            let Some((head, tail)) = wire.split_at_checked(split) else {
                continue;
            };
            let mut parser = create(ReasoningParserContext {
                tokenizer: Arc::new(fake_tokenizer()),
            })
            .unwrap();
            parser.initialize(&[THINK_START_ID]).unwrap();

            let collected = collect_attributed(parser.as_mut(), decode([head, tail]).to_vec());

            assert_eq!(
                collected.reasoning_text, "reason",
                "{name} split at {split}"
            );
            assert_eq!(
                collected.content_text,
                format!("{opener}call"),
                "{name} split at {split}"
            );
        }
    }
}

#[test]
fn ordinary_tool_call_opener_stays_reasoning() {
    let tokenizer = fake_tokenizer();
    for (name, create, opener, _) in implicit_end_families() {
        let mut parser = create(ReasoningParserContext {
            tokenizer: Arc::new(fake_tokenizer()),
        })
        .unwrap();
        parser.initialize(&[THINK_START_ID]).unwrap();

        // The model quotes the opener with ordinary tokens inside reasoning.
        let ids = [
            tokenizer.encode("quote ", false).unwrap(),
            tokenizer.encode_ordinary(opener).unwrap(),
        ]
        .concat();
        let collected = collect_attributed(parser.as_mut(), vec![decode_ids(&tokenizer, &ids)]);

        assert_eq!(
            collected.reasoning_text,
            format!("quote {opener}"),
            "{name}"
        );
        assert_eq!(collected.content_text, "", "{name}");
    }
}

#[test]
fn delimited_ordinary_start_delimiter_stays_content() {
    let tokenizer = fake_tokenizer();
    let mut parser =
        DelimitedReasoningParserBuilder::new(Arc::new(fake_tokenizer()), "<think>", "</think>")
            .build()
            .unwrap();
    parser.initialize(&[THINK_END_ID]).unwrap();

    let ids = [
        tokenizer.encode_ordinary("<think>").unwrap(),
        tokenizer.encode("x", false).unwrap(),
    ]
    .concat();
    let delta = parser.push(decode_ids(&tokenizer, &ids));
    assert_eq!(delta.reasoning, None);
    assert_eq!(content_str(&delta), Some("<think>x"));
}

#[test]
fn delimited_ordinary_partial_end_delimiter_streams_immediately() {
    let tokenizer = fake_tokenizer();
    let mut parser =
        DelimitedReasoningParserBuilder::new(Arc::new(fake_tokenizer()), "<think>", "</think>")
            .build()
            .unwrap();
    parser.initialize(&[THINK_START_ID]).unwrap();

    // Not held back: ordinary bytes cannot grow into the dedicated token.
    let delta = parser.push(decode_ids(
        &tokenizer,
        &tokenizer.encode_ordinary("reason</thi").unwrap(),
    ));
    assert_eq!(reasoning_str(&delta), Some("reason</thi"));
}

/// Build one chunk per piece, each carrying a single token attributed to it.
///
/// A `Some(text)` piece produces one token visibly anchored at the piece start;
/// a `None` piece produces one zero-width token. A piece spelling a delimiter
/// of [`fake_tokenizer`] carries that delimiter's token ID; every other token
/// ID is the 1-based position in the script.
pub(crate) fn attributed_chunks(pieces: &[Option<&str>]) -> Vec<DecodedText> {
    let tokenizer = fake_tokenizer();
    pieces
        .iter()
        .enumerate()
        .map(|(index, piece)| {
            let token_id =
                piece.and_then(|text| tokenizer.token_to_id(text)).unwrap_or(index as u32 + 1);
            match piece {
                Some(text) => DecodedText {
                    text: (*text).to_string(),
                    attributions: [TokenAttribution {
                        token_id,
                        position: 0,
                        anchor: TokenAnchor::Visible { byte_offset: 0 },
                    }]
                    .into_iter()
                    .collect(),
                },
                None => DecodedText {
                    text: String::new(),
                    attributions: [TokenAttribution {
                        token_id,
                        position: 0,
                        anchor: TokenAnchor::ZeroWidth { byte_offset: 0 },
                    }]
                    .into_iter()
                    .collect(),
                },
            }
        })
        .collect()
}

/// Token attributions and text collected from a stream of reasoning deltas.
#[derive(Default)]
pub(crate) struct CollectedAttributions {
    pub reasoning_ids: Vec<u32>,
    pub content_ids: Vec<u32>,
    pub reasoning_text: String,
    pub content_text: String,
}

impl CollectedAttributions {
    pub fn record(&mut self, delta: ReasoningDelta) {
        if let Some(reasoning) = delta.reasoning {
            self.reasoning_ids
                .extend(reasoning.attributions.iter().map(|attr| attr.token_id));
            self.reasoning_text.push_str(&reasoning.text);
        }
        if let Some(content) = delta.content {
            self.content_ids.extend(content.attributions.iter().map(|attr| attr.token_id));
            self.content_text.push_str(&content.text);
        }
    }
}

/// Push attributed chunks through a reasoning parser and collect what is
/// attributed to reasoning and content pieces.
pub(crate) fn collect_attributed(
    parser: &mut dyn ReasoningParser,
    chunks: Vec<DecodedText>,
) -> CollectedAttributions {
    let mut collected = CollectedAttributions::default();
    for chunk in chunks {
        collected.record(parser.push(chunk).unwrap());
    }
    collected.record(parser.finish().unwrap());
    collected
}

fn framed_parser() -> DelimitedReasoningParser {
    DelimitedReasoningParserBuilder::new(Arc::new(fake_tokenizer()), "<think>", "</think>")
        .with_after_start("\n")
        .with_before_end("\n")
        .with_after_end("\n\n")
        .build()
        .unwrap()
}

fn collect_framed(parser: &mut DelimitedReasoningParser, chunks: &[&str]) -> (String, String) {
    let mut result = (String::new(), String::new());
    let chunks = decode_chunks(&fake_tokenizer(), chunks);
    for chunk in chunks.into_iter().map(Some).chain(std::iter::once(None)) {
        let delta = match chunk {
            Some(chunk) => parser.push(chunk),
            None => parser.finish(),
        };
        if let Some(reasoning) = delta.reasoning {
            result.0.push_str(&reasoning.text);
        }
        if let Some(content) = delta.content {
            result.1.push_str(&content.text);
        }
    }
    result
}

#[test]
fn delimited_framing_preserves_body_whitespace_at_every_split() {
    let wire = "<think>\n\n  reason\t\n\n</think>\n\n\n    answer\n";
    let expected = ("\n  reason\t\n".to_string(), "\n    answer\n".to_string());
    for split in 0..=wire.len() {
        let mut parser = framed_parser();
        assert_eq!(
            collect_framed(&mut parser, &[&wire[..split], &wire[split..]]),
            expected,
            "split at {split}"
        );
    }
    let chars = wire
        .as_bytes()
        .chunks(1)
        .map(|c| std::str::from_utf8(c).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(collect_framed(&mut framed_parser(), &chars), expected);
}

#[test]
fn delimited_partial_framing_is_preserved_on_mismatch_or_finish() {
    for (wire, reasoning, content) in [
        ("<think>reason</think>\nanswer", "reason", "\nanswer"),
        ("<think>\nreason\nmore\n", "reason\nmore\n", ""),
        ("<think>\nreason\n</thi", "reason\n</thi", ""),
        ("<think>\nreason\n</think>\n", "reason", "\n"),
        ("  plain\n", "", "  plain\n"),
    ] {
        for split in 0..=wire.len() {
            assert_eq!(
                collect_framed(&mut framed_parser(), &[&wire[..split], &wire[split..]]),
                (reasoning.to_string(), content.to_string()),
                "wire {wire:?}, split {split}"
            );
        }
    }
}

#[test]
fn delimited_prompt_initialization_consumes_only_remaining_framing() {
    use vllm_tokenizer::Tokenizer;
    let tokenizer = fake_tokenizer();
    for (prompt, wire, reasoning, content) in [
        (
            "<think>",
            "\nreason\n</think>\n\nanswer",
            "reason",
            "answer",
        ),
        (
            "<think>\n",
            "\nreason\n</think>\n\nanswer",
            "\nreason",
            "answer",
        ),
        (
            "<think>\nprefill",
            "\nreason\n</think>\n\nanswer",
            "\nreason",
            "answer",
        ),
        ("</think>", "\n\n\nanswer", "", "\nanswer"),
        ("</think>\n", "\n\nanswer", "", "\nanswer"),
        ("</think>\n\n", "\nanswer", "", "\nanswer"),
        ("</think>\n\nprefill", "\nanswer", "", "\nanswer"),
    ] {
        let mut parser = framed_parser();
        parser.initialize(&tokenizer.encode(prompt, false).unwrap()).unwrap();
        assert_eq!(
            collect_framed(&mut parser, &[wire]),
            (reasoning.to_string(), content.to_string()),
            "prompt {prompt:?}"
        );
    }
}

#[test]
fn delimited_framing_holds_only_boundary_candidates() {
    let mut parser = framed_parser();
    let [first, more, end, answer] =
        decode(["<think>\nreason\n", "more\n", "</think>\n", "\n    answer"]);
    let first = parser.push(first);
    assert_eq!(reasoning_str(&first), Some("reason"));
    let more = parser.push(more);
    assert_eq!(reasoning_str(&more), Some("\nmore"));
    assert!(parser.push(end).is_empty());
    let answer = parser.push(answer);
    assert_eq!(content_str(&answer), Some("    answer"));
}

#[test]
fn delimited_start_prefix_is_consumed_only_before_the_marker() {
    for wire in [
        "\n<think>reason</think>answer",
        "\n\n<think>reason</think>answer",
    ] {
        for split in 0..=wire.len() {
            let mut parser = DelimitedReasoningParserBuilder::new(
                Arc::new(fake_tokenizer()),
                "<think>",
                "</think>",
            )
            .with_before_start("\n")
            .build()
            .unwrap();
            let expected_content = if wire.starts_with("\n\n") {
                "\nanswer"
            } else {
                "answer"
            };
            assert_eq!(
                collect_framed(&mut parser, &[&wire[..split], &wire[split..]]),
                ("reason".to_string(), expected_content.to_string())
            );
        }
    }
}

#[test]
fn delimited_framing_preserves_body_token_attributions() {
    let mut parser = framed_parser();
    let mut collected = CollectedAttributions::default();
    for chunk in attributed_chunks(&[
        Some("<think>"),
        Some("\n"),
        Some("reason"),
        None,
        Some("\n"),
        Some("</think>"),
        Some("\n"),
        Some("\n"),
        Some("    answer"),
    ]) {
        collected.record(parser.push(chunk));
    }
    collected.record(parser.finish());
    assert_eq!(collected.reasoning_text, "reason");
    assert_eq!(collected.content_text, "    answer");
    assert_eq!(collected.reasoning_ids, [3, 4]);
    assert_eq!(collected.content_ids, [9]);
}

/// The output grammar keeps the token each family's opener begins with out of
/// reasoning, so it never accepts an opener there that the parser would take
/// as the end of reasoning; the model reaches a tool call through `</think>`.
/// DeepSeek V4's opener begins with text and excludes nothing.
#[test]
fn grammar_excludes_opener_tokens_from_reasoning() {
    let tool_choice = ToolChoice::auto();
    let ctx = OutputGrammarContext {
        tools: &[],
        tool_choice: &tool_choice,
        tool_strict_level: Default::default(),
        parallel_tool_calls: true,
        answer: None,
        commentary: None,
    };
    let visible = Format::const_string("visible");
    for (name, create, _, token) in implicit_end_families() {
        let mut parser = create(ReasoningParserContext {
            tokenizer: Arc::new(fake_tokenizer()),
        })
        .unwrap();
        parser.initialize(&[THINK_START_ID]).unwrap();

        let format = parser.wrap_visible_format(&ctx, &visible).unwrap();

        let Some(Format::Sequence(outer)) = format else {
            panic!("{name}: {format:?}");
        };
        let Format::Sequence(reasoning) = &outer.elements[0] else {
            panic!("{name}: {outer:?}");
        };
        let Format::AnyTokens(body) = &reasoning.elements[0] else {
            panic!("{name}: {reasoning:?}");
        };
        let expected: Vec<TokenValue> =
            std::iter::once("</think>").chain(token).map(TokenValue::from).collect();
        assert_eq!(body.exclude_tokens, expected, "{name}");
    }
}

#[test]
fn delimited_parser_exposes_token_boundaries_after_prompt_initialization() {
    let tokenizer = Arc::new(fake_tokenizer());
    let mut parser =
        DeepSeekV3ReasoningParser::create(ReasoningParserContext { tokenizer }).unwrap();

    parser.initialize(&[THINK_START_ID]).unwrap();
    let boundaries = parser.reasoning_token_boundaries().unwrap();
    assert_eq!(boundaries.start_token_id, THINK_START_ID);
    assert_eq!(boundaries.end_token_id, THINK_END_ID);
    assert!(boundaries.in_reasoning);

    let tokenizer = Arc::new(fake_tokenizer());
    let mut parser =
        DeepSeekV3ReasoningParser::create(ReasoningParserContext { tokenizer }).unwrap();
    parser.initialize(&[THINK_END_ID]).unwrap();
    let boundaries = parser.reasoning_token_boundaries().unwrap();
    assert!(!boundaries.in_reasoning);
}
