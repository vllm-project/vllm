// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use vllm_tokenizer::test_utils::{decode_chunks, decode_ids};
use vllm_tokenizer::{DecodedText, TokenAnchor, TokenAttribution, Tokenizer as _};

use super::test_utils::{
    CollectedAttributions, THINK_END_ID, THINK_START_ID, attributed_chunks, content_str, decode,
    fake_tokenizer, reasoning_str,
};
use super::{DelimitedReasoningParser, DelimitedReasoningParserBuilder};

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
