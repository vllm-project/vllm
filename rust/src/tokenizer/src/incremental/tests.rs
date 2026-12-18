// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::{ByteDecodeStream, DecodeStream, IncrementalDecoder};
use crate::Tokenizer;
use crate::test_utils::TestTokenizer;

/// Exercise both implementations on the same byte-level input, independently
/// of which one the tokenizer would select in production.
pub(super) fn decoders<'a>(
    tokenizer: &'a dyn Tokenizer,
    prompt: &[u32],
    skip_special_tokens: bool,
    min_bytes_to_buffer: usize,
) -> [Box<dyn IncrementalDecoder + 'a>; 2] {
    [
        Box::new(DecodeStream::new(
            tokenizer,
            prompt,
            skip_special_tokens,
            min_bytes_to_buffer,
        )),
        Box::new(ByteDecodeStream::new(
            tokenizer,
            prompt,
            skip_special_tokens,
            min_bytes_to_buffer,
        )),
    ]
}

#[test]
fn holds_incomplete_utf8_until_complete() {
    let tokenizer = TestTokenizer::new();
    // Split a 2-, 3- or 4-byte character at every possible prompt boundary.
    for ch in ["é", "你", "鈀", "🐱"] {
        let ids = tokenizer.encode(ch, false).unwrap();
        let (&last_id, leading) = ids.split_last().unwrap();
        for split in 0..=leading.len() {
            for mut decoder in decoders(&tokenizer, &leading[..split], false, 0) {
                for &id in &leading[split..] {
                    assert_eq!(decoder.push_token(id).unwrap(), 0);
                    assert!(decoder.next_chunk().is_none());
                }
                assert_eq!(decoder.push_token(last_id).unwrap(), ch.len());
                assert_eq!(decoder.output(), ch);
                assert_eq!(decoder.next_chunk().unwrap().text, ch);
                let (last, full) = decoder.flush(None).unwrap();
                assert_eq!(last, None);
                assert_eq!(full.text, ch);
            }
        }
    }
}

#[test]
fn emits_ascii_immediately() {
    let tokenizer = TestTokenizer::new();
    for mut decoder in decoders(&tokenizer, &[], false, 0) {
        for &byte in b"Hello, world!" {
            assert_eq!(decoder.push_token(u32::from(byte)).unwrap(), 1);
            assert_eq!(decoder.next_chunk().unwrap().text.as_bytes(), [byte]);
        }
        let (last, full) = decoder.flush(None).unwrap();
        assert_eq!(last, None);
        assert_eq!(full.text, "Hello, world!");
    }
}

#[test]
fn flush_emits_buffered_incomplete_utf8() {
    let tokenizer = TestTokenizer::new();
    for mut decoder in decoders(&tokenizer, &[], false, 0) {
        assert_eq!(decoder.push_token(0xe4).unwrap(), 0);
        assert_eq!(decoder.push_token(0xbd).unwrap(), 0);
        let (last, full) = decoder.flush(None).unwrap();
        assert_eq!(last.unwrap().text, "�");
        assert_eq!(full.text, "�");
    }
}

// The byte decoder can release a literal U+FFFD or an invalid byte sooner.
// Both decoders must still deliver the same text, including through next_chunk.
#[test]
fn replacement_characters_survive_streaming() {
    let tokenizer = TestTokenizer::new().with_regular_token("�", 256);
    for id in [256, 0x80] {
        for mut decoder in decoders(&tokenizer, &[], false, 0) {
            let mut chunks = String::new();
            for token in [id, b'!' as u32] {
                decoder.push_token(token).unwrap();
                chunks.extend(decoder.next_chunk().map(|chunk| chunk.text));
            }
            let (last, full) = decoder.flush(None).unwrap();
            chunks.extend(last.map(|chunk| chunk.text));
            assert_eq!(chunks, "�!");
            assert_eq!(full.text, "�!");
        }
    }
}

#[test]
fn respects_skip_special_tokens() {
    let tokenizer = TestTokenizer::new().with_special_token("<special>", 256);
    for (skip, expected) in [(true, ""), (false, "<special>")] {
        for mut decoder in decoders(&tokenizer, &[], skip, 0) {
            assert_eq!(decoder.push_token(256).unwrap(), expected.len());
            assert_eq!(decoder.output(), expected);
        }
    }
}

#[test]
fn prompt_tokens_provide_context_without_re_emission() {
    let tokenizer = TestTokenizer::new();
    let prompt = tokenizer.encode("Hi", false).unwrap();
    for mut decoder in decoders(&tokenizer, &prompt, false, 0) {
        assert_eq!(decoder.push_token(b'!' as u32).unwrap(), 1);
        assert_eq!(decoder.output(), "!");
    }
}

#[test]
fn next_chunk_with_hold_back() {
    let tokenizer = TestTokenizer::new();
    // A cutoff inside a multibyte character holds the whole character back.
    for (input, hold_back, streamed, pending) in
        [("Hello!", 3, "Hel", "lo!"), ("你好A", 2, "你", "好A")]
    {
        for mut decoder in decoders(&tokenizer, &[], false, hold_back) {
            let mut chunks = String::new();
            for byte in input.bytes() {
                decoder.push_token(u32::from(byte)).unwrap();
                chunks.extend(decoder.next_chunk().map(|chunk| chunk.text));
            }
            assert_eq!(chunks, streamed);
            let (last, full) = decoder.flush(None).unwrap();
            assert_eq!(last.unwrap().text, pending);
            assert_eq!(full.text, input);
        }
    }
}

#[test]
fn completes_character_started_in_prompt_without_releasing_prompt_text() {
    // Qwen3 splits "A鈀!" as [32, 165 | 230, 222, 0] at this prompt
    // boundary. The first generated byte still leaves 鈀 (E9 88 80) incomplete.
    let tokenizer = TestTokenizer::new();
    for mut decoder in decoders(&tokenizer, &[b'A' as u32, 0xe9], true, 0) {
        assert_eq!(decoder.push_token(0x88).unwrap(), 0);
        assert!(decoder.next_chunk().is_none());
        decoder.push_token(0x80).unwrap();
        assert_eq!(decoder.next_chunk().unwrap().text, "鈀");
        decoder.push_token(b'!' as u32).unwrap();
        assert_eq!(decoder.flush(None).unwrap().1.text, "鈀!");
    }
}

#[test]
fn flush_without_push_token_does_not_leak_prompt() {
    let tokenizer = TestTokenizer::new();
    let prompt = tokenizer.encode(&"a".repeat(7001), false).unwrap();
    for ids in [&prompt[..], &[0xe4, 0xbd]] {
        // A preview may seed context from the prompt but pushes nothing.
        for preview in [false, true] {
            for mut decoder in decoders(&tokenizer, ids, false, 0) {
                if preview {
                    decoder.preview_token(b'!' as u32).unwrap();
                }
                let (last, full) = decoder.flush(None).unwrap();
                assert_eq!(last, None, "preview={preview}");
                assert!(full.is_fully_empty(), "preview={preview}");
            }
        }
    }
}
