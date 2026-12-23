// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::*;
use crate::IncrementalDecoder;
use crate::incremental::tests::decoders;
use crate::{AddedTokens, Result, Tokenizer, test_utils::TestTokenizer};

const SPECIAL_TOKEN_ID: u32 = 0x100;

/// Backend with tokens that decode to whole text pieces.
#[derive(Debug)]
struct PieceBackend;

impl Tokenizer for PieceBackend {
    fn encode_with(
        &self,
        _text: &str,
        _add_special_tokens: bool,
        _added_tokens: AddedTokens,
    ) -> Result<Vec<u32>> {
        unreachable!()
    }

    fn decode(&self, token_ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
        Ok(token_ids.iter().map(|&id| self.id_to_token(id).unwrap()).collect())
    }

    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.id_to_token(id).map(String::into_bytes)
    }

    fn token_to_id(&self, _token: &str) -> Option<u32> {
        unreachable!()
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        Some(
            match id {
                1 => "abcd",
                2 => "ab",
                3 => "<stop>",
                4 => "",
                _ => unreachable!("unexpected token id: {id}"),
            }
            .to_owned(),
        )
    }
}

/// Raw-byte backend with one filterable special token.
#[derive(Debug)]
struct Utf8SpecialBackend;

impl Tokenizer for Utf8SpecialBackend {
    fn encode_with(
        &self,
        _text: &str,
        _add_special_tokens: bool,
        _added_tokens: AddedTokens,
    ) -> Result<Vec<u32>> {
        unreachable!()
    }

    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let bytes: Vec<u8> = token_ids
            .iter()
            .filter(|&&id| !(skip_special_tokens && self.is_special_id(id)))
            .flat_map(|&id| self.token_bytes(id).unwrap())
            .collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        Some(if self.is_special_id(id) {
            b"<special>".to_vec()
        } else {
            vec![id as u8]
        })
    }

    fn token_to_id(&self, _token: &str) -> Option<u32> {
        unreachable!()
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        Some(id.to_string())
    }

    fn is_special_id(&self, token_id: u32) -> bool {
        token_id == SPECIAL_TOKEN_ID
    }
}

fn tokenizer_with_special_token() -> TestTokenizer {
    TestTokenizer::new().with_special_token("<special>", SPECIAL_TOKEN_ID)
}

fn visible(byte_offset: u32) -> TokenAnchor {
    TokenAnchor::Visible { byte_offset }
}

fn zero_width(byte_offset: u32) -> TokenAnchor {
    TokenAnchor::ZeroWidth { byte_offset }
}

fn decoded(text: &str, token_ids: &[u32], anchors: &[TokenAnchor]) -> DecodedText {
    assert_eq!(token_ids.len(), anchors.len());
    DecodedText {
        text: text.to_string(),
        attributions: token_ids
            .iter()
            .copied()
            .zip(anchors.iter().copied())
            // The token ID doubles as the position, so a test can follow each
            // record through splits and appends.
            .map(|(token_id, anchor)| TokenAttribution {
                token_id,
                position: token_id,
                anchor,
            })
            .collect(),
    }
}

#[test]
fn token_anchor_offset_by_preserves_anchor_kind() {
    for (anchor, delta, expected) in [
        (visible(3), -2, visible(1)),
        (zero_width(1), 4, zero_width(5)),
    ] {
        assert_eq!(anchor.offset_by(delta), expected);
    }
}

#[test]
fn decoded_text_append_rebases_attributions() {
    let mut combined = decoded("a", &[1], &[visible(0)]);
    combined.append(decoded(
        "你",
        &[2, 3, 4, 5],
        &[visible(0), visible(0), visible(0), zero_width(3)],
    ));

    assert_eq!(
        combined,
        decoded(
            "a你",
            &[1, 2, 3, 4, 5],
            &[
                visible(0),
                visible(1),
                visible(1),
                visible(1),
                zero_width(4),
            ],
        )
    );
}

#[test]
fn decoded_text_append_moves_allocations_into_empty_receiver() {
    let source = decoded(
        "hello",
        &[1, 2, 3, 4, 5],
        &[visible(0), visible(1), visible(2), visible(3), visible(4)],
    );
    let text_ptr = source.text.as_ptr();
    let attributions_ptr = source.attributions.as_ptr();
    let mut combined = DecodedText::default();

    combined.append(source);

    assert_eq!(combined.text.as_ptr(), text_ptr);
    assert_eq!(combined.attributions.as_ptr(), attributions_ptr);
}

#[test]
fn decoded_text_append_preserves_zero_width_only_receiver() {
    let mut combined = decoded("", &[1], &[zero_width(0)]);
    combined.append(decoded("a", &[2], &[visible(0)]));

    assert_eq!(
        combined,
        decoded("a", &[1, 2], &[zero_width(0), visible(0)])
    );
}

#[test]
fn decoded_text_drain_prefix_moves_anchors_before_boundary() {
    let mut dt = decoded("ab.cd", &[1, 2, 3], &[visible(0), visible(1), visible(3)]);

    let prefix = dt.drain_prefix(2);

    assert_eq!(prefix, decoded("ab", &[1, 2], &[visible(0), visible(1)]));
    assert_eq!(dt, decoded(".cd", &[3], &[visible(1)]));
}

#[test]
fn decoded_text_drain_prefix_keeps_straddling_token_in_prefix() {
    // One token decodes to "ab"; a split inside it keeps the token in the
    // prefix, the span holding its first byte.
    let mut dt = decoded("ab", &[1], &[visible(0)]);

    let prefix = dt.drain_prefix(1);

    assert_eq!(prefix, decoded("a", &[1], &[visible(0)]));
    assert_eq!(dt, decoded("b", &[], &[]));
}

#[test]
fn decoded_text_drain_prefix_visible_anchor_at_boundary_goes_to_suffix() {
    let mut dt = decoded("ab", &[1, 2], &[visible(0), visible(1)]);

    let prefix = dt.drain_prefix(1);

    assert_eq!(prefix, decoded("a", &[1], &[visible(0)]));
    assert_eq!(dt, decoded("b", &[2], &[visible(0)]));
}

#[test]
fn decoded_text_drain_prefix_zero_width_at_boundary_goes_to_prefix() {
    let mut dt = decoded("ab", &[1, 2], &[zero_width(1), visible(1)]);

    let prefix = dt.drain_prefix(1);

    assert_eq!(prefix, decoded("a", &[1], &[zero_width(1)]));
    assert_eq!(dt, decoded("b", &[2], &[visible(0)]));
}

#[test]
fn decoded_text_drain_prefix_shared_anchor_group_moves_together() {
    // A byte-fallback group jointly decoding one character shares one anchor;
    // the whole group stays on whichever side holds that first byte.
    let mut dt = decoded(
        "a你",
        &[1, 2, 3, 4],
        &[visible(0), visible(1), visible(1), visible(1)],
    );

    let prefix = dt.drain_prefix(1);

    assert_eq!(prefix, decoded("a", &[1], &[visible(0)]));
    assert_eq!(
        dt,
        decoded("你", &[2, 3, 4], &[visible(0), visible(0), visible(0)])
    );

    let prefix = dt.drain_prefix(3);

    assert_eq!(
        prefix,
        decoded("你", &[2, 3, 4], &[visible(0), visible(0), visible(0)])
    );
    assert_eq!(dt, decoded("", &[], &[]));
}

#[test]
fn decoded_text_drain_prefix_zero_drains_leading_zero_width() {
    let mut dt = decoded("ab", &[1, 2], &[zero_width(0), visible(0)]);

    let prefix = dt.drain_prefix(0);

    assert_eq!(prefix, decoded("", &[1], &[zero_width(0)]));
    assert_eq!(dt, decoded("ab", &[2], &[visible(0)]));
}

#[test]
fn decoded_text_drain_prefix_full_length_takes_trailing_zero_width() {
    let mut dt = decoded("ab", &[1, 2, 3], &[visible(0), visible(1), zero_width(2)]);

    let prefix = dt.drain_prefix(2);

    assert_eq!(
        prefix,
        decoded("ab", &[1, 2, 3], &[visible(0), visible(1), zero_width(2)])
    );
    assert_eq!(dt, decoded("", &[], &[]));
}

#[test]
fn decoded_text_drain_prefix_preserves_order_across_anchor_kinds() {
    let mut dt = decoded(
        "ab",
        &[1, 2, 3, 4],
        &[visible(0), zero_width(1), visible(1), zero_width(2)],
    );

    let prefix = dt.drain_prefix(1);

    assert_eq!(prefix, decoded("a", &[1, 2], &[visible(0), zero_width(1)]));
    assert_eq!(dt, decoded("b", &[3, 4], &[visible(0), zero_width(1)]));
}

/// `prefix`, `append_prefix` and `discard_prefix` split as `drain_prefix`
/// does.
#[test]
fn decoded_text_copied_and_discarded_prefixes_match_drain_prefix() {
    let original = decoded(
        "a你b",
        &[1, 2, 3, 4, 5, 6, 7],
        &[
            visible(0),
            visible(1),
            visible(1),
            visible(1),
            zero_width(4),
            visible(4),
            zero_width(5),
        ],
    );
    let receiver = decoded("x", &[9], &[visible(0)]);

    for len in [0, 1, 4, 5] {
        let mut drained = original.clone();
        let prefix = drained.drain_prefix(len);
        assert_eq!(original.prefix(len), prefix, "{len}");

        let mut appended = receiver.clone();
        appended.append_prefix(&original, len);
        let mut expected = receiver.clone();
        expected.append(prefix);
        assert_eq!(appended, expected, "{len}");

        let mut discarded = original.clone();
        discarded.discard_prefix(len);
        assert_eq!(discarded, drained, "{len}");
    }
}

#[test]
fn decoded_text_drain_prefix_then_append_reconstructs_original() {
    // ASCII, a byte-fallback group, and mid and trailing zero-width tokens.
    let original = decoded(
        "a你b",
        &[1, 2, 3, 4, 5, 6, 7],
        &[
            visible(0),
            visible(1),
            visible(1),
            visible(1),
            zero_width(4),
            visible(4),
            zero_width(5),
        ],
    );

    for len in [0, 1, 4, 5] {
        let mut rest = original.clone();
        let mut prefix = rest.drain_prefix(len);
        prefix.append(rest);
        assert_eq!(prefix, original, "split at byte {len}");
    }
}

#[test]
#[should_panic(expected = "not a char boundary")]
fn decoded_text_drain_prefix_panics_off_char_boundary() {
    let mut dt = decoded("a你", &[1, 2], &[visible(0), visible(1)]);

    let _ = dt.drain_prefix(2);
}

struct AttributionCase<'a> {
    tokenizer: &'a dyn Tokenizer,
    prompt_token_ids: Vec<u32>,
    token_ids: Vec<u32>,
    skip_special_tokens: bool,
    min_bytes_to_buffer: usize,
    truncate_output_to: Option<usize>,
    expected_chunks: Vec<DecodedText>,
    expected_full: DecodedText,
}

fn run_attribution_case(mut case: AttributionCase<'_>) {
    for (attribution, position) in case.expected_full.attributions.iter_mut().zip(0..) {
        attribution.position = position;
    }
    let fresh = || {
        decoders(
            case.tokenizer,
            &case.prompt_token_ids,
            case.skip_special_tokens,
            case.min_bytes_to_buffer,
        )
    };
    for mut decoder in fresh() {
        check_attribution(&case, &mut *decoder);
    }

    for intermediate in [false, true] {
        for mut decoder in fresh() {
            let mut output = DecodedText::default();
            for &id in &case.token_ids {
                decoder.push_token(id).unwrap();
                if intermediate && let Some(chunk) = decoder.next_chunk() {
                    output.append(chunk);
                }
            }
            let (last, len) = decoder.flush_remaining(case.truncate_output_to).unwrap();
            output.append(last);
            assert_eq!(len, case.expected_full.text.len());
            assert_eq!(output, case.expected_full);
            assert!(decoder.output().is_empty());
        }
    }
}

fn check_attribution(case: &AttributionCase<'_>, decoder: &mut dyn IncrementalDecoder) {
    let mut chunks = Vec::new();

    for token_id in &case.token_ids {
        decoder.push_token(*token_id).unwrap();
        while let Some(chunk) = decoder.next_chunk() {
            chunks.push(chunk);
        }
    }
    let (remaining, full) = decoder.flush(case.truncate_output_to).unwrap();
    if let Some(remaining) = remaining {
        chunks.push(remaining);
    }

    // Positions count the pushed tokens across chunks.
    let mut expected_chunks = case.expected_chunks.clone();
    for (attribution, position) in
        expected_chunks.iter_mut().flat_map(|chunk| &mut chunk.attributions).zip(0..)
    {
        attribution.position = position;
    }
    assert_eq!(chunks, expected_chunks, "chunks");
    assert_eq!(full, case.expected_full, "full output");
    assert_eq!(
        full.attributions.len(),
        case.token_ids.len(),
        "one attribution per pushed token"
    );
    assert_eq!(
        full.attributions
            .iter()
            .map(|attribution| attribution.token_id)
            .collect::<Vec<_>>(),
        case.token_ids,
        "attribution preserves pushed token IDs"
    );

    let mut reconstructed_text = String::new();
    let mut reconstructed_attributions = Vec::new();
    for chunk in &chunks {
        let chunk_start = reconstructed_text.len() as u32;
        reconstructed_text.push_str(&chunk.text);
        reconstructed_attributions.extend(chunk.attributions.iter().map(|attribution| {
            TokenAttribution {
                anchor: attribution.anchor.offset_by(i64::from(chunk_start)),
                ..*attribution
            }
        }));
    }
    assert_eq!(
        reconstructed_text, full.text,
        "chunk text reconstructs full text"
    );
    assert_eq!(
        reconstructed_attributions.as_slice(),
        full.attributions.as_slice(),
        "chunk attributions reconstruct full attributions"
    );
}

#[test]
fn attribution_ascii_tokens_have_one_visible_anchor_each() {
    let tokenizer = TestTokenizer::new();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![b'o' as u32, b'k' as u32],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![
            decoded("o", &[b'o' as u32], &[visible(0)]),
            decoded("k", &[b'k' as u32], &[visible(0)]),
        ],
        expected_full: decoded("ok", &[b'o' as u32, b'k' as u32], &[visible(0), visible(1)]),
    });
}

#[test]
fn attribution_byte_fallback_tokens_share_one_visible_anchor() {
    let tokenizer = TestTokenizer::new();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, 0xbd, 0xa0],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded(
            "你",
            &[0xe4, 0xbd, 0xa0],
            &[visible(0), visible(0), visible(0)],
        )],
        expected_full: decoded(
            "你",
            &[0xe4, 0xbd, 0xa0],
            &[visible(0), visible(0), visible(0)],
        ),
    });
}

#[test]
fn attribution_holdback_splits_text_without_repeating_token() {
    run_attribution_case(AttributionCase {
        tokenizer: &PieceBackend,
        prompt_token_ids: vec![],
        token_ids: vec![1],
        skip_special_tokens: false,
        min_bytes_to_buffer: 2,
        truncate_output_to: None,
        expected_chunks: vec![decoded("ab", &[1], &[visible(0)]), decoded("cd", &[], &[])],
        expected_full: decoded("abcd", &[1], &[visible(0)]),
    });
}

#[test]
fn attribution_filtered_special_token_is_zero_width_at_its_byte_boundary() {
    let tokenizer = tokenizer_with_special_token();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![b'a' as u32, SPECIAL_TOKEN_ID, b'b' as u32],
        skip_special_tokens: true,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![
            decoded("a", &[b'a' as u32], &[visible(0)]),
            decoded("", &[SPECIAL_TOKEN_ID], &[zero_width(0)]),
            decoded("b", &[b'b' as u32], &[visible(0)]),
        ],
        expected_full: decoded(
            "ab",
            &[b'a' as u32, SPECIAL_TOKEN_ID, b'b' as u32],
            &[visible(0), zero_width(1), visible(1)],
        ),
    });
}

#[test]
fn attribution_zero_width_preserves_order_inside_byte_fallback_group() {
    run_attribution_case(AttributionCase {
        tokenizer: &Utf8SpecialBackend,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, SPECIAL_TOKEN_ID, 0xbd, 0xa0],
        skip_special_tokens: true,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded(
            "你",
            &[0xe4, SPECIAL_TOKEN_ID, 0xbd, 0xa0],
            &[visible(0), zero_width(0), visible(0), visible(0)],
        )],
        expected_full: decoded(
            "你",
            &[0xe4, SPECIAL_TOKEN_ID, 0xbd, 0xa0],
            &[visible(0), zero_width(0), visible(0), visible(0)],
        ),
    });
}

#[test]
fn attribution_retained_special_token_has_visible_anchor() {
    run_attribution_case(AttributionCase {
        tokenizer: &Utf8SpecialBackend,
        prompt_token_ids: vec![],
        token_ids: vec![SPECIAL_TOKEN_ID],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded("<special>", &[SPECIAL_TOKEN_ID], &[visible(0)])],
        expected_full: decoded("<special>", &[SPECIAL_TOKEN_ID], &[visible(0)]),
    });
}

#[test]
fn attribution_empty_decode_resolves_to_zero_width_on_flush() {
    run_attribution_case(AttributionCase {
        tokenizer: &PieceBackend,
        prompt_token_ids: vec![],
        token_ids: vec![4],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded("", &[4], &[zero_width(0)])],
        expected_full: decoded("", &[4], &[zero_width(0)]),
    });
}

#[test]
fn attribution_incomplete_utf8_tokens_share_replacement_anchor_on_flush() {
    let tokenizer = TestTokenizer::new();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, 0xbd],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded("�", &[0xe4, 0xbd], &[visible(0), visible(0)])],
        expected_full: decoded("�", &[0xe4, 0xbd], &[visible(0), visible(0)]),
    });
}

#[test]
fn attribution_special_token_after_incomplete_utf8_anchors_at_its_own_spelling() {
    // A stray incomplete byte followed by a special token: the joint decode is
    // exactly `decode([0xe4]) ++ decode([special])`, so the special token owns
    // its own first byte instead of sharing the group's anchor at 0.
    let tokenizer = tokenizer_with_special_token();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, SPECIAL_TOKEN_ID],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded(
            "�<special>",
            &[0xe4, SPECIAL_TOKEN_ID],
            &[visible(0), visible(3)],
        )],
        expected_full: decoded(
            "�<special>",
            &[0xe4, SPECIAL_TOKEN_ID],
            &[visible(0), visible(3)],
        ),
    });
}

#[test]
fn attribution_ascii_token_after_incomplete_utf8_anchors_at_its_own_byte() {
    // Same rule for an ordinary token: the split is decided by the non-merge
    // equality, not by the token being special.
    let tokenizer = TestTokenizer::new();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, b'a' as u32],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded(
            "�a",
            &[0xe4, b'a' as u32],
            &[visible(0), visible(3)],
        )],
        expected_full: decoded("�a", &[0xe4, b'a' as u32], &[visible(0), visible(3)]),
    });
}

#[test]
fn attribution_byte_fallback_completion_keeps_shared_anchor_before_special_token() {
    // The completing byte merges with the pending group (no split); the special
    // token that follows a complete character is an ordinary independent token.
    let tokenizer = tokenizer_with_special_token();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, 0xbd, 0xa0, SPECIAL_TOKEN_ID],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![
            decoded(
                "你",
                &[0xe4, 0xbd, 0xa0],
                &[visible(0), visible(0), visible(0)],
            ),
            decoded("<special>", &[SPECIAL_TOKEN_ID], &[visible(0)]),
        ],
        expected_full: decoded(
            "你<special>",
            &[0xe4, 0xbd, 0xa0, SPECIAL_TOKEN_ID],
            &[visible(0), visible(0), visible(0), visible(3)],
        ),
    });
}

#[test]
fn attribution_filtered_special_between_incomplete_utf8_and_independent_token() {
    // A skipped special token sits between the pending byte and the independent
    // token; it stays zero-width in generation order and the split still applies.
    let tokenizer = tokenizer_with_special_token();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![],
        token_ids: vec![0xe4, SPECIAL_TOKEN_ID, b'a' as u32],
        skip_special_tokens: true,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded(
            "�a",
            &[0xe4, SPECIAL_TOKEN_ID, b'a' as u32],
            &[visible(0), zero_width(0), visible(3)],
        )],
        expected_full: decoded(
            "�a",
            &[0xe4, SPECIAL_TOKEN_ID, b'a' as u32],
            &[visible(0), zero_width(0), visible(3)],
        ),
    });
}

#[test]
fn attribution_truncation_converts_fully_removed_token_to_zero_width() {
    run_attribution_case(AttributionCase {
        tokenizer: &PieceBackend,
        prompt_token_ids: vec![],
        token_ids: vec![2, 3],
        skip_special_tokens: false,
        min_bytes_to_buffer: 32,
        truncate_output_to: Some(2),
        expected_chunks: vec![decoded("ab", &[2, 3], &[visible(0), zero_width(2)])],
        expected_full: decoded("ab", &[2, 3], &[visible(0), zero_width(2)]),
    });
}

#[test]
fn attribution_truncation_inside_token_retains_first_byte_anchor() {
    run_attribution_case(AttributionCase {
        tokenizer: &PieceBackend,
        prompt_token_ids: vec![],
        token_ids: vec![1],
        skip_special_tokens: false,
        min_bytes_to_buffer: 32,
        truncate_output_to: Some(2),
        expected_chunks: vec![decoded("ab", &[1], &[visible(0)])],
        expected_full: decoded("ab", &[1], &[visible(0)]),
    });
}

#[test]
fn attribution_excludes_prompt_context() {
    let tokenizer = TestTokenizer::new();
    run_attribution_case(AttributionCase {
        tokenizer: &tokenizer,
        prompt_token_ids: vec![b'H' as u32, b'i' as u32],
        token_ids: vec![b'!' as u32],
        skip_special_tokens: false,
        min_bytes_to_buffer: 0,
        truncate_output_to: None,
        expected_chunks: vec![decoded("!", &[b'!' as u32], &[visible(0)])],
        expected_full: decoded("!", &[b'!' as u32], &[visible(0)]),
    });
}
