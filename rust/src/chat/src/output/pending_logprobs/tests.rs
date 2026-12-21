// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_text::output::{DecodedText, TokenAnchor, TokenAttribution};
use vllm_text::{DecodedLogprobs, DecodedPositionLogprobs, DecodedTokenLogprob};

use super::PendingLogprobs;

/// The row of `token_id` at `position`, scored by its position.
fn row(position: u32, token_id: u32) -> DecodedPositionLogprobs {
    DecodedPositionLogprobs {
        entries: vec![DecodedTokenLogprob::from_text(
            token_id,
            "",
            -(position as f32),
            1,
        )],
    }
}

/// Rows for `(position, token_id)` pairs of one update.
fn rows(tokens: &[(u32, u32)]) -> DecodedLogprobs {
    DecodedLogprobs {
        positions: tokens.iter().map(|&(position, token_id)| row(position, token_id)).collect(),
    }
}

/// A piece holding the first byte of each `(position, token_id)` token.
fn piece(tokens: &[(u32, u32)]) -> DecodedText {
    attributed(tokens, |byte_offset| TokenAnchor::Visible { byte_offset })
}

fn attributed(tokens: &[(u32, u32)], anchor: impl Fn(u32) -> TokenAnchor) -> DecodedText {
    DecodedText {
        text: "x".repeat(tokens.len()),
        attributions: tokens
            .iter()
            .zip(0..)
            .map(|(&(position, token_id), byte_offset)| TokenAttribution {
                token_id,
                position,
                anchor: anchor(byte_offset),
            })
            .collect(),
    }
}

/// Positions of `rows`, read back from their scores.
fn positions(rows: &[DecodedPositionLogprobs]) -> Vec<u32> {
    rows.iter().map(|row| -row.entries[0].logprob as u32).collect()
}

/// The same token ID at two positions: each piece gets the row of its own
/// occurrence.
#[test]
fn a_repeated_token_takes_the_row_of_its_occurrence() {
    let mut pending = PendingLogprobs::default();
    pending.push(&rows(&[(0, 7), (1, 9), (2, 7)]));

    assert_eq!(positions(&pending.take(&piece(&[(2, 7)]))), [2]);
    assert_eq!(positions(&pending.take(&piece(&[(0, 7)]))), [0]);
}

/// Rows arrive before their text, which can come several updates later.
#[test]
fn rows_wait_for_text_released_in_a_later_update() {
    let mut pending = PendingLogprobs::default();
    pending.push(&rows(&[(0, 1)]));
    pending.trim();
    pending.push(&rows(&[(1, 2)]));
    pending.trim();

    assert_eq!(positions(&pending.take(&piece(&[(0, 1), (1, 2)]))), [0, 1]);
}

/// A taken row is gone, and zero-width tokens take nothing.
#[test]
fn a_row_is_taken_once_and_zero_width_tokens_take_none() {
    let mut pending = PendingLogprobs::default();
    pending.push(&rows(&[(0, 1), (1, 2)]));

    let zero_width = attributed(&[(1, 2)], |byte_offset| TokenAnchor::ZeroWidth {
        byte_offset,
    });
    assert_eq!(positions(&pending.take(&zero_width)), [] as [u32; 0]);
    assert_eq!(positions(&pending.take(&piece(&[(0, 1)]))), [0]);
    assert_eq!(positions(&pending.take(&piece(&[(0, 1)]))), [] as [u32; 0]);
}

/// Trimming keeps the rows past the highest emitted position, so content
/// emitted after a later reasoning piece of the same update still finds them,
/// and drops the rest, such as markers the parser consumed.
#[test]
fn trim_drops_rows_up_to_the_highest_emitted_position() {
    let mut pending = PendingLogprobs::default();
    pending.push(&rows(&[(0, 1), (1, 2), (2, 3), (3, 4)]));

    assert_eq!(positions(&pending.take(&piece(&[(2, 3)]))), [2]);
    assert_eq!(positions(&pending.take(&piece(&[(0, 1)]))), [0]);
    pending.trim();

    assert_eq!(pending.len(), 1);
    assert_eq!(positions(&pending.take(&piece(&[(1, 2)]))), [] as [u32; 0]);
    assert_eq!(positions(&pending.take(&piece(&[(3, 4)]))), [3]);
}
