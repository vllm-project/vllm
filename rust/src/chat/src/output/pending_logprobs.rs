// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Sampled rows waiting for the text of their tokens.
//!
//! The engine reports a token's row on the sampling clock, while its text
//! reaches a delta on the decoder clock, possibly several updates later and
//! after the parser held it. A decoded token carries its position among the
//! sampled tokens, so a delta takes the rows of the tokens whose first byte it
//! holds. Positions arrive in generation order, so the highest position
//! emitted is a watermark: rows up to it can no longer be taken and are
//! dropped.

use std::collections::VecDeque;

use vllm_text::output::{DecodedText, TokenAnchor};
use vllm_text::{DecodedLogprobs, DecodedPositionLogprobs};

/// Rows of the sampled tokens whose text may still be emitted, by position.
#[derive(Debug, Default)]
pub(crate) struct PendingLogprobs {
    /// Position of `rows[0]`.
    base: u32,
    /// One slot per sampled token from `base` on. A taken row leaves `None`
    /// as a tombstone, so the slot of a position stays at `position - base`.
    rows: VecDeque<Option<DecodedPositionLogprobs>>,
    /// Watermark for [`Self::trim`]: the highest position emitted in a text or
    /// reasoning piece so far, `None` before the first piece.
    emitted: Option<u32>,
}

impl PendingLogprobs {
    /// Queue a copy of one update's rows, which follow the queued ones.
    pub(crate) fn push(&mut self, logprobs: &DecodedLogprobs) {
        self.rows.extend(logprobs.positions.iter().cloned().map(Some));
    }

    /// Take the rows of the tokens whose first byte `piece` holds, in
    /// generation order. Zero-width tokens have no text and take nothing.
    /// Every token of the piece raises the watermark.
    pub(crate) fn take(&mut self, piece: &DecodedText) -> Vec<DecodedPositionLogprobs> {
        let mut rows = Vec::new();
        for attribution in &piece.attributions {
            self.emitted = self.emitted.max(Some(attribution.position));
            if !matches!(attribution.anchor, TokenAnchor::Visible { .. }) {
                continue;
            }
            let Some(row) = attribution
                .position
                .checked_sub(self.base)
                .and_then(|index| self.rows.get_mut(index as usize))
                .and_then(Option::take)
            else {
                continue;
            };
            debug_assert_eq!(
                row.entries.first().map(|entry| entry.token_id),
                Some(attribution.token_id),
                "a row belongs to the token at its position"
            );
            rows.push(row);
        }
        rows
    }

    /// Drop the slots up to the watermark: the tombstones, and the rows of
    /// tokens that showed no text, such as a marker the parser consumed. No
    /// later piece can hold these positions when the parser emits text in
    /// generation order.
    ///
    /// Call it after an update's pieces are all out, not at each take: within
    /// one update the combined parser emits the reasoning of an input before
    /// its content, so a piece can follow one that holds later positions.
    pub(crate) fn trim(&mut self) {
        let Some(emitted) = self.emitted else {
            return;
        };
        while self.base <= emitted && self.rows.pop_front().is_some() {
            self.base += 1;
        }
    }

    /// Number of queued rows, taken or not.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }
}

#[cfg(test)]
mod tests;
