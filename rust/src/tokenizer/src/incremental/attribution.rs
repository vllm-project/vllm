// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::mem::take;

use smallvec::SmallVec;

/// Position of one generated token in decoded text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenAnchor {
    /// The token contributed to visible decoded text.
    Visible { byte_offset: u32 },
    /// The token produced no visible decoded bytes.
    ZeroWidth { byte_offset: u32 },
}

impl TokenAnchor {
    fn byte_offset(self) -> u32 {
        match self {
            Self::Visible { byte_offset } | Self::ZeroWidth { byte_offset } => byte_offset,
        }
    }

    /// Whether the token belongs to the prefix `[0, len)`: a visible token
    /// whose first byte lies inside it, or a zero-width token at or before
    /// `len`.
    fn is_before(self, len: u32) -> bool {
        match self {
            Self::Visible { byte_offset } => byte_offset < len,
            Self::ZeroWidth { byte_offset } => byte_offset <= len,
        }
    }

    /// Return a new anchor offset by `delta` bytes.
    #[must_use]
    pub(super) fn offset_by(self, delta: i64) -> Self {
        let byte_offset = i64::from(self.byte_offset())
            .checked_add(delta)
            .and_then(|offset| u32::try_from(offset).ok())
            .expect("token anchor byte offset out of range");
        match self {
            Self::Visible { .. } => Self::Visible { byte_offset },
            Self::ZeroWidth { .. } => Self::ZeroWidth { byte_offset },
        }
    }
}

/// One generated token and its position in decoded text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenAttribution {
    /// Token ID passed to [`super::IncrementalDecoder::push_token`].
    pub token_id: u32,
    /// Index of this token among the tokens pushed to the decoder, which is
    /// also the index of its sampled row.
    pub position: u32,
    /// Position of the token in the decoded text.
    pub anchor: TokenAnchor,
}

/// Decoded text and the generated tokens attributed to it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecodedText {
    /// Decoded UTF-8 text.
    pub text: String,
    /// One entry per generated token, in generation order.
    ///
    /// Offsets are local to `text`. Visible offsets may repeat when multiple
    /// tokens jointly decode into one character. A zero-width offset may equal
    /// `text.len()`.
    /// Four inline records cover one complete UTF-8 byte-fallback sequence.
    pub attributions: SmallVec<[TokenAttribution; 4]>,
}

impl DecodedText {
    /// Create decoded text without token attribution records. Mostly for testing purposes.
    pub fn unattributed(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            attributions: SmallVec::new(),
        }
    }

    /// Return true when both the text and the attributions are empty.
    ///
    /// A piece that holds only zero-width tokens has no text and is not fully
    /// empty; test `text.is_empty()` to ask whether there is text.
    pub fn is_fully_empty(&self) -> bool {
        self.text.is_empty() && self.attributions.is_empty()
    }

    /// Take the decoded text and attributions, leaving `self` empty.
    pub fn take(&mut self) -> Self {
        take(self)
    }

    /// Clear the text and attributions, keeping the allocations.
    pub fn clear(&mut self) {
        self.text.clear();
        self.attributions.clear();
    }

    /// Truncate text and collapse removed anchors to the new boundary, so every
    /// token keeps its record.
    pub fn truncate(&mut self, len: usize) {
        self.text.truncate(len);
        let byte_offset = offset_as_u32(len);
        for attribution in &mut self.attributions {
            if attribution.anchor.byte_offset() >= byte_offset {
                attribution.anchor = TokenAnchor::ZeroWidth { byte_offset };
            }
        }
    }

    /// Split off and return the prefix `[0, len)`; the suffix stays in `self`,
    /// with its token anchors rebased by `-len`.
    ///
    /// Anchors follow the first-byte ownership rule: a `Visible` token moves to
    /// the prefix when its first byte lies inside the prefix, so a token
    /// straddling the split belongs to the span holding its first byte. A
    /// `ZeroWidth` token moves to the prefix when its offset is `<= len`,
    /// letting `drain_prefix(text.len())` take trailing zero-width tokens,
    /// unless a token before it stays: records are split in order, so a skipped
    /// token among the bytes of one character stays with that character.
    ///
    /// Panics if `len` is not a char boundary.
    #[must_use]
    pub fn drain_prefix(&mut self, len: usize) -> DecodedText {
        // Every record lies before the end of the text.
        if len == self.text.len() {
            return self.take();
        }
        let text = self.text[..len].to_owned();
        self.text.drain(..len);
        let len = offset_as_u32(len);

        let count = self.attributions_before(len);
        let attributions = self.attributions.drain(..count).collect();
        self.rebase(len);
        DecodedText { text, attributions }
    }

    /// Drop the prefix `[0, len)`, leaving the suffix as
    /// [`Self::drain_prefix`] would.
    pub fn discard_prefix(&mut self, len: usize) {
        if len == self.text.len() {
            self.clear();
            return;
        }
        self.text.drain(..len);
        let len = offset_as_u32(len);
        let count = self.attributions_before(len);
        self.attributions.drain(..count);
        self.rebase(len);
    }

    /// Number of leading records that belong to the prefix `[0, len)`.
    fn attributions_before(&self, len: u32) -> usize {
        self.attributions
            .iter()
            .take_while(|attribution| attribution.anchor.is_before(len))
            .count()
    }

    /// Move the anchors back by the `len` bytes removed before them.
    fn rebase(&mut self, len: u32) {
        for attribution in &mut self.attributions {
            attribution.anchor = attribution.anchor.offset_by(-i64::from(len));
        }
    }

    /// Split into one piece per generated token, in generation order, for a
    /// consumer that acts on single tokens.
    ///
    /// Tokens that jointly decode one character form one piece, together with
    /// the skipped tokens between them. Any other skipped token is a piece of
    /// its own, unlike with [`Self::drain_prefix`]. Text before the first
    /// record, which belongs to a token of an earlier chunk, is a piece without
    /// records.
    pub fn token_pieces(&self) -> impl Iterator<Item = DecodedText> {
        let end_of_text = offset_as_u32(self.text.len());
        let mut records = &self.attributions[..];
        let mut start = 0;
        std::iter::from_fn(move || {
            let count = match records.first().map(|record| record.anchor) {
                Some(anchor) if anchor.byte_offset() > start => 0,
                Some(TokenAnchor::ZeroWidth { .. }) => 1,
                Some(TokenAnchor::Visible { .. }) => {
                    records.iter().take_while(|record| record.anchor.byte_offset() == start).count()
                }
                None if start < end_of_text => 0,
                None => return None,
            };
            let (piece, rest) = records.split_at(count);
            let end = rest.first().map_or(end_of_text, |next| next.anchor.byte_offset());
            let piece = DecodedText {
                text: self.text[start as usize..end as usize].to_owned(),
                attributions: piece
                    .iter()
                    .map(|attribution| TokenAttribution {
                        anchor: attribution.anchor.offset_by(-i64::from(start)),
                        ..*attribution
                    })
                    .collect(),
            };
            (records, start) = (rest, end);
            Some(piece)
        })
    }

    /// Return a copy of the prefix `[0, len)` with the attributions
    /// [`Self::drain_prefix`] would move into it, leaving `self` unchanged.
    #[must_use]
    pub fn prefix(&self, len: usize) -> DecodedText {
        let mut prefix = DecodedText::default();
        prefix.append_prefix(self, len);
        prefix
    }

    /// Append a copy of the prefix `[0, len)` of `source` with the
    /// attributions [`Self::drain_prefix`] would move into it, rebasing their
    /// anchors.
    pub fn append_prefix(&mut self, source: &DecodedText, len: usize) {
        let byte_offset = offset_as_u32(self.text.len());
        let _combined_len =
            byte_offset.checked_add(offset_as_u32(len)).expect("decoded text exceeds 4 GiB");
        self.text.push_str(&source.text[..len]);
        let len = offset_as_u32(len);
        self.attributions.extend(
            source
                .attributions
                .iter()
                .take_while(|attribution| attribution.anchor.is_before(len))
                .map(|attribution| TokenAttribution {
                    anchor: attribution.anchor.offset_by(i64::from(byte_offset)),
                    ..*attribution
                }),
        );
    }

    /// Append another decoded fragment, rebasing its token anchors.
    pub fn append(&mut self, other: Self) {
        if self.is_fully_empty() {
            *self = other;
            return;
        }

        let byte_offset = offset_as_u32(self.text.len());
        let other_len = offset_as_u32(other.text.len());
        let _combined_len = byte_offset.checked_add(other_len).expect("decoded text exceeds 4 GiB");

        self.text.push_str(&other.text);
        self.attributions.extend(other.attributions.into_iter().map(|attribution| {
            TokenAttribution {
                anchor: attribution.anchor.offset_by(i64::from(byte_offset)),
                ..attribution
            }
        }));
    }
}

#[derive(Clone, Copy, Debug)]
enum PendingAnchor {
    Unresolved,
    Resolved(TokenAnchor),
}

#[derive(Clone, Copy, Debug)]
struct PendingAttribution {
    token_id: u32,
    anchor: PendingAnchor,
}

/// Cumulative decoded text plus the attribution state needed to emit local
/// chunks.
#[derive(Default)]
pub(super) struct AttributedTextBuffer {
    text: String,
    emitted_byte_offset: usize,
    attributions: Vec<PendingAttribution>,
    emitted_attribution_count: usize,
    pending_start: Option<usize>,
}

impl AttributedTextBuffer {
    /// Record a token awaiting visible decoded output.
    pub(super) fn record_pending_token(&mut self, token_id: u32) {
        self.pending_start.get_or_insert(self.attributions.len());
        self.attributions.push(PendingAttribution {
            token_id,
            anchor: PendingAnchor::Unresolved,
        });
    }

    /// Record a token that produced no visible decoded output.
    pub(super) fn record_zero_width_token(&mut self, token_id: u32) {
        self.attributions.push(PendingAttribution {
            token_id,
            anchor: PendingAnchor::Resolved(TokenAnchor::ZeroWidth {
                byte_offset: offset_as_u32(self.text.len()),
            }),
        });
    }

    /// Append visible text and anchor pending tokens at its start.
    pub(super) fn append_visible_text(&mut self, text: &str) {
        let byte_offset = offset_as_u32(self.text.len());
        if let Some(pending_start) = self.pending_start.take() {
            for attribution in &mut self.attributions[pending_start..] {
                if matches!(attribution.anchor, PendingAnchor::Unresolved) {
                    attribution.anchor =
                        PendingAnchor::Resolved(TokenAnchor::Visible { byte_offset });
                }
            }
        }
        self.text.push_str(text);
    }

    /// Resolve remaining pending tokens at the current text boundary.
    pub(super) fn resolve_pending_zero_width(&mut self) {
        let Some(pending_start) = self.pending_start.take() else {
            return;
        };
        let byte_offset = offset_as_u32(self.text.len());
        for attribution in &mut self.attributions[pending_start..] {
            if matches!(attribution.anchor, PendingAnchor::Unresolved) {
                attribution.anchor =
                    PendingAnchor::Resolved(TokenAnchor::ZeroWidth { byte_offset });
            }
        }
    }

    /// Emit the decoded text and resolved attributions not emitted yet.
    pub(super) fn take_ready(&mut self) -> Option<DecodedText> {
        let chunk_start = self.emitted_byte_offset;
        let attribution_end = self.emitted_attribution_count
            + self.attributions[self.emitted_attribution_count..]
                .iter()
                .take_while(|attribution| matches!(attribution.anchor, PendingAnchor::Resolved(_)))
                .count();

        if self.text.len() == chunk_start && attribution_end == self.emitted_attribution_count {
            return None;
        }

        let chunk_start_u32 = offset_as_u32(chunk_start);
        let attributions = self.attributions[self.emitted_attribution_count..attribution_end]
            .iter()
            .zip(self.emitted_attribution_count..)
            .map(|(attribution, position)| {
                let PendingAnchor::Resolved(anchor) = attribution.anchor else {
                    unreachable!("ready attributions must be resolved")
                };
                TokenAttribution {
                    token_id: attribution.token_id,
                    position: offset_as_u32(position),
                    anchor: anchor.offset_by(-i64::from(chunk_start_u32)),
                }
            })
            .collect();
        let text = self.text[chunk_start..].to_string();

        self.emitted_byte_offset = self.text.len();
        self.emitted_attribution_count = attribution_end;
        Some(DecodedText { text, attributions })
    }

    /// Emit the final chunk and take the complete decoded output.
    pub(super) fn finish(&mut self) -> (Option<DecodedText>, DecodedText) {
        let last_chunk = self.take_ready();
        let attributions = take(&mut self.attributions)
            .into_iter()
            .zip(0..)
            .map(|(attribution, position)| {
                let PendingAnchor::Resolved(anchor) = attribution.anchor else {
                    unreachable!("finish requires every attribution to be resolved")
                };
                TokenAttribution {
                    token_id: attribution.token_id,
                    position,
                    anchor,
                }
            })
            .collect();
        let full = DecodedText {
            text: take(&mut self.text),
            attributions,
        };
        self.emitted_byte_offset = 0;
        self.emitted_attribution_count = 0;
        self.pending_start = None;
        (last_chunk, full)
    }
}

fn offset_as_u32(offset: usize) -> u32 {
    u32::try_from(offset).expect("decoded text exceeds 4 GiB")
}

#[cfg(test)]
mod tests;
