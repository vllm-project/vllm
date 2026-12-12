// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Control tokens spelled out with ordinary tokens.
//!
//! Follows `token_ids.py` in Transformers `chat_parsing`: a control token the
//! model generated as its token keeps its spelling, so delimiters match it as
//! in text parsing. When the model spells one out with ordinary tokens (e.g.
//! quoting `<|end|>` in its answer), [`MARKER`] goes between its characters,
//! so no boundary or content-parser delimiter can match it, and the parser
//! strips the markers from everything it emits. Control tokens are the ones
//! `apply_chat_template(..., sanitize_control_tokens=True)` protects.
//!
//! Where Transformers decodes token IDs itself, this reads the token
//! attribution of the decoded text: a spelling is generated when one token of
//! that control token's ID starts at its first byte.

use std::borrow::Cow;
use std::collections::HashMap;
use std::iter::Peekable;
use std::mem::take;
use std::ops::Range;
use std::slice;

use regex::Regex;
use vllm_tokenizer::{DecodedText, TokenAnchor, TokenAttribution};

/// Inserted between the characters of spelled-out control tokens. A Unicode
/// noncharacter, reserved for internal use, so model output does not contain it.
pub(super) const MARKER: char = '\u{FDD2}';

/// The control tokens of a checkpoint, with their token IDs.
#[derive(Debug)]
pub(super) struct ControlTokens {
    ids: HashMap<String, u32>,
    /// Matches any control-token spelling, longest first.
    spellings: Regex,
    /// The longest spelling, in bytes.
    longest: usize,
    /// The first characters of the spellings.
    first_chars: Vec<char>,
}

impl ControlTokens {
    /// Compile `tokens`, as `(spelling, ID)` pairs; `None` when there are none.
    pub(super) fn new(tokens: impl IntoIterator<Item = (String, u32)>) -> Option<Self> {
        let ids: HashMap<String, u32> =
            tokens.into_iter().filter(|(spelling, _)| !spelling.is_empty()).collect();
        if ids.is_empty() {
            return None;
        }
        let mut spellings: Vec<&str> = ids.keys().map(String::as_str).collect();
        spellings.sort_by_key(|spelling| std::cmp::Reverse(spelling.len()));
        let pattern = spellings.iter().map(|spelling| regex::escape(spelling)).collect::<Vec<_>>();
        let mut first_chars: Vec<char> =
            spellings.iter().filter_map(|spelling| spelling.chars().next()).collect();
        first_chars.sort_unstable();
        first_chars.dedup();
        Some(Self {
            longest: spellings[0].len(),
            first_chars,
            spellings: Regex::new(&pattern.join("|")).expect("escaped literals compile"),
            ids,
        })
    }

    /// Defuse the spelled-out control tokens of `tail` followed by `delta`.
    ///
    /// Unless `last`, text that could still become a spelled-out control token
    /// stays in `tail` until later input decides.
    pub(super) fn defuse(
        &self,
        tail: &mut DecodedText,
        delta: DecodedText,
        last: bool,
    ) -> DecodedText {
        let mut text = take(tail);
        text.append(delta);
        // Text up to a generated control token is final.
        let mut generated_end = 0;
        let mut spelled = Vec::new();
        let mut tokens = text.attributions.iter().peekable();
        for found in self.spellings.find_iter(&text.text) {
            if self.is_generated(&mut tokens, found.as_str(), found.start()) {
                generated_end = found.end();
            } else {
                spelled.push(found.range());
            }
        }
        let mut ready_len = text.text.len();
        if !last {
            let held = self.held_start(&text.text, generated_end);
            // Never cut through a complete spelling, so that it is defused whole later.
            ready_len = spelled
                .iter()
                .find(|range| range.start < held && held < range.end)
                .map_or(held, |range| range.start);
        }
        spelled.retain(|range| range.end <= ready_len);
        let ready = text.drain_prefix(ready_len);
        *tail = text;
        if spelled.is_empty() {
            return ready;
        }
        insert_markers(ready, &spelled)
    }

    /// Whether the control token `spelling` at byte `start` was generated as
    /// its token, `tokens` being the text's attributions from before `start`.
    fn is_generated(
        &self,
        tokens: &mut Peekable<slice::Iter<'_, TokenAttribution>>,
        spelling: &str,
        start: usize,
    ) -> bool {
        let id = self.ids[spelling];
        let start = start as u32;
        // Anchors are in generation order, so their offsets never decrease.
        while tokens.next_if(|attribution| offset(attribution) < start).is_some() {}
        tokens
            .clone()
            .take_while(|attribution| offset(attribution) == start)
            .any(|attribution| {
                attribution.token_id == id
                    && matches!(attribution.anchor, TokenAnchor::Visible { .. })
            })
    }

    /// Where the longest suffix of `text` that could still become a control
    /// token starts, at or after `from`; `text.len()` when there is none.
    fn held_start(&self, text: &str, from: usize) -> usize {
        let window = text.ceil_char_boundary(text.len().saturating_sub(self.longest - 1).max(from));
        text[window..]
            .char_indices()
            .filter(|(_, character)| self.first_chars.contains(character))
            .map(|(at, _)| window + at)
            .find(|at| {
                let rest = &text[*at..];
                self.ids
                    .keys()
                    .any(|spelling| spelling.len() > rest.len() && spelling.starts_with(rest))
            })
            .unwrap_or(text.len())
    }
}

/// `piece` with [`MARKER`] between the characters of each of the sorted,
/// disjoint `spelled` ranges, its token anchors moved with their characters.
fn insert_markers(piece: DecodedText, spelled: &[Range<usize>]) -> DecodedText {
    let DecodedText {
        text: original,
        mut attributions,
    } = piece;
    let mut text = String::with_capacity(original.len() + 4 * MARKER.len_utf8() * spelled.len());
    let mut cursor = 0;
    for range in spelled {
        text.push_str(&original[cursor..range.start]);
        for (index, character) in original[range.clone()].chars().enumerate() {
            if index > 0 {
                text.push(MARKER);
            }
            text.push(character);
        }
        cursor = range.end;
    }
    text.push_str(&original[cursor..]);
    // Markers inserted in the ranges before the current anchor.
    let mut markers = 0;
    let mut ranges = spelled.iter().peekable();
    move_anchors(&mut attributions, |offset| {
        let offset_bytes = offset as usize;
        while let Some(range) = ranges.next_if(|range| range.end <= offset_bytes) {
            markers += original[range.clone()].chars().count() - 1;
        }
        // A marker goes before every character of a range but the first.
        let within = ranges.peek().filter(|range| range.start < offset_bytes).map_or(0, |range| {
            original[range.start..offset_bytes].chars().count()
        });
        offset + ((markers + within) * MARKER.len_utf8()) as u32
    });
    DecodedText { text, attributions }
}

/// `piece` without markers, its token anchors moved with their characters.
pub(super) fn strip_markers(piece: DecodedText) -> DecodedText {
    if !piece.text.contains(MARKER) {
        return piece;
    }
    let DecodedText {
        text,
        mut attributions,
    } = piece;
    let mut markers = text.match_indices(MARKER).peekable();
    let mut before = 0;
    move_anchors(&mut attributions, |offset| {
        while markers.next_if(|(at, _)| (*at as u32) < offset).is_some() {
            before += 1;
        }
        offset - (before * MARKER.len_utf8()) as u32
    });
    DecodedText {
        text: text.replace(MARKER, ""),
        attributions,
    }
}

/// Map the byte offsets of `attributions` by `moved`, in order.
fn move_anchors(attributions: &mut [TokenAttribution], mut moved: impl FnMut(u32) -> u32) {
    for attribution in attributions {
        let (TokenAnchor::Visible { byte_offset } | TokenAnchor::ZeroWidth { byte_offset }) =
            &mut attribution.anchor;
        *byte_offset = moved(*byte_offset);
    }
}

/// `text` without markers.
pub(super) fn strip_marker_str(text: &str) -> Cow<'_, str> {
    if text.contains(MARKER) {
        Cow::Owned(text.replace(MARKER, ""))
    } else {
        Cow::Borrowed(text)
    }
}

/// The byte offset of a token anchor.
fn offset(attribution: &TokenAttribution) -> u32 {
    match attribution.anchor {
        TokenAnchor::Visible { byte_offset } | TokenAnchor::ZeroWidth { byte_offset } => {
            byte_offset
        }
    }
}
