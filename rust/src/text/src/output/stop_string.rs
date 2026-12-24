// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Stop-string matching on decoded text.

use vllm_tokenizer::DecodedText;

/// Finds the first stop string completed in decoded text, and holds back the
/// text that a match could still cut off.
pub(super) struct StopStringMatcher {
    stops: Vec<String>,
    include_in_output: bool,
    /// All text since the last flush.
    text: String,
    /// The end of `text` that is not released yet.
    held: DecodedText,
}

impl StopStringMatcher {
    pub(super) fn new(stops: Vec<String>, include_in_output: bool) -> Self {
        Self {
            stops,
            include_in_output,
            text: String::new(),
            held: DecodedText::default(),
        }
    }

    /// Take the text of one token and return what can be released now, already
    /// cut if the token completed a stop string, with that stop string.
    ///
    /// A stop string completed while `can_match` is false is ignored for good,
    /// but one that only begins there can still match later.
    pub(super) fn push(
        &mut self,
        piece: DecodedText,
        can_match: bool,
    ) -> (DecodedText, Option<String>) {
        let new_bytes = piece.text.len();
        self.text.push_str(&piece.text);
        self.held.append(piece);

        if can_match
            && let Some((idx, off)) = matches_stop_string(&self.stops, &self.text, new_bytes)
        {
            let stop_str = self.stops[idx].clone();
            let end = match self.include_in_output {
                true => off + stop_str.len(),
                false => off,
            };
            let held_start = self.text.len() - self.held.text.len();
            self.held.truncate(end - held_start);
            return (self.flush(), Some(stop_str));
        }

        let cutoff = self.held.text.len().saturating_sub(self.min_bytes_to_buffer());
        // Ensure we split at a utf-8 char boundary.
        let cutoff = self.held.text.floor_char_boundary(cutoff);
        (self.held.drain_prefix(cutoff), None)
    }

    /// Release the held text and forget the text matched so far, at the end of
    /// the text or where the next piece does not continue it.
    pub(super) fn flush(&mut self) -> DecodedText {
        self.text.clear();
        self.held.take()
    }

    /// If we are excluding stop strings from output, we need to buffer
    /// the output so that we don't return the beginning of a stop string
    /// when streaming the outputs.
    fn min_bytes_to_buffer(&self) -> usize {
        match self.include_in_output {
            true => 0,
            false => self.stops.iter().map(|ss| ss.len()).max().unwrap_or(1).saturating_sub(1),
        }
    }
}

/// If stop string matches, returns tuple
/// (index into stop string vec, byte index of first byte of stop string in
/// output)
///
/// When several stop strings match within the newly generated text (for example
/// when a step appends multiple tokens, or one token decodes to several
/// characters), the stop string that completes earliest in the text is selected,
/// so the result matches appending one character at a time. Ties are broken by
/// stop-list order.
fn matches_stop_string(stops: &[String], output: &str, new_bytes: usize) -> Option<(usize, usize)> {
    // We compare byte subslices to avoid utf8 boundary problem
    let output = output.as_bytes();
    let next_off = (output.len() + 1) - new_bytes;
    stops
        .iter()
        .map(|ss| (ss.as_bytes(), ss.len(), next_off.saturating_sub(ss.len())))
        .enumerate()
        .filter_map(|(ss_idx, (ss, len, start_off))| {
            if len == 0 {
                return None;
            }
            output[start_off..]
                .windows(len)
                .position(|w| w == ss)
                .map(|pos| (ss_idx, start_off + pos, start_off + pos + len))
        })
        // `min_by_key` keeps the first minimum, so ties fall back to stop-list order.
        .min_by_key(|&(_, _, end)| end)
        .map(|(ss_idx, start, _)| (ss_idx, start))
}

#[cfg(test)]
mod tests {
    use vllm_tokenizer::{TokenAnchor, TokenAttribution};

    use super::*;

    fn decoded(text: &str, anchors: &[TokenAnchor]) -> DecodedText {
        DecodedText {
            text: text.to_string(),
            attributions: anchors
                .iter()
                .map(|&anchor| TokenAttribution {
                    token_id: 1,
                    position: 0,
                    anchor,
                })
                .collect(),
        }
    }

    fn visible(byte_offset: u32) -> TokenAnchor {
        TokenAnchor::Visible { byte_offset }
    }

    #[test]
    fn hold_back_splits_text_at_character_boundaries() {
        // A cutoff inside a multibyte character holds the whole character back.
        for (input, stop, streamed, pending) in [
            ("Hello!", "1234", "Hel", "lo!"),
            ("你好A", "123", "你", "好A"),
        ] {
            let mut matcher = StopStringMatcher::new(vec![stop.to_string()], false);
            let mut chunks = String::new();
            for ch in input.chars() {
                let (released, matched) = matcher.push(DecodedText::unattributed(ch), true);
                assert_eq!(matched, None);
                chunks.push_str(&released.text);
            }
            assert_eq!(chunks, streamed);
            assert_eq!(matcher.flush().text, pending);
        }
    }

    #[test]
    fn hold_back_splits_text_without_repeating_token() {
        let mut matcher = StopStringMatcher::new(vec!["123".to_string()], false);
        assert_eq!(
            matcher.push(decoded("abcd", &[visible(0)]), true),
            (decoded("ab", &[visible(0)]), None)
        );
        assert_eq!(matcher.flush(), decoded("cd", &[]));
    }

    #[test]
    fn truncation_converts_fully_removed_token_to_zero_width() {
        let mut matcher = StopStringMatcher::new(vec!["<stop>".to_string()], false);
        let mut output = matcher.push(decoded("ab", &[visible(0)]), true).0;
        output.append(matcher.push(decoded("<stop>", &[visible(0)]), true).0);
        assert_eq!(
            output,
            decoded(
                "ab",
                &[visible(0), TokenAnchor::ZeroWidth { byte_offset: 2 }]
            )
        );
    }

    #[test]
    fn truncation_inside_token_retains_first_byte_anchor() {
        let mut matcher = StopStringMatcher::new(vec!["cd".to_string()], false);
        assert_eq!(
            matcher.push(decoded("abcd", &[visible(0)]), true),
            (decoded("ab", &[visible(0)]), Some("cd".to_string()))
        );
    }

    #[test]
    fn stop_string_matches_at_end() {
        let stops = vec!["wor".to_string()];
        // Output: "say wor", last byte 'r' was just added (new_bytes=1)
        let result = matches_stop_string(&stops, "say wor", 1);
        assert_eq!(result, Some((0, 4)));
    }

    #[test]
    fn stop_string_no_match() {
        let stops = vec!["xyz".to_string()];
        let result = matches_stop_string(&stops, "say wor", 1);
        assert_eq!(result, None);
    }

    #[test]
    fn stop_string_matches_first_of_multiple() {
        let stops = vec!["wor".to_string(), "say".to_string()];
        // Only "wor" can complete in the 1-new-byte window; the "say" at index 0
        // is behind the window start and is not a candidate.
        let result = matches_stop_string(&stops, "say wor", 1);
        assert_eq!(result, Some((0, 4)));
    }

    /// Several stop strings can land in the same window when a step appends
    /// multiple tokens (speculative decoding) or when one token decodes to
    /// several characters. The earliest-completing one must win over stop-list
    /// order, so that a batched step agrees with character-at-a-time appending.
    #[test]
    fn stop_string_earliest_completing_wins_regardless_of_list_order() {
        // " The user is a": " is a" (5 bytes) was appended in one step. Both
        // "is" (index 10, completes at 12) and " a" (index 12, completes at 14)
        // land in the window. "is" completes earlier, so it wins either order.
        for stops in [vec!["a", "is"], vec!["is", "a"]] {
            let owned: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
            let is_idx = stops.iter().position(|s| *s == "is").unwrap();
            let result = matches_stop_string(&owned, " The user is a", " is a".len());
            assert_eq!(result, Some((is_idx, 10)), "stop list order {stops:?}");
        }
    }

    /// Both stops complete at the same offset, so stop-list order decides. This
    /// pins `min_by_key`'s first-minimum behavior, which is what implements the
    /// tie-break.
    #[test]
    fn stop_string_ties_broken_by_list_order() {
        for (stops, expected) in [(vec!["ab", "b"], (0, 0)), (vec!["b", "ab"], (0, 1))] {
            let owned: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
            let result = matches_stop_string(&owned, "ab", "ab".len());
            assert_eq!(result, Some(expected), "stop list order {stops:?}");
        }
    }

    #[test]
    fn stop_string_completion_position_not_start_position() {
        // "b" starts later than "abc" but completes earlier, so it must win.
        let stops = vec!["abc".to_string(), "b".to_string()];
        let result = matches_stop_string(&stops, "abc", 3);
        assert_eq!(result, Some((1, 1)));
    }

    #[test]
    fn stop_string_matches_second_of_multiple() {
        let stops = vec!["xyz".to_string(), "wor".to_string()];
        let result = matches_stop_string(&stops, "say wor", 1);
        assert_eq!(result, Some((1, 4)));
    }

    #[test]
    fn stop_string_matches_with_multiple_new_bytes() {
        let stops = vec!["wor".to_string()];
        // "say wor" where last 3 bytes "wor" were added at once
        let result = matches_stop_string(&stops, "say wor", 3);
        assert_eq!(result, Some((0, 4)));
    }

    #[test]
    fn stop_string_matches_leftmost_with_multiple_new_bytes() {
        let stops = vec!["\n".to_string()];
        let result = matches_stop_string(&stops, "Answer\n\n", 2);
        assert_eq!(result, Some((0, 6)));
    }

    #[test]
    fn stop_string_matches_at_beginning() {
        let stops = vec!["say".to_string()];
        let result = matches_stop_string(&stops, "say wor", 7);
        assert_eq!(result, Some((0, 0)));
    }

    #[test]
    fn stop_string_exact_output() {
        let stops = vec!["abc".to_string()];
        let result = matches_stop_string(&stops, "abc", 3);
        assert_eq!(result, Some((0, 0)));
    }

    #[test]
    fn stop_string_single_char() {
        let stops = vec!["!".to_string()];
        let result = matches_stop_string(&stops, "hello!", 1);
        assert_eq!(result, Some((0, 5)));
    }

    #[test]
    fn stop_string_not_in_new_bytes_region() {
        let stops = vec!["say".to_string()];
        // "say" is in the output but before the new byte region.
        // new_bytes=1 means only 'r' was added; "say" ended at byte 3,
        // but the search window starts at next_off - stop_len = 7+1-1 - 3 = 4.
        let result = matches_stop_string(&stops, "say wor", 1);
        assert_eq!(result, None);
    }

    #[test]
    fn stop_string_empty_list() {
        let stops: Vec<String> = vec![];
        let result = matches_stop_string(&stops, "hello", 1);
        assert_eq!(result, None);
    }

    #[test]
    fn empty_stop_string_is_ignored_by_matcher() {
        let stops = vec!["".to_string(), "world".to_string()];
        let result = matches_stop_string(&stops, "hello", 1);
        assert_eq!(result, None);
    }

    #[test]
    fn stop_string_multibyte_utf8() {
        let stops = vec!["世界".to_string()];
        // "你好世界" is 12 bytes: 你(3) + 好(3) + 世(3) + 界(3)
        // "世界" starts at byte 6
        let result = matches_stop_string(&stops, "你好世界", 3);
        assert_eq!(result, Some((0, 6)));
    }
}
