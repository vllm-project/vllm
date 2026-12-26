// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Stop-string matching on decoded text.

use vllm_tokenizer::DecodedText;

/// Finds the first stop string completed in decoded text, and holds back the
/// text that a match could still cut off: the longest end of the text that
/// begins a stop string.
pub(super) struct StopStringMatcher {
    stops: Vec<StopString>,
    include_in_output: bool,
    held: DecodedText,
}

impl StopStringMatcher {
    pub(super) fn new(stops: Vec<String>, include_in_output: bool) -> Self {
        Self {
            stops: stops.into_iter().map(StopString::new).collect(),
            include_in_output,
            held: DecodedText::default(),
        }
    }

    /// Take the text of one token and return what can be released now, already
    /// cut if the token completed a stop string, with that stop string.
    ///
    /// The stop string completed earliest in the text wins, whatever the token
    /// boundaries, and the first in the list among those completed together. A
    /// stop string completed while `can_match` is false is ignored for good,
    /// but one that only begins there can still match later.
    pub(super) fn push(
        &mut self,
        piece: DecodedText,
        can_match: bool,
    ) -> (DecodedText, Option<String>) {
        let piece_start = self.held.text.len();
        self.held.append(piece);

        for (offset, byte) in self.held.text.bytes().enumerate().skip(piece_start) {
            for stop in &mut self.stops {
                if stop.advance(byte) && can_match {
                    let end = offset + 1;
                    let stop_str = stop.text.clone();
                    self.held.truncate(match self.include_in_output {
                        true => end,
                        false => end - stop_str.len(),
                    });
                    return (self.flush(), Some(stop_str));
                }
            }
        }

        let hold = match self.include_in_output {
            true => 0,
            false => self.stops.iter().map(|stop| stop.matched).max().unwrap_or(0),
        };
        let released = self.held.drain_prefix(self.held.text.len() - hold);
        (released, None)
    }

    /// Release the held text and forget the text matched so far, at the end of
    /// the text or where the next piece does not continue it.
    pub(super) fn flush(&mut self) -> DecodedText {
        for stop in &mut self.stops {
            stop.matched = 0;
        }
        self.held.take()
    }
}

/// One stop string and how much of it the text ends with, tracked with the
/// Knuth-Morris-Pratt algorithm, so the cost per byte of text does not depend on
/// the length of the stop string.
struct StopString {
    text: String,
    /// For the first `i + 1` bytes of `text`, the length of the longest shorter
    /// prefix they end with: where to go on when the next byte does not match.
    fallbacks: Vec<usize>,
    /// Length of the longest prefix, short of the whole stop string, that the
    /// text ends with.
    matched: usize,
}

impl StopString {
    fn new(text: String) -> Self {
        let mut this = Self {
            text,
            fallbacks: vec![0],
            matched: 0,
        };
        // Matching the stop string against itself from its second byte finds the
        // fallback of each prefix from those of the shorter ones.
        for i in 1..this.text.len() {
            this.advance(this.text.as_bytes()[i]);
            this.fallbacks.push(this.matched);
        }
        this.matched = 0;
        this
    }

    /// Take the next byte of the text, and return whether it completes the stop
    /// string. An empty stop string never completes.
    fn advance(&mut self, byte: u8) -> bool {
        let stop = self.text.as_bytes();
        while stop.get(self.matched) != Some(&byte) {
            if self.matched == 0 {
                return false;
            }
            self.matched = self.fallbacks[self.matched - 1];
        }
        self.matched += 1;
        let completed = self.matched == stop.len();
        if completed {
            self.matched = self.fallbacks[self.matched - 1];
        }
        completed
    }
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
    fn hold_back_splits_text_without_repeating_token() {
        let mut matcher = StopStringMatcher::new(vec!["cd!".to_string()], false);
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

    /// Push `pieces` until one completes a stop string, and return all released
    /// text with the matched stop string.
    fn run(stops: &[&str], pieces: &[&str]) -> (String, Option<String>) {
        let stops = stops.iter().map(|stop| stop.to_string()).collect();
        let mut matcher = StopStringMatcher::new(stops, false);
        let mut text = String::new();
        for &piece in pieces {
            let (released, matched) = matcher.push(DecodedText::unattributed(piece), true);
            text.push_str(&released.text);
            if matched.is_some() {
                return (text, matched);
            }
        }
        text.push_str(&matcher.flush().text);
        (text, None)
    }

    #[test]
    fn finds_the_first_completed_stop_string() {
        for (stops, output, text, matched) in [
            (&["wor"][..], "say wor", "say ", Some("wor")),
            (&["say"], "say wor", "", Some("say")),
            (&["abc"], "abc", "", Some("abc")),
            (&["!"], "hello!", "hello", Some("!")),
            (&["xyz", "wor"], "say wor", "say ", Some("wor")),
            (&["xyz"], "say wor", "say wor", None),
            (&["\n"], "Answer\n\n", "Answer", Some("\n")),
            (&["世界"], "你好世界", "你好", Some("世界")),
            // An empty stop string is ignored.
            (&["", "world"], "hello", "hello", None),
            // The one that completes first wins, in either list order and even
            // when it starts later.
            (&["a", "is"], " The user is a", " The user ", Some("is")),
            (&["is", "a"], " The user is a", " The user ", Some("is")),
            (&["abc", "b"], "abc", "a", Some("b")),
            // Completed by the same byte, the first in the list wins.
            (&["ab", "b"], "ab", "", Some("ab")),
            (&["b", "ab"], "ab", "a", Some("b")),
            // The match begins inside a longer false start.
            (&["aab"], "aaab", "a", Some("aab")),
            (&["ababc"], "abababc!", "ab", Some("ababc")),
        ] {
            let expected = (text.to_string(), matched.map(str::to_string));
            // The same whether the text comes at once or by character.
            assert_eq!(run(stops, &[output]), expected, "{stops:?} {output:?}");
            let chars: Vec<_> = output.split_inclusive(|_| true).collect();
            assert_eq!(run(stops, &chars), expected, "{stops:?} {output:?}");
        }
    }

    #[test]
    fn ignored_match_can_begin_a_later_one() {
        let mut matcher = StopStringMatcher::new(vec!["aba".to_string()], false);
        let released = matcher.push(DecodedText::unattributed("xaba"), false);
        assert_eq!(released, (DecodedText::unattributed("xab"), None));
        let released = matcher.push(DecodedText::unattributed("ba"), true);
        assert_eq!(
            released,
            (DecodedText::unattributed(""), Some("aba".to_string()))
        );
    }
}
