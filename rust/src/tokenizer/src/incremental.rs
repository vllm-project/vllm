// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::ops::Range;

use crate::{Result, Tokenizer};

mod attribution;
mod bytes;

use attribution::AttributedTextBuffer;
pub use attribution::{DecodedText, TokenAnchor, TokenAttribution};
pub(crate) use bytes::ByteDecodeStream;

/// Stateful incremental decoder that emits text chunks one token at a time.
pub trait IncrementalDecoder: Send {
    /// Push one generated token and return how many new string bytes were
    /// added.
    fn push_token(&mut self, token_id: u32) -> Result<usize>;

    /// Return the text that pushing `token_id` now would release, without
    /// pushing it. A special token the output skips gives its spelling
    /// instead, like Python's `convert_ids_list_to_tokens`.
    ///
    /// Every candidate at one position is previewed on the same history of
    /// pushed tokens. May finish lazy prompt seeding, which never changes the
    /// output.
    fn preview_token(&mut self, token_id: u32) -> Result<String>;

    /// Consume any text which is currently ready.
    fn next_chunk(&mut self) -> Option<DecodedText>;

    /// Flush any remaining buffered text that has not yet been emitted.
    ///
    /// Called after the final generated token to force out buffered/incomplete
    /// fragments.
    fn flush(
        &mut self,
        truncate_output_to: Option<usize>,
    ) -> Result<(Option<DecodedText>, DecodedText)>;

    /// Return cumulative decoded text so far.
    fn output(&self) -> &str;
}

/// [`IncrementalDecoder`] built on [`Tokenizer::decode()`] with prefix-diffing.
///
/// This is the same sliding-window algorithm used by `tokenizers::DecodeStream`
pub(crate) struct DecodeStream<'a, T: Tokenizer + ?Sized> {
    tokenizer: &'a T,
    skip_special_tokens: bool,
    min_bytes_to_buffer: usize,
    // mutated state
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    prefix_seeded: bool,
    /// Joint decode from the last `push_token` that left tokens pending, i.e.
    /// `decode(context ++ pending)`. Used to split the pending group from the
    /// next token when that token provably does not merge with it.
    pending_string: Option<String>,
    decoded: AttributedTextBuffer,
}

impl<'a, T: Tokenizer + ?Sized> DecodeStream<'a, T> {
    pub(crate) fn new(
        tokenizer: &'a T,
        prompt_token_ids: &[u32],
        skip_special_tokens: bool,
        min_bytes_to_buffer: usize,
    ) -> Self {
        Self {
            tokenizer,
            skip_special_tokens,
            min_bytes_to_buffer,
            ids: prompt_token_ids.to_vec(),
            prefix: String::new(),
            prefix_index: 0,
            prefix_seeded: prompt_token_ids.is_empty(),
            pending_string: None,
            decoded: AttributedTextBuffer::default(),
        }
    }
}

/// Try a short tail suffix first (covers a CJK glyph straddling 1-2 token
/// boundaries); beyond 6 tokens the fallback full-prompt decode is no worse
/// than baseline so widening the sweep just adds overhead.
const SAFE_SUFFIX_MIN: usize = 4;
const SAFE_SUFFIX_MAX: usize = 6;

/// A UTF-8 character has at most 3 bytes before its last, and every token
/// that decodes to text holds at least one byte.
const MAX_PARTIAL_CHAR_TOKENS: usize = 3;

/// The most U+FFFD an incomplete character decodes to: byte fallback gives one
/// per byte, and a character has at most 3 bytes before its last.
const MAX_PENDING_REPLACEMENTS: usize = 3;

impl<T: Tokenizer + ?Sized> DecodeStream<'_, T> {
    /// Decide whether `token_id` can be anchored at its own first byte inside
    /// `new_chunk`, separately from the older tokens still pending.
    ///
    /// Pending tokens (an incomplete UTF-8 sequence, or text still empty in
    /// context) normally share one anchor with the token that completes them,
    /// because the tokenizer only defines their joint decode. That sharing is
    /// wrong when the new token does *not* merge with them, e.g. a stray
    /// incomplete byte followed by a special token or plain ASCII: the joint
    /// decode is then exactly `decode(pending) ++ decode([token_id])`, and the
    /// new token's first byte is known. Returns that split offset, or `None`
    /// when the tokens merge (byte fallback completing a character), when
    /// nothing is pending, or when the isolated decode is not provably
    /// consistent with the joint one. `pending` is the joint decode kept from the
    /// push that left tokens pending. Decoded text is never changed by this;
    /// only anchor placement is.
    fn pending_group_split(
        &self,
        pending: Option<&str>,
        token_id: u32,
        new_chunk: &str,
    ) -> Result<Option<usize>> {
        let Some(pending) = pending else {
            return Ok(None);
        };
        let prefix_len = self.prefix.len();
        let pending_chunk = &pending[pending.floor_char_boundary(prefix_len)..];
        // Empty pending text: today's shared anchor is already this token's first
        // byte. Not a prefix: the new token completed the pending character.
        if pending_chunk.is_empty() || !new_chunk.starts_with(pending_chunk) {
            return Ok(None);
        }
        let own = self.tokenizer.decode(&[token_id], self.skip_special_tokens)?;
        // Bytes of this token still pending are not in `new_chunk` yet.
        let own = &own[..determined_len(&own)];
        let independent = !own.is_empty()
            && new_chunk.len() == pending_chunk.len() + own.len()
            && new_chunk.ends_with(own);
        Ok(independent.then_some(pending_chunk.len()))
    }

    /// Decode prompt-only context for prefix seeding.
    ///
    /// Prompt ids may come from the model vocabulary rather than the local
    /// tokenizer vocabulary. For this seeding path, ids that cannot be mapped
    /// back to raw token text are dropped before retrying strict decode.
    fn decode_prompt_context(&self, ids: &[u32]) -> Result<(String, Vec<u32>)> {
        match self.tokenizer.decode(ids, self.skip_special_tokens) {
            Ok(decoded) => Ok((decoded, ids.to_vec())),
            Err(error) => {
                let filtered = ids
                    .iter()
                    .copied()
                    .filter(|&id| self.tokenizer.id_to_token(id).is_some())
                    .collect::<Vec<_>>();
                if filtered.len() == ids.len() {
                    return Err(error);
                }
                self.tokenizer
                    .decode(&filtered, self.skip_special_tokens)
                    .map(|decoded| (decoded, filtered))
            }
        }
    }

    /// Seed the prefix from the prompt context before the first generated
    /// token is pushed or previewed.
    fn ensure_seeded(&mut self) -> Result<()> {
        if !self.prefix_seeded && !self.ids.is_empty() {
            self.seed_prefix()?;
            self.prefix_seeded = true;
        }
        Ok(())
    }

    /// Return the range of `string`, the decode of `self.ids` with one more
    /// token, that the token releases: the determined text past the prefix,
    /// or `None` when there is none yet.
    fn release_range(&self, string: &str) -> Option<Range<usize>> {
        let prefix_len = self.prefix.len();
        // Byte fallback decodes a whole byte run as U+FFFD until it is valid,
        // which also replaces released text; nothing is determined then.
        let end = if string.starts_with(&self.prefix) {
            determined_len(string)
        } else {
            string.trim_end_matches('\u{FFFD}').len()
        };
        // Ensure we split at a utf-8 char boundary.
        (end > prefix_len).then(|| string.floor_char_boundary(prefix_len)..end)
    }

    /// Seed `self.prefix` from the shortest trailing prompt suffix whose
    /// filtered context is still long enough and whose decoded text is
    /// non-empty and has no U+FFFD. A clean decode means the suffix starts and
    /// ends at valid UTF-8/token boundaries, so priming from it is equivalent to
    /// priming from the full prompt. An empty decode (only skipped special
    /// tokens) says nothing about the text before it, which may end partway
    /// through a character.
    fn seed_prefix(&mut self) -> Result<()> {
        let prompt_len = self.ids.len();
        if prompt_len > SAFE_SUFFIX_MIN {
            let max_try = SAFE_SUFFIX_MAX.min(prompt_len - 1);
            for suffix_len in SAFE_SUFFIX_MIN..=max_try {
                let start = prompt_len - suffix_len;
                let (decoded, context_ids) = self.decode_prompt_context(&self.ids[start..])?;
                if !decoded.is_empty()
                    && !decoded.contains('\u{FFFD}')
                    && context_ids.len() >= SAFE_SUFFIX_MIN
                {
                    self.prefix = decoded;
                    self.ids = context_ids;
                    self.prefix_index = self.ids.len();
                    return Ok(());
                }
            }
        }
        let (decoded, context_ids) = self.decode_prompt_context(&self.ids)?;
        self.ids = context_ids;
        self.prefix_index = self.ids.len();
        if !decoded.ends_with('\u{FFFD}') {
            self.prefix = decoded;
            return Ok(());
        }
        // The prompt ends partway through a character. Keep that character's
        // tokens in the context so it decodes whole once completed (byte
        // fallback decodes a byte run only as a whole), and keep the prompt
        // text before it out of the output. A byte-level BPE token can hold
        // text and partial bytes together, so trimming may give the longer
        // prefix. Without a clean boundary within reach (a literal U+FFFD
        // right before the partial character looks the same), the whole
        // prompt stays in the context so no byte of the character is lost.
        let mut prefix = decoded.trim_end_matches('\u{FFFD}').to_owned();
        self.prefix_index = 0;
        let mut end = self.ids.len();
        let mut steps = 0;
        while end > 0 && steps < MAX_PARTIAL_CHAR_TOKENS {
            end -= 1;
            // Skipped special tokens and ids the tokenizer cannot map decode
            // to nothing, so they hold no byte of the character.
            let id = self.ids[end];
            if (self.skip_special_tokens && self.tokenizer.is_special_id(id))
                || self.tokenizer.id_to_token(id).is_none()
            {
                continue;
            }
            steps += 1;
            let text = self.tokenizer.decode(&self.ids[..end], self.skip_special_tokens)?;
            if !text.ends_with('\u{FFFD}') {
                self.prefix_index = end;
                if text.len() > prefix.len() {
                    prefix = text;
                }
                break;
            }
        }
        self.prefix = prefix;
        Ok(())
    }
}

/// Length of the text in `string` that later tokens cannot change: all but the
/// trailing U+FFFD an incomplete character may have decoded to. Any U+FFFD
/// before those is final, so a run of them never holds text back for long.
fn determined_len(string: &str) -> usize {
    let mut end = string.len();
    for _ in 0..MAX_PENDING_REPLACEMENTS {
        match string[..end].strip_suffix('\u{FFFD}') {
            Some(rest) => end = rest.len(),
            None => break,
        }
    }
    end
}

impl<T: Tokenizer + ?Sized> IncrementalDecoder for DecodeStream<'_, T> {
    fn push_token(&mut self, token_id: u32) -> Result<usize> {
        self.ensure_seeded()?;

        self.ids.push(token_id);
        let string = self.tokenizer.decode(&self.ids, self.skip_special_tokens)?;
        let release = self.release_range(&string);
        let produced_text = release.is_some();

        // Skipped undefined IDs leave the decoded text unchanged. Check only
        // non-emitting steps to avoid id_to_token's lookup and String allocation
        // on the normal path.
        let zero_width = (self.skip_special_tokens && self.tokenizer.is_special_id(token_id))
            || (!produced_text && self.tokenizer.id_to_token(token_id).is_none());
        if zero_width {
            self.decoded.record_zero_width_token(token_id);
        }
        if !produced_text {
            if !zero_width {
                self.decoded.record_pending_token(token_id);
                self.pending_string = Some(string);
            }
            return Ok(0);
        }

        let release = release.expect("text was produced");
        let new_chunk = &string[release.clone()];
        // Text is released, so the pending group resolves in this push either
        // way; never carry its joint decode into a later push.
        let pending = self.pending_string.take();
        let split = if zero_width {
            None
        } else {
            self.pending_group_split(pending.as_deref(), token_id, new_chunk)?
        };
        match split {
            Some(split) => {
                // Older pending tokens own the prefix (including any U+FFFD from
                // an incomplete character); this token owns exactly its own text.
                self.decoded.append_visible_text(&new_chunk[..split]);
                self.decoded.record_pending_token(token_id);
                self.decoded.append_visible_text(&new_chunk[split..]);
            }
            None => {
                if !zero_width {
                    self.decoded.record_pending_token(token_id);
                }
                self.decoded.append_visible_text(new_chunk);
            }
        }
        let new_bytes = new_chunk.len();
        if release.end == string.len() {
            self.ids.drain(..self.prefix_index);
            self.prefix = self.tokenizer.decode(&self.ids, self.skip_special_tokens)?;
            self.prefix_index = self.ids.len();
        } else {
            // This token completed characters and also started one. Only its
            // own bytes can hold the start, so the window restarts from it when
            // its decode ends in the same incomplete text; otherwise keep the
            // window. Either way a run of such tokens releases each character.
            let pending = &string[release.end..];
            let own = self.tokenizer.decode(&[token_id], self.skip_special_tokens)?;
            if own.ends_with(pending) {
                self.ids.drain(..self.ids.len() - 1);
                self.prefix_index = 0;
                self.prefix = own[..own.len() - pending.len()].to_owned();
                self.pending_string = Some(own);
            } else {
                self.prefix = string[..release.end].to_owned();
                self.pending_string = Some(string);
            }
        }
        Ok(new_bytes)
    }

    fn preview_token(&mut self, token_id: u32) -> Result<String> {
        if self.skip_special_tokens && self.tokenizer.is_special_id(token_id) {
            return self.tokenizer.decode(&[token_id], false);
        }
        self.ensure_seeded()?;

        self.ids.push(token_id);
        let string = self.tokenizer.decode(&self.ids, self.skip_special_tokens);
        self.ids.pop();
        let string = string?;
        Ok(self
            .release_range(&string)
            .map_or_else(String::new, |range| string[range].to_owned()))
    }

    fn next_chunk(&mut self) -> Option<DecodedText> {
        let cutoff = self.decoded.len().saturating_sub(self.min_bytes_to_buffer);
        // Ensure we split at a utf-8 char boundary.
        let cutoff = self.decoded.text().floor_char_boundary(cutoff);
        self.decoded.take_ready(cutoff)
    }

    fn flush(
        &mut self,
        truncate_output_to: Option<usize>,
    ) -> Result<(Option<DecodedText>, DecodedText)> {
        // Only pushed tokens leave text pending. Without them `ids` holds only
        // prompt context, and decoding it would re-emit prompt text.
        if self.pending_string.is_some() {
            let string = self.tokenizer.decode(&self.ids, self.skip_special_tokens)?;
            let prefix_len = self.prefix.len();
            // Ensure we split at a utf-8 char boundary.
            let new_chunk = &string[string.floor_char_boundary(prefix_len)..];
            if !new_chunk.is_empty() {
                self.decoded.append_visible_text(new_chunk);
            }
        }
        self.decoded.resolve_pending_zero_width();
        self.pending_string = None;
        self.ids.clear();
        self.prefix.clear();
        self.prefix_index = 0;
        self.prefix_seeded = true;
        if let Some(truncate_output_to) = truncate_output_to {
            self.decoded.truncate(truncate_output_to);
        }
        Ok(self.decoded.finish())
    }

    fn output(&self) -> &str {
        self.decoded.text()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::AddedTokens;
    use crate::test_utils::TestTokenizer;

    /// Backend that treats each token ID as a raw byte, producing lossy UTF-8.
    #[derive(Debug)]
    struct Utf8Backend;

    impl Tokenizer for Utf8Backend {
        fn encode_with(
            &self,
            _text: &str,
            _add_special_tokens: bool,
            _added_tokens: AddedTokens,
        ) -> Result<Vec<u32>> {
            unreachable!()
        }

        fn decode(&self, token_ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
            let bytes = token_ids.iter().map(|id| *id as u8).collect::<Vec<_>>();
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        }

        fn token_to_id(&self, _token: &str) -> Option<u32> {
            unreachable!()
        }

        fn id_to_token(&self, id: u32) -> Option<String> {
            Some(id.to_string())
        }
    }

    #[test]
    fn holds_incomplete_utf8_until_complete() {
        let backend = Utf8Backend;
        let mut decoder = backend.create_decode_stream(&[], false, 0);

        // 你 = U+4F60 = 0xE4 0xBD 0xA0
        assert_eq!(decoder.push_token(0xe4).unwrap(), 0);
        assert_eq!(decoder.push_token(0xbd).unwrap(), 0);
        assert_eq!(decoder.push_token(0xa0).unwrap(), 3); // "你" is 3 bytes
        assert_eq!(decoder.output(), "你");
    }

    #[test]
    fn emits_ascii_immediately() {
        let backend = Utf8Backend;
        let mut decoder = backend.create_decode_stream(&[], false, 0);

        assert_eq!(decoder.push_token(b'o' as u32).unwrap(), 1);
        assert_eq!(decoder.push_token(b'k' as u32).unwrap(), 1);
        assert_eq!(decoder.output(), "ok");
    }

    #[test]
    fn flush_returns_none_when_fully_consumed() {
        let backend = Utf8Backend;
        let mut decoder = backend.create_decode_stream(&[], false, 0);

        assert_eq!(decoder.push_token(b'o' as u32).unwrap(), 1);
        assert_eq!(decoder.next_chunk().unwrap().text, "o");
        assert_eq!(decoder.push_token(b'k' as u32).unwrap(), 1);
        assert_eq!(decoder.next_chunk().unwrap().text, "k");
        // All text already consumed via next_chunk
        let (last_chunk, full_text) = decoder.flush(None).unwrap();
        assert_eq!(last_chunk, None);
        assert_eq!(full_text.text, "ok");
    }

    #[test]
    fn flush_emits_buffered_incomplete_utf8() {
        let backend = Utf8Backend;
        let mut decoder = backend.create_decode_stream(&[], false, 0);

        // Push incomplete multi-byte sequence — step returns 0 bytes.
        assert_eq!(decoder.push_token(0xe4).unwrap(), 0);
        assert_eq!(decoder.push_token(0xbd).unwrap(), 0);

        // Flush forces out whatever the decoder can produce (lossy replacement).
        let (last_chunk, _full_text) = decoder.flush(None).unwrap();
        assert!(last_chunk.is_some());
    }

    /// Backend whose tokens are byte pieces, as in byte-level BPE, where one
    /// token can finish a character and start the next: ធ is E1 9E 92. Records
    /// the longest sequence it was asked to decode.
    #[derive(Debug, Default)]
    struct BytePieceBackend {
        longest_decode: AtomicUsize,
    }

    impl Tokenizer for BytePieceBackend {
        fn encode_with(
            &self,
            _text: &str,
            _add_special_tokens: bool,
            _added_tokens: AddedTokens,
        ) -> Result<Vec<u32>> {
            unreachable!()
        }

        fn decode(&self, token_ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
            self.longest_decode.fetch_max(token_ids.len(), Ordering::Relaxed);
            let bytes: Vec<u8> = token_ids
                .iter()
                .flat_map(|id| match id {
                    1 => &b"\xe1\x9e"[..],
                    2 => b"\x92\xe1\x9e",
                    3 => b"\x92",
                    4 => "\u{FFFD}".as_bytes(),
                    5 => b"!",
                    _ => unreachable!("unexpected token id: {id}"),
                })
                .copied()
                .collect();
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        }

        fn token_to_id(&self, _token: &str) -> Option<u32> {
            unreachable!()
        }

        fn id_to_token(&self, id: u32) -> Option<String> {
            Some(id.to_string())
        }
    }

    #[test]
    fn releases_each_character_a_straddling_token_completes() {
        let backend = BytePieceBackend::default();
        let mut decoder = backend.create_decode_stream(&[], false, 0);

        let new_bytes = [1, 2, 2, 3].map(|id| decoder.push_token(id).unwrap());
        assert_eq!(new_bytes, [0, 3, 3, 3]);
        let (_, full) = decoder.flush(None).unwrap();
        assert_eq!(full.text, "ធធធ");
        // Each token is anchored at the character holding its first byte.
        let anchors = full.attributions.iter().map(|attribution| attribution.anchor);
        assert_eq!(
            anchors.collect::<Vec<_>>(),
            [0, 0, 3, 6].map(|byte_offset| TokenAnchor::Visible { byte_offset })
        );
    }

    /// A run of tokens that each finish one character and start the next has
    /// no clean boundary, yet the decoded window stays short.
    #[test]
    fn straddling_run_keeps_decode_window_short() {
        let backend = BytePieceBackend::default();
        let mut decoder = backend.create_decode_stream(&[], false, 0);

        decoder.push_token(1).unwrap();
        for _ in 0..100 {
            decoder.preview_token(2).unwrap();
            assert_eq!(decoder.push_token(2).unwrap(), "ធ".len());
        }
        assert!(backend.longest_decode.load(Ordering::Relaxed) <= 3);
    }

    /// U+FFFD that no later token can change are released as they come, so a
    /// long run of them never makes a preview carry the whole run.
    #[test]
    fn replacement_run_is_released_as_it_grows() {
        let backend = BytePieceBackend::default();
        let mut decoder = backend.create_decode_stream(&[], false, 0);

        for i in 0..100 {
            assert!(decoder.preview_token(5).unwrap().len() <= "\u{FFFD}\u{FFFD}\u{FFFD}!".len());
            let new_bytes = decoder.push_token(4).unwrap();
            assert_eq!(new_bytes, if i < 3 { 0 } else { "\u{FFFD}".len() });
        }
        assert_eq!(decoder.flush(None).unwrap().1.text, "\u{FFFD}".repeat(100));
    }

    /// Byte fallback: ids are bytes, and a byte run decodes as one U+FFFD per
    /// byte unless the whole run is valid UTF-8.
    #[derive(Debug)]
    struct ByteFallbackBackend;

    impl Tokenizer for ByteFallbackBackend {
        fn encode_with(
            &self,
            _text: &str,
            _add_special_tokens: bool,
            _added_tokens: AddedTokens,
        ) -> Result<Vec<u32>> {
            unreachable!()
        }

        fn decode(&self, token_ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
            let bytes: Vec<u8> = token_ids.iter().map(|&id| id as u8).collect();
            Ok(String::from_utf8(bytes).unwrap_or_else(|_| "\u{FFFD}".repeat(token_ids.len())))
        }

        fn token_to_id(&self, _token: &str) -> Option<u32> {
            unreachable!()
        }

        fn id_to_token(&self, id: u32) -> Option<String> {
            Some(id.to_string())
        }
    }

    /// An incomplete character turns the released one before it back into
    /// U+FFFD too; none of those is released.
    #[test]
    fn byte_fallback_run_releases_only_complete_characters() {
        let backend = ByteFallbackBackend;
        let mut decoder = backend.create_decode_stream(&[], false, 0);

        // 鑫 = E9 91 AB, twice.
        let new_bytes =
            [0xe9, 0x91, 0xab, 0xe9, 0x91, 0xab].map(|id| decoder.push_token(id).unwrap());
        assert_eq!(new_bytes, [0, 0, 3, 0, 0, 3]);
        assert_eq!(decoder.flush(None).unwrap().1.text, "鑫鑫");
    }

    /// Backend where token 0 is a special token.
    #[derive(Debug)]
    struct SpecialTokenBackend;

    impl Tokenizer for SpecialTokenBackend {
        fn encode_with(
            &self,
            _text: &str,
            _add_special_tokens: bool,
            _added_tokens: AddedTokens,
        ) -> Result<Vec<u32>> {
            unreachable!()
        }

        fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
            let mut text = String::new();
            for &token_id in token_ids {
                match token_id {
                    0 if !skip_special_tokens => text.push_str("<special>"),
                    0 => {}
                    1 => text.push('a'),
                    2 => text.push('b'),
                    _ => {}
                }
            }
            Ok(text)
        }

        fn token_to_id(&self, _token: &str) -> Option<u32> {
            unreachable!()
        }

        fn id_to_token(&self, _id: u32) -> Option<String> {
            unreachable!()
        }

        fn is_special_id(&self, token_id: u32) -> bool {
            token_id == 0
        }
    }

    #[test]
    fn respects_skip_special_tokens() {
        let backend = SpecialTokenBackend;
        let mut skip_decoder = backend.create_decode_stream(&[], true, 0);
        let mut keep_decoder = backend.create_decode_stream(&[], false, 0);

        assert_eq!(skip_decoder.push_token(0).unwrap(), 0);
        assert_eq!(keep_decoder.push_token(0).unwrap(), 9); // "<special>" is 9 bytes
        assert_eq!(keep_decoder.output(), "<special>");
    }

    #[test]
    fn prompt_tokens_provide_context_without_re_emission() {
        let backend = Utf8Backend;
        let prompt = &[b'H' as u32, b'i' as u32];
        let mut decoder = backend.create_decode_stream(prompt, false, 0);

        // First generated token should not re-emit "Hi".
        let added = decoder.push_token(b'!' as u32).unwrap();
        assert_eq!(added, 1);
        assert_eq!(decoder.output(), "!");
    }

    #[test]
    fn completes_character_started_in_prompt_without_releasing_prompt_text() {
        // Qwen3 splits "A鈀!" as [32, 165 | 230, 222, 0] at this prompt
        // boundary. The first generated byte still leaves 鈀 (E9 88 80) incomplete.
        let mut decoder = Utf8Backend.create_decode_stream(&[b'A' as u32, 0xe9], true, 0);
        assert_eq!(decoder.push_token(0x88).unwrap(), 0);
        assert!(decoder.next_chunk().is_none());
        decoder.push_token(0x80).unwrap();
        assert_eq!(decoder.next_chunk().unwrap().text, "鈀");
        decoder.push_token(b'!' as u32).unwrap();
        assert_eq!(decoder.flush(None).unwrap().1.text, "鈀!");
    }

    #[test]
    fn prompt_context_filters_unknown_ids() {
        let tokenizer = TestTokenizer::new();
        assert_eq!(tokenizer.id_to_token(10_000), None);

        let cases: &[(&str, &[u32], u32, &str)] = &[
            (
                "suffix seed",
                &[
                    b'a' as u32,
                    b'b' as u32,
                    b'c' as u32,
                    10_000,
                    b'H' as u32,
                    b'i' as u32,
                ],
                b'!' as u32,
                "!",
            ),
            ("all unknown", &[10_000], b'!' as u32, "!"),
            (
                "unknown before incomplete utf-8",
                &[10_000, 0xe4, 0xbd],
                0xa0,
                "你",
            ),
            (
                "incomplete utf-8 before filtered suffix",
                &[0xe4, 0xbd, 10_000, 10_001, 10_002, 10_003, 10_004, 10_005],
                0xa0,
                "你",
            ),
        ];

        for &(name, prompt, token_id, output) in cases {
            let mut decoder = tokenizer.create_decode_stream(prompt, false, 0);
            assert_eq!(
                decoder.push_token(token_id).unwrap(),
                output.len(),
                "{name}"
            );
            assert_eq!(decoder.output(), output, "{name}");
        }
    }

    #[test]
    fn generated_unknown_ids_still_return_decode_error() {
        let tokenizer = TestTokenizer::new();
        assert_eq!(tokenizer.id_to_token(10_000), None);

        let prompt = &[10_000, b'H' as u32, b'i' as u32];
        let mut decoder = tokenizer.create_decode_stream(prompt, false, 0);

        let error = decoder.push_token(10_000).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("test tokenizer cannot decode unknown token id 10000")
        );
    }

    #[test]
    fn chunks_concatenate_to_full_text() {
        let backend = Utf8Backend;
        let mut decoder = backend.create_decode_stream(&[], false, 0);

        let input = b"Hello, world!";
        let mut out = String::new();
        for &byte in input {
            decoder.push_token(byte as u32).unwrap();
            if let Some(chunk) = decoder.next_chunk() {
                out.push_str(&chunk.text);
            }
        }
        let (last_chunk, full) = decoder.flush(None).unwrap();
        assert_eq!(last_chunk, None); // all consumed via next_chunk
        assert_eq!(out, "Hello, world!");
        assert_eq!(full.text, "Hello, world!");
    }

    /// Backend simulating non-monotonic decode where adding a token changes how
    /// earlier tokens decode (context-dependent normalization), causing
    /// prefix_len to land mid-UTF-8. Reproduces the class of bug from
    /// vllm-project/vllm#17448.
    #[derive(Debug)]
    struct NonMonotonicBackend;

    impl Tokenizer for NonMonotonicBackend {
        fn encode_with(
            &self,
            _text: &str,
            _add_special_tokens: bool,
            _added_tokens: AddedTokens,
        ) -> Result<Vec<u32>> {
            unreachable!()
        }

        fn decode(&self, token_ids: &[u32], _skip_special_tokens: bool) -> Result<String> {
            match token_ids {
                [1] => Ok("abc".into()),
                [1, 2] => Ok("ab".into()),
                // Token 3 triggers a normalization change: "ab" becomes emoji + "d".
                // prefix_len=3 ("abc") lands inside the 4-byte emoji 🎉.
                [1, 2, 3] => Ok("🎉d".into()), // 🎉 is 4 bytes + d = 5 bytes
                [2, 3] => Ok("🎉d".into()),    // prefix recompute after drain
                [3] => Ok("d".into()),         // after drain
                _ => panic!("unexpected decode: {:?}", token_ids),
            }
        }

        fn token_to_id(&self, _token: &str) -> Option<u32> {
            unreachable!()
        }

        fn id_to_token(&self, id: u32) -> Option<String> {
            Some(id.to_string())
        }
    }

    /// Without the char-boundary fix, this panics slicing mid-emoji.
    #[test]
    fn non_monotonic_decode_does_not_panic() {
        let backend = NonMonotonicBackend;
        let mut decoder = backend.create_decode_stream(&[], false, 0);

        // Token 1: "abc", prefix="abc"
        assert_eq!(decoder.push_token(1).unwrap(), 3);
        // Token 2: "ab" (shorter), no emit
        assert_eq!(decoder.push_token(2).unwrap(), 0);
        // Token 3: "🎉d" — prefix_len=3 is mid-emoji. Without fix this panics.
        let added = decoder.push_token(3).unwrap();
        assert!(added > 0);
    }

    #[test]
    fn next_chunk_with_hold_back() {
        let backend = Utf8Backend;
        // hold_back_bytes: 3 means we buffer the last 3 bytes
        let mut decoder = backend.create_decode_stream(&[], false, 3);

        let input = b"Hello!";
        let mut chunks = String::new();
        for &byte in input {
            decoder.push_token(byte as u32).unwrap();
            if let Some(chunk) = decoder.next_chunk() {
                chunks.push_str(&chunk.text);
            }
        }
        // With hold_back_bytes=3, last 3 bytes ("lo!") are held back
        assert_eq!(chunks, "Hel");
        // Flush returns the rest
        let (last_chunk, full) = decoder.flush(None).unwrap();
        assert_eq!(last_chunk.unwrap().text, "lo!");
        assert_eq!(full.text, "Hello!");
    }

    #[test]
    fn next_chunk_cutoff_respects_char_boundary() {
        // Regression: next_chunk's cutoff (len - min_bytes_to_buffer) must be
        // aligned to a UTF-8 char boundary like push_token/flush; otherwise
        // streaming multi-byte output (CJK/emoji) with a hold-back buffer (set
        // by a stop string) panics slicing cumulative_output mid-character.
        let backend = Utf8Backend;
        let mut decoder = backend.create_decode_stream(&[], false, 2);
        let mut out = String::new();
        for byte in "你好A".bytes() {
            decoder.push_token(u32::from(byte)).unwrap();
            if let Some(chunk) = decoder.next_chunk() {
                out.push_str(&chunk.text);
            }
        }
        let (last_chunk, full) = decoder.flush(None).unwrap();
        if let Some(chunk) = last_chunk {
            out.push_str(&chunk.text);
        }
        assert_eq!(full.text, "你好A");
        assert_eq!(out, "你好A");
    }

    #[test]
    fn flush_without_push_token_does_not_leak_prompt() {
        let backend = Utf8Backend;
        let prompt: Vec<u32> = b"The quick brown fox jumps over the lazy dog. "
            .iter()
            .cycle()
            .take(7001)
            .map(|&b| b as u32)
            .collect();
        let mut decoder = backend.create_decode_stream(&prompt, false, 0);

        let (last_chunk, full) = decoder.flush(None).unwrap();
        assert_eq!(last_chunk, None);
        assert_eq!(full.text, "");
    }

    #[test]
    fn flush_without_push_token_does_not_leak_undecodable_prompt_tail() {
        let backend = Utf8Backend;
        let prompt = vec![0xe4, 0xbd];
        // A preview seeds the prefix from the prompt but pushes nothing.
        for preview in [false, true] {
            let mut decoder = backend.create_decode_stream(&prompt, false, 0);
            if preview {
                decoder.preview_token(b'!' as u32).unwrap();
            }

            let (last_chunk, full) = decoder.flush(None).unwrap();
            assert_eq!(last_chunk, None, "preview={preview}");
            assert_eq!(full.text, "", "preview={preview}");
        }
    }
}
