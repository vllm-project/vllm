// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::Path;

use tekken::Tekkenizer;
use tracing::info;

use crate::{AddedTokens, EncodingWithSpecialTokensMask, Result, Tokenizer};

/// Mistral Tekken tokenizer from a `tekken.json` file.
pub struct TekkenTokenizer {
    inner: Tekkenizer,
    max_token_len: usize,
}

impl TekkenTokenizer {
    fn from_inner(inner: Tekkenizer) -> Self {
        let max_token_len = inner.vocab().iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            inner,
            max_token_len,
        }
    }

    /// Load a Mistral Tekken tokenizer from a `tekken.json` file.
    pub fn new(path: &Path) -> Result<Self> {
        info!(path = %path.display(), "loading tokenizer with Mistral Tekken");

        let inner = Tekkenizer::from_file(path).map_err(|error| {
            backend!(
                "failed to load tekken tokenizer from {}: {error}",
                path.display()
            )
        })?;
        Ok(Self::from_inner(inner))
    }
}

impl Tokenizer for TekkenTokenizer {
    fn encode_with(
        &self,
        text: &str,
        add_special_tokens: bool,
        _added_tokens: AddedTokens,
    ) -> Result<Vec<u32>> {
        // Tekken never matches control tokens in input text, so every policy
        // encodes the same.
        self.inner
            .encode(text, add_special_tokens, false)
            .map_err(|error| backend!("encoding failed: {error}"))
    }

    fn encode_with_special_tokens_mask(&self, text: &str) -> Result<EncodingWithSpecialTokensMask> {
        // Tekken adds only BOS, ahead of the text.
        let token_ids = self.encode(text, true)?;
        let mut special_tokens_mask = vec![false; token_ids.len()];
        special_tokens_mask[0] = true;
        Ok(EncodingWithSpecialTokensMask {
            token_ids,
            special_tokens_mask,
        })
    }

    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let policy = if skip_special_tokens {
            tekken::SpecialTokenPolicy::Ignore
        } else {
            tekken::SpecialTokenPolicy::Keep
        };
        self.inner
            .decode(token_ids, policy)
            .map_err(|error| backend!("decoding failed: {error}"))
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        // tekken-rs exposes `get_control_token` for special tokens. Try that first,
        // then fall back to encoding.
        self.inner.get_control_token(token).ok().or_else(|| {
            let ids = self.inner.encode(token, false, false).ok()?;
            if ids.len() == 1 { Some(ids[0]) } else { None }
        })
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_piece(id).ok()
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn is_special_id(&self, token_id: u32) -> bool {
        self.inner.is_special_token(token_id)
    }

    fn estimate_min_token(&self, text: &str) -> usize {
        text.len().checked_div(self.max_token_len).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;
    use tekken::config::TokenizerVersion;
    use tekken::{SpecialTokenInfo, TokenInfo};

    use super::*;

    fn test_tokenizer() -> TekkenTokenizer {
        let vocab = (0_u8..=255)
            .map(|byte| TokenInfo {
                rank: byte as usize,
                token_bytes: base64::engine::general_purpose::STANDARD.encode([byte]),
                token_str: None,
            })
            .collect();
        let special_tokens = vec![
            SpecialTokenInfo {
                rank: 0,
                token_str: "<control>".to_string(),
                is_control: true,
            },
            SpecialTokenInfo {
                rank: 1,
                token_str: "<s>".to_string(),
                is_control: true,
            },
        ];
        let inner = Tekkenizer::new(
            vocab,
            &special_tokens,
            r"(?s).",
            258,
            2,
            TokenizerVersion::V3,
            None,
        )
        .expect("build Tekken tokenizer");
        TekkenTokenizer::from_inner(inner)
    }

    #[test]
    fn estimate_min_token_uses_max_token_len_in_vocabulary() {
        let tokenizer = test_tokenizer();
        // In test_tokenizer, vocab tokens are 1 byte each, but "<control>" special token is 9 bytes.
        // Therefore max_token_len = 9.
        assert_eq!(tokenizer.estimate_min_token(""), 0);
        assert_eq!(tokenizer.estimate_min_token("12345678"), 0);
        assert_eq!(tokenizer.estimate_min_token("123456789"), 1);
        assert_eq!(tokenizer.estimate_min_token("123456789012345678"), 2);
    }

    #[test]
    fn ordinary_matches_tekkens_empty_special_encoding() {
        let tokenizer = test_tokenizer();
        let text = "user <control> text";
        let control_id = tokenizer.token_to_id("<control>").unwrap();
        let ordinary_ids = tokenizer.encode_ordinary(text).unwrap();

        assert_eq!(control_id, 0);
        assert_eq!(ordinary_ids, tokenizer.encode(text, false).unwrap());
        assert!(!ordinary_ids.contains(&control_id));
        assert_eq!(tokenizer.decode(&ordinary_ids, false).unwrap(), text);
    }

    #[test]
    fn special_tokens_mask_marks_only_the_added_bos() {
        let tokenizer = test_tokenizer();
        let text = "hi <s>";
        let encoding = tokenizer.encode_with_special_tokens_mask(text).unwrap();

        assert_eq!(encoding.token_ids, tokenizer.encode(text, true).unwrap());
        assert_eq!(encoding.token_ids[0], tokenizer.token_to_id("<s>").unwrap());
        assert_eq!(
            encoding.special_tokens_mask,
            [true, false, false, false, false, false, false]
        );
    }
}
