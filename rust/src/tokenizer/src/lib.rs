// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use crate::incremental::DecodeStream;

mod byte_level_decode;
mod checkpoint_json;
#[macro_use]
mod error;
mod hf;
mod incremental;
mod tekken;
#[cfg(any(test, feature = "test-utils"))]
pub mod test_utils;
mod tiktoken;
mod unavailable;

pub use checkpoint_json::{
    CheckpointJsonError, ReadCheckpointJsonError, parse_checkpoint_json, read_checkpoint_json,
};
pub use error::{Result, TokenizerError};
pub use hf::HuggingFaceTokenizer;
pub use incremental::{DecodedText, IncrementalDecoder, TokenAnchor, TokenAttribution};
pub use tekken::TekkenTokenizer;
pub use tiktoken::{TiktokenOptions, TiktokenTokenizer};
pub use unavailable::UnavailableTokenizer;

/// Which added-vocabulary entries an encode call matches in its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddedTokens {
    /// Every added token. What [`Tokenizer::encode`] matches.
    All,
    /// Only added tokens not flagged `special`; special spellings encode as
    /// text, like transformers' `split_special_tokens=True`.
    NonSpecial,
    /// None: the base vocabulary only. What [`Tokenizer::encode_ordinary`]
    /// matches.
    None,
}

/// The token IDs of `encode(text, true)` with their special tokens mask.
#[derive(Debug, Clone)]
pub struct EncodingWithSpecialTokensMask {
    pub token_ids: Vec<u32>,
    /// One entry per token: `true` for each token the tokenizer added around
    /// the text, such as BOS, `[CLS]`, `[SEP]` or EOS, and `false` for the
    /// text's own tokens, including special tokens spelled in it.
    pub special_tokens_mask: Vec<bool>,
}

pub trait Tokenizer: Send + Sync {
    /// Encode one prompt string into token IDs, matching only the
    /// `added_tokens` entries of the added vocabulary.
    fn encode_with(
        &self,
        text: &str,
        add_special_tokens: bool,
        added_tokens: AddedTokens,
    ) -> Result<Vec<u32>>;

    /// Encode one prompt string into token IDs.
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.encode_with(text, add_special_tokens, AddedTokens::All)
    }

    /// Equivalent to `encode(text, false)`, except that every added,
    /// special, and control-token matcher is bypassed.
    fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with(text, false, AddedTokens::None)
    }

    /// Equivalent to `encode(text, true)`, also returning the special tokens
    /// mask of the tokens the tokenizer added around the text.
    ///
    /// The default marks no tokens, which is right for backends that add none.
    fn encode_with_special_tokens_mask(&self, text: &str) -> Result<EncodingWithSpecialTokensMask> {
        let token_ids = self.encode(text, true)?;
        let special_tokens_mask = vec![false; token_ids.len()];
        Ok(EncodingWithSpecialTokensMask {
            token_ids,
            special_tokens_mask,
        })
    }

    /// Decode one token sequence into text.
    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String>;

    /// Return the raw bytes one token ID contributes to decoded text.
    ///
    /// Only backends whose decode is the lossy UTF-8 of their tokens' bytes
    /// joined in order (byte-level BPE, tiktoken) implement this; a token's
    /// bytes may then hold part of a multi-byte character. Special tokens give
    /// their spelling. `None` for other backends and for IDs without a token.
    fn token_bytes(&self, _token_id: u32) -> Option<Vec<u8>> {
        None
    }

    /// Convert one token string into a token ID, returning `None` if the token
    /// is not in the tokenizer vocabulary.
    fn token_to_id(&self, token: &str) -> Option<u32>;

    /// Convert one token ID into the tokenizer's raw token string.
    fn id_to_token(&self, id: u32) -> Option<String>;

    /// Borrow tokenizer added-vocabulary entries as `(token, id)` pairs.
    ///
    /// Backends that do not expose the distinction between model vocabulary
    /// and added vocabulary return an empty list.
    // TODO: add support to all tokenizer backends
    fn added_vocab(&self) -> &[(String, u32)] {
        &[]
    }

    /// Return the vocabulary size. Backends that cannot report it fall back to
    /// `usize::MAX`, an effectively unbounded value used only by test stubs.
    fn vocab_size(&self) -> usize {
        usize::MAX
    }

    /// Return whether the given token ID is special.
    fn is_special_id(&self, _token_id: u32) -> bool {
        false
    }

    /// Estimate the minimum token count for a text input.
    ///
    /// The estimate is based on the formula:
    /// `length of the text / max_token_len_in_vocabulary`.
    fn estimate_min_token(&self, text: &str) -> usize {
        text.len()
    }

    /// Create a stateful incremental decoder primed with the given prompt
    /// tokens.
    ///
    /// The prompt tokens provide left context for the first generated token;
    /// the decoder does not re-emit prompt text.
    fn create_decode_stream(
        &self,
        prompt_token_ids: &[u32],
        skip_special_tokens: bool,
        min_bytes_to_buffer: usize,
    ) -> Box<dyn IncrementalDecoder + '_> {
        Box::new(DecodeStream::new(
            self,
            prompt_token_ids,
            skip_special_tokens,
            min_bytes_to_buffer,
        ))
    }
}

pub type DynTokenizer = Arc<dyn Tokenizer>;
