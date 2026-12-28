// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use crate::Result;

mod attribution;
mod bytes;
mod generic;

#[cfg(test)]
mod tests;

pub use attribution::{DecodedText, TokenAnchor, TokenAttribution};
pub(crate) use bytes::ByteDecodeStream;
pub(crate) use generic::DecodeStream;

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

    /// Return both the previewed text from [`Self::preview_token`] and the raw
    /// bytes this token contributes to decoded text, or the UTF-8 bytes of the
    /// previewed text when the backend has no per-token raw bytes.
    fn preview_token_with_bytes(&mut self, token_id: u32) -> Result<(String, Vec<u8>)> {
        let token = self.preview_token(token_id)?;
        let bytes = token.as_bytes().to_vec();
        Ok((token, bytes))
    }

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
