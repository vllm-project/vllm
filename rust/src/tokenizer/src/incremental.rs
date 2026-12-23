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

    /// Flush only the unconsumed output and report the total decoded byte length.
    /// Without prior calls to `next_chunk`, the remainder is the full output.
    fn flush_remaining(
        &mut self,
        truncate_output_to: Option<usize>,
    ) -> Result<(DecodedText, usize)> {
        let (last, full) = self.flush(truncate_output_to)?;
        Ok((last.unwrap_or_default(), full.text.len()))
    }

    /// Return cumulative decoded text so far.
    fn output(&self) -> &str;
}
