// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prompt writer for renderers that return token IDs, like deepseek-recipe's:
//! the prompt is text plus the byte ranges of explicit special tokens.

use std::fmt::{self, Write as _};
use std::ops::Range;

use vllm_text::Prompt;
use vllm_text::tokenizer::DynTokenizer;

use crate::error::{Error, Result};

/// Special-token spellings with their added-vocabulary IDs.
#[derive(Debug)]
struct TokenTable {
    tokens: Vec<(&'static str, u32)>,
    /// The distinct first bytes of the spellings, to find candidates. A first
    /// byte is never a UTF-8 continuation byte, so a candidate is always on a
    /// char boundary.
    leading_bytes: Vec<u8>,
}

impl TokenTable {
    fn new(tokenizer: &DynTokenizer, spellings: &[&'static str]) -> Result<Self> {
        let added_vocab = tokenizer.added_vocab();
        let mut tokens = Vec::with_capacity(spellings.len());
        let mut leading_bytes = Vec::new();
        for &token in spellings {
            let id = added_vocab
                .iter()
                .find_map(|(text, id)| (text == token).then_some(*id))
                .ok_or_else(|| {
                    Error::ChatTemplate(format!("tokenizer lacks added token {token:?}"))
                })?;
            tokens.push((token, id));
            let first = *token.as_bytes().first().expect("special token spellings are non-empty");
            if !leading_bytes.contains(&first) {
                leading_bytes.push(first);
            }
        }
        Ok(Self {
            tokens,
            leading_bytes,
        })
    }

    /// Offset of the first byte in `haystack` that may start a spelling.
    #[inline(always)]
    fn find_candidate(&self, haystack: &[u8]) -> Option<usize> {
        // Use the vectorized `memchr` variants for 1-3 leading bytes, and fall
        // back to a linear scan for 4+.
        match *self.leading_bytes.as_slice() {
            [a] => memchr::memchr(a, haystack),
            [a, b] => memchr::memchr2(a, b, haystack),
            [a, b, c] => memchr::memchr3(a, b, c, haystack),
            ref bytes => haystack.iter().position(|byte| bytes.contains(byte)),
        }
    }
}

/// [`PromptWriter::control`] for formatted template text, written in place
/// like `write!`: `control!(out, "<|{role}|>")`.
#[doc(hidden)]
#[macro_export]
macro_rules! __prompt_writer_control {
    ($out:expr, $($arg:tt)*) => {
        $out.control_fmt(format_args!($($arg)*))
    };
}
pub use crate::__prompt_writer_control as control;

/// Tokenizer with the added-vocabulary IDs of the special tokens a renderer
/// writes.
pub struct SpecialTokenizer {
    tokenizer: DynTokenizer,
    control: TokenTable,
    assistant: TokenTable,
}

impl fmt::Debug for SpecialTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpecialTokenizer")
            .field("control", &self.control)
            .field("assistant", &self.assistant)
            .finish_non_exhaustive()
    }
}

impl SpecialTokenizer {
    /// `control_tokens` are recognized in template text
    /// ([`PromptWriter::control`]), `assistant_tokens` in replayed assistant
    /// text ([`PromptWriter::assistant`]).
    pub fn new(
        tokenizer: DynTokenizer,
        control_tokens: &[&'static str],
        assistant_tokens: &[&'static str],
    ) -> Result<Self> {
        Ok(Self {
            control: TokenTable::new(&tokenizer, control_tokens)?,
            assistant: TokenTable::new(&tokenizer, assistant_tokens)?,
            tokenizer,
        })
    }
}

/// Prompt writer: without a tokenizer it renders text; with one, each
/// special-token range encodes as its added-vocabulary ID and the text between
/// two ranges is encoded once with the base vocabulary, so special-token
/// spellings in client text stay plain text.
pub struct PromptWriter<'a> {
    text: String,
    tokenizer: Option<&'a SpecialTokenizer>,
    special_ranges: Vec<(Range<usize>, u32)>,
}

impl<'a> PromptWriter<'a> {
    pub fn new(tokenizer: Option<&'a SpecialTokenizer>) -> Self {
        Self {
            text: String::new(),
            tokenizer,
            special_ranges: Vec::new(),
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    /// Write template text, recognizing the control tokens it contains.
    pub fn control(&mut self, text: &str) {
        let start = self.text.len();
        self.text.push_str(text);
        if let Some(tokenizer) = self.tokenizer {
            self.recognize(start, &tokenizer.control);
        }
    }

    /// [`Self::control`] for formatted template text, written in place; call
    /// it through [`control!`].
    pub fn control_fmt(&mut self, args: fmt::Arguments<'_>) {
        let start = self.text.len();
        self.text.write_fmt(args).expect("writing to a String cannot fail");
        if let Some(tokenizer) = self.tokenizer {
            self.recognize(start, &tokenizer.control);
        }
    }

    /// Write replayed assistant text, recognizing the assistant tokens it
    /// contains.
    pub fn assistant(&mut self, text: &str) {
        let start = self.text.len();
        self.text.push_str(text);
        if let Some(tokenizer) = self.tokenizer {
            self.recognize(start, &tokenizer.assistant);
        }
    }

    /// Write literal text; special-token spellings in it stay plain text.
    pub fn ordinary(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// Mark each spelling in `table` within the text written from `start` on
    /// as a special token.
    fn recognize(&mut self, start: usize, table: &TokenTable) {
        let text = self.text.as_bytes();
        let mut at = start;
        while let Some(offset) = table.find_candidate(&text[at..]) {
            let candidate = at + offset;
            let rest = &text[candidate..];
            match table.tokens.iter().find(|(token, _)| rest.starts_with(token.as_bytes())) {
                Some(&(token, id)) => {
                    at = candidate + token.len();
                    self.special_ranges.push((candidate..at, id));
                }
                None => at = candidate + 1,
            }
        }
    }

    pub fn finish(self) -> Result<Prompt> {
        let Some(tokenizer) = self.tokenizer else {
            return Ok(Prompt::Text(self.text));
        };
        let encode_plain = |text: &str| -> Result<Vec<u32>> {
            if text.is_empty() {
                return Ok(Vec::new());
            }
            Ok(tokenizer.tokenizer.encode_ordinary(text)?)
        };
        let mut token_ids = Vec::new();
        let mut start = 0;
        for (range, id) in &self.special_ranges {
            token_ids.extend(encode_plain(&self.text[start..range.start])?);
            token_ids.push(*id);
            start = range.end;
        }
        token_ids.extend(encode_plain(&self.text[start..])?);
        Ok(Prompt::TokenIds(token_ids))
    }
}
