// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prompt writer for renderers that return token IDs, like deepseek-recipe's:
//! the prompt is text plus the byte ranges of explicit special tokens.

use std::fmt;
use std::ops::Range;

use vllm_text::Prompt;
use vllm_text::tokenizer::DynTokenizer;

use crate::error::{Error, Result};

/// Special-token spellings with their added-vocabulary IDs.
#[derive(Debug)]
struct TokenTable {
    tokens: Vec<(&'static str, u32)>,
    /// The distinct first characters of the spellings, to find candidates.
    leading_chars: Vec<char>,
}

impl TokenTable {
    fn new(tokenizer: &DynTokenizer, spellings: &[&'static str]) -> Result<Self> {
        let added_vocab = tokenizer.added_vocab();
        let mut tokens = Vec::with_capacity(spellings.len());
        let mut leading_chars = Vec::new();
        for &token in spellings {
            let id = added_vocab
                .iter()
                .find_map(|(text, id)| (text == token).then_some(*id))
                .ok_or_else(|| {
                    Error::ChatTemplate(format!("tokenizer lacks added token {token:?}"))
                })?;
            tokens.push((token, id));
            let first = token.chars().next().expect("special token spellings are non-empty");
            if !leading_chars.contains(&first) {
                leading_chars.push(first);
            }
        }
        Ok(Self {
            tokens,
            leading_chars,
        })
    }
}

/// Tokenizer with the added-vocabulary IDs of the special tokens a renderer
/// writes.
pub(super) struct SpecialTokenizer {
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
    pub(super) fn new(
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
pub(super) struct PromptWriter<'a> {
    text: String,
    tokenizer: Option<&'a SpecialTokenizer>,
    special_ranges: Vec<(Range<usize>, u32)>,
}

impl<'a> PromptWriter<'a> {
    pub(super) fn new(tokenizer: Option<&'a SpecialTokenizer>) -> Self {
        Self {
            text: String::new(),
            tokenizer,
            special_ranges: Vec::new(),
        }
    }

    pub(super) fn text(&self) -> &str {
        &self.text
    }

    /// Write template text, recognizing the control tokens it contains.
    pub(super) fn control(&mut self, text: &str) {
        match self.tokenizer {
            Some(tokenizer) => self.recognizing(text, &tokenizer.control),
            None => self.text.push_str(text),
        }
    }

    /// Write replayed assistant text, recognizing the assistant tokens it
    /// contains.
    pub(super) fn assistant(&mut self, text: &str) {
        match self.tokenizer {
            Some(tokenizer) => self.recognizing(text, &tokenizer.assistant),
            None => self.text.push_str(text),
        }
    }

    /// Write literal text; special-token spellings in it stay plain text.
    pub(super) fn ordinary(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// Write `text`, each spelling in `table` as a special token.
    fn recognizing(&mut self, mut text: &str, table: &TokenTable) {
        while let Some(start) = text.find(table.leading_chars.as_slice()) {
            let rest = &text[start..];
            let Some(&(token, id)) = table.tokens.iter().find(|(token, _)| rest.starts_with(token))
            else {
                let next = start + rest.chars().next().map_or(1, char::len_utf8);
                self.text.push_str(&text[..next]);
                text = &text[next..];
                continue;
            };
            self.text.push_str(&text[..start]);
            let begin = self.text.len();
            self.text.push_str(token);
            self.special_ranges.push((begin..self.text.len(), id));
            text = &rest[token.len()..];
        }
        self.text.push_str(text);
    }

    pub(super) fn finish(self) -> Result<Prompt> {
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
