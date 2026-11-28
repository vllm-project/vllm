// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Exact tokenization of long prompts that extend earlier ones, such as a chat
//! that grows by one turn per request, or a batch of prompts that differ only
//! in their last few tokens.
//!
//! A prompt is tokenized as the cached tokens of its longest cached prefix
//! followed by the tokens of the rest. That is exact only when the prefix ends
//! at a *cut*: a position where the tokenizer provably tokenizes the text
//! before and after it independently, so that
//! `encode(a + b) == encode(a) ++ encode(b)`. [`CutRules`] derives the cuts a
//! tokenizer allows from its `tokenizer.json`, and allows none when it can't
//! prove them.

use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use serde_json::Value;
use smallvec::SmallVec;

use crate::Result;

/// Texts shorter than this are tokenized directly: they gain little and would
/// crowd the cache.
const MIN_CACHED_TEXT_BYTES: usize = 4 * 1024;

/// How many of a text's last cuts are cached as its prefixes. A chat's next
/// request usually shares the current one up to one of its last few cuts: the
/// generation prompt that opens the reply is rendered differently once the
/// reply is in the history.
const MAX_CACHED_PREFIXES: usize = 4;

/// Bytes of texts and token IDs kept by a cache before it evicts the least
/// recently used texts.
const CACHE_CAPACITY_BYTES: usize = 256 * 1024 * 1024;

/// The cuts a tokenizer allows.
///
/// - After an added token: Hugging Face tokenizers split the text on added
///   tokens before normalizing it, and tokenize the pieces between them
///   independently. That holds when no added token strips whitespace around
///   it, matches only whole words, or is matched on normalized text, and when
///   no two added tokens overlap or contain one another, so that every
///   occurrence of an added token is a match whatever follows it.
/// - After `\n` when the next character is not `\n`: only for BPE models none
///   of whose merges joins a newline with another character, under a
///   normalizer that maps each character on its own without producing or
///   removing newlines, and with no pre-tokenizer that splits the normalized
///   text. Gemma's tokenizers are such.
#[derive(Debug, Clone)]
pub(crate) struct CutRules {
    /// Added-token contents, by their last byte.
    added_tokens_by_last_byte: FxHashMap<u8, Vec<Box<[u8]>>>,
    /// Whether two bytes end an added token, indexed by the two bytes as a
    /// big-endian `u16`; a cheap filter before comparing whole tokens.
    added_token_ends: Box<[u64; 1024]>,
    /// Whether one-byte added tokens exist, which the two-byte filter misses.
    has_one_byte_added_token: bool,
    newline_cuts: bool,
}

impl CutRules {
    /// Derive the cuts allowed by a tokenizer from its `tokenizer.json`, or
    /// `None` when not even cuts after added tokens can be proven exact.
    pub(crate) fn from_tokenizer_json(json: &Value) -> Option<Self> {
        let added_tokens = exact_added_tokens(json)?;
        let newline_cuts = !added_tokens.iter().any(|token| token.contains(&b'\n'))
            && normalizer_keeps_newline_cuts(json)
            && pre_tokenizer_keeps_newline_cuts(json)
            && model_keeps_newline_cuts(json);

        let mut added_tokens_by_last_byte = FxHashMap::<u8, Vec<Box<[u8]>>>::default();
        let mut added_token_ends = Box::new([0u64; 1024]);
        let mut has_one_byte_added_token = false;
        for token in added_tokens {
            match *token {
                [] => continue,
                [_] => has_one_byte_added_token = true,
                [.., a, b] => {
                    let bit = usize::from(u16::from_be_bytes([a, b]));
                    added_token_ends[bit / 64] |= 1 << (bit % 64);
                }
            }
            let last = *token.last().expect("non-empty token");
            added_tokens_by_last_byte.entry(last).or_default().push(token);
        }
        Some(Self {
            added_tokens_by_last_byte,
            added_token_ends,
            has_one_byte_added_token,
            newline_cuts,
        })
    }

    /// Whether `text[..end]` ends with an added token.
    fn ends_with_added_token(&self, text: &[u8], end: usize) -> bool {
        let prefix = &text[..end];
        let Some(&last) = prefix.last() else {
            return false;
        };
        let Some(tokens) = self.added_tokens_by_last_byte.get(&last) else {
            return false;
        };
        if let [.., a, b] = prefix {
            let bit = usize::from(u16::from_be_bytes([*a, *b]));
            if !self.has_one_byte_added_token
                && self.added_token_ends[bit / 64] & (1 << (bit % 64)) == 0
            {
                return false;
            }
        }
        tokens.iter().any(|token| prefix.ends_with(token))
    }

    /// Whether `end` is a cut of `text`, `0 < end <= text.len()`. The end of
    /// the text counts as a cut when the text could be cut there once it is
    /// extended, which a lookup then checks against the extended text.
    pub(crate) fn is_cut(&self, text: &[u8], end: usize) -> bool {
        if end == 0 || end > text.len() {
            return false;
        }
        (self.newline_cuts && text[end - 1] == b'\n' && text.get(end) != Some(&b'\n'))
            || self.ends_with_added_token(text, end)
    }

    /// The cuts of `text`, from its end to its start.
    fn cuts_rev<'a>(&'a self, text: &'a [u8]) -> impl Iterator<Item = usize> + 'a {
        // Every cut follows a newline or the last byte of an added token.
        let mut is_cut_end = [false; 256];
        if self.newline_cuts {
            is_cut_end[usize::from(b'\n')] = true;
        }
        for &last in self.added_tokens_by_last_byte.keys() {
            is_cut_end[usize::from(last)] = true;
        }
        let candidates = (1..=text.len())
            .rev()
            .filter(move |&end| is_cut_end[usize::from(text[end - 1])]);
        candidates.filter(move |&end| self.is_cut(text, end))
    }
}

/// The added-token contents, when cutting after any of them is exact.
fn exact_added_tokens(json: &Value) -> Option<Vec<Box<[u8]>>> {
    let mut tokens = Vec::new();
    for token in json.get("added_tokens")?.as_array()? {
        // `normalized` defaults to true for tokens that are not special.
        let flag = |name, default| token.get(name).and_then(Value::as_bool).unwrap_or(default);
        if flag("lstrip", false)
            || flag("rstrip", false)
            || flag("single_word", false)
            || flag("normalized", true)
        {
            return None;
        }
        let content = token.get("content")?.as_str()?;
        tokens.push(Box::<[u8]>::from(content.as_bytes()));
    }
    tokens.sort_unstable();
    tokens.dedup();
    // Overlapping or nested added tokens make a match depend on what follows.
    for a in &tokens {
        if a.is_empty() {
            return None;
        }
        for b in &tokens {
            let contains = a != b && a.windows(b.len()).any(|window| window == &**b);
            let overlaps = (1..a.len().min(b.len())).any(|len| a[a.len() - len..] == b[..len]);
            if contains || overlaps {
                return None;
            }
        }
    }
    Some(tokens)
}

/// A `Replace` of a non-empty string by a non-empty string, neither with a
/// newline: maps each occurrence on its own, keeps every newline, and starts
/// every replacement with a character other than a newline.
fn newline_safe_replace(normalizer: &Value) -> Option<(&str, &str)> {
    if normalizer.get("type")?.as_str()? != "Replace" {
        return None;
    }
    let pattern = normalizer.get("pattern")?.get("String")?.as_str()?;
    let content = normalizer.get("content")?.as_str()?;
    let safe = !pattern.is_empty()
        && !content.is_empty()
        && !pattern.contains('\n')
        && !content.contains('\n');
    safe.then_some((pattern, content))
}

/// The normalizer's string replacements in order, when it is made of them
/// only; `Some(vec![])` without a normalizer.
fn normalizer_replacements(json: &Value) -> Option<Vec<(&str, &str)>> {
    match json.get("normalizer") {
        None | Some(Value::Null) => Some(Vec::new()),
        Some(normalizer) if normalizer.get("type")?.as_str()? == "Sequence" => normalizer
            .get("normalizers")?
            .as_array()?
            .iter()
            .map(newline_safe_replace)
            .collect(),
        Some(normalizer) => Some(vec![newline_safe_replace(normalizer)?]),
    }
}

fn normalizer_keeps_newline_cuts(json: &Value) -> bool {
    normalizer_replacements(json).is_some()
}

/// Without a pre-tokenizer, or with a `Split` on a string the normalizer has
/// replaced everywhere, the normalized text between added tokens is one word.
fn pre_tokenizer_keeps_newline_cuts(json: &Value) -> bool {
    let pre_tokenizer = match json.get("pre_tokenizer") {
        None | Some(Value::Null) => return true,
        Some(pre_tokenizer) => pre_tokenizer,
    };
    let split_pattern = (pre_tokenizer.get("type").and_then(Value::as_str) == Some("Split"))
        .then(|| pre_tokenizer.get("pattern")?.get("String")?.as_str())
        .flatten();
    let (Some(pattern), Some(replacements)) = (split_pattern, normalizer_replacements(json)) else {
        return false;
    };
    // The pattern must be replaced by some step and not reintroduced by a
    // later one.
    let Some(removed_at) = replacements
        .iter()
        .rposition(|(from, to)| *from == pattern && !to.contains(pattern))
    else {
        return false;
    };
    !pattern.is_empty()
        && !replacements[removed_at + 1..].iter().any(|(_, to)| to.contains(pattern))
}

/// A BPE model whose merges never join a newline with another character, and
/// that spells a newline with its own vocabulary entry.
fn model_keeps_newline_cuts(json: &Value) -> bool {
    let Some(model) = json.get("model") else {
        return false;
    };
    // An absent or null option is unset.
    let unset_or = |name: &str, unset: Value| {
        model.get(name).is_none_or(|value| value.is_null() || *value == unset)
    };
    let plain_bpe = model.get("type").and_then(Value::as_str) == Some("BPE")
        && unset_or("dropout", Value::Null)
        && unset_or("continuing_subword_prefix", Value::from(""))
        && unset_or("end_of_word_suffix", Value::from(""))
        && unset_or("ignore_merges", Value::from(false));
    let newline_in_vocab = model.get("vocab").and_then(|vocab| vocab.get("\n")).is_some();
    let Some(merges) = model.get("merges").and_then(Value::as_array) else {
        return false;
    };
    plain_bpe
        && newline_in_vocab
        && merges.iter().all(|merge| {
            let (left, right) = match merge {
                Value::String(merge) => match merge.split_once(' ') {
                    Some(pair) => pair,
                    None => return false,
                },
                Value::Array(pair) => match pair.as_slice() {
                    [Value::String(left), Value::String(right)] => (left.as_str(), right.as_str()),
                    _ => return false,
                },
                _ => return false,
            };
            let mut chars = left.chars().chain(right.chars());
            let first_is_newline = chars.next().is_some_and(|c| c == '\n');
            chars.all(|c| (c == '\n') == first_is_newline)
        })
}

/// One cached text: its tokens, and the prefixes of it that end at a cut.
struct Record {
    text: Arc<str>,
    token_ids: Arc<[u32]>,
    /// `(byte length, token count)` of each cached prefix.
    prefixes: SmallVec<[(usize, usize); MAX_CACHED_PREFIXES]>,
    last_used: u64,
}

impl Record {
    fn size(&self) -> usize {
        self.text.len() + self.token_ids.len() * size_of::<u32>()
    }
}

/// The tokens of a cached prefix.
struct Hit {
    len: usize,
    token_ids: Arc<[u32]>,
    token_count: usize,
}

#[derive(Default)]
struct CacheState {
    records: FxHashMap<u64, Record>,
    /// Records by the byte length of their cached prefixes.
    by_prefix_len: FxHashMap<usize, SmallVec<[u64; 1]>>,
    next_id: u64,
    clock: u64,
    size: usize,
}

impl CacheState {
    fn evict_to(&mut self, size: usize) {
        let mut by_age: Vec<_> =
            self.records.iter().map(|(&id, record)| (record.last_used, id)).collect();
        by_age.sort_unstable();
        for (_, id) in by_age {
            if self.size <= size {
                break;
            }
            let record = self.records.remove(&id).expect("listed record");
            self.size -= record.size();
            for (len, _) in record.prefixes {
                if let Some(ids) = self.by_prefix_len.get_mut(&len) {
                    ids.retain(|other| *other != id);
                    if ids.is_empty() {
                        self.by_prefix_len.remove(&len);
                    }
                }
            }
        }
    }
}

/// A bounded, thread-safe least-recently-used cache of the tokens of long
/// texts' prefixes that end at a cut.
pub(crate) struct PrefixCache {
    rules: CutRules,
    /// Texts shorter than this are tokenized directly.
    min_text_bytes: usize,
    /// Bytes of texts and token IDs kept before evicting.
    capacity: usize,
    state: Mutex<CacheState>,
}

impl PrefixCache {
    pub(crate) fn new(rules: CutRules) -> Self {
        Self::with_limits(rules, MIN_CACHED_TEXT_BYTES, CACHE_CAPACITY_BYTES)
    }

    fn with_limits(rules: CutRules, min_text_bytes: usize, capacity: usize) -> Self {
        Self {
            rules,
            min_text_bytes,
            capacity,
            state: Mutex::default(),
        }
    }

    /// Tokenize `text` like `encode` does, reusing the tokens of its longest
    /// cached prefix and caching its last cuts' prefixes. `encode` must
    /// tokenize a text on its own, adding no tokens around it.
    pub(crate) fn encode(
        &self,
        text: &str,
        encode: impl Fn(&str) -> Result<Vec<u32>>,
    ) -> Result<Vec<u32>> {
        if text.len() < self.min_text_bytes {
            return encode(text);
        }
        let bytes = text.as_bytes();
        let hit = self.lookup(bytes);
        let start = hit.as_ref().map_or(0, |hit| hit.len);
        if start == text.len() {
            let hit = hit.expect("a hit covers the text");
            return Ok(hit.token_ids[..hit.token_count].to_vec());
        }

        let mut cuts: SmallVec<[usize; MAX_CACHED_PREFIXES]> = (self.rules.cuts_rev(bytes))
            .take_while(|&end| end > start)
            .take(MAX_CACHED_PREFIXES)
            .collect();
        cuts.reverse();

        let mut token_ids = match &hit {
            Some(hit) => {
                let mut token_ids = Vec::with_capacity(hit.token_count + (text.len() - start) / 2);
                token_ids.extend_from_slice(&hit.token_ids[..hit.token_count]);
                token_ids
            }
            None => Vec::new(),
        };
        let mut prefixes = SmallVec::new();
        let mut piece_start = start;
        for &end in &cuts {
            token_ids.extend(encode(&text[piece_start..end])?);
            prefixes.push((end, token_ids.len()));
            piece_start = end;
        }
        if piece_start < text.len() {
            token_ids.extend(encode(&text[piece_start..])?);
        }
        if !prefixes.is_empty() {
            self.insert(text, &token_ids, prefixes);
        }
        Ok(token_ids)
    }

    /// Tokenize several texts like [`Self::encode`] does, tokenizing their
    /// longest shared prefix that ends at a cut once.
    pub(crate) fn encode_batch(
        &self,
        texts: &[&str],
        encode: impl Fn(&str) -> Result<Vec<u32>>,
    ) -> Result<Vec<Vec<u32>>> {
        let shared = match texts {
            [] | [_] => None,
            [first, rest @ ..] => {
                let first = first.as_bytes();
                let common = (rest.iter())
                    .map(|text| {
                        first.iter().zip(text.as_bytes()).take_while(|(a, b)| a == b).count()
                    })
                    .min()
                    .unwrap_or(0);
                // A cut of the shared prefix's end must hold in every text.
                (self.rules.cuts_rev(&first[..common]))
                    .find(|&end| texts.iter().all(|text| self.rules.is_cut(text.as_bytes(), end)))
            }
        };
        let Some(shared) = shared.filter(|&end| end >= self.min_text_bytes) else {
            return texts.iter().map(|text| self.encode(text, &encode)).collect();
        };
        let shared_token_ids = self.encode(&texts[0][..shared], &encode)?;
        texts
            .iter()
            .map(|text| {
                let tail = encode(&text[shared..])?;
                let mut token_ids = Vec::with_capacity(shared_token_ids.len() + tail.len());
                token_ids.extend_from_slice(&shared_token_ids);
                token_ids.extend(tail);
                Ok(token_ids)
            })
            .collect()
    }

    /// The tokens of the longest cached prefix of `text` that ends at a cut of
    /// `text`.
    fn lookup(&self, text: &[u8]) -> Option<Hit> {
        let mut state = self.state.lock();
        if state.records.is_empty() {
            return None;
        }
        let (len, id) = self.rules.cuts_rev(text).find_map(|end| {
            let ids = state.by_prefix_len.get(&end)?;
            let id = ids.iter().copied().find(|id| {
                let record = &state.records[id];
                record.text.as_bytes()[..end] == text[..end]
            })?;
            Some((end, id))
        })?;
        state.clock += 1;
        let clock = state.clock;
        let record = state.records.get_mut(&id).expect("indexed record");
        record.last_used = clock;
        let token_count = record
            .prefixes
            .iter()
            .find_map(|&(prefix_len, token_count)| (prefix_len == len).then_some(token_count))
            .expect("indexed prefix");
        Some(Hit {
            len,
            token_ids: record.token_ids.clone(),
            token_count,
        })
    }

    fn insert(
        &self,
        text: &str,
        token_ids: &[u32],
        prefixes: SmallVec<[(usize, usize); MAX_CACHED_PREFIXES]>,
    ) {
        let mut record = Record {
            text: Arc::from(text),
            token_ids: Arc::from(token_ids),
            prefixes,
            last_used: 0,
        };
        let size = record.size();
        if size > self.capacity {
            return;
        }
        let mut state = self.state.lock();
        state.clock += 1;
        record.last_used = state.clock;
        let id = state.next_id;
        state.next_id += 1;
        for &(len, _) in &record.prefixes {
            state.by_prefix_len.entry(len).or_default().push(id);
        }
        state.size += size;
        state.records.insert(id, record);
        if state.size > self.capacity {
            state.evict_to(self.capacity / 4 * 3);
        }
    }
}

#[cfg(test)]
mod tests;
