// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashSet;
use std::path::Path;
use std::sync::Mutex;

use base64::Engine as _;
use fastokens::{AddedTokenConfig, AddedTokenPolicy};
use fs_err as fs;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Deserialize;
use thiserror_ext::AsReport as _;
use tracing::{info, warn};

use crate::byte_level_decode::{ByteLevelTable, encode_byte_level};
use crate::incremental::ByteDecodeStream;
use crate::{AddedTokens, IncrementalDecoder, Result, Tokenizer, read_checkpoint_json};

// Use fastokens' own constants for the split patterns: it picks its fast scanner
// by exact string comparison, so a copy that drifts would silently get slower.

/// Default regex pattern used when loading tiktoken from a BPE file. This is
/// the same `cl100k_base` pattern that HuggingFace transformers uses as its
/// default in `TikTokenConverter`.
const CL100K_BASE_PATTERN: &str = fastokens::tiktoken::CL100K_BASE_PATTERN;

/// Qwen BPE pattern from the checkpoint's `pretokenize_regex`.
const QWEN_PATTERN: &str = fastokens::tiktoken::QWEN35_PATTERN;

/// Kimi BPE pattern from `moonshotai/Kimi-K2-Instruct/tokenization_kimi.py`.
const KIMI_PATTERN: &str = fastokens::tiktoken::KIMI_PATTERN;

/// Fallback number of reserved special-token slots to assume when the caller
/// passes no model `vocab_size`.
///
/// 256 is the value used by Kimi K2 / K2.5 (`tokenization_kimi.py`'s
/// `num_reserved_special_tokens`) and by Llama 3, and it appears to be the most
/// common convention among modern tiktoken-based HF tokenizers. When a
/// `vocab_size` is given we honour it instead of this fallback — see
/// [`TiktokenOptions::vocab_size`].
const FALLBACK_NUM_RESERVED_SPECIAL_TOKENS: u32 = 256;
const DISABLE_RIPTOKEN_ENV: &str = "VLLM_RS_DISABLE_RIPTOKEN";

/// Parsed entry from `tokenizer_config.json`'s `added_tokens_decoder`.
#[derive(Debug, Clone, Deserialize)]
struct AddedToken {
    content: String,
    /// HuggingFace `added_tokens_decoder` entries can be marked `"special":
    /// true|false`. Special tokens are dropped from output when `decode` is
    /// called with `skip_special_tokens = true`. Defaults to `false` when
    /// the field is omitted, matching HuggingFace's `AddedToken` default —
    /// so only tokens explicitly marked special are stripped during normal
    /// decode (where `skip_special_tokens` itself defaults to true).
    #[serde(default)]
    special: bool,
}

/// Minimal subset of `tokenizer_config.json` needed by the tiktoken loader.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct TiktokenTokenizerConfig {
    /// Format:
    /// `{ "added_tokens_decoder": { "163584": { "content": "[BOS]", "special":
    /// true }, ... } }`
    #[serde(default)]
    added_tokens_decoder: FxHashMap<u32, AddedToken>,
}

/// What the tiktoken loader takes from the model config. The caller passes the
/// effective config it already resolved; the tokenizer does not open
/// `config.json` itself.
#[derive(Debug, Clone, Copy)]
pub struct TiktokenOptions<'a> {
    /// The model's `model_type`, which selects the BPE split pattern:
    /// `cl100k_base` unless the model type has its own.
    pub model_type: Option<&'a str>,
    /// The model's vocabulary size, which bounds the reserved special-token
    /// range after the BPE vocabulary.
    pub vocab_size: Option<u32>,
}

/// Tiktoken tokenizer from `tiktoken.model` or `*.tiktoken` BPE files.
pub struct TiktokenTokenizer {
    backend: Backend,
    metadata: TokenMetadata,
}

enum Backend {
    Fastokens(FastokensBackend),
    Riptoken(RiptokenBackend),
    TiktokenRs(TiktokenRsBackend),
}

struct FastokensBackend {
    inner: Box<fastokens::Tokenizer>,
    /// The bytes of each base token. Added tokens are not byte-level pieces:
    /// they decode to their content, as in tiktoken.
    base_tokens: ByteLevelTable,
}

struct RiptokenBackend {
    inner: Box<riptoken::CoreBPE>,
    allowed_special_tokens: Vec<String>,
}

struct TiktokenRsBackend {
    inner: Box<tiktoken_rs::CoreBPE>,
    /// Reverse map for special / added token strings populated from the
    /// reserved range. This lets `token_to_id` answer special-token lookups
    /// directly without round-tripping through `tiktoken-rs`'s encoder,
    /// which can panic for unknown special-looking strings.
    special_token_ids_by_text: FxHashMap<String, u32>,
    /// Set of out-of-vocab token IDs we have already warned about. The
    /// reserved-slot population in the constructor should keep this empty
    /// under normal operation; it only fills up if a model emits ids at or
    /// above `vocab_upper_bound` (e.g. an engine sampling bug). We dedupe
    /// so streaming decode (which calls `decode` repeatedly on the same prefix)
    /// does not spam.
    warned_unknown_ids: Mutex<FxHashSet<u32>>,
}

struct TokenMetadata {
    /// Number of regular BPE tokens. Token ids in `[0, num_base_tokens)` are
    /// BPE tokens that always decode to text; ids in `[num_base_tokens,
    /// vocab_upper_bound)` live in the special-token slots and are subject
    /// to `skip_special_tokens` filtering.
    num_base_tokens: u32,
    /// Exclusive upper bound on token IDs that `inner` is guaranteed to know
    /// how to decode.
    ///
    /// The constructor registers every id in `[num_base_tokens,
    /// vocab_upper_bound)` with the inner `CoreBPE` as a (named or
    /// `<|reserved_token_{id}|>`) special token, and the BPE
    /// encoder densely covers `[0, num_base_tokens)`. So any id below this
    /// bound is in one of the inner `CoreBPE`'s decoder maps and
    /// `_decode_native_and_split` will not panic on it. `decode` filters
    /// out ids at or above this bound to keep that guarantee.
    vocab_upper_bound: u32,
    /// Ids in `[num_base_tokens, vocab_upper_bound)` whose
    /// `added_tokens_decoder` entry was explicitly marked `"special":
    /// false` — i.e. tokens that should still appear in output
    /// even when `skip_special_tokens = true`. For Kimi K2 / K2.5 this
    /// typically holds the tool-call markers and `<think>` / `</think>`.
    /// Reserved-slot placeholders are not in this set (they default to
    /// special and get skipped).
    non_special_added_ids: FxHashSet<u32>,
    /// Spellings of `non_special_added_ids`, the tokens
    /// [`AddedTokens::NonSpecial`] still matches.
    non_special_added_tokens: Vec<String>,
    /// Raw token string by token id. Base BPE tokens are represented with
    /// lossy UTF-8, matching decode behavior for byte sequences that are not
    /// valid UTF-8 on their own.
    token_by_id: FxHashMap<u32, String>,
}

impl TokenMetadata {
    fn filter_special_tokens(&self, token_ids: &[u32]) -> Vec<u32> {
        token_ids
            .iter()
            .copied()
            .filter(|&id| {
                id < self.num_base_tokens
                    || id >= self.vocab_upper_bound
                    || self.non_special_added_ids.contains(&id)
            })
            .collect()
    }

    fn is_special_id(&self, token_id: u32) -> bool {
        token_id >= self.num_base_tokens
            && token_id < self.vocab_upper_bound
            && !self.non_special_added_ids.contains(&token_id)
    }

    fn id_to_token(&self, token_id: u32) -> Option<String> {
        self.token_by_id.get(&token_id).cloned()
    }
}

impl FastokensBackend {
    fn encode(&self, text: &str, policy: AddedTokenPolicy) -> Result<Vec<u32>> {
        self.inner
            .encode_with_policy(text, false, policy)
            .map_err(|error| backend!("encoding failed: {}", error.as_report()))
    }

    fn decode(&self, token_ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(token_ids.len() * 4);
        for &token_id in token_ids {
            // An unknown id contributes no text, as with riptoken.
            if let Some(token) = self.token_bytes(token_id) {
                bytes.extend_from_slice(token);
            }
        }
        // TODO: use `from_utf8_lossy_owned` once it's stabilized.
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        self.base_tokens
            .get(token_id)
            .or_else(|| Some(self.inner.added_tokens()?.id_to_token(token_id)?.as_bytes()))
    }

    /// Base tokens first, by their exact bytes, as tiktoken's
    /// `encode_single_token` and riptoken do.
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner
            .model()
            .token_to_id(&encode_byte_level(token.as_bytes()))
            .or_else(|| self.inner.added_tokens()?.token_to_id(token))
    }
}

impl RiptokenBackend {
    fn encode(&self, text: &str) -> Vec<u32> {
        // TODO: avoid collecting `allowed_special` every time this method is called.
        let allowed_special: HashSet<&str> =
            self.allowed_special_tokens.iter().map(String::as_str).collect();
        self.inner.encode(text, &allowed_special)
    }

    fn decode(&self, token_ids: &[u32]) -> String {
        let bytes = self.inner.decode_bytes(token_ids);
        String::from_utf8_lossy_owned(bytes)
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.encode_single_token(token.as_bytes())
    }
}

impl TiktokenRsBackend {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode_with_special_tokens(text)
    }

    fn decode(&self, token_ids: &[u32], metadata: &TokenMetadata) -> String {
        let safe_ids: Vec<u32> = token_ids
            .iter()
            .copied()
            .filter(|&id| {
                if id >= metadata.vocab_upper_bound {
                    self.warn_unknown_id(id);
                    return false;
                }
                true
            })
            .collect();
        let bytes: Vec<u8> = self.inner._decode_native_and_split(safe_ids).flatten().collect();
        String::from_utf8_lossy_owned(bytes)
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        if let Some(&token_id) = self.special_token_ids_by_text.get(token) {
            return Some(token_id);
        }

        // Fall back to ordinary encoding for regular vocabulary items. This
        // deliberately avoids `encode_with_special_tokens`: older `tiktoken-rs`
        // versions can panic if the input text merely *looks* like a special
        // token but is not registered in `special_tokens_encoder`.
        let ids = self.inner.encode_ordinary(token);
        if ids.len() == 1 { Some(ids[0]) } else { None }
    }

    /// Log a warning the first time an unknown token id is seen during decode,
    /// deduped across calls so streaming decode does not spam the log for
    /// the same id.
    fn warn_unknown_id(&self, token_id: u32) {
        let newly_inserted = self
            .warned_unknown_ids
            .lock()
            .map(|mut set| set.insert(token_id))
            .unwrap_or(false);
        if newly_inserted {
            warn!(
                token_id,
                "tiktoken-rs decode encountered token id not in the vocabulary; skipping. \
                 This typically indicates a sparse-vocab model whose `added_tokens_decoder` \
                 does not list every reserved id in the special-token range."
            );
        }
    }
}

impl TiktokenTokenizer {
    /// Load a tiktoken tokenizer from a `.tiktoken` / `tiktoken.model` BPE
    /// file.
    ///
    /// The BPE file format is one `<base64-token-bytes> <rank>` pair per line,
    /// the same format used by OpenAI's tiktoken and by HuggingFace model
    /// repos that ship tiktoken files (e.g. DeepSeek, Kimi K2).
    ///
    /// Special / added tokens are read from `tokenizer_config.json` in the same
    /// directory when present.
    ///
    /// Tries fastokens, then riptoken (unless `VLLM_RS_DISABLE_RIPTOKEN` is
    /// set), then tiktoken-rs. riptoken merges tied pairs in pieces of 500
    /// bytes or more from the right, so for a file fastokens rejects such
    /// pieces can encode differently from tiktoken.
    pub fn new(path: &Path, options: TiktokenOptions<'_>) -> Result<Self> {
        match Self::new_fastokens(path, options) {
            Ok(tokenizer) => return Ok(tokenizer),
            Err(error) => {
                warn!(
                    path = %path.display(),
                    error = %error.as_report(),
                    "failed to load tokenizer with fastokens; falling back (riptoken, if used, can \
                     encode pieces of 500 bytes or more differently from tiktoken)"
                );
            }
        }

        if std::env::var_os(DISABLE_RIPTOKEN_ENV).is_some() {
            return Self::new_tiktoken_rs(path, options);
        }

        match Self::new_riptoken(path, options) {
            Ok(tokenizer) => Ok(tokenizer),
            Err(error) => {
                warn!(
                    path = %path.display(),
                    error = %error.as_report(),
                    "failed to load tokenizer with riptoken; falling back to tiktoken-rs"
                );
                Self::new_tiktoken_rs(path, options)
            }
        }
    }

    /// Load from `tiktoken.model` / `*.tiktoken` with fastokens.
    ///
    /// fastokens turns the ranks into BPE merges, so it rejects rank tables
    /// that are sparse or hold a token that does not split into two
    /// lower-ranked tokens.
    pub fn new_fastokens(path: &Path, options: TiktokenOptions<'_>) -> Result<Self> {
        info!(path = %path.display(), "loading tokenizer with fastokens (BPE file)");

        let config = LoadedTiktokenConfig::load(path, options.vocab_size)?;
        let ranks: Vec<(Vec<u8>, u32)> = config.encoder.into_iter().collect();
        // tiktoken matches an added token by its exact text, so the HF
        // `single_word`/`lstrip`/`rstrip`/`normalized` flags stay off.
        let added_tokens: Vec<AddedTokenConfig> = config
            .special_tokens_encoder
            .into_iter()
            .map(|(content, id)| AddedTokenConfig {
                id,
                content,
                single_word: false,
                lstrip: false,
                rstrip: false,
                normalized: false,
                special: config.metadata.is_special_id(id),
            })
            .collect();
        let inner = fastokens::Tokenizer::from_tiktoken_ranks_with_added_tokens(
            &ranks,
            bpe_pattern(options.model_type),
            &added_tokens,
        )
        .map_err(|error| {
            backend!(
                "failed to create fastokens tokenizer from {}: {}",
                path.display(),
                error.as_report()
            )
        })?;

        // fastokens rejects sparse ranks, so every base id has a token.
        let base_tokens = ByteLevelTable::new(
            (0..config.metadata.num_base_tokens).map(|id| inner.model().id_to_token(id)),
        );

        Ok(Self {
            backend: Backend::Fastokens(FastokensBackend {
                inner: Box::new(inner),
                base_tokens,
            }),
            metadata: config.metadata,
        })
    }

    /// Load from `tiktoken.model` / `*.tiktoken` with riptoken.
    pub fn new_riptoken(path: &Path, options: TiktokenOptions<'_>) -> Result<Self> {
        info!(path = %path.display(), "loading tokenizer with riptoken (BPE file)");

        let config = LoadedTiktokenConfig::load(path, options.vocab_size)?;
        let allowed_special_tokens = config.special_tokens_encoder.keys().cloned().collect();
        let inner = riptoken::CoreBPE::new(
            config.encoder.into_iter().collect(),
            config.special_tokens_encoder.into_iter().collect(),
            bpe_pattern(options.model_type),
        )
        .map_err(|error| {
            backend!(
                "failed to create riptoken tokenizer from {}: {error}",
                path.display()
            )
        })?;

        Ok(Self {
            backend: Backend::Riptoken(RiptokenBackend {
                inner: Box::new(inner),
                allowed_special_tokens,
            }),
            metadata: config.metadata,
        })
    }

    /// Load from `tiktoken.model` / `*.tiktoken` with tiktoken-rs.
    pub fn new_tiktoken_rs(path: &Path, options: TiktokenOptions<'_>) -> Result<Self> {
        info!(path = %path.display(), "loading tokenizer with tiktoken-rs (BPE file)");

        let config = LoadedTiktokenConfig::load(path, options.vocab_size)?;
        let special_token_ids_by_text = config.special_tokens_encoder.clone();
        let inner = tiktoken_rs::CoreBPE::new(
            config.encoder,
            config.special_tokens_encoder,
            bpe_pattern(options.model_type),
        )
        .map_err(|error| {
            backend!(
                "failed to create tiktoken-rs tokenizer from {}: {error}",
                path.display()
            )
        })?;

        Ok(Self {
            backend: Backend::TiktokenRs(TiktokenRsBackend {
                inner: Box::new(inner),
                special_token_ids_by_text,
                warned_unknown_ids: Mutex::new(FxHashSet::default()),
            }),
            metadata: config.metadata,
        })
    }
}

struct LoadedTiktokenConfig {
    encoder: FxHashMap<Vec<u8>, u32>,
    special_tokens_encoder: FxHashMap<String, u32>,
    metadata: TokenMetadata,
}

impl LoadedTiktokenConfig {
    fn load(path: &Path, vocab_size: Option<u32>) -> Result<Self> {
        let content = fs::read_to_string(path)
            .map_err(|error| backend!("failed to read tiktoken file: {}", error.as_report()))?;
        let mut encoder: FxHashMap<Vec<u8>, u32> =
            FxHashMap::with_capacity_and_hasher(content.lines().count(), Default::default());
        for (index, line) in content.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let at = || format!("{}:{}", path.display(), index + 1);
            let mut parts = line.split_whitespace();
            let token_b64 = parts
                .next()
                .ok_or_else(|| backend!("missing token in tiktoken file at {}", at()))?;
            let rank_str = parts
                .next()
                .ok_or_else(|| backend!("missing rank in tiktoken file at {}", at()))?;
            let token_bytes =
                base64::engine::general_purpose::STANDARD.decode(token_b64).map_err(|error| {
                    backend!("invalid base64 in tiktoken file at {}: {error}", at())
                })?;
            let rank: u32 = rank_str
                .parse()
                .map_err(|error| backend!("invalid rank in tiktoken file at {}: {error}", at()))?;
            encoder.insert(token_bytes, rank);
        }

        let parent_dir = path.parent();

        // Read added/special tokens (id -> {name, special}) from
        // tokenizer_config.json in the same dir.
        let added_tokens_by_id = parent_dir
            .map(|dir| dir.join("tokenizer_config.json"))
            .filter(|p| p.exists())
            .and_then(|config_path| read_checkpoint_json(&config_path).ok())
            .map(|config: TiktokenTokenizerConfig| config.added_tokens_decoder)
            .unwrap_or_default();

        // Build the full special-tokens encoder by populating the reserved
        // range that follows the BPE vocabulary. Unknown reserved slots get
        // Python-compatible placeholder names so sampled ids can still decode.
        //
        // Note: `*.tiktoken` ranks are token ids, and they are not guaranteed
        // to be contiguous. The base-vocab boundary is therefore `max_rank + 1`,
        // not `encoder.len()`.
        let num_base_tokens =
            encoder.values().copied().max().map_or(0, |max_rank| max_rank.saturating_add(1));
        let max_added_id = added_tokens_by_id.keys().copied().max().unwrap_or(0);
        let reserved_end = vocab_size
            .unwrap_or_else(|| num_base_tokens.saturating_add(FALLBACK_NUM_RESERVED_SPECIAL_TOKENS))
            .max(num_base_tokens)
            .max(max_added_id.saturating_add(1));

        let mut special_tokens_encoder: FxHashMap<String, u32> =
            FxHashMap::with_capacity_and_hasher(
                (reserved_end - num_base_tokens) as usize,
                Default::default(),
            );
        let mut non_special_added_ids: FxHashSet<u32> = FxHashSet::default();
        let mut non_special_added_tokens = Vec::new();
        for id in num_base_tokens..reserved_end {
            let name = match added_tokens_by_id.get(&id) {
                Some(token) => {
                    if !token.special {
                        non_special_added_ids.insert(id);
                        non_special_added_tokens.push(token.content.clone());
                    }
                    token.content.clone()
                }
                None => format!("<|reserved_token_{id}|>"),
            };
            special_tokens_encoder.insert(name, id);
        }

        let mut token_by_id: FxHashMap<u32, String> = FxHashMap::with_capacity_and_hasher(
            encoder.len() + special_tokens_encoder.len(),
            Default::default(),
        );
        for (token_bytes, &id) in &encoder {
            token_by_id.insert(id, String::from_utf8_lossy(token_bytes).into_owned());
        }
        for (token, &id) in &special_tokens_encoder {
            token_by_id.insert(id, token.clone());
        }

        Ok(Self {
            encoder,
            special_tokens_encoder,
            metadata: TokenMetadata {
                num_base_tokens,
                vocab_upper_bound: reserved_end,
                non_special_added_ids,
                non_special_added_tokens,
                token_by_id,
            },
        })
    }
}

impl Tokenizer for TiktokenTokenizer {
    fn encode_with(
        &self,
        text: &str,
        _add_special_tokens: bool,
        added_tokens: AddedTokens,
    ) -> Result<Vec<u32>> {
        // Tiktoken does not have a separate add_special_tokens toggle; every
        // backend recognizes registered special tokens in the input.
        Ok(match added_tokens {
            AddedTokens::All => match &self.backend {
                Backend::Fastokens(backend) => backend.encode(text, AddedTokenPolicy::All)?,
                Backend::Riptoken(backend) => backend.encode(text),
                Backend::TiktokenRs(backend) => backend.encode(text),
            },
            AddedTokens::NonSpecial => {
                // Every added token is registered as a tiktoken special token,
                // so allow only the ones not flagged `special`.
                // TODO: avoid collecting `allowed_special` every time this method is called.
                let allowed_special = || -> HashSet<&str> {
                    self.metadata.non_special_added_tokens.iter().map(String::as_str).collect()
                };
                match &self.backend {
                    Backend::Fastokens(backend) => {
                        backend.encode(text, AddedTokenPolicy::SkipSpecial)?
                    }
                    Backend::Riptoken(backend) => backend.inner.encode(text, &allowed_special()),
                    Backend::TiktokenRs(backend) => {
                        backend
                            .inner
                            .encode(text, &allowed_special())
                            .map_err(|error| backend!("tiktoken-rs failed to encode: {error}"))?
                            .0
                    }
                }
            }
            AddedTokens::None => match &self.backend {
                Backend::Fastokens(backend) => backend.encode(text, AddedTokenPolicy::None)?,
                Backend::Riptoken(backend) => backend.inner.encode_ordinary(text),
                Backend::TiktokenRs(backend) => backend.inner.encode_ordinary(text),
            },
        })
    }

    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        // Logprobs decode candidates individually, so avoid the general sequence pipeline.
        if let &[token_id] = token_ids {
            if skip_special_tokens && self.metadata.is_special_id(token_id) {
                return Ok(String::new());
            }
            if let Some(token) = self.metadata.id_to_token(token_id) {
                return Ok(token);
            }
        }

        // Filter passes:
        //
        // 1. The constructor registers every id in `[num_base_tokens, vocab_upper_bound)` as a
        //    special token (named or `<|reserved_token_{id}|>` placeholder, matching
        //    `tokenization_kimi.py`). The tiktoken-rs backend additionally drops ids at or above
        //    that bound so `_decode_native_and_split` cannot panic; riptoken's `decode_bytes`
        //    already skips unknown ids, and so does `FastokensBackend::decode`.
        //
        // 2. When `skip_special_tokens = true`, ids in `[num_base_tokens, vocab_upper_bound)` are
        //    dropped *unless* they were marked `"special": false` in `added_tokens_decoder`. This
        //    matches HuggingFace's tokenizer semantics: tool-call markers and `<think>` /
        //    `</think>` (which Kimi K2 / K2.5 declare as non-special) stay in the output, while
        //    BOS/EOS/header tokens and reserved-slot placeholders are stripped.
        //
        // Lossy UTF-8 decoding (instead of strict `String::from_utf8`) is used so
        // partial multi-byte sequences become `\u{FFFD}`, which `DecodeStream`
        // relies on to detect incomplete characters during streaming.
        let ids = if skip_special_tokens {
            &self.metadata.filter_special_tokens(token_ids)
        } else {
            token_ids
        };

        Ok(match &self.backend {
            Backend::Fastokens(backend) => backend.decode(ids),
            Backend::Riptoken(backend) => backend.decode(ids),
            Backend::TiktokenRs(backend) => backend.decode(ids, &self.metadata),
        })
    }

    fn token_bytes(&self, token_id: u32) -> Option<Vec<u8>> {
        match &self.backend {
            Backend::Fastokens(backend) => backend.token_bytes(token_id).map(<[u8]>::to_vec),
            Backend::Riptoken(backend) => backend.inner.decode_single_token_bytes(token_id).ok(),
            // Same bound as `TiktokenRsBackend::decode`, which would panic past it.
            Backend::TiktokenRs(backend) => {
                (token_id < self.metadata.vocab_upper_bound).then(|| {
                    backend.inner._decode_native_and_split(vec![token_id]).flatten().collect()
                })
            }
        }
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        match &self.backend {
            Backend::Fastokens(backend) => backend.token_to_id(token),
            Backend::Riptoken(backend) => backend.token_to_id(token),
            Backend::TiktokenRs(backend) => backend.token_to_id(token),
        }
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.metadata.id_to_token(id)
    }

    fn is_special_id(&self, token_id: u32) -> bool {
        self.metadata.is_special_id(token_id)
    }

    fn create_decode_stream(
        &self,
        prompt_token_ids: &[u32],
        skip_special_tokens: bool,
        min_bytes_to_buffer: usize,
    ) -> Box<dyn IncrementalDecoder + '_> {
        Box::new(ByteDecodeStream::new(
            self,
            prompt_token_ids,
            skip_special_tokens,
            min_bytes_to_buffer,
        ))
    }

    fn vocab_size(&self) -> usize {
        // Exclusive upper bound on token ids the tokenizer can decode (BPE base
        // tokens plus the registered special/reserved slots), used to range-check
        // `bad_words` token IDs so tiktoken models are not exempt from validation.
        self.metadata.vocab_upper_bound as usize
    }
}

/// Select the BPE regex pattern for a tiktoken model by its `model_type`.
///
/// Most tiktoken models use the `cl100k_base` regex. Kimi and Qwen4 models ship
/// custom regexes in their Python tokenizer implementations; we mirror the
/// explicit `model_type` switch used by Dynamo instead of heuristically parsing
/// Python source files.
fn bpe_pattern(model_type: Option<&str>) -> &'static str {
    match model_type {
        Some("kimi" | "kimi_k2" | "kimi_k25" | "kimi_k3" | "kimi_k31" | "deepseek_v3") => {
            KIMI_PATTERN
        }
        Some("qwen4_moe") => QWEN_PATTERN,
        _ => CL100K_BASE_PATTERN,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use base64::Engine as _;
    use tempfile::TempDir;

    use super::{
        Backend, CL100K_BASE_PATTERN, KIMI_PATTERN, QWEN_PATTERN, TiktokenOptions,
        TiktokenTokenizer, TiktokenTokenizerConfig, bpe_pattern,
    };
    use crate::{AddedTokens, Tokenizer};

    /// Options with no model type and no model `vocab_size`, so the
    /// constructor takes the `cl100k_base` pattern and the
    /// `FALLBACK_NUM_RESERVED_SPECIAL_TOKENS` (256) path.
    const DEFAULT_OPTIONS: TiktokenOptions<'static> = TiktokenOptions {
        model_type: None,
        vocab_size: None,
    };

    /// Write a minimal `*.tiktoken` BPE file (one token per byte 0..=255) into
    /// `dir` and return its path. The single-byte vocab is enough to
    /// exercise the multi-byte / streaming UTF-8 paths without depending on
    /// any pretrained tokenizer asset.
    fn write_synthetic_bpe_file(dir: &std::path::Path) -> PathBuf {
        let mut content = String::new();
        for byte in 0u8..=255 {
            let b64 = base64::engine::general_purpose::STANDARD.encode([byte]);
            content.push_str(&format!("{b64} {}\n", byte as u32));
        }
        let path = dir.join("test.tiktoken");
        fs::write(&path, content).expect("write tiktoken file");
        path
    }

    /// Write a synthetic `*.tiktoken` file whose base-vocab ranks are
    /// sparse/non-contiguous.
    ///
    /// This reproduces the important edge case for `num_base_tokens`: it must
    /// be derived from `max_rank + 1`, not `encoder.len()`, otherwise
    /// high-rank base tokens get misclassified as reserved/special ids.
    fn write_sparse_rank_bpe_file(dir: &std::path::Path) -> PathBuf {
        let mut content = String::new();
        for byte in 0u8..=255 {
            let b64 = base64::engine::general_purpose::STANDARD.encode([byte]);
            content.push_str(&format!("{b64} {}\n", byte as u32));
        }

        let high_rank_token = base64::engine::general_purpose::STANDARD.encode(b"SPARSE");
        content.push_str(&format!("{high_rank_token} 1000\n"));

        let path = dir.join("sparse-rank.tiktoken");
        fs::write(&path, content).expect("write sparse-rank tiktoken file");
        path
    }

    /// Write a `*.tiktoken` file of the 256 single bytes followed by `merges`,
    /// ranked in order from 256.
    fn write_bpe_file_with_merges(dir: &Path, merges: &[&[u8]]) -> PathBuf {
        let mut content = String::new();
        let tokens = (0u8..=255).map(|byte| vec![byte]).chain(merges.iter().map(|m| m.to_vec()));
        for (rank, token) in tokens.enumerate() {
            let b64 = base64::engine::general_purpose::STANDARD.encode(token);
            content.push_str(&format!("{b64} {rank}\n"));
        }
        let path = dir.join("merges.tiktoken");
        fs::write(&path, content).expect("write tiktoken file");
        path
    }

    /// What tiktoken gives for a run of `n` `a` bytes when `aa` (rank 256) is
    /// the only merge: every pair ties, and the leftmost merges first.
    fn leftmost_pair_ids(n: usize) -> Vec<u32> {
        let mut ids = vec![256; n / 2];
        if n % 2 == 1 {
            ids.push(u32::from(b'a'));
        }
        ids
    }

    #[test]
    fn tiktoken_load_error_names_the_physical_line() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let path = dir.path().join("bad.tiktoken");
        fs::write(&path, "IQ== 0\n\nIg== x\n").expect("write tiktoken file");

        let Err(error) = TiktokenTokenizer::new_riptoken(&path, DEFAULT_OPTIONS) else {
            panic!("a malformed rank should fail to load");
        };
        assert_eq!(
            error.to_string(),
            format!(
                "tokenizer error: invalid rank in tiktoken file at {}:3: invalid digit \
                 found in string",
                path.display()
            )
        );
    }

    /// Build a `TiktokenTokenizer` with each backend from a BPE file.
    fn explicit_backends(path: &Path, options: TiktokenOptions<'_>) -> Vec<TiktokenTokenizer> {
        vec![
            TiktokenTokenizer::new_fastokens(path, options).expect("load fastokens backend"),
            TiktokenTokenizer::new_riptoken(path, options).expect("load riptoken backend"),
            TiktokenTokenizer::new_tiktoken_rs(path, options).expect("load tiktoken-rs backend"),
        ]
    }

    fn tiktoken_backends() -> (Vec<TiktokenTokenizer>, TempDir) {
        let dir = tempfile::tempdir().expect("create temp dir");
        let path = write_synthetic_bpe_file(dir.path());
        (explicit_backends(&path, DEFAULT_OPTIONS), dir)
    }

    /// Verify that tiktoken decode uses lossy UTF-8 (producing `\u{FFFD}`)
    /// rather than returning an error for incomplete multi-byte sequences.
    /// This is critical for streaming decode — `DecodeStream` relies on
    /// `\u{FFFD}` to detect incomplete characters.
    #[test]
    fn tiktoken_decode_incomplete_utf8_produces_replacement_char() {
        let (backends, _dir) = tiktoken_backends();

        for backend in backends {
            let ids = backend.encode("你", false).unwrap();
            let full = backend.decode(&ids, false).unwrap();
            assert_eq!(full, "你");
            // The synthetic vocab has single bytes only, so a prefix is a partial character.
            assert_eq!(backend.decode(&ids[..1], false).unwrap(), "\u{FFFD}");

            let text_with_multibyte = "Hello你好World";
            let all_ids = backend.encode(text_with_multibyte, false).unwrap();
            for &id in &all_ids {
                let bytes = [u8::try_from(id).expect("synthetic token id must fit in one byte")];
                let expected = String::from_utf8_lossy(&bytes);
                assert_eq!(backend.decode(&[id], false).unwrap(), expected);
            }
        }
    }

    /// Per-token bytes keep a multi-byte character split across tokens, join
    /// to the decoded text, and give a special token's spelling.
    #[test]
    fn tiktoken_token_bytes_are_raw_bytes() {
        let (backends, _dir) = tiktoken_backends();
        for backend in backends {
            let ids = backend.encode("你!", false).unwrap();
            let bytes = ids.iter().map(|&id| backend.token_bytes(id).unwrap()).collect::<Vec<_>>();
            assert_eq!(bytes, [[0xe4], [0xbd], [0xa0], *b"!"]);
            for (&id, bytes) in ids.iter().zip(&bytes) {
                assert_eq!(
                    backend.decode(&[id], false).unwrap(),
                    String::from_utf8_lossy(bytes)
                );
            }
            assert_eq!(backend.token_bytes(300).unwrap(), b"<|reserved_token_300|>");
            assert_eq!(
                backend.decode(&[300], false).unwrap(),
                "<|reserved_token_300|>"
            );
            assert_eq!(backend.token_bytes(600), None);
        }
    }

    #[test]
    fn tiktoken_vocab_size_reports_upper_bound() {
        // The synthetic BPE file has 256 base tokens (bytes 0..=255) and ships no
        // sibling config, so the constructor uses the 256-slot reserved fallback,
        // giving a vocab upper bound of 512.
        let (backends, _dir) = tiktoken_backends();
        for backend in backends {
            assert_eq!(backend.vocab_size(), 512);
        }
    }

    /// When the caller passes the model's `vocab_size`, the reserved-token range
    /// must be sized to it rather than to the 256-slot fallback. This is the
    /// general (non-Kimi-specific) path: any tiktoken model whose config says
    /// e.g. `vocab_size = 280` should populate reserved slots for
    /// `[num_base_tokens, 280)` and nothing beyond.
    #[test]
    fn tiktoken_reserved_range_uses_vocab_size_option() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let bpe_path = write_synthetic_bpe_file(dir.path());
        // num_base_tokens = 256, vocab_size = 280 → reserved range = [256, 280) (24
        // slots, smaller than the 256 fallback so we can prove the config value
        // is honoured).

        for backend in explicit_backends(
            &bpe_path,
            TiktokenOptions {
                vocab_size: Some(280),
                ..DEFAULT_OPTIONS
            },
        ) {
            // Inside the configured range: reserved placeholder, round-trips both ways.
            let in_range_id: u32 = 270;
            let placeholder = format!("<|reserved_token_{in_range_id}|>");
            assert_eq!(backend.decode(&[in_range_id], false).unwrap(), placeholder);
            assert_eq!(
                backend.encode(&placeholder, false).unwrap(),
                vec![in_range_id]
            );
            assert_eq!(
                backend.id_to_token(in_range_id).as_deref(),
                Some(placeholder.as_str())
            );

            // Outside the configured range: not registered as a reserved slot — falls
            // through to the backend's unknown-id behavior. The point is that we *don't*
            // over-populate beyond what the model actually exposes.
            let out_of_range_id: u32 = 290;
            let out_of_range_placeholder = format!("<|reserved_token_{out_of_range_id}|>");
            assert_eq!(backend.decode(&[out_of_range_id], false).unwrap(), "");
            assert_eq!(backend.token_to_id(&out_of_range_placeholder), None);
            assert_eq!(backend.id_to_token(out_of_range_id), None);
        }
    }

    /// Sparse/non-contiguous BPE ranks must still count as base-vocab ids.
    ///
    /// Regression shape:
    /// - base vocabulary contains ids 0..=255 and also a normal BPE token at id 1000
    /// - if `num_base_tokens` were computed as `encoder.len()` (257), id 1000 would be
    ///   misclassified as special/reserved and disappear under `skip_special_tokens = true`
    #[test]
    fn tiktoken_sparse_base_ranks_are_not_misclassified_as_special() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let bpe_path = write_sparse_rank_bpe_file(dir.path());
        let options = TiktokenOptions {
            vocab_size: Some(1002),
            ..DEFAULT_OPTIONS
        };

        // fastokens rejects sparse ranks, so `new` falls back to riptoken.
        assert!(TiktokenTokenizer::new_fastokens(&bpe_path, options).is_err());
        let fallback = TiktokenTokenizer::new(&bpe_path, options).expect("load fallback backend");
        assert!(matches!(fallback.backend, Backend::Riptoken(_)));
        for backend in [
            fallback,
            TiktokenTokenizer::new_riptoken(&bpe_path, options).expect("load riptoken backend"),
            TiktokenTokenizer::new_tiktoken_rs(&bpe_path, options)
                .expect("load tiktoken-rs backend"),
        ] {
            let sparse_id = backend.token_to_id("SPARSE");
            assert_eq!(sparse_id, Some(1000));
            assert_eq!(backend.id_to_token(1000).as_deref(), Some("SPARSE"));
            assert!(!backend.is_special_id(1000));
            assert_eq!(backend.decode(&[1000], false).unwrap(), "SPARSE");
            assert_eq!(backend.decode(&[1000], true).unwrap(), "SPARSE");
        }
    }

    /// `skip_special_tokens` must:
    ///  * keep regular BPE token text unchanged,
    ///  * drop ids whose `added_tokens_decoder` entry says `"special": true`,
    ///  * drop reserved-slot placeholder ids (which default to special),
    ///  * keep ids whose `added_tokens_decoder` entry says `"special": false` — this is how Kimi K2
    ///    / K2.5 marks tool-call markers and `<think>` / `</think>`.
    ///
    /// Synthetic backend has `num_base_tokens = 256`. We write a
    /// `tokenizer_config.json` that names ids 257 (special) and 258
    /// (non-special), and a `vocab_size` covering both.
    /// Id 259 stays a default reserved placeholder (special).
    #[test]
    fn tiktoken_skip_special_tokens_filters_special_but_keeps_non_special_added_tokens() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let bpe_path = write_synthetic_bpe_file(dir.path());
        fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
                "added_tokens_decoder": {
                    "257": { "content": "<|im_end|>", "special": true },
                    "258": { "content": "<|tool_call_begin|>", "special": false }
                }
            }"#,
        )
        .expect("write tokenizer_config.json");

        for backend in explicit_backends(
            &bpe_path,
            TiktokenOptions {
                vocab_size: Some(260),
                ..DEFAULT_OPTIONS
            },
        ) {
            // Resolve the BPE ids for "Hi" so we can interleave them with special-token
            // ids.
            let h = backend.encode("H", false).unwrap()[0];
            let i = backend.encode("i", false).unwrap()[0];

            let special_id: u32 = 257; // <|im_end|>
            let non_special_id: u32 = 258; // <|tool_call_begin|>
            let reserved_id: u32 = 259; // default <|reserved_token_259|> placeholder

            assert_eq!(backend.decode(&[special_id], false).unwrap(), "<|im_end|>");
            assert_eq!(backend.decode(&[special_id], true).unwrap(), "");
            assert_eq!(
                backend.decode(&[non_special_id], true).unwrap(),
                "<|tool_call_begin|>"
            );
            assert_eq!(backend.decode(&[reserved_id], true).unwrap(), "");

            let ids = vec![h, special_id, i, non_special_id, reserved_id];

            // skip_special_tokens = false: everything is rendered as-is.
            let kept = backend.decode(&ids, false).unwrap();
            assert_eq!(
                kept,
                "H<|im_end|>i<|tool_call_begin|><|reserved_token_259|>"
            );

            // skip_special_tokens = true: special token (257) and reserved placeholder
            // (259) are dropped; the non-special added token (258) survives.
            let stripped = backend.decode(&ids, true).unwrap();
            assert_eq!(stripped, "Hi<|tool_call_begin|>");
        }
    }

    #[test]
    fn tiktoken_added_token_policies_select_registered_tokens() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let bpe_path = write_synthetic_bpe_file(dir.path());
        fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
                "added_tokens_decoder": {
                    "257": { "content": "<|im_end|>", "special": true },
                    "258": { "content": "<|tool_call_begin|>", "special": false }
                }
            }"#,
        )
        .expect("write tokenizer_config.json");

        let input = "<|im_end|><|tool_call_begin|><|reserved_token_259|>";
        let expected: Vec<u32> = input.as_bytes().iter().copied().map(u32::from).collect();
        for backend in explicit_backends(
            &bpe_path,
            TiktokenOptions {
                vocab_size: Some(260),
                ..DEFAULT_OPTIONS
            },
        ) {
            assert_eq!(backend.encode("<|im_end|>", false).unwrap(), vec![257]);
            assert_eq!(
                backend.encode("<|tool_call_begin|>", false).unwrap(),
                vec![258]
            );
            assert_eq!(
                backend.encode("<|reserved_token_259|>", false).unwrap(),
                vec![259]
            );
            assert_eq!(backend.encode_ordinary(input).unwrap(), expected);

            let mut non_special = b"<|im_end|>".map(u32::from).to_vec();
            non_special.push(258);
            non_special.extend(b"<|reserved_token_259|>".map(u32::from));
            assert_eq!(
                backend.encode_with(input, false, AddedTokens::NonSpecial).unwrap(),
                non_special
            );
        }
    }

    #[test]
    fn bpe_pattern_by_model_type() {
        for model_type in [
            "kimi",
            "kimi_k2",
            "kimi_k25",
            "kimi_k3",
            "kimi_k31",
            "deepseek_v3",
        ] {
            assert_eq!(bpe_pattern(Some(model_type)), KIMI_PATTERN, "{model_type}");
        }
        assert_eq!(bpe_pattern(Some("qwen4_moe")), QWEN_PATTERN);
        assert_eq!(bpe_pattern(Some("gpt2")), CL100K_BASE_PATTERN);
        assert_eq!(bpe_pattern(None), CL100K_BASE_PATTERN);
    }

    #[test]
    fn tiktoken_tokenizer_config_models_added_tokens_decoder() {
        let config: TiktokenTokenizerConfig = serde_json::from_value(serde_json::json!({
            "added_tokens_decoder": {
                "257": { "content": "<think>" },
                "258": { "content": "</think>", "special": true }
            }
        }))
        .unwrap();

        let added_tokens = config.added_tokens_decoder;
        assert_eq!(added_tokens.len(), 2);
        assert_eq!(
            added_tokens.get(&257).map(|t| t.content.as_str()),
            Some("<think>")
        );
        assert_eq!(added_tokens.get(&257).map(|t| t.special), Some(false));
        assert_eq!(
            added_tokens.get(&258).map(|t| (t.content.as_str(), t.special)),
            Some(("</think>", true))
        );
    }

    /// Reserved token ids in `[num_base_tokens, num_base_tokens + 256)` must
    /// decode to their placeholder name (matching `tokenization_kimi.py`'s
    /// `<|reserved_token_{i}|>` format), even when the source
    /// `tokenizer_config.json` does not list them in `added_tokens_decoder`.
    ///
    /// In our synthetic backend `num_base_tokens = 256` (256 single-byte BPE
    /// tokens), so the reserved range is `[256, 512)`. Picking id 300 —
    /// well inside that range and absent from any `added_tokens_decoder` —
    /// should round-trip both ways.
    #[test]
    fn tiktoken_reserved_token_round_trip() {
        let (backends, _dir) = tiktoken_backends();

        for backend in backends {
            let reserved_id: u32 = 300;
            let placeholder = format!("<|reserved_token_{reserved_id}|>");

            let decoded = backend.decode(&[reserved_id], false).unwrap();
            assert_eq!(decoded, placeholder);

            // The placeholder name should also encode back to the same single id, since
            // the constructor registers it as a special token with `CoreBPE`.
            let encoded = backend.encode(&placeholder, false).unwrap();
            assert_eq!(encoded, vec![reserved_id]);

            assert_eq!(backend.token_to_id(&placeholder), Some(reserved_id));
            assert_eq!(
                backend.id_to_token(reserved_id).as_deref(),
                Some(placeholder.as_str())
            );
        }
    }

    /// Decoding a token id that is beyond even the reserved range must not
    /// panic — it falls through to the warn-and-skip backstop instead of
    /// crashing the worker thread.
    #[test]
    fn tiktoken_rs_decode_unknown_token_id_does_not_panic() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let path = write_synthetic_bpe_file(dir.path());
        let backend = TiktokenTokenizer::new_tiktoken_rs(&path, DEFAULT_OPTIONS)
            .expect("load tiktoken-rs backend");

        // ID well above num_base_tokens (256) + reserved (256) = 512 — guaranteed
        // unknown.
        let unknown_id: u32 = 999_999;
        let result = backend.decode(&[unknown_id], false);
        assert_eq!(result.unwrap(), "");
        assert_eq!(backend.decode(&[unknown_id], true).unwrap(), "");

        // Mixed: known bytes for "Hi" surrounding an unknown id should yield just "Hi".
        let h = backend.encode("H", false).unwrap()[0];
        let i = backend.encode("i", false).unwrap()[0];
        let result = backend.decode(&[h, unknown_id, i], false).unwrap();
        assert_eq!(result, "Hi");
    }

    #[test]
    fn riptoken_decode_unknown_token_id_does_not_panic() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let path = write_synthetic_bpe_file(dir.path());
        let backend =
            TiktokenTokenizer::new_riptoken(&path, DEFAULT_OPTIONS).expect("load riptoken backend");

        let unknown_id: u32 = 999_999;
        assert_eq!(backend.decode(&[unknown_id], false).unwrap(), "");

        let h = backend.encode("H", false).unwrap()[0];
        let i = backend.encode("i", false).unwrap()[0];
        assert_eq!(backend.decode(&[h, unknown_id, i], false).unwrap(), "Hi");
    }

    #[test]
    fn fastokens_decode_unknown_token_id_does_not_panic() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let path = write_synthetic_bpe_file(dir.path());
        let backend = TiktokenTokenizer::new_fastokens(&path, DEFAULT_OPTIONS)
            .expect("load fastokens backend");

        let unknown_id: u32 = 999_999;
        assert_eq!(backend.decode(&[unknown_id], false).unwrap(), "");
        assert_eq!(backend.decode(&[unknown_id], true).unwrap(), "");

        let h = backend.encode("H", false).unwrap()[0];
        let i = backend.encode("i", false).unwrap()[0];
        assert_eq!(backend.decode(&[h, unknown_id, i], false).unwrap(), "Hi");
    }

    /// Streaming decode of CJK text through tiktoken should produce the
    /// original text without errors, even though individual tokens may
    /// represent partial UTF-8 byte sequences.
    #[test]
    fn tiktoken_streaming_decode_multibyte() {
        let (backends, _dir) = tiktoken_backends();
        for backend in backends {
            let text = "你好世界"; // 4 CJK characters
            let ids = backend.encode(text, false).unwrap();

            let mut decoder = backend.create_decode_stream(&[], false, 0);
            let mut output = String::new();
            for &id in &ids {
                decoder.push_token(id).unwrap();
                if let Some(chunk) = decoder.next_chunk() {
                    output.push_str(&chunk.text);
                }
            }
            let (last_chunk, full) = decoder.flush(None).unwrap();
            if let Some(chunk) = last_chunk {
                output.push_str(&chunk.text);
            }

            assert_eq!(output, text);
            assert_eq!(full.text, text);
        }
    }

    /// Mixed ASCII and multi-byte text should stream correctly through
    /// tiktoken.
    #[test]
    fn tiktoken_streaming_decode_mixed_ascii_and_multibyte() {
        let (backends, _dir) = tiktoken_backends();
        for backend in backends {
            let text = "Hello 你好 World 🌍";
            let ids = backend.encode(text, false).unwrap();

            let mut decoder = backend.create_decode_stream(&[], false, 0);
            let mut output = String::new();
            for &id in &ids {
                decoder.push_token(id).unwrap();
                if let Some(chunk) = decoder.next_chunk() {
                    output.push_str(&chunk.text);
                }
            }
            let (last_chunk, full) = decoder.flush(None).unwrap();
            if let Some(chunk) = last_chunk {
                output.push_str(&chunk.text);
            }

            assert_eq!(output, text);
            assert_eq!(full.text, text);
        }
    }

    #[test]
    fn tiktoken_token_to_id_resolves_added_special_tokens() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let bpe_path = write_synthetic_bpe_file(dir.path());
        fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
                "added_tokens_decoder": {
                    "257": { "content": "<think>", "special": false },
                    "258": { "content": "</think>", "special": false }
                }
            }"#,
        )
        .expect("write tokenizer_config.json");

        for backend in explicit_backends(
            &bpe_path,
            TiktokenOptions {
                vocab_size: Some(259),
                ..DEFAULT_OPTIONS
            },
        ) {
            assert_eq!(backend.token_to_id("<think>"), Some(257));
            assert_eq!(backend.token_to_id("</think>"), Some(258));
            assert_eq!(backend.id_to_token(257).as_deref(), Some("<think>"));
            assert_eq!(backend.id_to_token(258).as_deref(), Some("</think>"));
            assert_eq!(
                backend.decode(&[257, 258], true).unwrap(),
                "<think></think>"
            );
        }
    }

    #[test]
    fn riptoken_token_to_id_uses_encode_single_token_path() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let bpe_path = write_synthetic_bpe_file(dir.path());
        fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
                "added_tokens_decoder": {
                    "257": { "content": "<think>", "special": false }
                }
            }"#,
        )
        .expect("write tokenizer_config.json");
        let backend = TiktokenTokenizer::new_riptoken(
            &bpe_path,
            TiktokenOptions {
                vocab_size: Some(258),
                ..DEFAULT_OPTIONS
            },
        )
        .expect("load riptoken backend");

        assert_eq!(backend.token_to_id("H"), Some(b'H' as u32));
        assert_eq!(backend.id_to_token(b'H' as u32).as_deref(), Some("H"));
        assert_eq!(backend.token_to_id("<think>"), Some(257));
        assert_eq!(backend.id_to_token(257).as_deref(), Some("<think>"));
    }

    #[test]
    fn fastokens_token_to_id_resolves_base_and_added_tokens() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let bpe_path = write_synthetic_bpe_file(dir.path());
        fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
                "added_tokens_decoder": {
                    "257": { "content": "<think>", "special": false }
                }
            }"#,
        )
        .expect("write tokenizer_config.json");
        let backend = TiktokenTokenizer::new_fastokens(
            &bpe_path,
            TiktokenOptions {
                vocab_size: Some(258),
                ..DEFAULT_OPTIONS
            },
        )
        .expect("load fastokens backend");

        assert_eq!(backend.token_to_id("H"), Some(b'H' as u32));
        assert_eq!(backend.id_to_token(b'H' as u32).as_deref(), Some("H"));
        assert_eq!(backend.token_to_id("<think>"), Some(257));
        assert_eq!(backend.id_to_token(257).as_deref(), Some("<think>"));
    }

    #[test]
    fn tiktoken_rs_token_to_id_handles_unknown_special_like_text_without_panicking() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let path = write_synthetic_bpe_file(dir.path());
        let backend = TiktokenTokenizer::new_tiktoken_rs(&path, DEFAULT_OPTIONS)
            .expect("load tiktoken-rs backend");

        assert_eq!(backend.token_to_id("<|definitely_not_registered|>"), None);
    }

    #[test]
    fn riptoken_token_to_id_handles_unknown_special_like_text_without_panicking() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let path = write_synthetic_bpe_file(dir.path());
        let backend =
            TiktokenTokenizer::new_riptoken(&path, DEFAULT_OPTIONS).expect("load riptoken backend");

        assert_eq!(backend.token_to_id("<|definitely_not_registered|>"), None);
    }

    #[test]
    fn fastokens_token_to_id_handles_unknown_special_like_text_without_panicking() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let path = write_synthetic_bpe_file(dir.path());
        let backend = TiktokenTokenizer::new_fastokens(&path, DEFAULT_OPTIONS)
            .expect("load fastokens backend");

        assert_eq!(backend.token_to_id("<|definitely_not_registered|>"), None);
    }

    /// Run lengths around the points where a backend switches merge algorithm
    /// (fastokens above 128 bytes, riptoken at 500).
    const RUN_LENGTHS: [usize; 10] = [0, 1, 2, 127, 128, 129, 499, 500, 501, 1001];

    /// Long pieces must still merge equal-rank pairs from the left, as
    /// tiktoken does.
    #[test]
    fn tiktoken_long_runs_merge_equal_rank_pairs_from_the_left() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let path = write_bpe_file_with_merges(dir.path(), &[b"aa"]);

        for (name, tokenizer) in [
            ("new", TiktokenTokenizer::new(&path, DEFAULT_OPTIONS)),
            (
                "fastokens",
                TiktokenTokenizer::new_fastokens(&path, DEFAULT_OPTIONS),
            ),
            (
                "tiktoken-rs",
                TiktokenTokenizer::new_tiktoken_rs(&path, DEFAULT_OPTIONS),
            ),
        ] {
            let tokenizer = tokenizer.expect("load tokenizer");
            for n in RUN_LENGTHS {
                let ids = tokenizer.encode(&"a".repeat(n), false).unwrap();
                assert_eq!(ids, leftmost_pair_ids(n), "{name}: run of {n}");
            }
        }
    }

    /// An added token decodes to its content, even when that content is made
    /// only of characters the GPT-2 byte-level table maps back to bytes.
    #[test]
    fn tiktoken_decode_emits_latin1_added_token_content() {
        let dir = tempfile::tempdir().expect("create temp dir");
        let bpe_path = write_synthetic_bpe_file(dir.path());
        fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
                "added_tokens_decoder": {
                    "257": { "content": "<|é|>", "special": false }
                }
            }"#,
        )
        .expect("write tokenizer_config.json");
        let options = TiktokenOptions {
            vocab_size: Some(258),
            ..DEFAULT_OPTIONS
        };

        let backends = std::iter::once(TiktokenTokenizer::new(&bpe_path, options).unwrap())
            .chain(explicit_backends(&bpe_path, options));
        for backend in backends {
            let ids = backend.encode("x<|é|>y", false).unwrap();
            assert_eq!(ids, [u32::from(b'x'), 257, u32::from(b'y')]);
            assert_eq!(backend.decode(&ids, false).unwrap(), "x<|é|>y");
            assert_eq!(backend.decode(&[257], true).unwrap(), "<|é|>");
        }
    }

    /// `token_to_id` finds a vocabulary entry that the split pattern cuts
    /// into several pieces. tiktoken-rs looks base tokens up by encoding the
    /// text, so it misses such entries and is not checked here.
    #[test]
    fn tiktoken_token_to_id_finds_entries_the_split_pattern_cuts() {
        let dir = tempfile::tempdir().expect("create temp dir");
        // cl100k_base splits ` I'` into ` I` and `'`.
        let path = write_bpe_file_with_merges(dir.path(), &[b" I", b" I'"]);

        for tokenizer in [
            TiktokenTokenizer::new(&path, DEFAULT_OPTIONS),
            TiktokenTokenizer::new_fastokens(&path, DEFAULT_OPTIONS),
            TiktokenTokenizer::new_riptoken(&path, DEFAULT_OPTIONS),
        ] {
            let tokenizer = tokenizer.expect("load tokenizer");
            assert_eq!(
                tokenizer.encode(" I'", false).unwrap(),
                [256, u32::from(b'\'')]
            );
            assert_eq!(tokenizer.token_to_id(" I'"), Some(257));
            assert_eq!(tokenizer.token_to_id(" I"), Some(256));
        }
    }
}
