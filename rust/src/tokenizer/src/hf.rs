// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::Path;
use std::sync::{Arc, LazyLock, OnceLock};

use fastokens::decoders::Decoder as FastokensDecoder;
use fastokens::post_processors::ProcessedEncoding;
use fastokens::{AddedTokenPolicy, Tokenizer as FastokensTokenizer};
use thiserror_ext::AsReport as _;
use tokenizers::{
    AddedVocabulary, Model as _, OffsetType, PreTokenizer as _, Tokenizer as HfTokenizer,
};
use tracing::{info, warn};

use crate::byte_level_decode::{ByteLevelTable, byte_level_token_bytes, decode_byte_level};
use crate::hf::added_tokens::load_tokenizer_json_with_extra_tokens;
use crate::incremental::{ByteDecodeStream, DecodeStream};
use crate::{AddedTokens, EncodingWithSpecialTokensMask, IncrementalDecoder, Result, Tokenizer};

mod added_tokens;

static EMPTY_HF_ADDED_VOCABULARY: LazyLock<AddedVocabulary> = LazyLock::new(AddedVocabulary::new);

enum Backend {
    Hf {
        tokenizer: Box<HfTokenizer>,
        /// The tokenizer's added vocabulary with special tokens encoded as
        /// text, for [`AddedTokens::NonSpecial`].
        non_special_added_vocabulary: Box<AddedVocabulary>,
    },
    Fastokens(Box<FastokensTokenizer>),
    /// Fastokens tokenizer whose decoder is pure GPT-2 byte-level, so we can
    /// bypass `Decoder::decode`'s `Vec<String>`/`join("")` assembly and decode
    /// from the bytes of each token ID, computed once at load.
    FastokensByteLevel {
        tokenizer: Box<FastokensTokenizer>,
        table: ByteLevelTable,
    },
}

/// True if `dec` is effectively a single `ByteLevel` stage — one `ByteLevel`
/// leaf in a tree of `Sequence`s, where `Fuse` is a no-op for our purposes.
fn is_byte_level_only(dec: &FastokensDecoder) -> bool {
    fn count_byte_level(dec: &FastokensDecoder) -> Option<usize> {
        match dec {
            FastokensDecoder::ByteLevel(_) => Some(1),
            FastokensDecoder::Fuse => Some(0),
            FastokensDecoder::Sequence(steps) => steps.iter().map(count_byte_level).sum(),
            FastokensDecoder::ByteFallback(_)
            | FastokensDecoder::Replace(_)
            | FastokensDecoder::Strip { .. } => None,
        }
    }
    count_byte_level(dec) == Some(1)
}

fn decode_fastokens_byte_level(
    t: &FastokensTokenizer,
    table: &ByteLevelTable,
    token_ids: &[u32],
    skip_special_tokens: bool,
) -> Result<String> {
    let mut bytes = Vec::with_capacity(token_ids.len() * 4);
    for &id in token_ids {
        if skip_special_tokens && t.is_special_token(id) {
            continue;
        }
        match table.get(id) {
            Some(token) => bytes.extend_from_slice(token),
            None => bytes.extend(decode_byte_level(t.id_to_token(id))),
        }
    }
    Ok(String::from_utf8(bytes)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
}

/// Run `tokenizer`'s encode pipeline with `added_vocabulary` in place of its
/// own.
fn encode_hf_with_added_vocabulary(
    tokenizer: &HfTokenizer,
    added_vocabulary: &AddedVocabulary,
    text: &str,
    add_special_tokens: bool,
) -> tokenizers::Result<Vec<u32>> {
    let mut pretokenized = added_vocabulary.extract_and_normalize(tokenizer.get_normalizer(), text);

    if let Some(pre_tokenizer) = tokenizer.get_pre_tokenizer() {
        pre_tokenizer.pre_tokenize(&mut pretokenized)?;
    }
    pretokenized.tokenize(|normalized| tokenizer.get_model().tokenize(normalized.get()))?;
    let encoding = pretokenized.into_encoding(None, 0, OffsetType::Byte)?;
    let encoding = tokenizer.post_process(encoding, None, add_special_tokens)?;
    Ok(encoding.get_ids().to_vec())
}

struct HfFallback {
    // The files can change after startup. Keep the merged JSON that fastokens loaded.
    json: Box<[u8]>,
    tokenizer: OnceLock<Option<HuggingFaceTokenizer>>,
}

/// Tokenizer from `tokenizer.json` in HuggingFace format.
///
/// This tries to load with `fastokens` first for better performance, then falls
/// back to HuggingFace's `tokenizers` if the former fails (e.g. due to
/// unsupported tokenizer features or file formats).
pub struct HuggingFaceTokenizer {
    backend: Backend,
    fallback: Option<Box<HfFallback>>,
    special_token_ids: Arc<[u32]>,
    added_vocab: Box<[(String, u32)]>,
    vocab_size: usize,
}

impl HuggingFaceTokenizer {
    fn from_hf_backend(mut tokenizer: HfTokenizer, vocab_size: usize) -> Self {
        // Like `new_fastokens`: the Python frontend never applies `tokenizer.json`'s
        // truncation and padding.
        tokenizer.with_truncation(None).expect("clearing truncation cannot fail");
        tokenizer.with_padding(None);
        let added_vocab = {
            let mut vocab: Vec<_> = tokenizer
                .get_added_tokens_decoder()
                .iter()
                .map(|(&id, token)| (token.content.clone(), id))
                .collect();
            vocab.sort_unstable_by_key(|(_, id)| *id);
            vocab.into_boxed_slice()
        };
        let special_token_ids = {
            let mut ids: Vec<u32> = tokenizer
                .get_added_tokens_decoder()
                .iter()
                .filter(|(_id, token)| token.special)
                .map(|(id, _token)| *id)
                .collect();
            ids.sort_unstable();
            ids.dedup();
            Arc::from(ids)
        };
        // Clone rather than rebuild with `add_tokens`, which would reassign IDs.
        let mut non_special_added_vocabulary = tokenizer.get_added_vocabulary().clone();
        non_special_added_vocabulary.set_encode_special_tokens(true);
        Self {
            fallback: None,
            backend: Backend::Hf {
                tokenizer: Box::new(tokenizer),
                non_special_added_vocabulary: Box::new(non_special_added_vocabulary),
            },
            special_token_ids,
            added_vocab,
            vocab_size,
        }
    }

    fn from_fastokens_backend(tokenizer: FastokensTokenizer) -> Self {
        let added_vocab = {
            let mut vocab: Vec<_> = tokenizer
                .added_tokens()
                .into_iter()
                .flat_map(|added_tokens| added_tokens.iter())
                .map(|token| (token.content.to_string(), token.id))
                .collect();
            vocab.sort_unstable_by_key(|(_, id)| *id);
            vocab.into_boxed_slice()
        };
        let special_token_ids = {
            let mut ids: Vec<u32> = tokenizer
                .added_tokens()
                .into_iter()
                .flat_map(|added_tokens| added_tokens.iter())
                .filter(|token| token.special)
                .map(|token| token.id)
                .collect();
            ids.sort_unstable();
            ids.dedup();
            Arc::from(ids)
        };
        let byte_level = tokenizer.decoder().is_some_and(is_byte_level_only);
        // Added tokens can also be present in the base vocabulary (e.g. Step-5).
        // Count the merged vocabulary, matching Hugging Face tokenizers.
        let vocab_size = tokenizer.model().vocab_size()
            + added_vocab
                .iter()
                .filter(|(token, _)| tokenizer.model().token_to_id(token).is_none())
                .count();
        let backend = if byte_level {
            // fastokens rejects non-contiguous model vocabularies, so this covers
            // every defined ID; decoding looks up any ID past it in the vocabulary.
            let id_bound = (tokenizer.model().vocab_size() as u32)
                .max(added_vocab.last().map_or(0, |(_, id)| id + 1));
            let table = ByteLevelTable::new((0..id_bound).map(|id| tokenizer.id_to_token(id)));
            Backend::FastokensByteLevel {
                tokenizer: Box::new(tokenizer),
                table,
            }
        } else {
            Backend::Fastokens(Box::new(tokenizer))
        };
        Self {
            backend,
            fallback: None,
            special_token_ids,
            added_vocab,
            vocab_size,
        }
    }

    /// Load from `tokenizer.json` with `fastokens`.
    pub fn new_fastokens(path: &Path) -> Result<Self> {
        info!(path = %path.display(), "loading tokenizer with fastokens");
        let tokenizer_json = load_tokenizer_json_with_extra_tokens(path)?;
        let json = serde_json::to_vec(&tokenizer_json).expect("a JSON value is serializable");
        let mut t = FastokensTokenizer::from_json(tokenizer_json).map_err(|error| {
            backend!(
                "failed to load tokenizer {}: {}",
                path.display(),
                error.as_report()
            )
        })?;
        // fastokens applies `tokenizer.json`'s truncation and padding on encode, but
        // transformers resets both on every call, so the Python frontend never sees them.
        t.set_truncation(None);
        t.set_padding(None);
        Ok(Self {
            fallback: Some(Box::new(HfFallback {
                json: json.into_boxed_slice(),
                tokenizer: OnceLock::new(),
            })),
            ..Self::from_fastokens_backend(t)
        })
    }

    /// Load from `tokenizer.json` with Hugging Face `tokenizers`.
    pub fn new_hf(path: &Path) -> Result<Self> {
        info!(path = %path.display(), "loading tokenizer with huggingface tokenizers");
        let tokenizer_json = load_tokenizer_json_with_extra_tokens(path)?;
        let t = serde_json::from_value::<HfTokenizer>(tokenizer_json).map_err(|error| {
            backend!(
                "failed to load tokenizer {}: {}",
                path.display(),
                error.as_report()
            )
        })?;
        let vocab_size = t.get_vocab_size(true);
        Ok(Self::from_hf_backend(t, vocab_size))
    }

    fn fallback_for(&self, error: fastokens::Error) -> Result<&Self> {
        if let fastokens::Error::PreTokenizer(_) = error
            && let Some(fallback) = &self.fallback
        {
            let cached = fallback.tokenizer.get_or_init(|| self.load_hf_fallback(&fallback.json));
            if let Some(hf) = cached {
                warn!("fastokens split failed, retrying with Hugging Face");
                return Ok(hf);
            }
        }

        Err(backend!("encoding failed: {}", error.as_report()))
    }

    fn load_hf_fallback(&self, json: &[u8]) -> Option<Self> {
        let tokenizer = HfTokenizer::from_bytes(json)
            .inspect_err(|error| {
                warn!(error = %error.as_report(), "failed to load Hugging Face fallback");
            })
            .ok()?;
        // Hugging Face can reassign added token IDs. Decoding still uses fastokens.
        let vocab = tokenizer.get_vocab(true);
        if vocab.len() != self.vocab_size
            || vocab.iter().any(|(token, &id)| self.token_to_id(token) != Some(id))
        {
            warn!("Hugging Face and fastokens vocabularies differ, skipping fallback");
            return None;
        }
        Some(Self::from_hf_backend(tokenizer, vocab.len()))
    }

    /// Load from `tokenizer.json` via fastokens or HuggingFace tokenizers.
    pub fn new(path: &Path) -> Result<Self> {
        match Self::new_fastokens(path) {
            Ok(tokenizer) => Ok(tokenizer),
            Err(error) => {
                warn!(
                    path = %path.display(),
                    error = %error.as_report(),
                    "failed to load tokenizer with fastokens; falling back to HuggingFace tokenizers"
                );
                Self::new_hf(path)
            }
        }
    }
}

impl Tokenizer for HuggingFaceTokenizer {
    fn encode_with(
        &self,
        text: &str,
        add_special_tokens: bool,
        added_tokens: AddedTokens,
    ) -> Result<Vec<u32>> {
        match &self.backend {
            Backend::Hf {
                tokenizer,
                non_special_added_vocabulary,
            } => {
                let ids = match added_tokens {
                    AddedTokens::All => tokenizer
                        .encode(text, add_special_tokens)
                        .map(|encoding| encoding.get_ids().to_vec()),
                    AddedTokens::NonSpecial => encode_hf_with_added_vocabulary(
                        tokenizer,
                        non_special_added_vocabulary,
                        text,
                        add_special_tokens,
                    ),
                    AddedTokens::None => encode_hf_with_added_vocabulary(
                        tokenizer,
                        &EMPTY_HF_ADDED_VOCABULARY,
                        text,
                        add_special_tokens,
                    ),
                };
                ids.map_err(|error| backend!("encoding failed: {}", error.as_report()))
            }
            Backend::Fastokens(t) | Backend::FastokensByteLevel { tokenizer: t, .. } => {
                let policy = match added_tokens {
                    AddedTokens::All => AddedTokenPolicy::All,
                    AddedTokens::NonSpecial => AddedTokenPolicy::SkipSpecial,
                    AddedTokens::None => AddedTokenPolicy::None,
                };
                t.encode_with_policy(text, add_special_tokens, policy).or_else(|error| {
                    self.fallback_for(error)?.encode_with(text, add_special_tokens, added_tokens)
                })
            }
        }
    }

    fn encode_with_special_tokens_mask(&self, text: &str) -> Result<EncodingWithSpecialTokensMask> {
        let (token_ids, mask) = match &self.backend {
            Backend::Hf { tokenizer, .. } => {
                let encoding = tokenizer
                    .encode(text, true)
                    .map_err(|error| backend!("encoding failed: {}", error.as_report()))?;
                (
                    encoding.get_ids().to_vec(),
                    encoding.get_special_tokens_mask().to_vec(),
                )
            }
            Backend::Fastokens(t) | Backend::FastokensByteLevel { tokenizer: t, .. } => {
                match t.encode_unpadded::<ProcessedEncoding>(text, true, AddedTokenPolicy::All) {
                    Ok(encoding) => (encoding.ids, encoding.special_tokens_mask),
                    Err(error) => {
                        return self.fallback_for(error)?.encode_with_special_tokens_mask(text);
                    }
                }
            }
        };
        Ok(EncodingWithSpecialTokensMask {
            token_ids,
            special_tokens_mask: mask.into_iter().map(|added| added == 1).collect(),
        })
    }

    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        match &self.backend {
            Backend::Hf { tokenizer: t, .. } => t
                .decode(token_ids, skip_special_tokens)
                .map_err(|error| backend!("decoding failed: {}", error.as_report())),
            Backend::Fastokens(t) => t
                .decode(token_ids, skip_special_tokens)
                .map_err(|error| backend!("decoding failed: {}", error.as_report())),
            Backend::FastokensByteLevel { tokenizer, table } => {
                decode_fastokens_byte_level(tokenizer, table, token_ids, skip_special_tokens)
            }
        }
    }

    fn token_bytes(&self, token_id: u32) -> Option<Vec<u8>> {
        match &self.backend {
            Backend::FastokensByteLevel { tokenizer: t, .. } => {
                t.id_to_token(token_id).map(byte_level_token_bytes)
            }
            // Byte-level tokenizers load with fastokens. The `tokenizers` fallback
            // is for components fastokens lacks, which byte-level ones rarely use.
            Backend::Hf { .. } | Backend::Fastokens(_) => None,
        }
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        match &self.backend {
            Backend::Hf { tokenizer: t, .. } => t.token_to_id(token),
            Backend::Fastokens(t) | Backend::FastokensByteLevel { tokenizer: t, .. } => {
                t.token_to_id(token)
            }
        }
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        match &self.backend {
            Backend::Hf { tokenizer: t, .. } => t.id_to_token(id),
            Backend::Fastokens(t) | Backend::FastokensByteLevel { tokenizer: t, .. } => {
                t.id_to_token(id).map(ToOwned::to_owned)
            }
        }
    }

    fn added_vocab(&self) -> &[(String, u32)] {
        &self.added_vocab
    }

    fn is_special_id(&self, token_id: u32) -> bool {
        self.special_token_ids.binary_search(&token_id).is_ok()
    }

    fn create_decode_stream(
        &self,
        prompt_token_ids: &[u32],
        skip_special_tokens: bool,
        min_bytes_to_buffer: usize,
    ) -> Box<dyn IncrementalDecoder + '_> {
        match self.backend {
            Backend::FastokensByteLevel { .. } => Box::new(ByteDecodeStream::new(
                self,
                prompt_token_ids,
                skip_special_tokens,
                min_bytes_to_buffer,
            )),
            Backend::Hf { .. } | Backend::Fastokens(_) => Box::new(DecodeStream::new(
                self,
                prompt_token_ids,
                skip_special_tokens,
                min_bytes_to_buffer,
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use serde_json::{Value, json};
    use tempfile::tempdir;
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::{AddedToken, Tokenizer as HfTokenizer};

    use super::{HuggingFaceTokenizer, Tokenizer};
    use crate::byte_level_decode::ByteLevelTable;
    use crate::{AddedTokens, TokenAnchor, TokenAttribution};

    const REGULAR_TOKEN: &str = "<|regular|>";
    const SPECIAL_TOKEN: &str = "<|special|>";

    fn tiny_bpe_tokenizer() -> HfTokenizer {
        let vocab = [
            ("<unk>".to_string(), 0),
            ("h".to_string(), 1),
            ("e".to_string(), 2),
            ("l".to_string(), 3),
            ("o".to_string(), 4),
            ("he".to_string(), 5),
            ("ll".to_string(), 6),
            ("hell".to_string(), 7),
            ("hello".to_string(), 8),
        ];
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("l".to_string(), "l".to_string()),
            ("he".to_string(), "ll".to_string()),
            ("hell".to_string(), "o".to_string()),
        ];
        let model = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .unk_token("<unk>".to_string())
            .build()
            .expect("build bpe tokenizer");
        HfTokenizer::new(model)
    }

    fn ordinary_test_tokenizer_json(fused: bool, with_added_tokens: bool) -> Value {
        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        let vocab = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, token)| (token.to_string(), json!(id)))
            .collect::<serde_json::Map<_, _>>();

        let pre_tokenizer = if fused {
            json!({
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": "\\S+|\\s+"},
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": true,
                        "use_regex": false
                    }
                ]
            })
        } else {
            json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            })
        };
        let added_tokens = with_added_tokens.then(|| {
            json!([
                {
                    "id": 256,
                    "content": REGULAR_TOKEN,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": true,
                    "special": false
                },
                {
                    "id": 257,
                    "content": SPECIAL_TOKEN,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }
            ])
        });

        json!({
            "version": "1.0",
            "truncation": {
                "direction": "Right",
                "max_length": 24,
                "strategy": "LongestFirst",
                "stride": 0
            },
            "padding": null,
            "added_tokens": added_tokens.unwrap_or_else(|| json!([])),
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": pre_tokenizer,
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        })
    }

    fn write_tokenizer_json(dir: &Path, name: &str, value: &Value) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(
            &path,
            serde_json::to_vec(value).expect("serialize tokenizer"),
        )
        .expect("write tokenizer");
        path
    }

    fn assert_ordinary_matches_added_empty(
        constructor: fn(&Path) -> crate::Result<HuggingFaceTokenizer>,
        fused: bool,
    ) {
        let dir = tempdir().expect("create temp dir");
        let added_path = write_tokenizer_json(
            dir.path(),
            "with-added.json",
            &ordinary_test_tokenizer_json(fused, true),
        );
        let empty_path = write_tokenizer_json(
            dir.path(),
            "added-empty.json",
            &ordinary_test_tokenizer_json(fused, false),
        );
        let tokenizer = constructor(&added_path).expect("load tokenizer with added tokens");
        let added_empty = constructor(&empty_path).expect("load tokenizer with empty added tokens");

        assert_eq!(
            tokenizer.encode(REGULAR_TOKEN, false).unwrap(),
            vec![tokenizer.token_to_id(REGULAR_TOKEN).unwrap()]
        );
        assert_eq!(
            tokenizer.encode(SPECIAL_TOKEN, false).unwrap(),
            vec![tokenizer.token_to_id(SPECIAL_TOKEN).unwrap()]
        );
        assert_eq!(
            tokenizer.added_vocab(),
            vec![
                (REGULAR_TOKEN.to_string(), 256),
                (SPECIAL_TOKEN.to_string(), 257),
            ]
        );

        for text in [
            "",
            "hello",
            "Cafe\u{301}",
            REGULAR_TOKEN,
            SPECIAL_TOKEN,
            "hello <|regular|> Cafe\u{301} <|special|> tail",
        ] {
            assert_eq!(
                tokenizer.encode_ordinary(text).unwrap(),
                added_empty.encode(text, false).unwrap(),
                "fused={fused}, text={text:?}",
            );
        }
        assert!(
            tokenizer
                .encode_ordinary("hello <|regular|> Cafe\u{301} <|special|> tail")
                .unwrap()
                .len()
                > 24,
            "configured truncation must be ignored, like the Python frontend",
        );
    }

    #[test]
    fn retries_failed_splits_with_the_original_vocabulary() {
        let dir = tempdir().unwrap();
        let mut value = ordinary_test_tokenizer_json(true, true);
        // Grouping digits from the right can exhaust the PCRE2 JIT stack.
        value["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
            json!(r"\d{1,2}(?=(?:\d{2})*(?!\d))|\D+");
        value["post_processor"] = special_token_template();
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);
        let fast = HuggingFaceTokenizer::new_fastokens(&path).unwrap();
        let hf = HuggingFaceTokenizer::new_hf(&path).unwrap();
        dir.close().unwrap();

        let text = format!("{REGULAR_TOKEN}{}{SPECIAL_TOKEN}", "7".repeat(12_000));
        for policy in [AddedTokens::All, AddedTokens::NonSpecial, AddedTokens::None] {
            assert_eq!(
                fast.encode_with(&text, false, policy).unwrap(),
                hf.encode_with(&text, false, policy).unwrap()
            );
        }

        let actual = fast.encode_with_special_tokens_mask(&text).unwrap();
        let expected = hf.encode_with_special_tokens_mask(&text).unwrap();
        assert_eq!(actual.token_ids, expected.token_ids);
        assert_eq!(actual.special_tokens_mask, expected.special_tokens_mask);
    }

    #[test]
    fn hf_ordinary_matches_original_encode_with_added_empty() {
        for fused in [false, true] {
            assert_ordinary_matches_added_empty(HuggingFaceTokenizer::new_hf, fused);
        }
    }

    #[test]
    fn fastokens_ordinary_matches_original_encode_with_added_empty() {
        for fused in [false, true] {
            assert_ordinary_matches_added_empty(HuggingFaceTokenizer::new_fastokens, fused);
        }
    }

    fn special_token_template() -> Value {
        let special = json!({"SpecialToken": {"id": SPECIAL_TOKEN, "type_id": 0}});
        json!({
            "type": "TemplateProcessing",
            "single": [special, {"Sequence": {"id": "A", "type_id": 0}}, special],
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {
                SPECIAL_TOKEN: {"id": SPECIAL_TOKEN, "ids": [257], "tokens": [SPECIAL_TOKEN]}
            }
        })
    }

    /// The mask marks the tokens a `TemplateProcessing` post-processor adds
    /// around the text, but not the same special token spelled in the text,
    /// identically on both backends.
    #[test]
    fn special_tokens_mask_marks_only_post_processor_tokens() {
        let dir = tempdir().expect("create temp dir");
        let mut json = ordinary_test_tokenizer_json(false, true);
        json["post_processor"] = special_token_template();
        let path = write_tokenizer_json(dir.path(), "template.json", &json);
        let text = format!("hi{SPECIAL_TOKEN}");

        for constructor in [
            HuggingFaceTokenizer::new_fastokens,
            HuggingFaceTokenizer::new_hf,
        ] {
            let tokenizer = constructor(&path).expect("load tokenizer");
            let encoding = tokenizer.encode_with_special_tokens_mask(&text).unwrap();
            assert_eq!(encoding.token_ids, tokenizer.encode(&text, true).unwrap());
            assert_eq!(encoding.token_ids[3..], [257, 257]);
            assert_eq!(
                encoding.special_tokens_mask,
                [true, false, false, false, true]
            );
        }
    }

    /// `NonSpecial` encodes the special spelling as base pieces while the
    /// regular added token still matches, identically on both backends.
    #[test]
    fn added_token_policies_agree_across_backends() {
        let dir = tempdir().expect("create temp dir");
        let text = format!("{REGULAR_TOKEN}{SPECIAL_TOKEN}");
        for fused in [false, true] {
            let path = write_tokenizer_json(
                dir.path(),
                &format!("fused-{fused}.json"),
                &ordinary_test_tokenizer_json(fused, true),
            );
            let backends = [
                HuggingFaceTokenizer::new_hf,
                HuggingFaceTokenizer::new_fastokens,
            ]
            .map(|constructor| constructor(&path).expect("load tokenizer"));
            let encodings = backends.each_ref().map(|tokenizer| {
                [AddedTokens::All, AddedTokens::NonSpecial, AddedTokens::None]
                    .map(|policy| tokenizer.encode_with(&text, false, policy).unwrap())
            });
            assert_eq!(encodings[0], encodings[1], "fused={fused}");

            let [all, non_special, none] = &encodings[0];
            let regular_pieces = backends[0].encode_ordinary(REGULAR_TOKEN).unwrap();
            let special_pieces = backends[0].encode_ordinary(SPECIAL_TOKEN).unwrap();
            assert_eq!(*all, vec![256, 257], "fused={fused}");
            assert_eq!(
                *non_special,
                [&[256][..], &special_pieces].concat(),
                "fused={fused}"
            );
            assert_eq!(
                *none,
                [regular_pieces, special_pieces].concat(),
                "fused={fused}"
            );
        }
    }

    /// Added tokens store raw text, including whitespace that the GPT-2 byte
    /// table never emits, so a byte-level decode must pass it through verbatim,
    /// along with characters the table does emit in the same token (`é`).
    #[test]
    fn added_tokens_with_raw_whitespace_decode_verbatim() {
        const OPEN: &str = "<parameter name=\"";
        const CLOSE: &str = "\n</parameter>";
        const MIXED: &str = "\ncafé";

        let mut value = ordinary_test_tokenizer_json(false, false);
        value["added_tokens"] = json!(
            [OPEN, CLOSE, MIXED]
                .iter()
                .enumerate()
                .map(|(i, content)| {
                    json!({
                        "id": 256 + i,
                        "content": content,
                        "single_word": false,
                        "lstrip": false,
                        "rstrip": false,
                        "normalized": false,
                        "special": false
                    })
                })
                .collect::<Vec<_>>()
        );
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);
        let text = format!("{OPEN}city\">\nParis{CLOSE}{MIXED}");

        let fastokens = HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper");
        assert!(matches!(
            fastokens.backend,
            super::Backend::FastokensByteLevel { .. }
        ));
        let hf = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");
        for wrapper in [fastokens, hf] {
            let ids = wrapper.encode(&text, false).expect("encode");
            assert!((256..=258).all(|id| ids.contains(&id)), "ids={ids:?}");
            assert_eq!(wrapper.decode(&ids, true).expect("decode"), text);
        }
    }

    /// A byte-level tokenizer reports each token's raw bytes, so a character
    /// split across tokens stays split, the bytes join to the decoded text,
    /// and decoding one token gives their lossy UTF-8; added tokens give their
    /// spelling. The `tokenizers` fallback and other decoders have none.
    #[test]
    fn byte_level_token_bytes_join_to_decoded_text() {
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(
            dir.path(),
            "tokenizer.json",
            &ordinary_test_tokenizer_json(false, true),
        );
        let text = format!("é€ {REGULAR_TOKEN}{SPECIAL_TOKEN}");
        let tokenizer = HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper");
        let ids = tokenizer.encode(&text, false).unwrap();
        let bytes: Vec<Vec<u8>> =
            ids.iter().map(|&id| tokenizer.token_bytes(id).unwrap()).collect();
        assert_eq!(bytes.concat(), text.as_bytes());
        assert_eq!(bytes[..5], [[0xc3], [0xa9], [0xe2], [0x82], [0xac]]);
        assert_eq!(
            bytes[6..],
            [REGULAR_TOKEN.as_bytes(), SPECIAL_TOKEN.as_bytes()]
        );
        assert_eq!(tokenizer.decode(&ids, false).unwrap(), text);
        for (&id, bytes) in ids.iter().zip(&bytes) {
            assert_eq!(
                tokenizer.decode(&[id], false).unwrap(),
                String::from_utf8_lossy(bytes)
            );
        }
        assert_eq!(tokenizer.token_bytes(10_000), None);

        let hf = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");
        assert_eq!(hf.token_bytes(ids[0]), None);

        let mut no_decoder = tiny_bpe_tokenizer();
        no_decoder.add_special_tokens(&[AddedToken::from("<|im_end|>", true)]);
        let path = dir.path().join("no-decoder.json");
        no_decoder.save(&path, false).expect("save tokenizer json");
        let tokenizer = HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper");
        assert_eq!(tokenizer.token_bytes(8), None);
    }

    /// fastokens reuses regex matches from the previous input on the same thread
    /// when the two share a long prefix. A whitespace match ending in the shared
    /// prefix can still depend on the next byte (`\s+(?!\S)` before `x`, or
    /// `\s*[\r\n]+` absorbing the spaces before `\n`), so it must not be reused.
    #[test]
    fn fastokens_encode_does_not_depend_on_previous_input() {
        let mut value = ordinary_test_tokenizer_json(true, false);
        value["truncation"] = Value::Null;
        value["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
            json!(r"\s*[\r\n]+|\s+(?!\S)|\s+|\S+");
        value["model"]["vocab"]["ĠĠ"] = json!(256);
        value["model"]["merges"] = json!(["Ġ Ġ"]);
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);
        let fastokens = HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper");
        let hf = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");

        let spaces = " ".repeat(5000);
        let previous = format!("{spaces}x");
        let text = format!("{spaces}\n");
        let expected = hf.encode(&text, false).unwrap();

        fastokens.encode(&previous, false).unwrap();
        assert_eq!(fastokens.encode(&text, false).unwrap(), expected);
        fastokens.encode_ordinary(&previous).unwrap();
        assert_eq!(fastokens.encode_ordinary(&text).unwrap(), expected);
    }

    /// tencent/Hy3's byte-level vocab has no token for `\r` (ByteLevel's `č`). Hugging Face drops
    /// it, and the bytes on either side may then merge.
    #[test]
    fn fastokens_matches_hf_when_a_byte_has_no_token() {
        for fused in [false, true] {
            let mut value = ordinary_test_tokenizer_json(fused, false);
            let vocab = value["model"]["vocab"].as_object_mut().unwrap();
            vocab.remove("\u{10d}").expect("ByteLevel maps `\\r` to `č`");
            for (id, token_id) in vocab.values_mut().enumerate() {
                *token_id = json!(id);
            }
            let pair = vocab.len() as u32;
            vocab.insert("ĠĠ".to_string(), json!(pair));
            vocab.insert("ĠĠĊ".to_string(), json!(pair + 1));
            value["model"]["merges"] = json!(["Ġ Ġ", "ĠĠ Ċ"]);
            let dir = tempdir().expect("create temp dir");
            let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);
            let fastokens =
                HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper");
            let hf = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");

            if fused {
                // `\S+|\s+` keeps "  \r\n" in one piece: HF merges across the dropped byte.
                assert_eq!(hf.encode("  \r\n", false).unwrap(), vec![pair + 1]);
            }
            for text in [
                "\r",
                "a\rb",
                "  \r\n",
                "line one.\r\nline two",
                "x  \r\n  y",
                "é\r中",
            ] {
                let expected = hf.encode(text, false).unwrap();
                assert_eq!(fastokens.encode(text, false).unwrap(), expected, "{text:?}");
                assert_eq!(
                    fastokens.encode_ordinary(text).unwrap(),
                    expected,
                    "{text:?}"
                );
            }
        }
    }

    #[test]
    fn hf_vocab_size_counts_added_tokens() {
        let mut tokenizer = tiny_bpe_tokenizer();
        tokenizer.add_special_tokens(&[AddedToken::from("<|im_end|>", true)]);
        let expected = tokenizer.get_vocab_size(true);

        let dir = tempdir().expect("create temp dir");
        let path = dir.path().join("tokenizer.json");
        tokenizer.save(&path, false).expect("save tokenizer json");

        let wrapper = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");
        assert_eq!(wrapper.vocab_size(), expected);
    }

    #[test]
    fn fastokens_vocab_size_counts_overlapping_added_tokens_once() {
        let mut tokenizer = tiny_bpe_tokenizer();
        tokenizer.add_special_tokens(&[
            AddedToken::from("<unk>", true),
            AddedToken::from("<|im_end|>", true),
        ]);
        tokenizer.add_tokens(&[AddedToken::from("hello", false)]);
        let dir = tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        tokenizer.save(&path, false).unwrap();

        let hf = HuggingFaceTokenizer::new_hf(&path).unwrap();
        let fast = HuggingFaceTokenizer::new_fastokens(&path).unwrap();
        assert_eq!(fast.vocab_size(), hf.vocab_size());
        assert_eq!(fast.vocab_size(), 10);
        assert_eq!(
            fast.encode("hello<|im_end|>", false).unwrap(),
            hf.encode("hello<|im_end|>", false).unwrap()
        );
    }

    #[test]
    fn hf_constructor_resolves_added_token_ids() {
        let mut tokenizer = tiny_bpe_tokenizer();
        tokenizer.add_special_tokens(&[AddedToken::from("<|im_end|>", true)]);

        let dir = tempdir().expect("create temp dir");
        let path = dir.path().join("tokenizer.json");
        tokenizer.save(&path, false).expect("save tokenizer json");

        let wrapper = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");
        let special_id = wrapper.token_to_id("<|im_end|>").expect("resolve added special token id");
        assert!(wrapper.is_special_id(special_id));
    }

    #[test]
    fn new_fastokens_preserves_special_ids_from_fastokens_metadata() {
        let mut tokenizer = tiny_bpe_tokenizer();
        tokenizer.add_special_tokens(&[AddedToken::from("<|im_end|>", true)]);

        let dir = tempdir().expect("create temp dir");
        let path = dir.path().join("tokenizer.json");
        tokenizer.save(&path, false).expect("save tokenizer json");

        let wrapper = HuggingFaceTokenizer::new_fastokens(&path)
            .expect("load wrapper with fastokens backend");
        assert!(matches!(
            wrapper.backend,
            super::Backend::Fastokens(_) | super::Backend::FastokensByteLevel { .. },
        ));
        let special_id = wrapper.token_to_id("<|im_end|>").expect("resolve added special token id");
        assert!(wrapper.is_special_id(special_id));
    }

    #[test]
    fn constructors_merge_extra_added_tokens_from_tokenizer_config() {
        let tokenizer = tiny_bpe_tokenizer();

        let dir = tempdir().expect("create temp dir");
        let path = dir.path().join("tokenizer.json");
        tokenizer.save(&path, false).expect("save tokenizer json");
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
                "added_tokens_decoder": {
                    "9": {
                        "content": "<|image_pad|>",
                        "special": true,
                        "normalized": false
                    }
                }
            }"#,
        )
        .expect("write tokenizer config");

        for wrapper in [
            HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper"),
            HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper"),
        ] {
            assert_eq!(wrapper.token_to_id("<|image_pad|>"), Some(9));
            assert_eq!(wrapper.id_to_token(9).as_deref(), Some("<|image_pad|>"));
            assert!(wrapper.is_special_id(9));
        }
    }

    /// BPE tokenizer that round-trips through fastokens with a genuine
    /// `ByteLevel` decoder; vocab covers both GPT-2 (Ġ U+0120) and non-GPT-2
    /// (｜ U+FF5C) codepoints.
    fn tiny_byte_level_bpe() -> fastokens::Tokenizer {
        let raw = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "single_word": false,
                 "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                              "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                        "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": {
                    "<|endoftext|>": 0,
                    "H": 1, "e": 2, "l": 3, "o": 4, "w": 5, "r": 6, "d": 7,
                    "Ġ": 8, "!": 9,
                    "｜": 10
                },
                "merges": []
            }
        }"#;
        let value: serde_json::Value = serde_json::from_str(raw).expect("parse tokenizer json");
        fastokens::Tokenizer::from_json(value).expect("build fastokens tokenizer")
    }

    #[test]
    fn byte_level_detected_direct() {
        let t = tiny_byte_level_bpe();
        assert!(super::is_byte_level_only(t.decoder().expect("decoder")));
    }

    #[test]
    fn byte_level_detected_inside_sequence() {
        let raw = r#"{
            "type": "Sequence",
            "decoders": [
                {"type": "ByteLevel", "add_prefix_space": false,
                 "trim_offsets": true, "use_regex": true},
                {"type": "Fuse"}
            ]
        }"#;
        let config: fastokens::DecoderConfig =
            serde_json::from_str(raw).expect("parse decoder config");
        let dec =
            fastokens::decoders::Decoder::from_config(config).expect("build decoder from config");
        assert!(super::is_byte_level_only(&dec));
    }

    /// Fast path must produce byte-identical output to fastokens' own decode.
    #[test]
    fn fast_byte_level_matches_fastokens_decode() {
        let t = tiny_byte_level_bpe();
        let wrapper = HuggingFaceTokenizer::from_fastokens_backend(tiny_byte_level_bpe());
        let cases: &[&[u32]] = &[
            &[],
            &[1, 2, 3, 3, 4],                   // "Hello"
            &[1, 2, 3, 3, 4, 8, 5, 4, 6, 3, 7], // "Hello world"
            &[0, 1, 2, 3, 3, 4, 0, 9, 0],       // specials interleaved
            &[10, 1, 2, 3, 3, 4, 10],           // ｜Hello｜ (non-GPT2 chars)
        ];
        for ids in cases {
            for &skip in &[false, true] {
                let expected = t.decode(ids, skip).expect("fastokens decode");
                let got = wrapper.decode(ids, skip).expect("fast-path decode");
                assert_eq!(got, expected, "ids={ids:?} skip={skip}");
            }
        }
    }

    #[test]
    fn fast_byte_level_decodes_ids_past_the_byte_table() {
        let t = tiny_byte_level_bpe();
        let mut wrapper = HuggingFaceTokenizer::from_fastokens_backend(tiny_byte_level_bpe());
        let super::Backend::FastokensByteLevel { table, .. } = &mut wrapper.backend else {
            panic!("expected the byte-level backend");
        };
        *table = ByteLevelTable::default();
        let ids = [0, 1, 2, 3, 3, 4, 10, 999];
        for skip in [false, true] {
            assert_eq!(
                wrapper.decode(&ids, skip).expect("fallback decode"),
                t.decode(&ids, skip).expect("fastokens decode"),
                "skip={skip}"
            );
        }
    }

    #[test]
    fn fast_byte_level_skips_undefined_ids() {
        let wrapper = HuggingFaceTokenizer::from_fastokens_backend(tiny_byte_level_bpe());
        assert_eq!(
            wrapper.decode(&[1, 2, 999, 3, 3, 4], false).expect("with the id"),
            wrapper.decode(&[1, 2, 3, 3, 4], false).expect("without the id")
        );
    }

    #[test]
    fn decode_stream_anchors_undefined_ids_zero_width() {
        let wrapper = HuggingFaceTokenizer::from_fastokens_backend(tiny_byte_level_bpe());
        assert!(matches!(
            wrapper.backend,
            super::Backend::FastokensByteLevel { .. }
        ));

        let mut stream = wrapper.create_decode_stream(&[], false, 0);
        for id in [999, 1, 999, 2] {
            stream.push_token(id).expect("push token");
        }
        let (_, full) = stream.flush(None).expect("flush");
        assert_eq!(full.text, "He");
        assert_eq!(
            full.attributions.as_slice(),
            [
                TokenAttribution {
                    token_id: 999,
                    position: 0,
                    anchor: TokenAnchor::ZeroWidth { byte_offset: 0 }
                },
                TokenAttribution {
                    token_id: 1,
                    position: 1,
                    anchor: TokenAnchor::Visible { byte_offset: 0 }
                },
                TokenAttribution {
                    token_id: 999,
                    position: 2,
                    anchor: TokenAnchor::ZeroWidth { byte_offset: 1 }
                },
                TokenAttribution {
                    token_id: 2,
                    position: 3,
                    anchor: TokenAnchor::Visible { byte_offset: 1 }
                },
            ]
        );
    }

    /// SentencePiece-style tokenizer where every byte is a `<0xNN>`
    /// byte-fallback token with id `byte + 1`, plus a special `</s>`.
    fn byte_fallback_tokenizer_json() -> Value {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".to_string(), json!(0));
        for byte in 0..=255u32 {
            vocab.insert(format!("<0x{byte:02X}>"), json!(byte + 1));
        }
        vocab.insert("</s>".to_string(), json!(EOS_ID));
        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{
                "id": EOS_ID,
                "content": "</s>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {
                "type": "Sequence",
                "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": "<unk>",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": true,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        })
    }

    const EOS_ID: u32 = 257;

    /// Push `generated` after `prompt` and return the flushed text.
    fn decode_after_prompt(
        tokenizer: &HuggingFaceTokenizer,
        prompt: &[u32],
        generated: &[u32],
    ) -> String {
        let mut stream = tokenizer.create_decode_stream(prompt, true, 0);
        for &id in generated {
            stream.push_token(id).expect("push token");
        }
        stream.flush(None).expect("flush").1.text
    }

    /// A prompt can end partway through a character. With byte fallback, the
    /// decoder turns a byte run into U+FFFD unless the whole run is valid
    /// UTF-8, so the prompt's trailing bytes must stay in the decode context.
    #[test]
    fn decode_stream_prompt_ending_mid_character_byte_fallback() {
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(
            dir.path(),
            "byte-fallback.json",
            &byte_fallback_tokenizer_json(),
        );
        let ids = |bytes: &[u8]| bytes.iter().map(|&byte| u32::from(byte) + 1).collect::<Vec<_>>();
        let with_eos = |bytes: &[u8], count: usize| {
            let mut ids = ids(bytes);
            ids.extend(std::iter::repeat_n(EOS_ID, count));
            ids
        };
        // Ids past the tokenizer vocabulary, which a larger model vocabulary
        // still admits in a prompt.
        let with_unknown = |bytes: &[u8]| {
            let mut ids = ids(bytes);
            ids.extend([10_000, 10_001, 10_002]);
            ids
        };
        // 鑫 is E9 91 AB, 龘 is E9 BE 98.
        let cases = [
            (ids(b"Hi \xE9\x91"), ids(b"\xAB\xE9\xBE\x98!"), "鑫龘!"),
            (ids(b"Hi \xE9\x91\xAB\xE9\xBE"), ids(b"\x98!"), "龘!"),
            (ids(b"Hi \xE9"), ids(b"\x91\xAB!"), "鑫!"),
            // Skipped special tokens after the partial bytes decode to nothing.
            (with_eos(b"Hi \xE9", 3), ids(b"\x91\xAB!"), "鑫!"),
            // Enough of them to fill a short prompt suffix on their own.
            (with_eos(b"Hi \xE9", 6), ids(b"\x91\xAB!"), "鑫!"),
            // Ids the tokenizer cannot map decode to nothing as well.
            (
                with_unknown(b"Hi \xE9\x91"),
                ids(b"\xAB\xE9\xBE\x98!"),
                "鑫龘!",
            ),
            // A literal U+FFFD before the partial character hides the boundary.
            // This tokenizer decodes the prompt as one invalid byte run, so no
            // prompt text can be told apart; the generated text stays intact.
            (
                ids(b"Hi \xEF\xBF\xBD\xE9\x91"),
                ids(b"\xAB\xE9\xBE\x98!"),
                "Hi \u{FFFD}鑫龘!",
            ),
        ];
        let tokenizers = [
            ("hf", HuggingFaceTokenizer::new_hf(&path).expect("load hf")),
            (
                "fastokens",
                HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens"),
            ),
        ];
        for (loader, tokenizer) in &tokenizers {
            for (prompt, generated, expected) in &cases {
                assert_eq!(
                    decode_after_prompt(tokenizer, prompt, generated),
                    *expected,
                    "{loader} prompt={prompt:?}"
                );
            }
        }
    }

    /// With byte-level BPE, one token can hold a space and the first byte of a
    /// character. The space belongs to the prompt.
    #[test]
    fn decode_stream_prompt_ending_mid_character_byte_level() {
        let mut value = ordinary_test_tokenizer_json(false, false);
        let vocab = value["model"]["vocab"].as_object_mut().expect("vocab");
        let space_e9 = u32::try_from(vocab.len()).expect("vocab size");
        vocab.insert("\u{120}\u{E9}".to_string(), json!(space_e9));
        value["model"]["merges"] = json!([["\u{120}", "\u{E9}"]]);
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(dir.path(), "byte-level.json", &value);
        for constructor in [
            HuggingFaceTokenizer::new_hf,
            HuggingFaceTokenizer::new_fastokens,
        ] {
            let tokenizer = constructor(&path).expect("load tokenizer");
            // 鑫 is E9 91 AB; " \xE9" is the merged token.
            let ids = tokenizer.encode("Hi 鑫!", false).expect("encode");
            assert_eq!(ids[2], space_e9);
            assert_eq!(decode_after_prompt(&tokenizer, &ids[..3], &ids[3..]), "鑫!");
        }
    }
}
