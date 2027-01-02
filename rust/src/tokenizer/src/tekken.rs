// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::Deserialize;
use serde::de::IgnoredAny;
use tekken::config::TokenizerVersion;
use tekken::{AudioConfig, SpecialTokenInfo, TekkenConfig, Tekkenizer, TokenInfo};
use tracing::info;

use crate::incremental::ByteDecodeStream;
use crate::{
    AddedTokens, EncodingWithSpecialTokensMask, IncrementalDecoder, Result, Tokenizer,
    read_checkpoint_json,
};

/// Prompt settings a v15 `tekken.json` declares in `model_settings_builder`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSettings {
    pub reasoning_effort: Option<ReasoningEfforts>,
    /// Whether the prompt carries the schema of a JSON response format.
    pub json_schema: bool,
}

/// The reasoning efforts a model accepts, and the one used when none is given.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ReasoningEfforts {
    pub default: String,
    pub values: Vec<String>,
}

#[derive(Deserialize)]
struct TekkenFile {
    vocab: Vec<TokenInfo>,
    #[serde(default)]
    special_tokens: Vec<SpecialTokenInfo>,
    config: TekkenConfig,
    audio: Option<AudioConfig>,
    model_settings_builder: Option<SettingsBuilder>,
}

#[derive(Deserialize)]
struct SettingsBuilder {
    reasoning_effort: Option<ReasoningEfforts>,
    json_schema: Option<IgnoredAny>,
}

/// Mistral Tekken tokenizer from a `tekken.json` file.
pub struct TekkenTokenizer {
    inner: Tekkenizer,
    /// Raw bytes of each token after the special tokens: tekken-rs decodes only
    /// whole characters, and a token may hold part of one.
    base_tokens: Vec<Vec<u8>>,
    model_settings: Option<ModelSettings>,
}

impl TekkenTokenizer {
    /// Load a Mistral Tekken tokenizer from a `tekken.json` file.
    pub fn new(path: &Path) -> Result<Self> {
        info!(path = %path.display(), "loading tokenizer with Mistral Tekken");

        Self::load(path).map_err(|error| {
            backend!(
                "failed to load tekken tokenizer from {}: {error}",
                path.display()
            )
        })
    }

    fn load(path: &Path) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let file: TekkenFile = read_checkpoint_json(path)?;
        let base_tokens = file
            .vocab
            .iter()
            .take(file.config.default_vocab_size - file.config.default_num_special_tokens)
            .map(|token| STANDARD.decode(&token.token_bytes))
            .collect::<std::result::Result<_, _>>()?;
        let Some(settings) = file.model_settings_builder else {
            return Ok(Self {
                inner: Tekkenizer::from_file(path)?,
                base_tokens,
                model_settings: None,
            });
        };
        // `Tekkenizer::from_file` rejects reasoning efforts it does not know.
        let inner = Tekkenizer::new(
            file.vocab,
            &file.special_tokens,
            &file.config.pattern,
            file.config.default_vocab_size,
            file.config.default_num_special_tokens,
            TokenizerVersion::from_string(&file.config.version).ok_or("unknown version")?,
            file.audio,
        )?;
        Ok(Self {
            inner,
            base_tokens,
            model_settings: Some(ModelSettings {
                reasoning_effort: settings.reasoning_effort,
                json_schema: settings.json_schema.is_some(),
            }),
        })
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
        let bytes: Vec<u8> = token_ids
            .iter()
            .filter(|&&id| !(skip_special_tokens && self.is_special_id(id)))
            .filter_map(|&id| self.token_bytes(id))
            .flatten()
            .collect();
        Ok(String::from_utf8_lossy_owned(bytes))
    }

    fn token_bytes(&self, token_id: u32) -> Option<Vec<u8>> {
        if self.is_special_id(token_id) {
            return self.inner.id_to_piece(token_id).ok().map(String::into_bytes);
        }
        self.base_tokens
            .get(token_id as usize - self.inner.num_special_tokens())
            .cloned()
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

    fn token_to_id(&self, token: &str) -> Option<u32> {
        // tekken-rs exposes `get_control_token` for special tokens. Try that first,
        // then fall back to encoding.
        self.inner.get_control_token(token).ok().or_else(|| {
            let ids = self.inner.encode(token, false, false).ok()?;
            if ids.len() == 1 { Some(ids[0]) } else { None }
        })
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.token_bytes(id).map(String::from_utf8_lossy_owned)
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn is_special_id(&self, token_id: u32) -> bool {
        self.inner.is_special_token(token_id)
    }

    fn model_settings(&self) -> Option<&ModelSettings> {
        self.model_settings.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use serde_json::{Value, json};

    use super::*;

    /// A tokenizer with one token per byte and two special tokens.
    fn load(version: &str, settings: Option<Value>) -> TekkenTokenizer {
        let vocab: Vec<_> = (0_u8..=255)
            .map(|byte| json!({"rank": byte, "token_bytes": STANDARD.encode([byte])}))
            .collect();
        let mut file = json!({
            "config": {
                "pattern": "(?s).",
                "num_vocab_tokens": 256,
                "default_vocab_size": 258,
                "default_num_special_tokens": 2,
                "version": version,
            },
            "vocab": vocab,
            "special_tokens": [
                {"rank": 0, "token_str": "<control>", "is_control": true},
                {"rank": 1, "token_str": "<s>", "is_control": true},
            ],
        });
        if let Some(settings) = settings {
            file["model_settings_builder"] = settings;
        }
        let mut path = tempfile::NamedTempFile::new().unwrap();
        path.write_all(file.to_string().as_bytes()).unwrap();
        TekkenTokenizer::new(path.path()).unwrap()
    }

    fn test_tokenizer() -> TekkenTokenizer {
        load("v13", None)
    }

    #[test]
    fn model_settings_come_from_the_file() {
        let tokenizer = load(
            "v15",
            Some(json!({
                "reasoning_effort": {"default": "high", "values": ["low", "high", "max"]},
                "json_schema": {"type": "json_schema"},
            })),
        );
        assert_eq!(
            tokenizer.model_settings(),
            Some(&ModelSettings {
                reasoning_effort: Some(ReasoningEfforts {
                    default: "high".to_string(),
                    values: ["low", "high", "max"].map(str::to_string).to_vec(),
                }),
                json_schema: true,
            })
        );
        assert_eq!(test_tokenizer().model_settings(), None);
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
    fn characters_split_over_tokens_decode() {
        // Each token of the test vocabulary is one byte.
        let tokenizer = test_tokenizer();
        let text = "a\u{1F600}\u{e9}";
        let ids = tokenizer.encode(text, false).unwrap();
        assert_eq!(ids.len(), text.len());

        let mut stream = tokenizer.create_decode_stream(&[], false, 0);
        let released: Vec<_> = ids.iter().map(|&id| stream.push_token(id).unwrap()).collect();
        assert_eq!(released, [1, 0, 0, 0, 4, 0, 2]);
        assert_eq!(stream.output(), text);

        // Output that stops inside a character.
        assert_eq!(tokenizer.decode(&ids[..3], false).unwrap(), "a\u{FFFD}");
        assert_eq!(tokenizer.id_to_token(ids[1]).unwrap(), "\u{FFFD}");
        assert_eq!(tokenizer.token_bytes(ids[1]).unwrap(), [0xF0]);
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
