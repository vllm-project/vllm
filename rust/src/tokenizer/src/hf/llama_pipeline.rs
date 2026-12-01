// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde_json::Value;
use tokenizers::decoders::byte_fallback::ByteFallback;
use tokenizers::decoders::fuse::Fuse;
use tokenizers::decoders::sequence::Sequence;
use tokenizers::decoders::strip::Strip;
use tokenizers::normalizers::Replace;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::{DecoderWrapper, PreTokenizerWrapper};

/// SentencePiece's word boundary marker.
const SPACE_MARKER: char = '▁';

/// The pipeline Transformers' `LlamaTokenizer` and `CodeLlamaTokenizer` build in place of
/// the one stored in `tokenizer.json`.
///
/// Transformers takes the vocabulary, merges and post-processor from the file, and builds
/// the rest itself: no normalizer, a `Metaspace` pre-tokenizer, and the decoder that
/// undoes it. Llama-2, TinyLlama and CodeLlama still ship the layout their file had when
/// it was converted from SentencePiece: a `Prepend("▁")` normalizer and no pre-tokenizer.
/// Loaded as is, that layout differs in two ways. It prepends `▁` to the text after every
/// special token. And the content of a special token declared `normalized` goes through
/// the same normalizer, so it only matches behind a `▁`: the `<s>` that follows `</s>` in
/// a multi-turn Llama-2 chat is split into plain characters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LlamaPipeline {
    prepend_scheme: PrependScheme,
    strip_leading_space: bool,
}

impl LlamaPipeline {
    /// The pipeline of `LlamaTokenizer`, from its `legacy` and `add_prefix_space` options.
    pub fn llama(legacy: bool, add_prefix_space: bool) -> Self {
        let prepend_scheme = match (add_prefix_space, legacy) {
            (false, _) => PrependScheme::Never,
            (true, true) => PrependScheme::Always,
            (true, false) => PrependScheme::First,
        };
        Self {
            prepend_scheme,
            strip_leading_space: add_prefix_space,
        }
    }

    /// The pipeline of `CodeLlamaTokenizer`, from its `add_prefix_space` option.
    pub fn code_llama(add_prefix_space: bool) -> Self {
        Self {
            prepend_scheme: if add_prefix_space {
                PrependScheme::First
            } else {
                PrependScheme::Never
            },
            strip_leading_space: true,
        }
    }

    /// Replace the normalizer, pre-tokenizer and decoder of `tokenizer_json`, returning
    /// whether it did.
    ///
    /// Transformers builds this pipeline for BPE models only, and loads a byte-level
    /// `tokenizer.json` as is whatever its `tokenizer_class` says, so those are left alone.
    /// The file is patched before it is parsed, because the matcher of a `normalized`
    /// added token is built from the normalizer present at parse time.
    pub(super) fn apply(self, tokenizer_json: &mut Value) -> bool {
        let byte_level = ["pre_tokenizer", "decoder"]
            .into_iter()
            .any(|component| declares_byte_level(&tokenizer_json[component]));
        if tokenizer_json["model"]["type"] != "BPE" || byte_level {
            return false;
        }

        tokenizer_json["normalizer"] = Value::Null;
        tokenizer_json["pre_tokenizer"] = serialize(PreTokenizerWrapper::Metaspace(
            Metaspace::new(SPACE_MARKER, self.prepend_scheme, false),
        ));
        tokenizer_json["decoder"] = serialize(self.decoder());
        true
    }

    fn decoder(self) -> DecoderWrapper {
        let mut decoders = vec![
            DecoderWrapper::Replace(
                Replace::new(SPACE_MARKER.to_string(), " ").expect("a string pattern is valid"),
            ),
            DecoderWrapper::ByteFallback(ByteFallback::new()),
            DecoderWrapper::Fuse(Fuse::new()),
        ];
        if self.strip_leading_space {
            decoders.push(DecoderWrapper::Strip(Strip::new(' ', 1, 0)));
        }
        DecoderWrapper::Sequence(Sequence::new(decoders))
    }
}

/// Whether a serialized pre-tokenizer or decoder is, or contains, a `ByteLevel`.
fn declares_byte_level(component: &Value) -> bool {
    component["type"] == "ByteLevel"
        || ["pretokenizers", "decoders"]
            .into_iter()
            .filter_map(|key| component[key].as_array())
            .flatten()
            .any(declares_byte_level)
}

fn serialize(component: impl serde::Serialize) -> Value {
    serde_json::to_value(component).expect("a tokenizer component serializes to JSON")
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use serde_json::{Map, json};
    use tempfile::tempdir;

    use super::*;
    use crate::{HuggingFaceTokenizer, Tokenizer};

    const VOCAB: [&str; 22] = [
        "<unk>", "<s>", "</s>", "<0x0A>", "▁", "h", "e", "l", "o", "w", "r", "d", "he", "ll",
        "hell", "hello", "wo", "rl", "worl", "world", "▁hello", "▁world",
    ];
    const MERGES: [(&str, &str); 10] = [
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        ("w", "o"),
        ("r", "l"),
        ("wo", "rl"),
        ("worl", "d"),
        ("▁", "hello"),
        ("▁", "world"),
    ];
    const TEXTS: [&str; 6] = [
        "hello world",
        "hello</s>world",
        "hello</s>\nworld",
        "<s>hello</s><s>world",
        " hello",
        "hello </s> world",
    ];

    /// The tiny SentencePiece tokenizer in the layout of a `tokenizer.json` converted before
    /// Transformers built the Llama pipeline itself, with `<s>` and `</s>` declared
    /// `normalized` as Llama-2's are.
    fn legacy_tokenizer_json() -> Value {
        let special = |id: usize| {
            json!({
                "id": id,
                "content": VOCAB[id],
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": true,
                "special": true
            })
        };
        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [special(0), special(1), special(2)],
            "normalizer": {
                "type": "Sequence",
                "normalizers": [
                    {"type": "Prepend", "prepend": "▁"},
                    {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
                ]
            },
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0}
                ]
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": "<unk>",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": true,
                "byte_fallback": true,
                "ignore_merges": false,
                "vocab": VOCAB
                    .iter()
                    .enumerate()
                    .map(|(id, token)| (token.to_string(), json!(id)))
                    .collect::<Map<_, _>>(),
                "merges": MERGES
            }
        })
    }

    /// How a pipeline encodes `TEXTS` and decodes the third one, in the format of
    /// `gen_llama_reference.py`.
    fn encode_report(name: &str, tokenizer: &HuggingFaceTokenizer) -> String {
        let mut report = format!("{name}\n");
        for text in TEXTS {
            let ids = tokenizer.encode(text, false).unwrap();
            let tokens: Vec<_> = ids.iter().map(|&id| tokenizer.id_to_token(id).unwrap()).collect();
            writeln!(report, "  {text:?} -> {tokens:?}").unwrap();
        }
        let ids = tokenizer.encode(TEXTS[2], false).unwrap();
        writeln!(
            report,
            "  decode: {:?}",
            tokenizer.decode(&ids, false).unwrap()
        )
        .unwrap();
        report
    }

    /// The expected report is what Transformers 5.24.1's `LlamaTokenizer` and
    /// `CodeLlamaTokenizer` produce for the same vocabulary and merges, as printed by
    /// `fixtures/generate_llama_pipeline.py`.
    #[test]
    fn encodes_and_decodes_like_transformers() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&legacy_tokenizer_json()).unwrap()).unwrap();

        let report: String = [
            (
                "llama(legacy=false, add_prefix_space=true)",
                LlamaPipeline::llama(false, true),
            ),
            (
                "llama(legacy=true, add_prefix_space=true)",
                LlamaPipeline::llama(true, true),
            ),
            (
                "llama(legacy=false, add_prefix_space=false)",
                LlamaPipeline::llama(false, false),
            ),
            (
                "code_llama(add_prefix_space=true)",
                LlamaPipeline::code_llama(true),
            ),
            (
                "code_llama(add_prefix_space=false)",
                LlamaPipeline::code_llama(false),
            ),
        ]
        .into_iter()
        .map(|(name, pipeline)| {
            let tokenizer = HuggingFaceTokenizer::new_with_llama_pipeline(&path, pipeline).unwrap();
            encode_report(name, &tokenizer)
        })
        .collect();

        assert_eq!(report, include_str!("fixtures/llama_pipeline.txt"));
    }

    #[test]
    fn leaves_byte_level_and_non_bpe_files_alone() {
        let pipeline = LlamaPipeline::llama(false, true);
        let byte_level = json!({
            "model": {"type": "BPE"},
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [{"type": "Digits"}, {"type": "ByteLevel"}]
            },
            "decoder": {"type": "ByteLevel"},
        });
        let unigram = json!({
            "model": {"type": "Unigram"},
            "normalizer": {"type": "NFKC"},
            "pre_tokenizer": null,
            "decoder": null,
        });

        for original in [byte_level, unigram] {
            let mut patched = original.clone();
            assert!(!pipeline.apply(&mut patched));
            assert_eq!(patched, original);
        }
    }
}
