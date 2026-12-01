// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod config;
mod model_files;
mod overrides;

use std::collections::BTreeSet;
use std::sync::Arc;

use serde_json::{Map, Value};
use tracing::info;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_tokenizer::{
    DynTokenizer, HuggingFaceTokenizer, LlamaPipeline, TekkenTokenizer, TiktokenOptions,
    TiktokenTokenizer, Tokenizer, UnavailableTokenizer,
};

use self::config::{GenerationConfig, load_generation_config, parse_sampling_defaults};
pub use self::config::{
    HfChatTemplate, HfNamedChatTemplate, HfSpecialTokens, HfTokenizerConfig, ModelConfig,
    NamedSpecialToken, load_model_config, load_tokenizer_config,
};
pub use self::model_files::{
    HfToken, ModelFileSources, ModelSource, ResolvedModelFiles, TokenizerSource,
};
pub use self::overrides::HfOverrides;
use crate::backend::{DefaultMaxTokens, GenerationConfigMode, SamplingHints, TextBackend};
use crate::error::Result;

/// Load the tokenizer; a bare tiktoken file takes its split pattern and
/// reserved-token range from the effective model config.
fn load_tokenizer(
    tokenizer: &TokenizerSource,
    tokenizer_config: &HfTokenizerConfig,
    model_config: &ModelConfig,
) -> Result<DynTokenizer> {
    match tokenizer {
        TokenizerSource::HuggingFace(path) => {
            let tokenizer = match llama_pipeline(tokenizer_config, model_config) {
                Some(pipeline) => HuggingFaceTokenizer::new_with_llama_pipeline(path, pipeline)?,
                None => HuggingFaceTokenizer::new(path)?,
            };
            Ok(Arc::new(tokenizer))
        }
        TokenizerSource::Tiktoken(path) => Ok(Arc::new(TiktokenTokenizer::new(
            path,
            TiktokenOptions {
                model_type: model_config.model_type(),
                vocab_size: Some(model_config.vocab_size()?),
            },
        )?)),
        TokenizerSource::Tekken(path) => Ok(Arc::new(TekkenTokenizer::new(path)?)),
    }
}

/// The pipeline Transformers builds for a Llama checkpoint instead of loading the one in
/// its `tokenizer.json`, if it builds one.
///
/// `AutoTokenizer` instantiates the class `tokenizer_config.json` names, unless the model
/// type has a tokenizer class of its own: `mistral`, `mixtral`, `phi3` and `llava` name
/// `LlamaTokenizer` too, but load `tokenizer.json` as is. So this covers `llama` only, and
/// leaves a checkpoint that names no class to the file, as Transformers does.
fn llama_pipeline(
    tokenizer_config: &HfTokenizerConfig,
    model_config: &ModelConfig,
) -> Option<LlamaPipeline> {
    if model_config.model_type() != Some("llama") {
        return None;
    }
    let class = tokenizer_config.tokenizer_class.as_deref()?;
    let add_prefix_space = tokenizer_config.add_prefix_space.unwrap_or(true);
    match class.strip_suffix("Fast").unwrap_or(class) {
        "LlamaTokenizer" => Some(LlamaPipeline::llama(
            tokenizer_config.legacy.unwrap_or(false),
            add_prefix_space,
        )),
        "CodeLlamaTokenizer" => Some(LlamaPipeline::code_llama(add_prefix_space)),
        _ => None,
    }
}

/// [`TextBackend`] implementation built on Hugging Face model files.
pub struct HfTextBackend {
    model_id: String,
    files: ResolvedModelFiles,
    /// [`UnavailableTokenizer`] when the files resolve no tokenizer
    /// (`--skip-tokenizer-init`).
    tokenizer: DynTokenizer,
    /// EOS ids and sampling defaults, fixed at load.
    sampling_hints: SamplingHints,
    /// Model vocabulary size from the selected text config.
    model_vocab_size: usize,
    /// Model config (`config.json`).
    model_config: ModelConfig,
}

impl HfTextBackend {
    /// Load the text backend from resolved Hugging Face model files.
    pub fn from_resolved_model_files(
        files: ResolvedModelFiles,
        model_id: String,
        generation_config_mode: GenerationConfigMode,
        override_generation_config: &Map<String, Value>,
    ) -> Result<Self> {
        let tokenizer_config = load_tokenizer_config(files.tokenizer_config_path.as_deref())?;
        let model_config = load_model_config(files.config_path.as_deref())?;
        let model_vocab_size = model_config.vocab_size()? as usize;
        let tokenizer = match &files.tokenizer {
            Some(tokenizer) => load_tokenizer(tokenizer, &tokenizer_config, &model_config)?,
            None => Arc::new(UnavailableTokenizer::new(model_vocab_size)),
        };
        let generation_config = load_generation_config(files.generation_config_path.as_deref())?;
        let (primary_eos_token_id, extra_eos_token_ids) = resolve_eos_token_ids(
            &tokenizer_config,
            &model_config,
            &generation_config,
            tokenizer.as_ref(),
        );
        let sampling_hints = build_sampling_hints(
            generation_config_mode,
            generation_config.sampling,
            override_generation_config,
            primary_eos_token_id,
            extra_eos_token_ids,
        )?;

        info!(
            model_id,
            "loaded text backend with Hugging Face model files"
        );

        Ok(Self {
            model_id,
            files,
            tokenizer,
            sampling_hints,
            model_vocab_size,
            model_config,
        })
    }

    /// Expose the resolved model files for use by the chat backend to load the
    /// chat template.
    pub fn resolved_model_files(&self) -> &ResolvedModelFiles {
        &self.files
    }
}

/// Resolve EOS hints from tokenizer, model, and generation configs.
///
/// Resolution rules:
/// 1. Use the tokenizer-side EOS token as the primary EOS when it resolves to a
///    token id.
/// 2. Fall back to the first model-config EOS id when the tokenizer config does
///    not provide a primary EOS.
/// 3. Keep any remaining model/generation EOS ids as extra stop-token ids so
///    they still participate in stopping and min-token handling.
fn resolve_eos_token_ids(
    tokenizer_config: &HfTokenizerConfig,
    model_config: &ModelConfig,
    generation_config: &GenerationConfig,
    tokenizer: &dyn Tokenizer,
) -> (Option<u32>, BTreeSet<u32>) {
    let model_config_eos_token_ids = model_config.eos_token_ids();
    let primary_eos_token_id = tokenizer_config
        .special_tokens
        .eos_token
        .as_ref()
        .and_then(|token| tokenizer.token_to_id(token.as_str()))
        .or_else(|| model_config_eos_token_ids.first().copied());

    let mut extra_eos_token_ids = generation_config
        .eos_token_id
        .clone()
        .map(|value| value.into_set())
        .unwrap_or_default();
    extra_eos_token_ids.extend(model_config_eos_token_ids.iter().copied());
    if let Some(primary_eos_token_id) = primary_eos_token_id {
        extra_eos_token_ids.remove(&primary_eos_token_id);
    }

    (primary_eos_token_id, extra_eos_token_ids)
}

impl TextBackend for HfTextBackend {
    fn tokenizer(&self) -> DynTokenizer {
        self.tokenizer.clone()
    }

    fn has_tokenizer(&self) -> bool {
        self.files.tokenizer.is_some()
    }

    fn is_moe(&self) -> bool {
        self.model_config.is_moe()
    }

    fn model_vocab_size(&self) -> usize {
        self.model_vocab_size
    }

    fn config_dtype(&self) -> Option<ModelDtype> {
        self.model_config.dtype()
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn sampling_hints(&self) -> Result<SamplingHints> {
        Ok(self.sampling_hints.clone())
    }
}

/// Merge `--override-generation-config` over the model's sampling keys, which
/// `vllm` mode skips; a `null` override clears a default.
fn build_sampling_hints(
    mode: GenerationConfigMode,
    model_sampling: Map<String, Value>,
    overrides: &Map<String, Value>,
    primary_eos_token_id: Option<u32>,
    extra_eos_token_ids: BTreeSet<u32>,
) -> Result<SamplingHints> {
    let mut sampling = match mode {
        GenerationConfigMode::Auto => model_sampling,
        // `lower_sampling_params` applies vLLM fallback values instead.
        GenerationConfigMode::Vllm => Map::new(),
    };
    sampling.extend(overrides.clone());
    let defaults = parse_sampling_defaults(sampling)?;
    // An operator-set `max_new_tokens` caps every request; the model's is a fallback.
    let default_max_tokens = defaults.max_new_tokens.map(|max_tokens| {
        if overrides.contains_key("max_new_tokens") {
            DefaultMaxTokens::Cap(max_tokens)
        } else {
            DefaultMaxTokens::Fallback(max_tokens)
        }
    });

    Ok(SamplingHints {
        primary_eos_token_id,
        extra_eos_token_ids,
        default_temperature: defaults.temperature,
        default_top_p: defaults.top_p,
        default_top_k: defaults.top_k,
        default_min_p: defaults.min_p,
        default_repetition_penalty: defaults.repetition_penalty,
        default_presence_penalty: defaults.presence_penalty,
        default_frequency_penalty: defaults.frequency_penalty,
        default_max_tokens,
        default_skip_special_tokens: defaults.skip_special_tokens,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::{Map, Value, json};
    use vllm_tokenizer::{AddedTokens, Tokenizer};

    use super::{
        GenerationConfig, GenerationConfigMode, HfOverrides, HfTextBackend, HfTokenizerConfig,
        LlamaPipeline, ModelConfig, ModelFileSources, ModelSource, ResolvedModelFiles,
        build_sampling_hints, llama_pipeline, resolve_eos_token_ids,
    };
    use crate::backend::TextBackend as _;

    struct FakeTokenizer;

    impl Tokenizer for FakeTokenizer {
        fn encode_with(
            &self,
            _text: &str,
            _add_special_tokens: bool,
            _added_tokens: AddedTokens,
        ) -> vllm_tokenizer::Result<Vec<u32>> {
            Ok(vec![])
        }

        fn decode(
            &self,
            _token_ids: &[u32],
            _skip_special_tokens: bool,
        ) -> vllm_tokenizer::Result<String> {
            Ok(String::new())
        }

        fn token_to_id(&self, token: &str) -> Option<u32> {
            (token == "</s>").then_some(2)
        }

        fn id_to_token(&self, id: u32) -> Option<String> {
            (id == 2).then(|| "</s>".to_string())
        }
    }

    /// A bare tiktoken file takes its split pattern from the effective
    /// `model_type` and its reserved range from the effective `vocab_size`.
    #[tokio::test]
    async fn tiktoken_options_come_from_the_effective_model_config() {
        fn base64(bytes: &[u8]) -> String {
            const DIGITS: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for chunk in bytes.chunks(3) {
                let n = chunk
                    .iter()
                    .enumerate()
                    .fold(0u32, |n, (i, &b)| n | u32::from(b) << (16 - 8 * i));
                for i in 0..4 {
                    out.push(if i <= chunk.len() {
                        DIGITS[(n >> (18 - 6 * i) & 63) as usize] as char
                    } else {
                        '='
                    });
                }
            }
            out
        }

        // One token per byte, plus merges up to "中a" as a single token. The
        // `cl100k_base` pattern keeps "中a" in one piece; Kimi's splits Han
        // characters from Latin ones.
        let merges: [&[u8]; 3] = [&"中".as_bytes()[..2], "中".as_bytes(), "中a".as_bytes()];
        let bpe: String = (0u8..=255)
            .map(|byte| vec![byte])
            .chain(merges.iter().map(|merge| merge.to_vec()))
            .enumerate()
            .map(|(rank, token)| format!("{} {rank}\n", base64(&token)))
            .collect();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("tiktoken.model"), bpe).unwrap();
        // The padded `vocab_size` is not the tokenizer's: rows past
        // `unpadded_vocab_size` are not tokens.
        let config = serde_json::json!({
            "text_config": {
                "model_type": "gpt2",
                "vocab_size": 300,
                "unpadded_vocab_size": 270,
            }
        });
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        let load = async |overrides: HfOverrides| {
            let mut files =
                ResolvedModelFiles::new(dir.path().to_str().unwrap(), None).await.unwrap();
            files.apply_overrides(&overrides).unwrap();
            HfTextBackend::from_resolved_model_files(
                files,
                "test-model".to_string(),
                GenerationConfigMode::Auto,
                &Default::default(),
            )
            .unwrap()
        };

        let generic = load(HfOverrides::default()).await;
        assert_eq!(generic.tokenizer().vocab_size(), 270);
        assert_eq!(generic.tokenizer().encode("中a", false).unwrap(), [258]);

        // The override exists only in the effective config, not in the
        // `config.json` next to `tiktoken.model`.
        let kimi = load(HfOverrides(
            serde_json::json!({"text_config": {"model_type": "kimi_k25"}})
                .as_object()
                .unwrap()
                .clone(),
        ))
        .await;
        assert_eq!(
            kimi.tokenizer().encode("中a", false).unwrap(),
            [257, u32::from(b'a')]
        );
    }

    /// The checkpoints named in the comments are the ones `AutoTokenizer` was observed to
    /// build (or not build) the Llama pipeline for, with Transformers 5.24.1.
    #[test]
    fn llama_pipeline_follows_the_class_transformers_instantiates() {
        let pipeline = |model_type: &str, tokenizer_config: Value| {
            let tokenizer_config: HfTokenizerConfig =
                serde_json::from_value(tokenizer_config).unwrap();
            let model_config: ModelConfig =
                serde_json::from_value(json!({"model_type": model_type})).unwrap();
            llama_pipeline(&tokenizer_config, &model_config)
        };
        let llama = LlamaPipeline::llama;

        // Llama-2 and TinyLlama; `LlamaTokenizerFast` is the same class.
        let config = json!({"tokenizer_class": "LlamaTokenizer", "legacy": false});
        assert_eq!(pipeline("llama", config), Some(llama(false, true)));
        let config = json!({"tokenizer_class": "LlamaTokenizerFast"});
        assert_eq!(pipeline("llama", config), Some(llama(false, true)));
        // Yi and SOLAR.
        let config = json!({"tokenizer_class": "LlamaTokenizer", "legacy": true});
        assert_eq!(pipeline("llama", config), Some(llama(true, true)));
        let config = json!({"tokenizer_class": "LlamaTokenizer", "add_prefix_space": false});
        assert_eq!(pipeline("llama", config), Some(llama(false, false)));
        // CodeLlama.
        let config = json!({"tokenizer_class": "CodeLlamaTokenizer"});
        assert_eq!(
            pipeline("llama", config),
            Some(LlamaPipeline::code_llama(true))
        );

        // Zephyr and Mistral-7B (`mistral`), Mixtral, Phi-3 and LLaVA name `LlamaTokenizer`
        // too, but load `tokenizer.json` as is.
        for model_type in ["mistral", "mixtral", "phi3", "llava"] {
            let config = json!({"tokenizer_class": "LlamaTokenizer"});
            assert_eq!(pipeline(model_type, config), None);
        }
        let config = json!({"tokenizer_class": "PreTrainedTokenizerFast"});
        assert_eq!(pipeline("llama", config), None);
        assert_eq!(pipeline("llama", json!({})), None);
        // A `legacy` that is not a bool reads as absent instead of failing the load.
        let config = json!({"tokenizer_class": "LlamaTokenizer", "legacy": "yes"});
        assert_eq!(pipeline("llama", config), Some(llama(false, true)));
    }

    #[tokio::test]
    async fn skip_tokenizer_init_loads_a_model_without_tokenizer_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"vocab_size": 128, "eos_token_id": [7, 9]}"#,
        )
        .unwrap();
        // Unreadable tokenizer-side metadata must not matter when skipping.
        std::fs::write(dir.path().join("tokenizer_config.json"), "not json").unwrap();
        let sources = |skip_tokenizer_init| ModelFileSources {
            model: ModelSource {
                id: dir.path().to_str().unwrap().to_string(),
                revision: None,
            },
            tokenizer: None,
            hf_config: None,
            skip_tokenizer_init,
            hf_token: None,
        };

        assert!(ResolvedModelFiles::from_sources(&sources(false)).await.is_err());

        let files = ResolvedModelFiles::from_sources(&ModelFileSources {
            // Ignored when skipping, even if it does not exist.
            tokenizer: Some(ModelSource {
                id: dir.path().join("missing").to_str().unwrap().to_string(),
                revision: None,
            }),
            ..sources(true)
        })
        .await
        .unwrap();
        assert!(files.tokenizer.is_none());
        assert!(files.tokenizer_config_path.is_none());
        let backend = HfTextBackend::from_resolved_model_files(
            files,
            "test-model".to_string(),
            GenerationConfigMode::Auto,
            &Default::default(),
        )
        .unwrap();
        assert!(!backend.has_tokenizer());
        assert!(backend.tokenizer().encode("hi", false).is_err());
        assert_eq!(backend.tokenizer_vocab_size(), 128);
        // Without a tokenizer, the primary EOS comes from the model config.
        let hints = backend.sampling_hints().unwrap();
        assert_eq!(hints.primary_eos_token_id, Some(7));
        assert_eq!(hints.extra_eos_token_ids, BTreeSet::from([9]));
    }

    #[test]
    fn eos_resolution_uses_model_config_when_tokenizer_has_no_eos() {
        let tokenizer_config: HfTokenizerConfig = serde_json::from_str("{}").unwrap();
        let model_config: ModelConfig =
            serde_json::from_str(r#"{"eos_token_id":[200006,200010]}"#).unwrap();
        let generation_config: GenerationConfig = serde_json::from_str("{}").unwrap();

        let (primary, extra) = resolve_eos_token_ids(
            &tokenizer_config,
            &model_config,
            &generation_config,
            &FakeTokenizer,
        );

        assert_eq!(primary, Some(200006));
        assert_eq!(extra, BTreeSet::from([200010]));
    }

    #[test]
    fn eos_resolution_keeps_tokenizer_eos_primary() {
        let tokenizer_config: HfTokenizerConfig =
            serde_json::from_str(r#"{"eos_token":"</s>"}"#).unwrap();
        let model_config: ModelConfig =
            serde_json::from_str(r#"{"eos_token_id":[2,200006]}"#).unwrap();
        let generation_config: GenerationConfig =
            serde_json::from_str(r#"{"eos_token_id":[2,200010]}"#).unwrap();

        let (primary, extra) = resolve_eos_token_ids(
            &tokenizer_config,
            &model_config,
            &generation_config,
            &FakeTokenizer,
        );

        assert_eq!(primary, Some(2));
        assert_eq!(extra, BTreeSet::from([200006, 200010]));
    }

    #[test]
    fn vllm_generation_config_keeps_eos_and_uses_neutral_sampling_defaults() {
        let generation_config = json_object(
            r#"{
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.1,
                "repetition_penalty": 1.1,
                "presence_penalty": 1.5,
                "frequency_penalty": 0.5,
                "max_new_tokens": 4096
            }"#,
        );
        let extra_eos_token_ids = BTreeSet::from([3]);
        let hints_for = |mode| {
            build_sampling_hints(
                mode,
                generation_config.clone(),
                &Map::new(),
                Some(2),
                extra_eos_token_ids.clone(),
            )
            .unwrap()
        };

        let hints = (
            hints_for(GenerationConfigMode::Auto),
            hints_for(GenerationConfigMode::Vllm),
        );

        expect_test::expect![[r#"
            (
                SamplingHints {
                    primary_eos_token_id: Some(
                        2,
                    ),
                    extra_eos_token_ids: {
                        3,
                    },
                    default_temperature: Some(
                        0.6,
                    ),
                    default_top_p: Some(
                        0.95,
                    ),
                    default_top_k: Some(
                        20,
                    ),
                    default_min_p: Some(
                        0.1,
                    ),
                    default_repetition_penalty: Some(
                        1.1,
                    ),
                    default_presence_penalty: Some(
                        1.5,
                    ),
                    default_frequency_penalty: Some(
                        0.5,
                    ),
                    default_max_tokens: Some(
                        Fallback(
                            4096,
                        ),
                    ),
                    default_skip_special_tokens: None,
                },
                SamplingHints {
                    primary_eos_token_id: Some(
                        2,
                    ),
                    extra_eos_token_ids: {
                        3,
                    },
                    default_temperature: None,
                    default_top_p: None,
                    default_top_k: None,
                    default_min_p: None,
                    default_repetition_penalty: None,
                    default_presence_penalty: None,
                    default_frequency_penalty: None,
                    default_max_tokens: None,
                    default_skip_special_tokens: None,
                },
            )
        "#]]
        .assert_debug_eq(&hints);
    }

    fn json_object(json: &str) -> Map<String, Value> {
        serde_json::from_str(json).unwrap()
    }

    #[tokio::test]
    async fn override_generation_config_merges_over_model_defaults() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"vocab_size": 128}"#).unwrap();
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "skip_special_tokens": false}"#,
        )
        .unwrap();
        let files = ResolvedModelFiles::from_sources(&ModelFileSources {
            model: ModelSource {
                id: dir.path().to_str().unwrap().to_string(),
                revision: None,
            },
            tokenizer: None,
            hf_config: None,
            skip_tokenizer_init: true,
            hf_token: None,
        })
        .await
        .unwrap();
        let hints = |mode, overrides: &str| {
            HfTextBackend::from_resolved_model_files(
                files.clone(),
                "test-model".to_string(),
                mode,
                &json_object(overrides),
            )
            .and_then(|backend| backend.sampling_hints())
        };
        let overrides =
            r#"{"temperature": 0.2, "top_k": null, "min_p": 0.05, "max_new_tokens": 64}"#;

        // `auto` keeps the model's `top_p` and `skip_special_tokens`; `vllm` keeps
        // only the overrides.
        expect_test::expect![[r#"
            (
                SamplingHints {
                    primary_eos_token_id: None,
                    extra_eos_token_ids: {},
                    default_temperature: Some(
                        0.2,
                    ),
                    default_top_p: Some(
                        0.95,
                    ),
                    default_top_k: None,
                    default_min_p: Some(
                        0.05,
                    ),
                    default_repetition_penalty: None,
                    default_presence_penalty: None,
                    default_frequency_penalty: None,
                    default_max_tokens: Some(
                        Cap(
                            64,
                        ),
                    ),
                    default_skip_special_tokens: Some(
                        false,
                    ),
                },
                SamplingHints {
                    primary_eos_token_id: None,
                    extra_eos_token_ids: {},
                    default_temperature: Some(
                        0.2,
                    ),
                    default_top_p: None,
                    default_top_k: None,
                    default_min_p: Some(
                        0.05,
                    ),
                    default_repetition_penalty: None,
                    default_presence_penalty: None,
                    default_frequency_penalty: None,
                    default_max_tokens: Some(
                        Cap(
                            64,
                        ),
                    ),
                    default_skip_special_tokens: None,
                },
            )
        "#]]
        .assert_debug_eq(&(
            hints(GenerationConfigMode::Auto, overrides).unwrap(),
            hints(GenerationConfigMode::Vllm, overrides).unwrap(),
        ));
        assert!(hints(GenerationConfigMode::Vllm, r#"{"temperature": "hot"}"#).is_err());
        assert_eq!(
            hints(
                GenerationConfigMode::Auto,
                r#"{"skip_special_tokens": true}"#
            )
            .unwrap()
            .default_skip_special_tokens,
            Some(true)
        );
    }
}
