// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::{DefaultOnError, serde_as};
use thiserror_ext::AsReport as _;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_tokenizer::read_checkpoint_json;

use crate::error::{Error, Result};
use crate::normalize_top_k;

/// Minimal subset of `tokenizer_config.json` needed by chat/EOS handling.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct HfTokenizerConfig {
    #[serde(flatten)]
    pub special_tokens: HfSpecialTokens,
    pub chat_template: Option<HfChatTemplate>,
    /// The `tokenizer_class` field from HuggingFace tokenizer configs. Some
    /// tiktoken-based models (e.g. DeepSeek, Kimi K2) set this to a value
    /// containing "Tiktoken" which can be used as a hint for backend
    /// selection.
    pub tokenizer_class: Option<String>,
    /// The Hugging Face `response_template`: a declarative description of the
    /// model's output protocol, executed by the `hf` unified parser.
    pub response_template: Option<serde_json::Value>,
}

/// The `chat_template` field of `tokenizer_config.json`: one template, or the
/// named templates Transformers serializes as a list of `{name, template}`
/// (e.g. `default` and `tool_use`).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum HfChatTemplate {
    Single(String),
    Named(Vec<HfNamedChatTemplate>),
}

/// One entry of a list-form `chat_template`.
#[derive(Debug, Clone, Deserialize)]
pub struct HfNamedChatTemplate {
    pub name: String,
    pub template: String,
}

impl HfChatTemplate {
    /// The template Transformers uses when no tools are passed: the single
    /// template, or the one named `default`.
    pub fn default_template(&self) -> Option<&str> {
        match self {
            Self::Single(template) => Some(template),
            Self::Named(_) => self.named("default"),
        }
    }

    /// The template Transformers prefers when tools are passed: the one named
    /// `tool_use`, if any.
    pub fn tool_use_template(&self) -> Option<&str> {
        self.named("tool_use")
    }

    /// Look up a named template. Transformers collects the list into a dict,
    /// so a later entry wins over an earlier one with the same name.
    fn named(&self, name: &str) -> Option<&str> {
        match self {
            Self::Single(_) => None,
            Self::Named(templates) => templates
                .iter()
                .rev()
                .find(|template| template.name == name)
                .map(|template| template.template.as_str()),
        }
    }
}

/// Hugging Face named special tokens may be serialized as a string or an
/// object carrying the token content.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum NamedSpecialToken {
    Text(String),
    WithContent { content: String },
}

impl Serialize for NamedSpecialToken {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl From<NamedSpecialToken> for String {
    fn from(value: NamedSpecialToken) -> Self {
        match value {
            NamedSpecialToken::Text(string) => string,
            NamedSpecialToken::WithContent { content } => content,
        }
    }
}

impl NamedSpecialToken {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Text(value) => value,
            Self::WithContent { content } => content,
        }
    }
}

/// Minimal set of special-token entries needed by chat/EOS handling.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct HfSpecialTokens {
    pub bos_token: Option<NamedSpecialToken>,
    pub eos_token: Option<NamedSpecialToken>,
    pub unk_token: Option<NamedSpecialToken>,
    pub pad_token: Option<NamedSpecialToken>,
}

impl HfSpecialTokens {
    /// Returns true if we don't discover any special tokens in the config.
    pub fn is_empty(&self) -> bool {
        self.bos_token.is_none()
            && self.eos_token.is_none()
            && self.unk_token.is_none()
            && self.pad_token.is_none()
    }
}

/// Minimal subset of `config.json` (the model's main HF config).
///
/// This intentionally supports only the layouts we currently care about in
/// the Rust frontend:
/// - pure text models that keep text metadata at the top level
/// - composite models that expose a nested `text_config`, its `llm_config`
///   alias (used by Nemotron), or a `thinker_config` whose own `text_config`
///   holds the text config (Qwen2.5-Omni, Qwen3-Omni, Qwen3-ASR, matching
///   their Python `get_text_config()` overrides)
///
/// We do not support additional entry points such as `decoder`, `generator`, or
/// `text_encoder`.
#[serde_as]
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ModelConfig {
    model_type: Option<String>,
    vocab_size: Option<u32>,
    /// Real vocabulary size when `vocab_size` is the padded embedding size
    /// (Inkling).
    unpadded_vocab_size: Option<u32>,
    eos_token_id: Option<OneOrManyTokenIds>,
    num_experts: Option<OneOrManyExpertCount>,
    moe_num_experts: Option<OneOrManyExpertCount>,
    n_routed_experts: Option<OneOrManyExpertCount>,
    num_local_experts: Option<OneOrManyExpertCount>,
    block_configs: Vec<BlockConfig>,
    /// Checkpoint dtype; `torch_dtype` before transformers 4.56. An unexpected
    /// value reads as absent rather than failing model loading.
    #[serde_as(as = "DefaultOnError")]
    dtype: Option<ModelDtype>,
    #[serde_as(as = "DefaultOnError")]
    torch_dtype: Option<ModelDtype>,
    #[serde(alias = "llm_config", alias = "thinker_config")]
    text_config: Option<Box<ModelConfig>>,
}

/// `generation_config.json`: EOS ids typed, everything else kept raw so
/// overrides can merge over it before [`SamplingDefaults`] parses the result.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(super) struct GenerationConfig {
    pub eos_token_id: Option<OneOrManyTokenIds>,
    #[serde(flatten)]
    pub sampling: Map<String, Value>,
}

/// Sampling keys of a merged generation config.
#[serde_with::skip_serializing_none]
#[derive(Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub(super) struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    #[serde(deserialize_with = "deserialize_top_k")]
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub max_new_tokens: Option<u32>,
    /// vLLM-specific, `--override-generation-config` only.
    pub default_max_new_tokens: Option<NonZeroU32>,
    pub skip_special_tokens: Option<bool>,
}

/// Deserialize a generation-config `top_k` into the text sampling model.
///
/// Null, `-1`, and `0` all disable top-k sampling; positive limits are
/// preserved.
fn deserialize_top_k<'de, D>(deserializer: D) -> std::result::Result<Option<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<i64>::deserialize(deserializer)?
        .map(normalize_top_k)
        .transpose()
        .map(Option::flatten)
        .map_err(serde::de::Error::custom)
}

/// HF generation configs allow either one EOS id or a list of EOS ids.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(super) enum OneOrManyTokenIds {
    One(u32),
    Many(Vec<u32>),
}

impl OneOrManyTokenIds {
    pub(super) fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(id) => std::slice::from_ref(id),
            Self::Many(ids) => ids.as_slice(),
        }
    }

    pub(super) fn into_set(self) -> BTreeSet<u32> {
        self.as_slice().iter().copied().collect()
    }
}

/// Hugging Face configs may expose the expert count either as one integer or
/// as a list of repeated integers.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(super) enum OneOrManyExpertCount {
    One(u32),
    Many(Vec<u32>),
}

impl OneOrManyExpertCount {
    fn first_value(&self) -> u32 {
        match self {
            Self::One(value) => *value,
            // Python currently takes the first value for list[int] expert
            // counts in remote-code configs.
            Self::Many(values) => values.first().copied().unwrap_or(0),
        }
    }
}

/// Heterogeneous block-level MoE metadata used as a fallback when no top-level
/// expert-count field is available.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(super) struct BlockConfig {
    pub block_type: String,
    pub n_routed_experts: u32,
}

impl ModelConfig {
    /// Return the config that the Rust frontend treats as the text/LLM config.
    ///
    /// This is deliberately narrower than Python/transformers: we only support
    /// the top-level config itself or the innermost of nested text configs.
    fn effective_text_config(&self) -> &Self {
        self.text_config.as_deref().map_or(self, Self::effective_text_config)
    }

    /// Return the effective Hugging Face `model_type` used by the Rust
    /// frontend.
    ///
    /// This follows the same simplified text-config selection as the rest of
    /// this type: the top-level config wins, otherwise a nested `text_config`
    /// may provide the value.
    pub fn model_type(&self) -> Option<&str> {
        self.model_type.as_deref().or_else(|| self.text_config.as_deref()?.model_type())
    }

    /// Return the checkpoint dtype, following the same text-config selection
    /// as `model_type`.
    pub fn dtype(&self) -> Option<ModelDtype> {
        (self.dtype.or(self.torch_dtype)).or_else(|| self.text_config.as_deref()?.dtype())
    }

    /// Return the effective model vocabulary size, following the same
    /// simplified text-config selection as `model_type`.
    ///
    /// `unpadded_vocab_size` wins over `vocab_size`, like Python's
    /// `get_vocab_size`: rows past it pad the embedding and are not tokens.
    pub fn vocab_size(&self) -> Result<u32> {
        if let Some(vocab_size) = self.unpadded_vocab_size.or(self.vocab_size) {
            Ok(vocab_size)
        } else if let Some(text_config) = self.text_config.as_deref() {
            text_config.vocab_size()
        } else {
            Err(Error::Tokenizer(
                "the model config does not define `vocab_size`".to_string(),
            ))
        }
    }

    /// Return the effective model-side EOS token ids, following the same
    /// simplified text-config selection as `vocab_size`.
    pub(super) fn eos_token_ids(&self) -> &[u32] {
        if let Some(eos_token_id) = self.eos_token_id.as_ref() {
            eos_token_id.as_slice()
        } else if let Some(text_config) = self.text_config.as_deref() {
            text_config.eos_token_ids()
        } else {
            &[]
        }
    }

    /// Match Python's current expert-count priority on the selected text
    /// config.
    ///
    /// The only intentional simplification here is how we pick the text config:
    /// Rust only looks at the top level or nested `text_config`s (including
    /// the `llm_config` and `thinker_config` aliases), not the broader
    /// transformers composite-config surface.
    fn num_experts_from_block_configs(&self) -> u32 {
        self.effective_text_config()
            .block_configs
            .iter()
            .filter(|block| block.block_type == "moe")
            .map(|block| block.n_routed_experts)
            .max()
            .unwrap_or(0)
    }

    pub(super) fn num_experts(&self) -> u32 {
        let config = self.effective_text_config();
        let direct = [
            config.num_experts.as_ref(),
            config.moe_num_experts.as_ref(),
            config.n_routed_experts.as_ref(),
            config.num_local_experts.as_ref(),
        ]
        .into_iter()
        .flatten()
        .map(OneOrManyExpertCount::first_value)
        .next()
        .unwrap_or(0);

        if direct > 0 {
            direct
        } else {
            self.num_experts_from_block_configs()
        }
    }

    pub(super) fn is_moe(&self) -> bool {
        self.num_experts() > 0
    }
}

/// Build the HF-shaped config the frontend reads from a Mistral-native `params.json`:
/// the fields Python's mistral config parser maps that this frontend uses.
pub(super) fn mistral_params_to_config(
    params: &Value,
    eos_token_id: Option<u32>,
) -> anyhow::Result<Value> {
    let params = params
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("params.json must be a JSON object"))?;
    let vocab_size = params
        .get("vocab_size")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow::anyhow!("params.json does not define `vocab_size`"))?;
    let mut config = Map::new();
    config.insert("model_type".to_string(), "mistral".into());
    config.insert("vocab_size".to_string(), vocab_size.into());
    if let Some(num_experts) = params.get("moe").and_then(|moe| moe.get("num_experts")) {
        config.insert("num_local_experts".to_string(), num_experts.clone());
    }
    if let Some(eos_token_id) = eos_token_id {
        config.insert("eos_token_id".to_string(), eos_token_id.into());
    }
    Ok(Value::Object(config))
}

/// The id of the `</s>` special token in a `tekken.json`, if it has one.
pub(super) fn tekken_eos_token_id(path: &Path) -> anyhow::Result<Option<u32>> {
    #[derive(Deserialize)]
    struct SpecialToken {
        rank: u32,
        token_str: String,
    }
    #[derive(Default, Deserialize)]
    #[serde(default)]
    struct Tekken {
        special_tokens: Vec<SpecialToken>,
    }
    let tekken: Tekken =
        read_checkpoint_json(path).map_err(|error| anyhow::anyhow!(error.to_report_string()))?;
    Ok(tekken
        .special_tokens
        .iter()
        .find(|token| token.token_str == "</s>")
        .map(|token| token.rank))
}

/// Load the tokenizer-side EOS metadata if a config file is present.
pub fn load_tokenizer_config(path: Option<&Path>) -> Result<HfTokenizerConfig> {
    read_json_file(path)
}

/// Load `generation_config.json`, if present.
pub(super) fn load_generation_config(path: Option<&Path>) -> Result<GenerationConfig> {
    read_json_file(path)
}

/// Parse merged generation-config JSON into its sampling defaults.
pub(super) fn parse_sampling_defaults(config: Map<String, Value>) -> Result<SamplingDefaults> {
    serde_json::from_value(Value::Object(config)).map_err(|error| {
        Error::Tokenizer(format!(
            "failed to parse generation config: {}",
            error.as_report()
        ))
    })
}

/// Load the model-side config (`config.json`) if present.
pub fn load_model_config(path: Option<&Path>) -> Result<ModelConfig> {
    read_json_file(path)
}

fn read_json_file<T>(path: Option<&Path>) -> Result<T>
where
    T: for<'de> Deserialize<'de> + Default,
{
    let Some(path) = path else {
        return Ok(T::default());
    };
    read_checkpoint_json(path).map_err(|error| Error::Tokenizer(error.to_report_string()))
}

#[cfg(test)]
mod tests {
    use super::{HfTokenizerConfig, ModelConfig, ModelDtype, SamplingDefaults};

    #[test]
    fn config_json_reads_bare_constants_as_null() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        std::fs::write(
            &path,
            r#"{"time_step_limit": [0.0, Infinity], "low": -Infinity, "nan": NaN,
                "max": {"__float__": "Infinity"}, "text": "a \"NaN\" b"}"#,
        )
        .unwrap();
        let config: serde_json::Value = super::read_json_file(Some(&path)).unwrap();
        assert_eq!(
            config,
            serde_json::json!({
                "time_step_limit": [0.0, null],
                "low": null,
                "nan": null,
                "max": {"__float__": "Infinity"},
                "text": "a \"NaN\" b",
            })
        );
    }

    #[test]
    fn tokenizer_config_reads_single_and_named_chat_templates() {
        let single: HfTokenizerConfig =
            serde_json::from_str(r#"{"chat_template":"single"}"#).unwrap();
        let named: HfTokenizerConfig = serde_json::from_str(
            r#"{"chat_template":[
                {"name":"default","template":"old default"},
                {"name":"tool_use","template":"tool use"},
                {"name":"default","template":"default"}
            ]}"#,
        )
        .unwrap();
        let without_default: HfTokenizerConfig =
            serde_json::from_str(r#"{"chat_template":[{"name":"rag","template":"rag"}]}"#).unwrap();

        let selected = [single, named, without_default].map(|config| {
            let template = config.chat_template.unwrap();
            (
                template.default_template().map(str::to_owned),
                template.tool_use_template().map(str::to_owned),
            )
        });
        assert_eq!(
            selected,
            [
                (Some("single".to_string()), None),
                (Some("default".to_string()), Some("tool use".to_string())),
                (None, None),
            ]
        );
    }

    #[test]
    fn generation_config_normalizes_vllm_top_k_values() {
        for (input, expected) in [
            (r#"{"top_k":null}"#, None),
            (r#"{"top_k":-1}"#, None),
            (r#"{"top_k":0}"#, None),
            (r#"{"top_k":20}"#, Some(20)),
        ] {
            let config: SamplingDefaults = serde_json::from_str(input).unwrap();
            assert_eq!(config.top_k, expected, "input={input}");
        }

        for input in [r#"{"top_k":-2}"#, r#"{"top_k":4294967296}"#] {
            serde_json::from_str::<SamplingDefaults>(input).unwrap_err();
        }
    }

    #[test]
    fn model_config_reads_checkpoint_dtype() {
        for (config, expected) in [
            (r#"{"dtype":"bfloat16"}"#, Some(ModelDtype::BFloat16)),
            (r#"{"torch_dtype":"float16"}"#, Some(ModelDtype::Float16)),
            // Both names, as written by some transformers versions.
            (
                r#"{"dtype":"bfloat16","torch_dtype":"bfloat16"}"#,
                Some(ModelDtype::BFloat16),
            ),
            (
                r#"{"text_config":{"torch_dtype":"float32"}}"#,
                Some(ModelDtype::Float32),
            ),
            (r#"{"torch_dtype":"float8_e4m3fn"}"#, None),
            (r#"{"torch_dtype":{"unexpected":true}}"#, None),
            ("{}", None),
        ] {
            let config: ModelConfig = serde_json::from_str(config).unwrap();
            assert_eq!(config.dtype(), expected, "{config:?}");
        }
        // An unexpected dtype does not fail the rest of the config.
        let config: ModelConfig =
            serde_json::from_str(r#"{"torch_dtype":"float8_e4m3fn","model_type":"llama"}"#)
                .unwrap();
        assert_eq!(config.model_type(), Some("llama"));
    }

    #[test]
    fn model_config_detects_moe_from_named_expert_fields() {
        let field_names = [
            "num_experts",
            "moe_num_experts",
            "n_routed_experts",
            "num_local_experts",
        ];

        for field_name in field_names {
            let config: ModelConfig =
                serde_json::from_str(&format!(r#"{{"{field_name}": 64}}"#)).unwrap();
            assert_eq!(config.num_experts(), 64, "field_name={field_name}");
            assert!(config.is_moe(), "field_name={field_name}");
        }
    }

    #[test]
    fn model_config_uses_first_value_for_list_expert_counts() {
        let config: ModelConfig = serde_json::from_str(r#"{"num_experts":[16,16]}"#).unwrap();

        assert_eq!(config.num_experts(), 16);
        assert!(config.is_moe());
    }

    #[test]
    fn model_config_falls_back_to_block_configs_maximum() {
        let config: ModelConfig = serde_json::from_str(
            r#"{
                "block_configs": [
                    {"block_type":"attention","n_routed_experts":9},
                    {"block_type":"moe","n_routed_experts":32},
                    {"block_type":"moe","n_routed_experts":64}
                ]
            }"#,
        )
        .unwrap();

        assert_eq!(config.num_experts(), 64);
        assert!(config.is_moe());
    }

    #[test]
    fn model_config_prefers_nested_text_config_like_python_hf_text_config() {
        let config: ModelConfig = serde_json::from_str(
            r#"{
                "model_type": "top_level",
                "num_experts": 64,
                "text_config": {
                    "model_type": "nested",
                    "num_local_experts": 8
                }
            }"#,
        )
        .unwrap();

        assert_eq!(config.num_experts(), 8);
        assert_eq!(config.model_type(), Some("top_level"));
        assert!(config.is_moe());
    }

    #[test]
    fn model_config_prefers_unpadded_vocab_size() {
        // Inkling-Small's `config.json`: `vocab_size` is the padded embedding size.
        let config: ModelConfig = serde_json::from_str(
            r#"{
                "text_config": {
                    "vocab_size": 201024,
                    "unpadded_vocab_size": 200058
                }
            }"#,
        )
        .unwrap();

        assert_eq!(config.vocab_size().unwrap(), 200058);
    }

    #[test]
    fn model_config_uses_nested_vocab_size_when_top_level_is_absent() {
        let config: ModelConfig = serde_json::from_str(
            r#"{
                "text_config": {
                    "vocab_size": 151936
                }
            }"#,
        )
        .unwrap();

        assert_eq!(config.vocab_size().unwrap(), 151936);
    }

    #[test]
    fn model_config_uses_llm_config_for_nemotron_composite_models() {
        let config: ModelConfig = serde_json::from_str(
            r#"{
                "model_type": "nemotron_h_omni",
                "llm_config": {
                    "model_type": "nemotron_h",
                    "vocab_size": 131072,
                    "n_routed_experts": 256,
                    "eos_token_id": 2
                }
            }"#,
        )
        .unwrap();

        assert_eq!(config.model_type(), Some("nemotron_h_omni"));
        assert_eq!(config.vocab_size().unwrap(), 131072);
        assert_eq!(config.eos_token_ids(), &[2]);
        assert_eq!(config.num_experts(), 256);
    }

    #[test]
    fn model_config_uses_thinker_text_config_for_qwen3_asr() {
        let config: ModelConfig = serde_json::from_str(
            r#"{
                "model_type": "qwen3_asr",
                "thinker_config": {
                    "model_type": "qwen3_asr_thinker",
                    "audio_config": {"model_type": "qwen3_asr_audio_encoder"},
                    "text_config": {
                        "model_type": "qwen3",
                        "vocab_size": 151936
                    }
                }
            }"#,
        )
        .unwrap();

        assert_eq!(config.model_type(), Some("qwen3_asr"));
        assert_eq!(config.vocab_size().unwrap(), 151936);
        assert!(config.eos_token_ids().is_empty());
        assert!(!config.is_moe());
    }

    #[test]
    fn model_config_uses_thinker_text_config_and_ignores_talker_for_qwen3_omni() {
        let config: ModelConfig = serde_json::from_str(
            r#"{
                "model_type": "qwen3_omni_moe",
                "talker_config": {
                    "model_type": "qwen3_omni_moe_talker",
                    "text_config": {"vocab_size": 3072, "num_experts": 128}
                },
                "thinker_config": {
                    "model_type": "qwen3_omni_moe_thinker",
                    "text_config": {
                        "model_type": "qwen3_omni_moe_text",
                        "vocab_size": 152064,
                        "num_experts": 128
                    }
                }
            }"#,
        )
        .unwrap();

        assert_eq!(config.model_type(), Some("qwen3_omni_moe"));
        assert_eq!(config.vocab_size().unwrap(), 152064);
        assert_eq!(config.num_experts(), 128);
        assert!(config.is_moe());
    }

    #[test]
    fn model_config_prefers_top_level_values_over_thinker_text_config() {
        // `--hf-overrides` patches the top level, so it must keep winning.
        let config: ModelConfig = serde_json::from_str(
            r#"{
                "vocab_size": 151936,
                "eos_token_id": 151645,
                "thinker_config": {
                    "text_config": {"vocab_size": 152064, "eos_token_id": 151643}
                }
            }"#,
        )
        .unwrap();

        assert_eq!(config.vocab_size().unwrap(), 151936);
        assert_eq!(config.eos_token_ids(), &[151645]);
    }

    #[test]
    fn model_config_reads_top_level_eos_token_ids() {
        let single: ModelConfig = serde_json::from_str(r#"{"eos_token_id":151645}"#).unwrap();
        let many: ModelConfig =
            serde_json::from_str(r#"{"eos_token_id":[128001,128008,128009]}"#).unwrap();
        let null: ModelConfig = serde_json::from_str(r#"{"eos_token_id":null}"#).unwrap();

        assert_eq!(single.eos_token_ids(), &[151645]);
        assert_eq!(many.eos_token_ids(), &[128001, 128008, 128009]);
        assert!(null.eos_token_ids().is_empty());
    }

    #[test]
    fn model_config_uses_nested_eos_token_ids_when_top_level_is_absent() {
        let config: ModelConfig = serde_json::from_str(
            r#"{
                "text_config": {
                    "eos_token_id": [59246, 59253, 59255]
                }
            }"#,
        )
        .unwrap();

        assert_eq!(config.eos_token_ids(), &[59246, 59253, 59255]);
    }

    #[test]
    fn model_config_rejects_missing_vocab_size() {
        let config: ModelConfig = serde_json::from_str(r#"{}"#).unwrap();

        let error = config.vocab_size().unwrap_err();
        assert!(error.to_string().contains("does not define `vocab_size`"));
    }

    #[test]
    fn model_config_defaults_to_non_moe_when_no_expert_metadata_exists() {
        let config: ModelConfig = serde_json::from_str(r#"{}"#).unwrap();

        assert_eq!(config.num_experts(), 0);
        assert!(!config.is_moe());
    }
}
