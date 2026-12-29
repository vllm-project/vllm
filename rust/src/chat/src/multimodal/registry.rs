// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use llm_multimodal::registry::{ModelRegistryError, RegistryResult};
use llm_multimodal::{
    EncoderInputFormat, ModelMetadata, ModelProcessorSpec, ModelRegistry, TokenId,
};

use super::MmModality;
use super::chunk::ChunkSpec;

/// Checkpoint lookups the model specs make, as `llm-multimodal` makes them
/// for its own specs.
#[easy_ext::ext(ModelMetadataExt)]
pub(crate) impl ModelMetadata<'_> {
    fn token_id(&self, token: &str) -> RegistryResult<TokenId> {
        self.tokenizer.token_to_id(token).map(|id| id as TokenId).ok_or_else(|| {
            ModelRegistryError::TokenNotFound {
                token: token.to_string(),
            }
        })
    }

    /// `text` encoded on its own, failing rather than splicing nothing.
    fn encode_plain(&self, spec: &'static str, text: &str) -> RegistryResult<Vec<TokenId>> {
        let ids = self.tokenizer.encode_text(text).ok_or_else(|| {
            ModelRegistryError::TextEncodingFailed {
                spec,
                text: text.to_string(),
            }
        })?;
        Ok(ids.into_iter().map(|id| id as TokenId).collect())
    }

    fn config_u32(&self, path: &[&str]) -> Option<u32> {
        let value = path.iter().try_fold(self.config, |value, key| value.get(*key))?;
        value.as_u64().map(|v| v as u32)
    }

    fn config_model_type(&self) -> Option<&str> {
        self.config.get("model_type")?.as_str()
    }
}

/// Model-specific multimodal facts: processor specs consulted before the
/// `llm-multimodal` registry, model type aliases, and default item limits.
#[derive(Clone, Default)]
pub struct MultimodalRegistry {
    /// Consulted before the `llm-multimodal` registry, first match in
    /// registration order.
    specs: Vec<&'static dyn ModelProcessorSpec>,
    /// Config `model_type` → the `model_type` whose spec it reuses.
    model_type_aliases: HashMap<String, String>,
    /// Per-prompt item cap for a modality `--limit-mm-per-prompt` gives no
    /// count, by checkpoint `model_type`.
    default_item_limits: HashMap<String, HashMap<MmModality, usize>>,
    /// Encoder chunking layout by checkpoint `model_type` and modality.
    chunk_specs: HashMap<String, HashMap<MmModality, ChunkSpec>>,
    /// Video metadata the model reads under another key than the processor
    /// writes, by checkpoint `model_type`: processor key → model key.
    renamed_video_metadata: HashMap<String, HashMap<String, String>>,
    /// Config fields of the `(start, end)` tokens a video replacement takes the
    /// place of together with the placeholder, by checkpoint `model_type`.
    video_wrappers: HashMap<String, (String, String)>,
    /// Checkpoint `model_type`s whose images are preprocessed one by one.
    separate_images: HashSet<String>,
    /// Checkpoint `model_type`s whose prompts are split at the images before
    /// they are tokenized.
    split_prompts: HashSet<String>,
}

impl MultimodalRegistry {
    /// Add a spec, consulted after every spec registered earlier and before
    /// the `llm-multimodal` registry. A spec built at runtime is leaked once at
    /// startup with `Box::leak`.
    pub fn register(&mut self, spec: &'static dyn ModelProcessorSpec) -> &mut Self {
        self.specs.push(spec);
        self
    }

    /// Look up the spec of a checkpoint whose config `model_type` is
    /// `model_type` as if it were `target`, for a model that reuses another
    /// family's spec unchanged. The spec still sees this model's own metadata.
    pub fn alias_model_type(&mut self, model_type: &str, target: &str) -> &mut Self {
        self.model_type_aliases.insert(model_type.to_string(), target.to_string());
        self
    }

    /// Cap `modality` at `limit` items per prompt for a checkpoint whose
    /// config `model_type` is `model_type`, when `--limit-mm-per-prompt` gives
    /// it no count, as Python's `BaseProcessingInfo.default_mm_limits` does.
    /// Keyed by `model_type` rather than the resolved spec, which may also
    /// match a model by its path.
    pub fn set_default_item_limit(
        &mut self,
        model_type: &str,
        modality: MmModality,
        limit: usize,
    ) -> &mut Self {
        (self.default_item_limits.entry(model_type.to_string()).or_default())
            .insert(modality, limit);
        self
    }

    /// Register how a model's preprocessed `modality` item splits into chunks
    /// under `--mm-encoder-max-input-size`.
    pub(crate) fn set_chunk_spec(
        &mut self,
        model_type: &str,
        modality: MmModality,
        spec: ChunkSpec,
    ) -> &mut Self {
        (self.chunk_specs.entry(model_type.to_string()).or_default()).insert(modality, spec);
        self
    }

    /// Send the video metadata the processor writes as `key` under `model_key`,
    /// kept on the CPU, to a checkpoint whose config `model_type` is
    /// `model_type`.
    pub fn rename_video_metadata(
        &mut self,
        model_type: &str,
        key: &str,
        model_key: &str,
    ) -> &mut Self {
        (self.renamed_video_metadata.entry(model_type.to_string()).or_default())
            .insert(key.to_string(), model_key.to_string());
        self
    }

    /// For a checkpoint whose config `model_type` is `model_type`, replace a
    /// video placeholder together with the tokens the config fields `start` and
    /// `end` name where they surround it, and alone elsewhere.
    pub fn replace_video_wrapper(&mut self, model_type: &str, start: &str, end: &str) -> &mut Self {
        self.video_wrappers
            .insert(model_type.to_string(), (start.to_string(), end.to_string()));
        self
    }

    /// Preprocess the images of a request one by one for a checkpoint whose
    /// config `model_type` is `model_type`: its processor pads a batch to the
    /// largest image, and the model takes each image at its own size.
    pub fn preprocess_images_separately(&mut self, model_type: &str) -> &mut Self {
        self.separate_images.insert(model_type.to_string());
        self
    }

    /// Tokenize the text before, between and after the images as separate
    /// prompts, each with its own special tokens, for a checkpoint whose config
    /// `model_type` is `model_type`.
    pub fn split_prompt_at_images(&mut self, model_type: &str) -> &mut Self {
        self.split_prompts.insert(model_type.to_string());
        self
    }

    /// Resolve the model processor spec for one loaded model: a registered
    /// spec first, then the `llm-multimodal` registry, through a model type
    /// alias if any.
    pub(crate) fn lookup_spec(
        &self,
        metadata: &ModelMetadata<'_>,
    ) -> Option<&'static dyn ModelProcessorSpec> {
        let target = metadata
            .config_model_type()
            .and_then(|model_type| self.model_type_aliases.get(model_type));
        let Some(target) = target else {
            return self.lookup_spec_unaliased(metadata);
        };
        let mut config = metadata.config.clone();
        config["model_type"] = target.as_str().into();
        self.lookup_spec_unaliased(&ModelMetadata {
            config: &config,
            ..*metadata
        })
    }

    /// The first registered spec matching `metadata`, else the
    /// `llm-multimodal` registry's.
    fn lookup_spec_unaliased(
        &self,
        metadata: &ModelMetadata<'_>,
    ) -> Option<&'static dyn ModelProcessorSpec> {
        static LLM_MULTIMODAL_REGISTRY: LazyLock<ModelRegistry> =
            LazyLock::new(|| ModelRegistry::for_format(EncoderInputFormat::Reference));

        self.specs
            .iter()
            .copied()
            .find(|spec| spec.matches(metadata))
            .or_else(|| LLM_MULTIMODAL_REGISTRY.lookup(metadata))
    }

    /// The default item cap per prompt for `modality` of a loaded model, if
    /// its architecture has one.
    pub(crate) fn default_item_limit(
        &self,
        metadata: &ModelMetadata<'_>,
        modality: MmModality,
    ) -> Option<usize> {
        let model_type = metadata.config_model_type()?;
        self.default_item_limits.get(model_type)?.get(&modality).copied()
    }

    /// Encoder chunking layout for `modality` of a loaded model, if supported.
    pub(crate) fn chunk_spec(
        &self,
        metadata: &ModelMetadata<'_>,
        modality: MmModality,
    ) -> Option<ChunkSpec> {
        let model_type = metadata.config_model_type()?;
        self.chunk_specs.get(model_type)?.get(&modality).copied()
    }

    /// The model keys of the video metadata a loaded model reads under another
    /// name, by processor key.
    pub(crate) fn renamed_video_metadata(
        &self,
        metadata: &ModelMetadata<'_>,
    ) -> HashMap<String, String> {
        metadata
            .config_model_type()
            .and_then(|model_type| self.renamed_video_metadata.get(model_type))
            .cloned()
            .unwrap_or_default()
    }

    /// The `(start, end)` tokens a loaded model's video replacement takes the
    /// place of together with the placeholder, if any.
    pub(crate) fn video_wrapper(&self, metadata: &ModelMetadata<'_>) -> Option<(u32, u32)> {
        let (start, end) = self.video_wrappers.get(metadata.config_model_type()?)?;
        Some((
            metadata.config_u32(&[start.as_str()])?,
            metadata.config_u32(&[end.as_str()])?,
        ))
    }

    /// Whether a loaded model's images are preprocessed one by one.
    pub(crate) fn preprocesses_images_separately(&self, metadata: &ModelMetadata<'_>) -> bool {
        metadata
            .config_model_type()
            .is_some_and(|model_type| self.separate_images.contains(model_type))
    }

    /// Whether a loaded model's prompts are split at the images before they are
    /// tokenized.
    pub(crate) fn splits_prompt_at_images(&self, metadata: &ModelMetadata<'_>) -> bool {
        metadata
            .config_model_type()
            .is_some_and(|model_type| self.split_prompts.contains(model_type))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use llm_multimodal::registry::RegistryResult;
    use llm_multimodal::{
        Modality, ModelMetadata, ModelProcessorSpec, PreprocessedEncoderInputs, PromptReplacement,
        TokenId,
    };
    use serde_json::json;

    use super::{ModelMetadataExt, MultimodalRegistry};
    use crate::multimodal::MmModality;
    use crate::multimodal::models::test_helpers::TestTokenizer;

    /// A spec that matches one config `model_type` and serves nothing.
    struct TestSpec {
        name: &'static str,
        model_type: &'static str,
    }

    impl ModelProcessorSpec for TestSpec {
        fn name(&self) -> &'static str {
            self.name
        }

        fn matches(&self, metadata: &ModelMetadata) -> bool {
            metadata.config_model_type() == Some(self.model_type)
        }

        fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
            unimplemented!()
        }

        fn placeholder_token_id(&self, _metadata: &ModelMetadata) -> RegistryResult<TokenId> {
            unimplemented!()
        }

        fn modality_limits(
            &self,
            _metadata: &ModelMetadata,
        ) -> RegistryResult<HashMap<Modality, usize>> {
            unimplemented!()
        }

        fn prompt_replacements(
            &self,
            _metadata: &ModelMetadata,
            _preprocessed: &PreprocessedEncoderInputs,
        ) -> RegistryResult<Vec<PromptReplacement>> {
            unimplemented!()
        }
    }

    fn metadata_of<'a>(
        tokenizer: &'a TestTokenizer,
        config: &'a serde_json::Value,
    ) -> ModelMetadata<'a> {
        ModelMetadata {
            model_id: "org/test-model",
            tokenizer,
            config,
        }
    }

    fn spec_name(registry: &MultimodalRegistry, model_type: &str) -> Option<&'static str> {
        let tokenizer = TestTokenizer::new(&[]);
        let config = json!({"model_type": model_type});
        (registry.lookup_spec(&metadata_of(&tokenizer, &config))).map(|spec| spec.name())
    }

    #[test]
    fn lookup_prefers_first_registered_spec_then_llm_multimodal() {
        let mut registry = MultimodalRegistry::default();
        registry.alias_model_type("test_alias", "qwen3_vl");
        assert_eq!(spec_name(&registry, "qwen3_vl"), Some("qwen3_vl"));
        assert_eq!(spec_name(&registry, "test_alias"), Some("qwen3_vl"));
        assert_eq!(spec_name(&registry, "test_unknown"), None);

        registry
            .register(&TestSpec {
                name: "first",
                model_type: "qwen3_vl",
            })
            .register(&TestSpec {
                name: "second",
                model_type: "qwen3_vl",
            });
        assert_eq!(spec_name(&registry, "qwen3_vl"), Some("first"));
        assert_eq!(spec_name(&registry, "test_alias"), Some("first"));
    }

    #[test]
    fn default_item_limit_is_keyed_by_model_type_and_modality() {
        let mut registry = MultimodalRegistry::default();
        registry.set_default_item_limit("test_model_type", MmModality::Video, 7);

        let tokenizer = TestTokenizer::new(&[]);
        let limit = |model_type: &str, modality| {
            let config = json!({"model_type": model_type});
            registry.default_item_limit(&metadata_of(&tokenizer, &config), modality)
        };
        assert_eq!(limit("test_model_type", MmModality::Video), Some(7));
        assert_eq!(limit("test_model_type", MmModality::Image), None);
        assert_eq!(limit("other_model_type", MmModality::Video), None);
    }
}
