// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use llm_multimodal::registry::{ModelRegistryError, RegistryResult};
use llm_multimodal::{
    EncoderInputFormat, ModelMetadata, ModelProcessorSpec, ModelRegistry, TokenId,
};

use super::video_pruning::VideoPruningPolicy;
use super::{MmModality, VideoPruningMethod};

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

/// What the Rust frontend does differently for one checkpoint `model_type`,
/// beyond what its processor spec says.
#[derive(Clone, Default)]
pub struct MultimodalOverrides {
    /// Per-prompt item cap for a modality `--limit-mm-per-prompt` gives no
    /// count, as Python's `BaseProcessingInfo.default_mm_limits`.
    pub default_item_limits: HashMap<MmModality, usize>,
    /// Video metadata the model reads under another key than the processor
    /// writes, kept on the CPU: processor key → model key.
    pub renamed_video_metadata: HashMap<String, String>,
    /// Config fields of the `(start, end)` tokens a video replacement takes the
    /// place of together with the placeholder, where they surround it.
    pub video_wrapper: Option<(&'static str, &'static str)>,
    /// Preprocess the images of a request one by one: the processor pads a batch
    /// to the largest image, and the model takes each image at its own size.
    pub separate_images: bool,
    /// Tokenize the text before, between and after the images as separate
    /// prompts, each with its own special tokens.
    pub split_prompt_at_images: bool,
}

impl MultimodalOverrides {
    /// The IDs of the `video_wrapper` tokens, if a loaded model has them.
    pub(crate) fn video_wrapper(&self, metadata: &ModelMetadata<'_>) -> Option<(u32, u32)> {
        let (start, end) = self.video_wrapper?;
        Some((metadata.config_u32(&[start])?, metadata.config_u32(&[end])?))
    }
}

/// Model-specific multimodal facts: processor specs consulted before the
/// `llm-multimodal` registry, model type aliases, and per-model overrides.
#[derive(Clone, Default)]
pub struct MultimodalRegistry {
    /// Consulted before the `llm-multimodal` registry, first match in
    /// registration order.
    specs: Vec<&'static dyn ModelProcessorSpec>,
    /// Config `model_type` → the `model_type` whose spec it reuses.
    model_type_aliases: HashMap<String, String>,
    /// By checkpoint `model_type` rather than the resolved spec, which may also
    /// match a model by its path.
    overrides: HashMap<String, MultimodalOverrides>,
    /// Names of the specs whose image placeholders expand by image size alone.
    pub(super) image_expansion_by_size: HashSet<&'static str>,
    /// Prompt reservation rules by resolved processor spec name and method.
    video_pruning: HashMap<(&'static str, VideoPruningMethod), VideoPruningPolicy>,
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

    /// The overrides of the checkpoints whose config `model_type` is
    /// `model_type`, to fill in.
    pub fn overrides_mut(&mut self, model_type: &str) -> &mut MultimodalOverrides {
        self.overrides.entry(model_type.to_string()).or_default()
    }

    /// Declare that the spec named `spec_name` expands an image's placeholder
    /// by the image's size alone: its replacements read nothing of a
    /// preprocessed batch but `feature_token_counts` and `item_sizes`, and its
    /// processor's token count does not depend on the request's token budget.
    /// A frontend that leaves preprocessing to a remote worker serves the
    /// images of only these specs.
    pub fn expand_images_by_size(&mut self, spec_name: &'static str) -> &mut Self {
        self.image_expansion_by_size.insert(spec_name);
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

    /// The overrides of a loaded model.
    pub(crate) fn overrides(&self, metadata: &ModelMetadata<'_>) -> MultimodalOverrides {
        metadata
            .config_model_type()
            .and_then(|model_type| self.overrides.get(model_type))
            .cloned()
            .unwrap_or_default()
    }

    pub(super) fn register_video_pruning(
        &mut self,
        spec: &'static str,
        method: VideoPruningMethod,
        policy: VideoPruningPolicy,
    ) {
        self.video_pruning.insert((spec, method), policy);
    }

    pub(super) fn video_pruning_policy(
        &self,
        spec: &'static str,
        method: VideoPruningMethod,
    ) -> Option<VideoPruningPolicy> {
        self.video_pruning.get(&(spec, method)).copied()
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
    fn overrides_are_keyed_by_model_type() {
        let mut registry = MultimodalRegistry::default();
        registry
            .overrides_mut("test_model_type")
            .default_item_limits
            .insert(MmModality::Video, 7);

        let tokenizer = TestTokenizer::new(&[]);
        let limit = |model_type: &str, modality| {
            let config = json!({"model_type": model_type});
            let overrides = registry.overrides(&metadata_of(&tokenizer, &config));
            overrides.default_item_limits.get(&modality).copied()
        };
        assert_eq!(limit("test_model_type", MmModality::Video), Some(7));
        assert_eq!(limit("test_model_type", MmModality::Image), None);
        assert_eq!(limit("other_model_type", MmModality::Video), None);
    }
}
