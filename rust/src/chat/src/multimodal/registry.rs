// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use llm_multimodal::{EncoderInputFormat, ModelMetadata, ModelProcessorSpec, ModelRegistry};

use super::MmModality;
use super::providers::{MultimodalProviderFactory, ProviderSelection};

/// Model-specific multimodal facts: processor specs consulted before the
/// `llm-multimodal` registry, model type aliases, default item limits, and
/// the processor providers `--mm-processor-provider` selects from.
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
    /// Processor providers other than the built-in SMG one, by name.
    providers: HashMap<String, Arc<dyn MultimodalProviderFactory>>,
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

    /// Make the processor provider `factory` selectable as `name`. A later
    /// registration under the same name replaces it.
    pub fn register_provider(
        &mut self,
        name: &str,
        factory: Arc<dyn MultimodalProviderFactory>,
    ) -> &mut Self {
        assert_ne!(
            name,
            ProviderSelection::SMG,
            "`smg` is the built-in provider"
        );
        self.providers.insert(name.to_string(), factory);
        self
    }

    /// The factory registered as `name`.
    pub(crate) fn provider(&self, name: &str) -> Option<&Arc<dyn MultimodalProviderFactory>> {
        self.providers.get(name)
    }

    /// Every selectable provider name, sorted, the built-in one included.
    pub(crate) fn provider_names(&self) -> Vec<&str> {
        let mut names: Vec<_> = (self.providers.keys().map(String::as_str))
            .chain([ProviderSelection::SMG])
            .collect();
        names.sort_unstable();
        names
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

    use super::MultimodalRegistry;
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
