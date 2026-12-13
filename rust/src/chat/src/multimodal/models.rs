// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Multimodal model support that lives in this repository until
//! `llm-multimodal` ships it.
//!
//! Both the specs and the model type aliases are consulted before the
//! `llm-multimodal` registry. Once `llm-multimodal` supports a model, delete
//! its entry in the same change that bumps the dependency.
//!
//! The default item limits hold vLLM's own per-model serving defaults, which
//! stay here whichever crate provides the spec.

use super::{
    MmModality, MultimodalConfigFiles, MultimodalModelContext, MultimodalRegistry, PreparedItem,
};
use crate::error::Result;
use futures::future::BoxFuture;
use llm_multimodal::{
    ImageFrame, ModelMetadata, ModelProcessorSpec, PreProcessorConfig, PromptReplacement, VideoClip,
};
use std::sync::Arc;
use vllm_engine_core_client::protocol::dtype::ModelDtype;

mod hy_v4_vl;
mod inkling2;
mod muse_spark;
mod nemotron_shortcut;
mod step3_vl;

/// Register the built-in multimodal specs, model type aliases, and default
/// item limits.
pub(crate) fn register_builtin(registry: &mut MultimodalRegistry) {
    // Specs for models that `llm-multimodal` does not have yet, one model per
    // submodule.
    registry
        .register(&nemotron_shortcut::SPEC)
        .register(&step3_vl::Step3VLVisionSpec)
        .register(&muse_spark::MuseSparkSpec)
        .register(&hy_v4_vl::Hy4VLSpec)
        .register(&inkling2::Inkling2Spec);

    registry
        // Kimi K3.1 ships K3's vision tower and preprocessing unchanged.
        .alias_model_type("kimi_k31", "kimi_k3")
        // Qwen4 MoE ships Qwen4Exp's vision tower and preprocessing unchanged.
        .alias_model_type("qwen4_moe", "qwen4_exp");

    registry.set_default_item_limit("nemotron4", MmModality::Video, 1);

    // The video limit of Python's `Qwen3VLProcessingInfo`, for the model types
    // it serves.
    for model_type in [
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
        "qwen4_moe",
    ] {
        registry.set_default_item_limit(model_type, MmModality::Video, 32);
    }
}

/// Model-owned preparation for layouts not expressible as a dense encoder batch.
pub(super) trait PreparedVisionProcessor: Send + Sync {
    fn prepare_images<'a>(
        &'a self,
        frames: Vec<Arc<ImageFrame>>,
        hashes: Vec<String>,
        context: &'a MultimodalModelContext,
        dtype: ModelDtype,
    ) -> BoxFuture<'a, Result<(Vec<PromptReplacement>, Vec<PreparedItem>)>>;

    fn prepare_video<'a>(
        &'a self,
        clip: Arc<VideoClip>,
        hash: String,
        context: &'a MultimodalModelContext,
        dtype: ModelDtype,
    ) -> BoxFuture<'a, Result<(PromptReplacement, PreparedItem)>>;

    /// Apply intrinsic model limits before either preprocessing or a cache hit.
    fn validate_video_count(&self, count: usize) -> Result<()>;
}

pub(super) trait PreparedVisionSpec: ModelProcessorSpec {
    fn resolve_config(
        &self,
        context: &mut MultimodalModelContext,
        files: MultimodalConfigFiles<'_>,
    ) -> Result<()>;

    fn processor(
        &self,
        config: &serde_json::Value,
        preprocessor: &PreProcessorConfig,
    ) -> Result<Arc<dyn PreparedVisionProcessor>>;
}

static PREPARED_VISION_SPECS: &[&dyn PreparedVisionSpec] = &[&nemotron_shortcut::SPEC];

pub(super) fn prepared_vision_spec(
    metadata: &ModelMetadata<'_>,
) -> Option<&'static dyn PreparedVisionSpec> {
    PREPARED_VISION_SPECS.iter().copied().find(|spec| spec.matches(metadata))
}

/// Ported from `llm-multimodal`'s `registry::test_helpers`, which is
/// `pub(super)` there and cannot be imported.
#[cfg(test)]
pub(crate) mod test_helpers {
    use std::collections::HashMap;

    use llm_multimodal::registry::Tokenizer;
    use llm_multimodal::{ImageSize, ModelMetadata, ModelProcessorSpec, PreprocessedEncoderInputs};

    use super::super::MultimodalRegistry;

    /// The registry with the built-in multimodal entries.
    pub fn builtin() -> MultimodalRegistry {
        let mut registry = MultimodalRegistry::default();
        super::register_builtin(&mut registry);
        registry
    }

    /// Resolve the spec for `metadata` through the built-in registry.
    pub fn lookup_spec(metadata: &ModelMetadata<'_>) -> Option<&'static dyn ModelProcessorSpec> {
        builtin().lookup_spec(metadata)
    }

    pub struct TestTokenizer {
        vocab: HashMap<String, u32>,
    }

    impl TestTokenizer {
        pub fn new(pairs: &[(&str, u32)]) -> Self {
            let vocab = pairs.iter().map(|(token, id)| ((*token).to_string(), *id)).collect();
            Self { vocab }
        }
    }

    impl Tokenizer for TestTokenizer {
        fn token_to_id(&self, token: &str) -> Option<u32> {
            self.vocab.get(token).copied()
        }

        fn id_to_token(&self, id: u32) -> Option<String> {
            self.vocab.iter().find(|&(_, &v)| v == id).map(|(k, _)| k.clone())
        }

        fn encode_text(&self, _text: &str) -> Option<Vec<u32>> {
            Some(Vec::new())
        }
    }

    pub fn test_preprocessed_with_tokens(
        item_sizes: &[ImageSize],
        feature_token_counts: &[usize],
    ) -> PreprocessedEncoderInputs {
        let sizes: Vec<(u32, u32)> = item_sizes.iter().map(|s| (s.height, s.width)).collect();
        PreprocessedEncoderInputs {
            encoder_input: ndarray::ArrayD::zeros(vec![1, 3, 336, 336]).into(),
            feature_token_counts: feature_token_counts.to_vec(),
            item_sizes: sizes,
            model_specific: HashMap::new(),
        }
    }
}
