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

use llm_multimodal::PreProcessorConfig;

use super::chunk::ChunkSpec;
use super::{MmModality, MultimodalOverrides, MultimodalRegistry};

mod hy_v4_vl;
mod inkling2;
mod muse_spark;
mod step3_vl;

/// Register the built-in multimodal specs, model type aliases, and default
/// item limits.
pub(crate) fn register_builtin(registry: &mut MultimodalRegistry) {
    // Specs for models that `llm-multimodal` does not have yet, one model per
    // submodule.
    registry
        .register(&step3_vl::Step3VLVisionSpec)
        .register(&muse_spark::MuseSparkSpec)
        .register(&hy_v4_vl::Hy4VLSpec)
        .register(&inkling2::Inkling2Spec);

    registry
        // Kimi K3.1 ships K3's vision tower and preprocessing unchanged.
        .alias_model_type("kimi_k31", "kimi_k3")
        // GLM-5.4 ships GLM-5.3-Flash's processor and media tokens unchanged.
        .alias_model_type("glm_loop", "glm5_next")
        // Qwen4 MoE ships Qwen4Exp's vision tower and preprocessing unchanged.
        .alias_model_type("qwen4_moe", "qwen4_exp")
        // Qwen2.5-VL ships Qwen2-VL's preprocessing unchanged; the vision
        // differences are model-side.
        .alias_model_type("qwen2_5_vl", "qwen2_vl");

    // The video limit of Python's `Qwen3VLProcessingInfo`, for the model types
    // it serves. Their HF processor gives every frame its own markers and, from
    // Transformers 5.25, drops the pair the chat template writes around the video.
    for model_type in [
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
        "qwen4_moe",
    ] {
        *registry.overrides_mut(model_type) = MultimodalOverrides {
            default_item_limits: [(MmModality::Video, 32)].into(),
            video_wrapper: Some(("vision_start_token_id", "vision_end_token_id")),
            ..Default::default()
        };
    }

    for model_type in ["glm53_flash", "glm5_next", "glm_loop"] {
        registry.overrides_mut(model_type).chunk_specs.insert(
            MmModality::Video,
            ChunkSpec {
                grid_key: "video_grid_thw",
                sliced_keys: &[],
            },
        );
    }

    // The seconds each temporal grid of the clip spans, which scale Qwen2.5-VL's
    // temporal M-RoPE positions. Qwen2-VL, EXAONE 4.5 and Qwen-Omni read the key
    // too but keep their default: Python sends them none, or that value.
    registry.overrides_mut("qwen2_5_vl").renamed_video_metadata =
        [("video_second_per_grid".into(), "second_per_grid_ts".into())].into();

    // A Pixtral tower counts an image's tokens from the size of its tensor. LLaVA
    // has one in some checkpoints; the others resize every image to one size.
    registry.overrides_mut("mistral3").separate_images = true;
    registry.overrides_mut("llava").separate_images = true;

    // Checked against full preprocessing by
    // `images_expanded_by_size_match_full_preprocessing`.
    for spec_name in [
        "deepseek_v41",
        "gemma4",
        "glm53_flash",
        "hy_v4_vl",
        "inkling",
        "inkling2",
        "kimi_k25",
        "kimi_k3",
        "llava",
        "llava_next",
        "minimax_m3",
        "muse_spark",
        "phi3_v",
        "qwen3_omni",
        "qwen3_vl",
        "qwen_vl",
    ] {
        registry.expand_images_by_size(spec_name);
    }

    // Phi-3-V's HF processor tokenizes each piece of text around the images on
    // its own, so each starts with a BOS token.
    registry.overrides_mut("phi3_v").split_prompt_at_images = true;
}

/// OpenAI CLIP normalization stats, the default of HF image processors.
pub(crate) const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
pub(crate) const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Processor config values with the defaults `llm-multimodal` reads them
/// with for its own processors.
#[easy_ext::ext(PreProcessorConfigExt)]
impl PreProcessorConfig {
    fn get_patch_size(&self, default: usize) -> usize {
        self.patch_size.as_ref().and_then(|p| p.height).map_or(default, |h| h as usize)
    }

    fn get_image_mean(&self) -> [f64; 3] {
        rgb_stats(&self.image_mean).unwrap_or(CLIP_MEAN)
    }

    fn get_image_std(&self) -> [f64; 3] {
        rgb_stats(&self.image_std).unwrap_or(CLIP_STD)
    }

    fn get_rescale_factor(&self) -> f64 {
        self.rescale_factor.unwrap_or(1.0 / 255.0)
    }
}

fn rgb_stats(values: &Option<Vec<f64>>) -> Option<[f64; 3]> {
    match values.as_deref()? {
        [r, g, b, ..] => Some([*r, *g, *b]),
        _ => None,
    }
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
