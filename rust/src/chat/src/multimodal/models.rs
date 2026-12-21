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

use llm_multimodal::VideoClip;

use super::{MmModality, MultimodalRegistry, VisionModalitySupport};

mod hy_v4_vl;
mod inkling2;
mod muse_spark;
mod step3_vl;

/// GLM-5.3 Flash rounds the number of pairs to nearest-even when resizing,
/// but encodes a full final pair by repeating the last frame. Only expose
/// that repeat to resize if the extra group would exceed the pixel cap.
pub(super) fn needs_video_padding(support: &VisionModalitySupport, clip: &VideoClip) -> bool {
    let config = &support.config;
    if support.spec.raw.name() != "glm53_flash"
        || !config.should_resize()
        || config.temporal_patch_size.unwrap_or(2) != 2
    {
        return false;
    }
    let (count, width, height) = if let Some(rgb) = clip.rgb_video() {
        let Some(first) = rgb.frames.first() else {
            return false;
        };
        (rgb.frames.len(), first.width, first.height)
    } else {
        let Some(first) = clip.frames.first() else {
            return false;
        };
        (clip.frames.len(), first.width(), first.height())
    };
    if count <= 1 || count % 4 != 1 || width == 0 || height == 0 {
        return false;
    }

    // Match the processor's spatial alignment and video-specific token limits.
    // An image config used as fallback has an unrelated max_image_tokens.
    let extra = |key| config.extra_usize(key).ok().flatten();
    let factor = config.get_patch_size(14)
        * config.merge_size.unwrap_or(2)
        * extra("patch_expand_factor").unwrap_or(1);
    let pixels_per_token = 2 * factor * factor;
    let max_tokens = config
        .max_pixels
        .map(|pixels| pixels / pixels_per_token)
        .or_else(|| extra("max_video_tokens"))
        .or_else(|| {
            if config.extra.contains_key("video_processor_type") {
                extra("max_image_tokens")
            } else {
                None
            }
        })
        .unwrap_or(240_000);
    let min_pixels = config
        .min_pixels
        .unwrap_or_else(|| extra("min_video_tokens").unwrap_or(16) * pixels_per_token);
    let (w, h) = (width as usize, height as usize);
    let grid = |w: usize, h: usize| w.div_ceil(factor).saturating_mul(h.div_ceil(factor));
    let mut patches = grid(w, h);
    // A small clip may be upscaled to the lower bound before the upper
    // bound is applied. Padding it unconditionally changes that upscale.
    if patches.saturating_mul(count / 2) < min_pixels.div_ceil(pixels_per_token) {
        let scale = (min_pixels as f64 / (count as f64 * width as f64 * height as f64)).sqrt();
        patches = grid(
            (width as f64 * scale).ceil() as usize,
            (height as f64 * scale).ceil() as usize,
        );
    }
    let rounded_limit = max_tokens / (count / 2);
    let padded_limit = max_tokens / count.div_ceil(2);
    // Even the minimum one-patch grid won't fit. Let the processor
    // reject the clip using its actual group count.
    if padded_limit == 0 {
        return true;
    }
    if patches <= rounded_limit {
        return patches > padded_limit;
    }

    // Resize will downscale. Its aligned grids are discrete, so the largest
    // grid fitting the rounded budget can already fit the padded one too.
    // Search for any attainable grid between the two limits, without
    // resampling the pixels twice.
    let (mut low, mut high) = (1, h);
    while low <= high {
        let mid = low + (high - low) / 2;
        let candidate = grid(((w as u64 * mid as u64 / h as u64) as usize).max(1), mid);
        if candidate > rounded_limit {
            high = mid - 1;
        } else if candidate <= padded_limit {
            low = mid + 1;
        } else {
            return true;
        }
    }
    false
}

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
        // Qwen4 MoE ships Qwen4Exp's vision tower and preprocessing unchanged.
        .alias_model_type("qwen4_moe", "qwen4_exp")
        // Qwen2.5-VL ships Qwen2-VL's preprocessing unchanged; the vision
        // differences are model-side.
        .alias_model_type("qwen2_5_vl", "qwen2_vl");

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
