// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::convert::Infallible;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use serde_json::Value;
use serde_with::{DeserializeFromStr, SerializeDisplay};
use vllm_text::tokenizer::DynTokenizer;

use super::{
    DeepSeekV4ChatRenderer, DeepSeekV32ChatRenderer, DeepSeekV41ChatRenderer, DynChatRenderer,
    ErgoChatRenderer, Glm5NextChatRenderer, HarmonyChatRenderer, InklingChatRenderer,
    KimiK3ChatRenderer, MistralChatRenderer, Qwen4ChatRenderer,
};
use crate::error::{Error, Result};
use crate::registry::{ModelRegistry, Registry};

/// `--tokenizer-mode`: `auto`, `hf`, or a registered renderer name.
#[derive(Debug, Clone, PartialEq, Eq, Default, DeserializeFromStr, SerializeDisplay)]
pub enum RendererSelection {
    /// Use model-based auto-detection, falling back to [`Self::Hf`].
    #[default]
    Auto,
    /// The built-in Hugging Face chat-template renderer, which is not a
    /// registry entry.
    Hf,
    /// Force one registered renderer by name.
    Explicit(String),
}

impl RendererSelection {
    pub const AUTO_LITERAL: &str = "auto";
    pub const HF_LITERAL: &str = "hf";
}

impl FromStr for RendererSelection {
    type Err = Infallible;

    /// Renderer names are matched case-insensitively.
    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        Ok(if value.eq_ignore_ascii_case(Self::AUTO_LITERAL) {
            Self::Auto
        } else if value.eq_ignore_ascii_case(Self::HF_LITERAL) {
            Self::Hf
        } else {
            Self::Explicit(value.to_ascii_lowercase())
        })
    }
}

impl fmt::Display for RendererSelection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str(Self::AUTO_LITERAL),
            Self::Hf => f.write_str(Self::HF_LITERAL),
            Self::Explicit(name) => f.write_str(name),
        }
    }
}

impl ModelRegistry {
    /// Validate an explicit renderer name without loading the model.
    pub fn validate_renderer_selection(&self, renderer: &RendererSelection) -> Result<()> {
        self.renderers.resolve(renderer, "", "").map(|_| ())
    }
}

/// Canonical public names for registered renderers.
pub mod names {
    pub const DEEPSEEK_V32: &str = "deepseek_v32";
    pub const DEEPSEEK_V4: &str = "deepseek_v4";
    pub const DEEPSEEK_V41: &str = "deepseek_v41";
    pub const ERGO: &str = "ergo";
    pub const GLM5_NEXT: &str = "glm5_next";
    pub const HARMONY: &str = "harmony";
    pub const INKLING: &str = "inkling";
    pub const KIMI_K3: &str = "kimi_k3";
    pub const MISTRAL: &str = "mistral";
    pub const QWEN4: &str = "qwen4";
}

/// Model facts a renderer is built from. Passed by value: one renderer is
/// built per model load, so it takes ownership instead of cloning.
///
/// A registry builds each registered renderer from this with the `create`
/// function it was registered with: by convention the renderer type's
/// inherent `create(ctx) -> Result<DynChatRenderer>`.
/// [`ChatRenderer`](super::ChatRenderer) has no constructor, so
/// unregistered implementations (the tokenizerless backend, test
/// renderers) need not provide one.
pub struct RendererContext<'a> {
    /// The checkpoint's config `model_type`, empty when it has none.
    pub model_type: &'a str,
    pub tokenizer: DynTokenizer,
    pub default_chat_template_kwargs: HashMap<String, Value>,
}

/// Constructor of one registered renderer, as a registry stores it.
pub type RendererCreator =
    Arc<dyn Fn(RendererContext<'_>) -> Result<DynChatRenderer> + Send + Sync>;

/// Registry and model matcher for renderers.
pub type RendererRegistry = Registry<RendererCreator>;

impl RendererRegistry {
    /// Register `create` under `name`: a renderer type's `create` function, or
    /// a closure for a renderer built with captured configuration.
    pub fn register(
        &mut self,
        name: &str,
        create: impl Fn(RendererContext<'_>) -> Result<DynChatRenderer> + Send + Sync + 'static,
    ) -> &mut Self {
        self.insert(name, Arc::new(create))
    }

    /// The renderer `selection` names for the model, with its canonical name,
    /// or `None` for the built-in HF renderer, which an alias of `hf` also
    /// names.
    pub fn resolve(
        &self,
        selection: &RendererSelection,
        model_type: &str,
        model_id: &str,
    ) -> Result<Option<(&str, &RendererCreator)>> {
        let name = match selection {
            RendererSelection::Auto => match self.resolve_auto(Some(model_type), model_id) {
                Some(name) => name,
                None => return Ok(None),
            },
            RendererSelection::Hf => return Ok(None),
            RendererSelection::Explicit(name) => match self.canonical_name(name) {
                RendererSelection::HF_LITERAL => return Ok(None),
                name => name,
            },
        };
        match self.get_named(name) {
            Some(entry) => Ok(Some(entry)),
            None => {
                let mut available_names = vec![
                    RendererSelection::AUTO_LITERAL.to_string(),
                    RendererSelection::HF_LITERAL.to_string(),
                ];
                available_names.extend(self.list());
                Err(Error::RendererUnavailableByName {
                    name: name.to_string(),
                    available_names,
                })
            }
        }
    }
}

/// Register the built-in renderers and their `model_type` mappings.
pub(crate) fn register_builtin(registry: &mut RendererRegistry) {
    registry
        .register(names::DEEPSEEK_V32, DeepSeekV32ChatRenderer::create)
        .auto_by_model_type("deepseek_v32", names::DEEPSEEK_V32)
        .register(names::DEEPSEEK_V4, DeepSeekV4ChatRenderer::create)
        .auto_by_model_type("deepseek_v4", names::DEEPSEEK_V4)
        .register(names::DEEPSEEK_V41, DeepSeekV41ChatRenderer::create)
        .auto_by_model_type("deepseek_v41", names::DEEPSEEK_V41)
        .register(names::HARMONY, HarmonyChatRenderer::create)
        .auto_by_model_type("gpt_oss", names::HARMONY)
        .register(names::INKLING, InklingChatRenderer::create)
        .auto_by_model_type("inkling_mm_model", names::INKLING)
        .auto_by_model_type(super::inkling::INKLING2_MODEL_TYPE, names::INKLING)
        .auto_by_model_type(super::inkling::INKLING2_LOOP_MODEL_TYPE, names::INKLING)
        .register(names::KIMI_K3, KimiK3ChatRenderer::create)
        .auto_by_model_type("kimi_k3", names::KIMI_K3)
        .auto_by_model_type(super::kimi_k3::KIMI_K31_MODEL_TYPE, names::KIMI_K3)
        // GLM-5.3 shares `glm_moe_dsa` with GLM-5 through GLM-5.2, whose
        // templates differ, so only its multimodal `glm5_next` maps here.
        .register(names::GLM5_NEXT, Glm5NextChatRenderer::create)
        .auto_by_model_type(super::glm5_next::GLM5_NEXT_MODEL_TYPE, names::GLM5_NEXT)
        .auto_by_model_type(super::glm5_next::GLM_LOOP_MODEL_TYPE, names::GLM5_NEXT)
        // Explicit only (`--tokenizer-mode mistral`): HF-format Mistral checkpoints share
        // `model_type` `mistral` and keep their chat template.
        .register(names::MISTRAL, MistralChatRenderer::create)
        .register(names::QWEN4, Qwen4ChatRenderer::create)
        .auto_by_model_type("qwen4_moe", names::QWEN4)
        .register(names::ERGO, ErgoChatRenderer::create)
        .auto_by_model_type("ergo", names::ERGO)
        // Python's `hy_v4` mode renders HY4-VL with its HF renderer.
        .alias("hy_v4", RendererSelection::HF_LITERAL);
}

#[cfg(test)]
mod tests {
    use thiserror_ext::AsReport as _;

    use super::{RendererRegistry, RendererSelection, register_builtin};
    use crate::registry::test_registry;

    fn builtin() -> RendererRegistry {
        let mut registry = RendererRegistry::default();
        register_builtin(&mut registry);
        registry
    }

    fn resolved_name(registry: &RendererRegistry, selection: &str, model_type: &str) -> String {
        let selection = selection.parse().unwrap();
        match registry.resolve(&selection, model_type, "test-model").unwrap() {
            Some((name, _)) => name.to_string(),
            None => RendererSelection::HF_LITERAL.to_string(),
        }
    }

    #[test]
    fn renderer_selection_display_round_trips() {
        for selection in [
            RendererSelection::Auto,
            RendererSelection::Hf,
            RendererSelection::Explicit("test_renderer".to_string()),
        ] {
            assert_eq!(
                selection.to_string().parse::<RendererSelection>().unwrap(),
                selection
            );
        }
        assert_eq!(
            "AUTO".parse::<RendererSelection>().unwrap(),
            RendererSelection::Auto
        );
        assert_eq!(
            "HF".parse::<RendererSelection>().unwrap(),
            RendererSelection::Hf
        );
        assert_eq!(
            "Test_Renderer".parse::<RendererSelection>().unwrap(),
            RendererSelection::Explicit("test_renderer".to_string())
        );
    }

    #[test]
    fn auto_resolves_by_model_type_and_falls_back_to_hf() {
        let registry = test_registry().renderers;
        assert_eq!(
            resolved_name(&registry, "auto", "test_model_type"),
            "test_renderer"
        );
        assert_eq!(resolved_name(&registry, "auto", "other"), "hf");
        assert_eq!(resolved_name(&registry, "hf", "test_model_type"), "hf");
        assert_eq!(
            resolved_name(&registry, "test_renderer", "other"),
            "test_renderer"
        );
    }

    #[test]
    fn auto_resolves_glm5_next_from_model_type_only() {
        // GLM-5.3 shares `glm_moe_dsa` with GLM-5 through GLM-5.2, whose
        // templates differ, so it needs an explicit `glm5_next`.
        assert_eq!(resolved_name(&builtin(), "auto", "glm5_next"), "glm5_next");
        assert_eq!(resolved_name(&builtin(), "auto", "glm_moe_dsa"), "hf");
    }

    #[test]
    fn auto_resolves_looped_inkling2_to_inkling() {
        assert_eq!(
            resolved_name(&builtin(), "auto", "inkling2_loop"),
            "inkling"
        );
    }

    #[test]
    fn hy_v4_names_the_hf_renderer() {
        assert_eq!(resolved_name(&builtin(), "hy_v4", "hy_v4_vl"), "hf");
    }

    #[test]
    fn auto_resolves_ergo_from_model_type() {
        assert_eq!(resolved_name(&builtin(), "auto", "ergo"), "ergo");
    }

    #[test]
    fn renderer_selection_expected_error_message() {
        let error = test_registry()
            .validate_renderer_selection(&"unknown".parse().unwrap())
            .unwrap_err();
        expect_test::expect![
            "unknown renderer `unknown` (expected one of: auto, hf, test_renderer)"
        ]
        .assert_eq(&error.to_report_string());
    }
}
