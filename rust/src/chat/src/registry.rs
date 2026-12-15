// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Registries of the model-specific implementations the frontend selects at
//! model load.

use std::collections::HashMap;

use crate::multimodal::{self, MultimodalRegistry};
use crate::parser::reasoning::{self, ReasoningParserRegistry};
use crate::parser::tool::{self, ToolParserRegistry};
use crate::parser::unified::{self, UnifiedParserRegistry};
use crate::renderer::{self, RendererRegistry};

/// Named implementations of one kind and the identity keys `auto` resolves
/// through.
#[derive(Clone)]
pub struct Registry<C> {
    creators: HashMap<String, C>,
    /// Alternative names, mapped to the registered name they stand for.
    aliases: HashMap<String, String>,
    /// Config `model_type` → name, exact; consulted before `model_ids`.
    model_types: HashMap<String, String>,
    /// Case-insensitive model-ID substring → name, first match in registration
    /// order.
    model_ids: Vec<(String, String)>,
}

impl<C> Default for Registry<C> {
    fn default() -> Self {
        Self {
            creators: HashMap::new(),
            aliases: HashMap::new(),
            model_types: HashMap::new(),
            model_ids: Vec::new(),
        }
    }
}

impl<C> Registry<C> {
    /// Add a creator under an exact name. Each kind wraps this in its typed
    /// `register`.
    pub(crate) fn insert(&mut self, name: &str, creator: C) -> &mut Self {
        self.creators.insert(name.to_string(), creator);
        self
    }

    /// Treat `alias` as another name for the implementation registered as
    /// `name`.
    pub fn alias(&mut self, alias: &str, name: &str) -> &mut Self {
        self.aliases.insert(alias.to_string(), name.to_string());
        self
    }

    /// Resolve `auto` to `name` for a model whose config `model_type` is
    /// exactly `model_type`.
    pub fn auto_by_model_type(&mut self, model_type: &str, name: &str) -> &mut Self {
        self.model_types.insert(model_type.to_string(), name.to_string());
        self
    }

    /// Resolve `auto` to `name` for a model whose ID contains `substring`,
    /// case-insensitively. The first registered match wins.
    pub fn auto_by_model_id(&mut self, substring: &str, name: &str) -> &mut Self {
        self.model_ids.push((substring.to_lowercase(), name.to_string()));
        self
    }

    /// The name `auto` resolves to: the `model_type` mapping if any, otherwise
    /// the first model-ID substring match.
    pub fn resolve_auto(&self, model_type: Option<&str>, model_id: &str) -> Option<&str> {
        if let Some(name) = model_type.and_then(|model_type| self.model_types.get(model_type)) {
            return Some(name);
        }
        let model_lower = model_id.to_lowercase();
        self.model_ids
            .iter()
            .find(|(substring, _)| model_lower.contains(substring))
            .map(|(_, name)| name.as_str())
    }

    /// Return the registered name `name` stands for: the target of an alias,
    /// otherwise `name` itself.
    pub fn canonical_name<'a>(&'a self, name: &'a str) -> &'a str {
        self.aliases.get(name).map_or(name, String::as_str)
    }

    /// Return true if `name` or the name it aliases is registered.
    pub fn contains(&self, name: &str) -> bool {
        self.creators.contains_key(self.canonical_name(name))
    }

    /// Return all registered names and aliases, sorted for stable display.
    pub fn list(&self) -> Vec<String> {
        let mut names: Vec<_> = self.creators.keys().chain(self.aliases.keys()).cloned().collect();
        names.sort_unstable();
        names
    }

    /// Get the creator registered as `name` or the name it aliases.
    pub fn get(&self, name: &str) -> Option<&C> {
        self.creators.get(self.canonical_name(name))
    }

    /// Like [`Self::get`], also returning the registered name.
    pub fn get_named(&self, name: &str) -> Option<(&str, &C)> {
        self.creators
            .get_key_value(self.canonical_name(name))
            .map(|(name, creator)| (name.as_str(), creator))
    }
}

/// Everything model-specific the frontend consults while loading a model.
///
/// No `Default`: an empty registry is a deliberate choice ([`Self::new`]), not
/// a fallback a caller gets by omission.
#[derive(Clone)]
pub struct ModelRegistry {
    /// Renderers other than the built-in HF renderer, which serves every model
    /// no renderer is selected for.
    pub renderers: RendererRegistry,
    pub tool_parsers: ToolParserRegistry,
    pub reasoning_parsers: ReasoningParserRegistry,
    pub unified_parsers: UnifiedParserRegistry,
    pub multimodal: MultimodalRegistry,
}

impl ModelRegistry {
    /// The generic frontend with no model families: the HF renderer and the
    /// `hf` parser, which read the checkpoint's chat and response templates
    /// (`auto` never selects the parser), and only `dynamo-multimodal`'s
    /// own multimodal specs.
    #[expect(clippy::new_without_default)]
    pub fn new() -> Self {
        let mut registry = Self {
            renderers: RendererRegistry::default(),
            tool_parsers: ToolParserRegistry::default(),
            reasoning_parsers: ReasoningParserRegistry::default(),
            unified_parsers: UnifiedParserRegistry::default(),
            multimodal: MultimodalRegistry::default(),
        };
        registry
            .unified_parsers
            .register(unified::names::HF, unified::HfUnifiedParser::create);
        registry
    }

    /// Run one registration function against this registry.
    pub fn register(&mut self, register: fn(&mut ModelRegistry)) -> &mut Self {
        register(self);
        self
    }
}

/// Register every model family built into `vllm-chat`.
pub fn register_builtin_models(registry: &mut ModelRegistry) {
    renderer::register_builtin(&mut registry.renderers);
    tool::register_builtin(&mut registry.tool_parsers);
    reasoning::register_builtin(&mut registry.reasoning_parsers);
    unified::register_builtin(&mut registry.unified_parsers);
    multimodal::register_builtin(&mut registry.multimodal);
}

/// The registry with the built-in model families, for tests.
#[cfg(test)]
pub(crate) fn builtin() -> ModelRegistry {
    let mut registry = ModelRegistry::new();
    registry.register(register_builtin_models);
    registry
}

/// A registry with one renderer and one parser of each kind under names no
/// built-in uses, for tests that assert on the set of registered names.
#[cfg(test)]
pub(crate) fn test_registry() -> ModelRegistry {
    let mut registry = ModelRegistry::new();
    registry
        .renderers
        .register("test_renderer", renderer::Qwen4ChatRenderer::create)
        .auto_by_model_type("test_model_type", "test_renderer");
    registry
        .tool_parsers
        .register("test_tool", tool::HermesToolParser::create)
        .alias("test_tool_alias", "test_tool");
    registry
        .reasoning_parsers
        .register("test_reasoning", reasoning::Qwen3ReasoningParser::create);
    registry
        .unified_parsers
        .register("test_unified", unified::Gemma4UnifiedParser::create);
    registry
}

#[cfg(test)]
mod tests {
    use super::Registry;

    #[test]
    fn auto_prefers_model_type_over_model_id() {
        let mut registry = Registry::<()>::default();
        registry
            .insert("by_id", ())
            .insert("by_type", ())
            .auto_by_model_id("example", "by_id")
            .auto_by_model_type("example_type", "by_type");

        assert_eq!(
            registry.resolve_auto(Some("example_type"), "org/Example-7B"),
            Some("by_type")
        );
        assert_eq!(
            registry.resolve_auto(Some("other_type"), "org/Example-7B"),
            Some("by_id")
        );
        assert_eq!(registry.resolve_auto(None, "org/Example-7B"), Some("by_id"));
        assert_eq!(
            registry.resolve_auto(Some("example_type"), "org/Other"),
            Some("by_type")
        );
        assert_eq!(registry.resolve_auto(None, "org/Other"), None);
    }

    #[test]
    fn auto_by_model_id_uses_first_match_case_insensitively() {
        let mut registry = Registry::<()>::default();
        registry
            .insert("specific", ())
            .insert("general", ())
            .auto_by_model_id("Family-V2", "specific")
            .auto_by_model_id("family", "general");

        assert_eq!(
            registry.resolve_auto(None, "org/FAMILY-v2-7b"),
            Some("specific")
        );
        assert_eq!(
            registry.resolve_auto(None, "org/family-v1"),
            Some("general")
        );
    }

    #[test]
    fn alias_resolves_to_registered_name() {
        let mut registry = Registry::<u8>::default();
        registry
            .insert("canonical", 1)
            .alias("other", "canonical")
            .alias("dangling", "missing");

        assert_eq!(registry.canonical_name("other"), "canonical");
        assert_eq!(registry.canonical_name("canonical"), "canonical");
        assert!(registry.contains("other"));
        assert_eq!(registry.get("other"), Some(&1));
        assert!(!registry.contains("dangling"));
        assert_eq!(registry.list(), ["canonical", "dangling", "other"]);
    }
}
