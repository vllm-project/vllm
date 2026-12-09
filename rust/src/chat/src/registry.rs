// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Registries of the model-specific implementations the frontend selects at
//! model load.

use std::collections::HashMap;
use std::fmt;

use itertools::Itertools as _;

use crate::multimodal::{MmModality, MultimodalRegistry};
use crate::parser::reasoning::ReasoningParserRegistry;
use crate::parser::tool::ToolParserRegistry;
use crate::parser::unified::{self, UnifiedParserRegistry};
use crate::renderer::RendererRegistry;

/// Named implementations of one kind and the identity keys `auto` resolves
/// through.
///
/// Each name, alias, and model-type rule is registered once. Registering one
/// again replaces the earlier entry, so the repeat is recorded and
/// [`ModelRegistry::validate`] reports it.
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
    /// Every repeated registration of a key, in registration order.
    duplicates: Vec<RegistryKey>,
}

impl<C> Default for Registry<C> {
    fn default() -> Self {
        Self {
            creators: HashMap::new(),
            aliases: HashMap::new(),
            model_types: HashMap::new(),
            model_ids: Vec::new(),
            duplicates: Vec::new(),
        }
    }
}

impl<C> Registry<C> {
    /// Add a creator under an exact name. Each kind wraps this in its typed
    /// `register`.
    pub(crate) fn insert(&mut self, name: &str, creator: C) -> &mut Self {
        if self.creators.insert(name.to_string(), creator).is_some() {
            self.duplicates.push(RegistryKey::Name(name.to_string()));
        }
        self
    }

    /// Treat `alias` as another name for the implementation registered as
    /// `name`.
    pub fn alias(&mut self, alias: &str, name: &str) -> &mut Self {
        if self.aliases.insert(alias.to_string(), name.to_string()).is_some() {
            self.duplicates.push(RegistryKey::Alias(alias.to_string()));
        }
        self
    }

    /// Resolve `auto` to `name` for a model whose config `model_type` is
    /// exactly `model_type`.
    pub fn auto_by_model_type(&mut self, model_type: &str, name: &str) -> &mut Self {
        if self.model_types.insert(model_type.to_string(), name.to_string()).is_some() {
            self.duplicates.push(RegistryKey::ModelType(model_type.to_string()));
        }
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

    /// The registered names, in no particular order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.creators.keys().map(String::as_str)
    }

    /// The aliases and the names they stand for, in no particular order.
    pub fn aliases(&self) -> impl Iterator<Item = (&str, &str)> {
        (self.aliases.iter()).map(|(alias, name)| (alias.as_str(), name.as_str()))
    }

    /// The `auto` rules by config `model_type`, in no particular order.
    pub fn model_type_rules(&self) -> impl Iterator<Item = (&str, &str)> {
        (self.model_types.iter()).map(|(model_type, name)| (model_type.as_str(), name.as_str()))
    }

    /// The `auto` rules by lowercased model-ID substring, in the order they
    /// are tried.
    pub fn model_id_rules(&self) -> impl Iterator<Item = (&str, &str)> {
        (self.model_ids.iter()).map(|(substring, name)| (substring.as_str(), name.as_str()))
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

    /// Append every key registered more than once, every alias or `auto` rule
    /// naming an unregistered implementation, and every alias hiding a name
    /// to `problems`, naming this registry `kind`.
    fn check(&self, kind: &'static str, problems: &mut Vec<RegistryProblem>) {
        problems.extend(
            (self.duplicates.iter().unique().cloned())
                .map(|key| RegistryProblem::DuplicateKey { kind, key }),
        );
        for (alias, name) in self.aliases.iter().sorted() {
            if self.creators.contains_key(alias) {
                problems.push(RegistryProblem::AliasShadowsName {
                    kind,
                    alias: alias.clone(),
                });
            }
            // `canonical_name` follows one alias, so the target must be a
            // registered name, not another alias.
            if !self.creators.contains_key(name) {
                problems.push(RegistryProblem::UnregisteredTarget {
                    kind,
                    rule: RegistryRule::Alias(alias.clone()),
                    name: name.clone(),
                });
            }
        }
        for (model_type, name) in self.model_types.iter().sorted() {
            if !self.contains(name) {
                problems.push(RegistryProblem::UnregisteredTarget {
                    kind,
                    rule: RegistryRule::ModelType(model_type.clone()),
                    name: name.clone(),
                });
            }
        }
        for (substring, name) in &self.model_ids {
            if !self.contains(name) {
                problems.push(RegistryProblem::UnregisteredTarget {
                    kind,
                    rule: RegistryRule::ModelId(substring.clone()),
                    name: name.clone(),
                });
            }
        }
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
    /// (`auto` never selects the parser), and only `llm-multimodal`'s own
    /// multimodal specs.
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

    /// Check the registrations: no key of any registry is registered twice,
    /// which would silently replace the earlier entry; each alias and `auto`
    /// rule names a registered implementation, no alias hides a registered
    /// name, and no tool or reasoning parser shares its name with a unified
    /// parser, which would take its selections. Call it once every
    /// registration function has run, since one family may name another
    /// family's implementation.
    pub fn validate(&self) -> Result<(), InvalidModelRegistry> {
        let mut problems = Vec::new();
        self.renderers.check("renderer", &mut problems);
        self.tool_parsers.check("tool parser", &mut problems);
        self.reasoning_parsers.check("reasoning parser", &mut problems);
        self.unified_parsers.check("unified parser", &mut problems);
        for (kind, names) in [
            ("tool parser", self.tool_parsers.list()),
            ("reasoning parser", self.reasoning_parsers.list()),
        ] {
            problems.extend(
                names
                    .into_iter()
                    .filter(|name| self.unified_parsers.contains(name))
                    .map(|name| RegistryProblem::ShadowedByUnifiedParser { kind, name }),
            );
        }
        for key in self.multimodal.duplicates().unique() {
            problems.push(RegistryProblem::DuplicateKey {
                kind: "multimodal",
                key: key.clone(),
            });
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(InvalidModelRegistry { problems })
        }
    }
}

/// One alias or `auto` rule of a [`Registry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegistryRule {
    Alias(String),
    /// An exact config `model_type`.
    ModelType(String),
    /// A model-ID substring.
    ModelId(String),
}

impl fmt::Display for RegistryRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Alias(alias) => write!(f, "alias `{alias}`"),
            Self::ModelType(model_type) => write!(f, "model-type rule `{model_type}`"),
            Self::ModelId(substring) => write!(f, "model-ID rule `{substring}`"),
        }
    }
}

/// A key a registry holds one entry for.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum RegistryKey {
    /// A registered name.
    Name(String),
    Alias(String),
    /// The exact config `model_type` of an `auto` rule.
    ModelType(String),
    /// A default item limit's config `model_type` and modality.
    ItemLimit {
        model_type: String,
        modality: MmModality,
    },
}

impl fmt::Display for RegistryKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name(name) => write!(f, "`{name}`"),
            Self::Alias(alias) => write!(f, "alias `{alias}`"),
            Self::ModelType(model_type) => write!(f, "model-type rule `{model_type}`"),
            Self::ItemLimit {
                model_type,
                modality,
            } => write!(
                f,
                "default `{}` item limit for model type `{model_type}`",
                modality.as_str()
            ),
        }
    }
}

/// A registration that cannot take effect, found by
/// [`ModelRegistry::validate`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RegistryProblem {
    #[error("{kind} {key} is registered more than once")]
    DuplicateKey {
        kind: &'static str,
        key: RegistryKey,
    },
    #[error("{kind} {rule} names `{name}`, which is not registered")]
    UnregisteredTarget {
        kind: &'static str,
        rule: RegistryRule,
        name: String,
    },
    #[error("{kind} alias `{alias}` hides the {kind} registered under that name")]
    AliasShadowsName { kind: &'static str, alias: String },
    #[error("{kind} `{name}` is unreachable: a unified parser is registered under that name")]
    ShadowedByUnifiedParser { kind: &'static str, name: String },
}

/// Every problem [`ModelRegistry::validate`] found.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid model registry: {}", problems.iter().join("; "))]
pub struct InvalidModelRegistry {
    pub problems: Vec<RegistryProblem>,
}

/// A registered renderer that renders every request as an empty prompt, for
/// tests that only need a renderer name.
#[cfg(test)]
struct TestChatRenderer;

#[cfg(test)]
impl crate::renderer::ChatRenderer for TestChatRenderer {
    fn render(
        &self,
        _request: &crate::request::ChatRequest,
    ) -> crate::Result<crate::renderer::RenderedPrompt> {
        Ok(crate::renderer::RenderedPrompt {
            prompt: vllm_text::Prompt::Text(String::new()),
            media_order: None,
            effective_template_kwargs: HashMap::new(),
        })
    }
}

/// A parser of every kind that does nothing, for tests that select parsers by
/// name without parsing.
#[cfg(test)]
struct TestParser;

#[cfg(test)]
impl vllm_parser::tool::ToolParser for TestParser {
    fn parse_into(
        &mut self,
        _chunk: vllm_tokenizer::DecodedText,
        _output: &mut vllm_parser::tool::ToolParserOutput,
    ) -> vllm_parser::tool::Result<()> {
        Ok(())
    }

    fn finish(&mut self) -> vllm_parser::tool::Result<vllm_parser::tool::ToolParserOutput> {
        Ok(Default::default())
    }

    fn reset(&mut self) -> String {
        String::new()
    }
}

#[cfg(test)]
impl vllm_parser::reasoning::ReasoningParser for TestParser {
    fn push(
        &mut self,
        delta: vllm_tokenizer::DecodedText,
    ) -> vllm_parser::reasoning::Result<vllm_parser::reasoning::ReasoningDelta> {
        Ok(vllm_parser::reasoning::ReasoningDelta {
            reasoning: None,
            content: Some(delta),
        })
    }
}

#[cfg(test)]
impl vllm_parser::unified::UnifiedParser for TestParser {
    fn parse_into(
        &mut self,
        _delta: vllm_tokenizer::DecodedText,
        _output: &mut vllm_parser::unified::UnifiedParserOutput,
    ) -> vllm_parser::unified::Result<()> {
        Ok(())
    }
}

/// A registry with one renderer and one parser of each kind under names no
/// built-in uses, for tests that assert on the set of registered names.
#[cfg(test)]
pub(crate) fn test_registry() -> ModelRegistry {
    let mut registry = ModelRegistry::new();
    registry
        .renderers
        .register("test_renderer", |_| {
            Ok(std::sync::Arc::new(TestChatRenderer))
        })
        .auto_by_model_type("test_model_type", "test_renderer");
    registry
        .tool_parsers
        .register("test_tool", |_| Ok(Box::new(TestParser)))
        .alias("test_tool_alias", "test_tool");
    registry
        .reasoning_parsers
        .register("test_reasoning", |_| Ok(Box::new(TestParser)));
    registry.unified_parsers.register("test_unified", |_| Ok(Box::new(TestParser)));
    registry
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use itertools::Itertools as _;

    use super::{ModelRegistry, Registry, TestChatRenderer, TestParser, test_registry};
    use crate::multimodal::MmModality;

    #[test]
    fn validate_accepts_consistent_registries() {
        ModelRegistry::new().validate().unwrap();
        test_registry().validate().unwrap();
    }

    #[test]
    fn validate_reports_every_registration_that_cannot_take_effect() {
        let mut registry = test_registry();
        registry
            .renderers
            .auto_by_model_type("other_model_type", "missing_renderer")
            // Repeats of a name and a model-type rule, reported once each.
            .register("test_renderer", |_| {
                Ok(std::sync::Arc::new(TestChatRenderer))
            })
            .register("test_renderer", |_| {
                Ok(std::sync::Arc::new(TestChatRenderer))
            })
            .auto_by_model_type("test_model_type", "test_renderer")
            // An alias registered before the name it hides.
            .alias("test_renderer_v2", "test_renderer")
            .register("test_renderer_v2", |_| {
                Ok(std::sync::Arc::new(TestChatRenderer))
            });
        registry
            .tool_parsers
            .register("test_tool_v2", |_| Ok(Box::new(TestParser)))
            .alias("test_tool_v2", "test_tool")
            .alias("test_tool_chained", "test_tool_alias")
            .alias("test_tool_alias", "test_tool")
            .auto_by_model_id("other", "missing_tool");
        registry.reasoning_parsers.alias("test_unified", "test_reasoning");
        registry
            .multimodal
            .alias_model_type("test_model_type", "qwen3_vl")
            .alias_model_type("test_model_type", "qwen3_vl")
            .set_default_item_limit("test_model_type", MmModality::Video, 1)
            .set_default_item_limit("test_model_type", MmModality::Image, 1)
            .set_default_item_limit("test_model_type", MmModality::Video, 2);

        let error = registry.validate().unwrap_err();
        expect![[r#"
            renderer `test_renderer` is registered more than once
            renderer model-type rule `test_model_type` is registered more than once
            renderer alias `test_renderer_v2` hides the renderer registered under that name
            renderer model-type rule `other_model_type` names `missing_renderer`, which is not registered
            tool parser alias `test_tool_alias` is registered more than once
            tool parser alias `test_tool_chained` names `test_tool_alias`, which is not registered
            tool parser alias `test_tool_v2` hides the tool parser registered under that name
            tool parser model-ID rule `other` names `missing_tool`, which is not registered
            reasoning parser `test_unified` is unreachable: a unified parser is registered under that name
            multimodal alias `test_model_type` is registered more than once
            multimodal default `video` item limit for model type `test_model_type` is registered more than once"#]].assert_eq(&error.problems.iter().join("\n"));
    }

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
