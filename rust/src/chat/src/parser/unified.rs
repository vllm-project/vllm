// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Unified parser registration and selection boundary for `vllm-chat`.

use std::sync::Arc;

use vllm_parser::unified::UnifiedParserContext;
pub use vllm_parser::unified::{
    BeamUnifiedParser, ErgoUnifiedParser, Gemma4UnifiedParser, HarmonyUnifiedParser,
    HfTemplateError, HfUnifiedParser, HyV3UnifiedParser, HyV4UnifiedParser, InklingUnifiedParser,
    KimiK3UnifiedParser, MuseUnifiedParser, ResponseTemplate, UnifiedParser,
};
use vllm_tokenizer::DynTokenizer;

use crate::parser::registered;
use crate::registry::Registry;
use crate::request::ChatTool;

/// Canonical public names for registered unified parsers.
pub mod names {
    pub const ERGO: &str = "ergo";
    pub const GEMMA4: &str = "gemma4";
    pub const HY_V3: &str = "hy_v3";
    pub const HY_V4: &str = "hy_v4";
    pub const INKLING: &str = "inkling";
    pub const KIMI_K3: &str = "kimi_k3";
    pub const MUSE: &str = "muse";
    /// Alias of [`MUSE`]: the parser name of the original Muse Spark plugin.
    pub const MUSE_SPARK: &str = "musespark";
    /// Alias of [`MUSE`]: Python's Muse Glimmer parser name.
    pub const MUSE_GLIMMER: &str = "muse_glimmer";
    /// Harmony (gpt-oss), under Python's reasoning parser name.
    pub const OPENAI_GPTOSS: &str = "openai_gptoss";
    /// Alias of [`OPENAI_GPTOSS`]: Python's gpt-oss tool parser name.
    pub const OPENAI: &str = "openai";

    /// Executes the checkpoint's Hugging Face `response_template`.
    pub const HF: &str = "hf";
    /// Beam checkpoints: [`HF`] with Beam's tool-call grammar, built from the
    /// model's template the same way.
    pub const BEAM: &str = "beam";
}

/// Constructor of one registered unified parser implementation, given the
/// model's `response_template` or why it is unavailable, as a registry stores
/// it.
pub type UnifiedParserCreator = Arc<
    dyn Fn(UnifiedParserContext<'_>) -> vllm_parser::unified::Result<Box<dyn UnifiedParser>>
        + Send
        + Sync,
>;

/// Registry and model matcher for unified parsers.
pub type UnifiedParserRegistry = Registry<UnifiedParserCreator>;

/// Register the built-in unified parsers and their model-ID mappings.
pub(crate) fn register_builtin(registry: &mut UnifiedParserRegistry) {
    registry.register(names::ERGO, ErgoUnifiedParser::create);
    registry.register(names::GEMMA4, Gemma4UnifiedParser::create);
    registry.register(names::HY_V3, HyV3UnifiedParser::create);
    registry.register(names::HY_V4, HyV4UnifiedParser::create);
    registry.register(names::INKLING, InklingUnifiedParser::create);
    registry.register(names::KIMI_K3, KimiK3UnifiedParser::create);
    registry.register(names::MUSE, MuseUnifiedParser::create);
    registry.alias(names::MUSE_SPARK, names::MUSE);
    registry.alias(names::MUSE_GLIMMER, names::MUSE);
    registry.register(names::OPENAI_GPTOSS, HarmonyUnifiedParser::create);
    registry.alias(names::OPENAI, names::OPENAI_GPTOSS);
    registry.register(names::BEAM, BeamUnifiedParser::create);

    registry
        .auto_by_model_id("amazon-fmr/ergo", names::ERGO)
        .auto_by_model_id("gemma-4", names::GEMMA4)
        .auto_by_model_id("gemma4", names::GEMMA4)
        // Nemotron 3.5 Bolt E2B and E4B are Gemma 4 models.
        .auto_by_model_id("nemotron-3.5-bolt-e", names::GEMMA4)
        .auto_by_model_id("hy3", names::HY_V3)
        .auto_by_model_id("hy4", names::HY_V4)
        .auto_by_model_id("inkling", names::INKLING)
        .auto_by_model_id("kimi-k3", names::KIMI_K3)
        .auto_by_model_id("kimi_k3", names::KIMI_K3)
        .auto_by_model_id("muse-spark", names::MUSE)
        .auto_by_model_id("gpt-oss", names::OPENAI_GPTOSS);
}

impl UnifiedParserRegistry {
    /// Register `create` under `name`: a parser type's `create` function, or a
    /// closure for a parser built with captured configuration.
    pub fn register(
        &mut self,
        name: &str,
        create: impl Fn(
            UnifiedParserContext<'_>,
        ) -> vllm_parser::unified::Result<Box<dyn UnifiedParser>>
        + Send
        + Sync
        + 'static,
    ) -> &mut Self {
        self.insert(name, Arc::new(create))
    }

    /// Construct a parser from an exact name, given the model's
    /// `response_template` or why it is unavailable.
    pub fn create(
        &self,
        name: &str,
        tools: &[ChatTool],
        tokenizer: DynTokenizer,
        response_template: &std::result::Result<Arc<ResponseTemplate>, HfTemplateError>,
    ) -> crate::Result<Box<dyn UnifiedParser>> {
        create(
            name,
            registered(self, "unified", name)?,
            tools,
            tokenizer,
            response_template,
        )
    }
}

/// Build a unified parser with the creator resolved for `name`.
pub(crate) fn create(
    name: &str,
    creator: &UnifiedParserCreator,
    tools: &[ChatTool],
    tokenizer: DynTokenizer,
    response_template: &std::result::Result<Arc<ResponseTemplate>, HfTemplateError>,
) -> crate::Result<Box<dyn UnifiedParser>> {
    creator.as_ref()(UnifiedParserContext {
        tools,
        tokenizer,
        response_template,
    })
    .map_err(|error| crate::Error::ParserInitialization {
        kind: "unified",
        name: name.to_string(),
        error: error.into(),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::{HfTemplateError, UnifiedParserRegistry, names, register_builtin};

    /// The built-in unified parsers.
    fn builtin() -> UnifiedParserRegistry {
        let mut registry = UnifiedParserRegistry::default();
        register_builtin(&mut registry);
        registry
    }

    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new()
            .with_regular_token("<|channel>", 256)
            .with_regular_token("<channel|>", 257)
    }

    fn inkling_tokenizer() -> TestTokenizer {
        TestTokenizer::new()
            .with_regular_token("<|message_model|>", 200001)
            .with_regular_token("<|content_text|>", 200004)
            .with_regular_token("<|content_thinking|>", 200008)
            .with_regular_token("<|end_message|>", 200010)
            .with_regular_token("<|content_invoke_tool_json|>", 200049)
    }

    #[test]
    fn factory_registers_gemma4() {
        let factory = builtin();

        assert!(factory.contains(names::GEMMA4));
        for model in [
            "google/gemma-4-27b-it",
            "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16",
        ] {
            assert_eq!(factory.resolve_auto(None, model), Some(names::GEMMA4));
        }
        factory
            .create(
                names::GEMMA4,
                &[],
                Arc::new(tokenizer()),
                &Err(HfTemplateError::Missing),
            )
            .unwrap();
    }

    #[test]
    fn factory_registers_inkling() {
        let factory = builtin();

        assert!(factory.contains(names::INKLING));
        assert_eq!(
            factory.resolve_auto(None, "thinkingmachines/Inkling"),
            Some(names::INKLING)
        );
        factory
            .create(
                names::INKLING,
                &[],
                Arc::new(inkling_tokenizer()),
                &Err(HfTemplateError::Missing),
            )
            .unwrap();
    }

    #[test]
    fn factory_registers_ergo() {
        let factory = builtin();
        let tokenizer = [
            "<ctrl0>",
            "<ctrl1>",
            "<ctrl2>",
            "<ctrl3>",
            "<ctrl4>",
            "<ctrl100>",
            "<eos>",
        ]
        .into_iter()
        .zip(256..)
        .fold(TestTokenizer::new(), |tokenizer, (token, id)| {
            tokenizer.with_special_token(token, id)
        });

        let model_id = "Amazon-FMR/Ergo";
        assert_eq!(factory.resolve_auto(None, model_id), Some(names::ERGO));
        assert_eq!(
            crate::registry::builtin()
                .resolve_reasoning_parser(&crate::ParserSelection::Auto, model_id),
            Some(names::ERGO)
        );
        factory
            .create(
                names::ERGO,
                &[],
                Arc::new(tokenizer),
                &Err(HfTemplateError::Missing),
            )
            .unwrap();
    }

    #[test]
    fn factory_registers_kimi_k3() {
        let factory = builtin();
        let tokenizer = TestTokenizer::new()
            .with_regular_token("<|open|>", 1001)
            .with_regular_token("<|close|>", 1002)
            .with_regular_token("<|sep|>", 1003)
            .with_regular_token("<|end_of_msg|>", 1004);

        assert!(factory.contains(names::KIMI_K3));
        assert_eq!(
            factory.resolve_auto(None, "moonshotai/Kimi-K3"),
            Some(names::KIMI_K3)
        );
        factory
            .create(
                names::KIMI_K3,
                &[],
                Arc::new(tokenizer),
                &Err(HfTemplateError::Missing),
            )
            .unwrap();
    }

    #[test]
    fn factory_registers_muse_spark() {
        let factory = builtin();
        let tokenizer = TestTokenizer::new()
            .with_regular_token("<|start|>", 200022)
            .with_regular_token("<|message|>", 200023)
            .with_regular_token("<|eom|>", 200007)
            .with_regular_token("<|eot|>", 200008);

        let model_id = "meta-models/Muse-Spark-open-816B-A42B-NVFP4";
        assert_eq!(factory.resolve_auto(None, model_id), Some(names::MUSE));
        assert_eq!(
            crate::registry::builtin()
                .resolve_reasoning_parser(&crate::ParserSelection::Auto, model_id),
            Some(names::MUSE)
        );
        assert_eq!(
            crate::registry::builtin().resolve_tool_parser(&crate::ParserSelection::Auto, model_id),
            Some(names::MUSE)
        );
        // Do not change automatic parser selection for existing Glimmer deployments.
        assert_eq!(
            factory.resolve_auto(None, "meta-models/Muse-Glimmer-30B"),
            None
        );
        for name in [names::MUSE, names::MUSE_SPARK, names::MUSE_GLIMMER] {
            factory
                .create(
                    name,
                    &[],
                    Arc::new(tokenizer.clone()),
                    &Err(HfTemplateError::Missing),
                )
                .unwrap();
            let explicit = crate::ParserSelection::Explicit(name.to_owned());
            crate::registry::builtin()
                .validate_parser_overrides(&explicit, &explicit)
                .unwrap();
        }
    }

    #[test]
    fn factory_registers_hy_v4() {
        let factory = builtin();
        let tokenizer = [
            "<think:opensource>",
            "</think:opensource>",
            "<tool_calls:opensource>",
            "</tool_calls:opensource>",
            "<tool_call:opensource>",
            "</tool_call:opensource>",
            "<arg_key:opensource>",
            "</arg_key:opensource>",
            "<arg_value:opensource>",
            "</arg_value:opensource>",
        ]
        .into_iter()
        .enumerate()
        .fold(TestTokenizer::new(), |tokenizer, (index, token)| {
            tokenizer.with_regular_token(token, 1000 + index as u32)
        });

        assert!(factory.contains(names::HY_V4));
        assert_eq!(
            factory.resolve_auto(None, "tencent/Hy4-preview"),
            Some(names::HY_V4)
        );
        factory
            .create(
                names::HY_V4,
                &[],
                Arc::new(tokenizer),
                &Err(HfTemplateError::Missing),
            )
            .unwrap();
    }
}
