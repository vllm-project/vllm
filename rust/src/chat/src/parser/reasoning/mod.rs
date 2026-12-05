// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Reasoning parser registration and selection boundary for `vllm-chat`.

use std::sync::{Arc, LazyLock};

use vllm_parser::reasoning::ReasoningParserContext;
pub use vllm_parser::reasoning::{
    CohereCmdReasoningParser, DeepSeekR1ReasoningParser, DeepSeekV3ReasoningParser,
    DeepSeekV4ReasoningParser, DeepSeekV41ReasoningParser, Glm45ReasoningParser,
    Glm47ReasoningParser, KimiK2ReasoningParser, KimiReasoningParser, MiMoReasoningParser,
    MiniMaxM2ReasoningParser, MiniMaxM3ReasoningParser, MistralReasoningParser,
    NemotronV3ReasoningParser, Qwen3ReasoningParser, ReasoningDelta, ReasoningError,
    ReasoningParser, SeedOssReasoningParser, Step3ReasoningParser, Step3p5ReasoningParser,
};
use vllm_tokenizer::DynTokenizer;

use crate::parser::ParserFactory;

/// Canonical public names for registered reasoning parsers.
pub mod names {
    pub const COHERE_CMD: &str = "cohere_cmd";
    pub const DEEPSEEK_R1: &str = "deepseek_r1";
    pub const DEEPSEEK_V3: &str = "deepseek_v3";
    pub const DEEPSEEK_V4: &str = "deepseek_v4";
    pub const DEEPSEEK_V41: &str = "deepseek_v41";
    pub const GLM45: &str = "glm45";
    pub const GLM47: &str = "glm47";
    pub const KIMI: &str = "kimi";
    pub const KIMI_K2: &str = "kimi_k2";
    pub const MIMO: &str = "mimo";
    pub const MINIMAX_M2: &str = "minimax_m2";
    pub const MINIMAX_M3: &str = "minimax_m3";
    pub const MISTRAL: &str = "mistral";
    pub const NEMOTRON_V3: &str = "nemotron_v3";
    pub const QWEN3: &str = "qwen3";
    pub const QWEN4: &str = "qwen4";
    pub const SEED_OSS: &str = "seed_oss";
    pub const STEP3: &str = "step3";
    pub const STEP3P5: &str = "step3p5";
    pub const STEP5: &str = "step5";
}

/// Constructor signature for one registered reasoning parser implementation.
type ReasoningParserCreator = Arc<
    dyn Fn(ReasoningParserContext) -> vllm_parser::reasoning::Result<Box<dyn ReasoningParser>>
        + Send
        + Sync,
>;

/// Registry and model matcher for reasoning parsers.
pub type ReasoningParserFactory = ParserFactory<ReasoningParserCreator>;

impl ReasoningParserFactory {
    /// Get the global reasoning parser factory with built-in registrations and
    /// model mappings.
    pub fn global() -> &'static Self {
        static INSTANCE: LazyLock<ReasoningParserFactory> =
            LazyLock::new(ReasoningParserFactory::new);
        &INSTANCE
    }

    /// Create the default registry with built-in parser names and model
    /// mappings.
    pub fn new() -> Self {
        let mut factory = Self::default();

        factory
            .register_parser(names::COHERE_CMD, CohereCmdReasoningParser::create)
            .register_parser(names::DEEPSEEK_R1, DeepSeekR1ReasoningParser::create)
            .register_parser(names::DEEPSEEK_V3, DeepSeekV3ReasoningParser::create)
            .register_parser(names::DEEPSEEK_V4, DeepSeekV4ReasoningParser::create)
            .register_parser(names::DEEPSEEK_V41, DeepSeekV41ReasoningParser::create)
            .register_parser(names::GLM45, Glm45ReasoningParser::create)
            .register_parser(names::GLM47, Glm47ReasoningParser::create)
            .register_parser(names::KIMI, KimiReasoningParser::create)
            .register_parser(names::KIMI_K2, KimiK2ReasoningParser::create)
            .register_parser(names::MIMO, MiMoReasoningParser::create)
            .register_parser(names::MINIMAX_M2, MiniMaxM2ReasoningParser::create)
            .register_parser(names::MINIMAX_M3, MiniMaxM3ReasoningParser::create)
            .register_parser(names::MISTRAL, MistralReasoningParser::create)
            .register_parser(names::NEMOTRON_V3, NemotronV3ReasoningParser::create)
            .register_parser(names::QWEN3, Qwen3ReasoningParser::create)
            .register_parser(names::QWEN4, DeepSeekV3ReasoningParser::create)
            .register_parser(names::SEED_OSS, SeedOssReasoningParser::create)
            .register_parser(names::STEP3, Step3ReasoningParser::create)
            .register_parser(names::STEP3P5, Step3p5ReasoningParser::create)
            .register_parser(names::STEP5, DeepSeekV3ReasoningParser::create);

        factory
            .register_pattern("deepseek-r1", names::DEEPSEEK_R1)
            .register_pattern("deepseek-v4.1", names::DEEPSEEK_V41)
            .register_pattern("deepseek-v4", names::DEEPSEEK_V4)
            .register_pattern("deepseek_v4", names::DEEPSEEK_V4)
            .register_pattern("deepseek-v3", names::DEEPSEEK_V3)
            .register_pattern("qwq", names::DEEPSEEK_R1)
            .register_pattern("mimo-v2", names::MIMO)
            // Qwen4 MoE checkpoints are `Qwen4-*`; Qwen4Exp ones are `Qwen3.x-*`.
            .register_pattern("qwen4", names::QWEN4)
            .register_pattern("qwen3", names::QWEN3)
            .register_pattern("glm-5", names::GLM47)
            .register_pattern("glm-4.7", names::GLM47)
            .register_pattern("glm-4.6", names::GLM45)
            .register_pattern("glm-4.5", names::GLM45)
            .register_pattern("kimi-k2", names::KIMI_K2)
            .register_pattern("kimi", names::KIMI)
            // step3p5 patterns must precede `step3`: substring matching would
            // otherwise route step3p5 IDs to step3.
            .register_pattern("step-3p5", names::STEP3P5)
            .register_pattern("step3p5", names::STEP3P5)
            .register_pattern("step-3.5", names::STEP3P5)
            .register_pattern("step3", names::STEP3)
            .register_pattern("step-5", names::STEP5)
            .register_pattern("step5", names::STEP5)
            .register_pattern("seed-oss", names::SEED_OSS)
            .register_pattern("seedoss", names::SEED_OSS)
            .register_pattern("minimax-m3", names::MINIMAX_M3)
            .register_pattern("mm-m3", names::MINIMAX_M3)
            .register_pattern("minimax", names::MINIMAX_M2)
            .register_pattern("mm-m2", names::MINIMAX_M2)
            .register_pattern("cohere", names::COHERE_CMD)
            .register_pattern("command", names::COHERE_CMD)
            .register_pattern("nano", names::NEMOTRON_V3)
            .register_pattern("nemotron", names::NEMOTRON_V3);

        factory
    }

    /// Register a parser under `name`, built by `create`: usually the parser
    /// type's `create` function.
    pub fn register_parser(
        &mut self,
        name: &str,
        create: impl Fn(
            ReasoningParserContext,
        ) -> vllm_parser::reasoning::Result<Box<dyn ReasoningParser>>
        + Send
        + Sync
        + 'static,
    ) -> &mut Self {
        self.register_creator(name, Arc::new(create))
    }

    /// Construct a parser from an exact name.
    pub fn create(
        &self,
        name: &str,
        tokenizer: DynTokenizer,
    ) -> crate::Result<Box<dyn ReasoningParser>> {
        let creator = self.creator(name).ok_or_else(|| crate::Error::ParserUnavailableByName {
            kind: "reasoning",
            name: name.to_string(),
            available_names: self.list(),
        })?;

        creator.as_ref()(ReasoningParserContext { tokenizer }).map_err(|error| {
            crate::Error::ParserInitialization {
                kind: "reasoning",
                name: name.to_string(),
                error: error.into(),
            }
        })
    }
}

#[cfg(test)]
mod tests;
