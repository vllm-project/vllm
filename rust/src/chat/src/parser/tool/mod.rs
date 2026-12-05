// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Tool parser registration and selection boundary for `vllm-chat`.

use std::sync::{Arc, LazyLock};

use vllm_tokenizer::DynTokenizer;

use vllm_parser::tool::ToolParserContext;
pub use vllm_parser::tool::{
    DeepSeekV3ToolParser, DeepSeekV4ToolParser, DeepSeekV31ToolParser, DeepSeekV32ToolParser,
    DeepSeekV41ToolParser, Glm45MoeToolParser, Glm47MoeToolParser, Granite4ToolParser,
    HermesToolParser, Internlm2ToolParser, KimiK2ToolParser, Llama3JsonToolParser, MiMoToolParser,
    MinimaxM2ToolParser, MinimaxM3ToolParser, MistralToolParser, Qwen3CoderToolParser,
    Qwen3JsonToolParser, SeedOssToolParser, Step5ToolParser, ToolParser, ToolParserError,
};

use crate::parser::ParserFactory;
use crate::request::ChatTool;

/// Canonical public names for registered tool parsers.
pub mod names {
    pub const DEEPSEEK_V3: &str = "deepseek_v3";
    pub const DEEPSEEK_V31: &str = "deepseek_v31";
    pub const DEEPSEEK_V32: &str = "deepseek_v32";
    pub const DEEPSEEK_V4: &str = "deepseek_v4";
    pub const DEEPSEEK_V41: &str = "deepseek_v41";
    pub const GLM45: &str = "glm45";
    pub const GLM47: &str = "glm47";
    pub const GRANITE4: &str = "granite4";
    pub const HERMES: &str = "hermes";
    // Matches the Python CLI name `--tool-call-parser internlm`, which Python
    // also routes to `Internlm2ToolParser` despite the version-agnostic name.
    pub const INTERNLM: &str = "internlm";
    pub const KIMI_K2: &str = "kimi_k2";
    pub const LLAMA3_JSON: &str = "llama3_json";
    pub const LLAMA4_JSON: &str = "llama4_json";
    pub const MIMO: &str = "mimo";
    pub const MINIMAX_M2: &str = "minimax_m2";
    pub const MINIMAX_M3: &str = "minimax_m3";
    pub const MISTRAL: &str = "mistral";
    pub const QWEN3_CODER: &str = "qwen3_coder";
    // The `<tool_call>`-wrapped JSON format of Qwen2.5, QwQ and Qwen3.
    pub const QWEN3_JSON: &str = "qwen3_json";
    // An alias of `qwen3_coder` for the same XML format.
    pub const QWEN3_XML: &str = "qwen3_xml";
    // Qwen4 uses the `qwen3_coder` XML format.
    pub const QWEN4: &str = "qwen4";
    pub const SEED_OSS: &str = "seed_oss";
    pub const STEP5: &str = "step5";
}

/// Constructor signature for one registered tool parser implementation.
type ToolParserCreator = Arc<
    dyn Fn(ToolParserContext<'_>) -> vllm_parser::tool::Result<Box<dyn ToolParser>> + Send + Sync,
>;

/// Registry and model matcher for tool parsers.
pub type ToolParserFactory = ParserFactory<ToolParserCreator>;

impl ToolParserFactory {
    /// Get the global tool parser factory with built-in registrations and model
    /// mappings.
    pub fn global() -> &'static Self {
        static INSTANCE: LazyLock<ToolParserFactory> = LazyLock::new(ToolParserFactory::new);
        &INSTANCE
    }

    /// Create the default registry with built-in parser names and model
    /// mappings.
    pub fn new() -> Self {
        let mut factory = Self::default();

        factory
            .register_parser(names::DEEPSEEK_V3, DeepSeekV3ToolParser::create)
            .register_parser(names::DEEPSEEK_V31, DeepSeekV31ToolParser::create)
            .register_parser(names::DEEPSEEK_V32, DeepSeekV32ToolParser::create)
            .register_parser(names::DEEPSEEK_V4, DeepSeekV4ToolParser::create)
            .register_parser(names::DEEPSEEK_V41, DeepSeekV41ToolParser::create)
            .register_parser(names::GLM45, Glm45MoeToolParser::create)
            .register_parser(names::GLM47, Glm47MoeToolParser::create)
            .register_parser(names::GRANITE4, Granite4ToolParser::create)
            .register_parser(names::HERMES, HermesToolParser::create)
            .register_parser(names::INTERNLM, Internlm2ToolParser::create)
            .register_parser(names::KIMI_K2, KimiK2ToolParser::create)
            .register_parser(names::LLAMA3_JSON, Llama3JsonToolParser::create)
            .register_parser(names::LLAMA4_JSON, Llama3JsonToolParser::create)
            .register_parser(names::MIMO, MiMoToolParser::create)
            .register_parser(names::MINIMAX_M2, MinimaxM2ToolParser::create)
            .register_parser(names::MINIMAX_M3, MinimaxM3ToolParser::create)
            .register_parser(names::MISTRAL, MistralToolParser::create)
            .register_parser(names::QWEN3_CODER, Qwen3CoderToolParser::create)
            .register_parser(names::QWEN3_XML, Qwen3CoderToolParser::create)
            .register_parser(names::QWEN4, Qwen3CoderToolParser::create)
            .register_parser(names::QWEN3_JSON, Qwen3JsonToolParser::create)
            .register_parser(names::STEP5, Step5ToolParser::create)
            .register_parser(names::SEED_OSS, SeedOssToolParser::create);

        factory
            .register_pattern("mistral-", names::MISTRAL)
            .register_pattern("mixtral-", names::MISTRAL)
            .register_pattern("mimo-v2", names::MIMO)
            // Qwen4 MoE checkpoints are `Qwen4-*`; Qwen4Exp ones are `Qwen3.x-*`.
            .register_pattern("qwen4", names::QWEN4)
            .register_pattern("qwen3-coder", names::QWEN3_CODER)
            .register_pattern("qwen3.5", names::QWEN3_CODER)
            .register_pattern("qwq", names::QWEN3_JSON)
            .register_pattern("qwen2.5", names::QWEN3_JSON)
            .register_pattern("qwen3", names::QWEN3_JSON)
            .register_pattern("hermes", names::HERMES)
            // Narrow to `internlm2` substring so it matches `internlm2-chat-7b`
            // and `internlm2_5-7b-chat` but NOT `internlm-chat-7b` (InternLM v1,
            // routes to Llama), `internlm3-*` (also Llama-architecture per
            // vllm/model_executor/models/registry.py:146), or `Intern-S1` /
            // `Intern-S1-Pro` (separate intern-s1 parser, see PR #40115).
            .register_pattern("internlm2", names::INTERNLM)
            .register_pattern("llama-4", names::LLAMA4_JSON)
            .register_pattern("llama-3.2", names::LLAMA3_JSON)
            .register_pattern("llama-3.1", names::LLAMA3_JSON)
            .register_pattern("deepseek-r1", names::DEEPSEEK_V3)
            .register_pattern("deepseek-v4.1", names::DEEPSEEK_V41)
            .register_pattern("deepseek-v4", names::DEEPSEEK_V4)
            .register_pattern("deepseek_v4", names::DEEPSEEK_V4)
            .register_pattern("deepseek-v3.2", names::DEEPSEEK_V32)
            .register_pattern("deepseek-v3.1", names::DEEPSEEK_V31)
            .register_pattern("deepseek-v3", names::DEEPSEEK_V3)
            .register_pattern("glm-5", names::GLM47)
            .register_pattern("glm-4.7", names::GLM47)
            .register_pattern("glm-4.6", names::GLM45)
            .register_pattern("glm-4.5", names::GLM45)
            .register_pattern("granite-4", names::GRANITE4)
            .register_pattern("kimi-k2", names::KIMI_K2)
            .register_pattern("minimax-m3", names::MINIMAX_M3)
            .register_pattern("mm-m3", names::MINIMAX_M3)
            .register_pattern("minimax", names::MINIMAX_M2)
            .register_pattern("mm-m2", names::MINIMAX_M2)
            .register_pattern("step-5", names::STEP5)
            .register_pattern("step5", names::STEP5)
            .register_pattern("seed-oss", names::SEED_OSS)
            .register_pattern("seedoss", names::SEED_OSS);

        factory
    }

    /// Register a parser under `name`, built by `create`: usually the parser
    /// type's `create` function.
    pub fn register_parser(
        &mut self,
        name: &str,
        create: impl Fn(ToolParserContext<'_>) -> vllm_parser::tool::Result<Box<dyn ToolParser>>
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
        tools: &[ChatTool],
        tokenizer: DynTokenizer,
    ) -> crate::Result<Box<dyn ToolParser>> {
        let creator = self.creator(name).ok_or_else(|| crate::Error::ParserUnavailableByName {
            kind: "tool",
            name: name.to_string(),
            available_names: self.list(),
        })?;

        creator.as_ref()(ToolParserContext { tools, tokenizer }).map_err(|error| {
            crate::Error::ParserInitialization {
                kind: "tool",
                name: name.to_string(),
                error: error.into(),
            }
        })
    }

    /// Resolve a parser from model ID and then construct it.
    pub fn create_for_model(
        &self,
        model_id: &str,
        tools: &[ChatTool],
        tokenizer: DynTokenizer,
    ) -> crate::Result<Box<dyn ToolParser>> {
        let name = self.resolve_name_for_model(model_id).ok_or_else(|| {
            crate::Error::ParserUnavailableForModel {
                kind: "tool",
                model_id: model_id.to_string(),
            }
        })?;
        self.create(name, tools, tokenizer)
    }
}

#[cfg(test)]
mod tests;
