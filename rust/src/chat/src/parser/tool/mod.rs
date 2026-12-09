// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Tool parser registration and selection boundary for `vllm-chat`.

use std::sync::Arc;

use vllm_tokenizer::DynTokenizer;

use vllm_parser::tool::ToolParserContext;
pub use vllm_parser::tool::{
    DeepSeekV3ToolParser, DeepSeekV4ToolParser, DeepSeekV31ToolParser, DeepSeekV32ToolParser,
    DeepSeekV41ToolParser, Glm45MoeToolParser, Glm47MoeToolParser, Granite4ToolParser,
    HermesToolParser, Internlm2ToolParser, KimiK2ToolParser, Llama3JsonToolParser, MiMoToolParser,
    MinimaxM2ToolParser, MinimaxM3ToolParser, MistralToolParser, Qwen3CoderToolParser,
    Qwen3JsonToolParser, SeedOssToolParser, Step5ToolParser, ToolParser, ToolParserError,
    ZayaToolParser,
};

use crate::parser::registered;
use crate::registry::Registry;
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
    pub const ZAYA: &str = "zaya";
    // An alias of `zaya`, the name the ZAYA1 model cards use.
    pub const ZAYA_XML: &str = "zaya_xml";
}

/// Constructor of one registered tool parser implementation, as a registry
/// stores it.
pub type ToolParserCreator = Arc<
    dyn Fn(ToolParserContext<'_>) -> vllm_parser::tool::Result<Box<dyn ToolParser>> + Send + Sync,
>;

/// Registry and model matcher for tool parsers.
pub type ToolParserRegistry = Registry<ToolParserCreator>;

/// Register the built-in tool parsers and their model-ID mappings.
pub(crate) fn register_builtin(registry: &mut ToolParserRegistry) {
    registry
        .register(names::DEEPSEEK_V3, DeepSeekV3ToolParser::create)
        .register(names::DEEPSEEK_V31, DeepSeekV31ToolParser::create)
        .register(names::DEEPSEEK_V32, DeepSeekV32ToolParser::create)
        .register(names::DEEPSEEK_V4, DeepSeekV4ToolParser::create)
        .register(names::DEEPSEEK_V41, DeepSeekV41ToolParser::create)
        .register(names::GLM45, Glm45MoeToolParser::create)
        .register(names::GLM47, Glm47MoeToolParser::create)
        .register(names::GRANITE4, Granite4ToolParser::create)
        .register(names::HERMES, HermesToolParser::create)
        .register(names::INTERNLM, Internlm2ToolParser::create)
        .register(names::KIMI_K2, KimiK2ToolParser::create)
        .register(names::LLAMA3_JSON, Llama3JsonToolParser::create)
        .register(names::LLAMA4_JSON, Llama3JsonToolParser::create)
        .register(names::MIMO, MiMoToolParser::create)
        .register(names::MINIMAX_M2, MinimaxM2ToolParser::create)
        .register(names::MINIMAX_M3, MinimaxM3ToolParser::create)
        .register(names::MISTRAL, MistralToolParser::create)
        .register(names::QWEN3_CODER, Qwen3CoderToolParser::create)
        .register(names::QWEN3_XML, Qwen3CoderToolParser::create)
        .register(names::QWEN4, Qwen3CoderToolParser::create)
        .register(names::QWEN3_JSON, Qwen3JsonToolParser::create)
        .register(names::STEP5, Step5ToolParser::create)
        .register(names::SEED_OSS, SeedOssToolParser::create)
        .register(names::ZAYA, ZayaToolParser::create)
        .register(names::ZAYA_XML, ZayaToolParser::create);

    registry
        .auto_by_model_id("mistral-", names::MISTRAL)
        .auto_by_model_id("mixtral-", names::MISTRAL)
        .auto_by_model_id("mimo-v2", names::MIMO)
        // Qwen4 MoE checkpoints are `Qwen4-*`; Qwen4Exp ones are `Qwen3.x-*`.
        .auto_by_model_id("qwen4", names::QWEN4)
        .auto_by_model_id("qwen3-coder", names::QWEN3_CODER)
        .auto_by_model_id("qwen3.5", names::QWEN3_CODER)
        .auto_by_model_id("qwq", names::QWEN3_JSON)
        .auto_by_model_id("qwen2.5", names::QWEN3_JSON)
        .auto_by_model_id("qwen3", names::QWEN3_JSON)
        .auto_by_model_id("hermes", names::HERMES)
        // Narrow to `internlm2` substring so it matches `internlm2-chat-7b`
        // and `internlm2_5-7b-chat` but NOT `internlm-chat-7b` (InternLM v1,
        // routes to Llama), `internlm3-*` (also Llama-architecture per
        // vllm/model_executor/models/registry.py:146), or `Intern-S1` /
        // `Intern-S1-Pro` (separate intern-s1 parser, see PR #40115).
        .auto_by_model_id("internlm2", names::INTERNLM)
        .auto_by_model_id("llama-4", names::LLAMA4_JSON)
        .auto_by_model_id("llama-3.2", names::LLAMA3_JSON)
        .auto_by_model_id("llama-3.1", names::LLAMA3_JSON)
        .auto_by_model_id("deepseek-r1", names::DEEPSEEK_V3)
        .auto_by_model_id("deepseek-v4.1", names::DEEPSEEK_V41)
        .auto_by_model_id("deepseek-v4", names::DEEPSEEK_V4)
        .auto_by_model_id("deepseek_v4", names::DEEPSEEK_V4)
        .auto_by_model_id("deepseek-v3.2", names::DEEPSEEK_V32)
        .auto_by_model_id("deepseek-v3.1", names::DEEPSEEK_V31)
        .auto_by_model_id("deepseek-v3", names::DEEPSEEK_V3)
        .auto_by_model_id("glm-5", names::GLM47)
        .auto_by_model_id("glm-4.7", names::GLM47)
        .auto_by_model_id("glm-4.6", names::GLM45)
        .auto_by_model_id("glm-4.5", names::GLM45)
        .auto_by_model_id("granite-4", names::GRANITE4)
        .auto_by_model_id("kimi-k2", names::KIMI_K2)
        .auto_by_model_id("minimax-m3", names::MINIMAX_M3)
        .auto_by_model_id("mm-m3", names::MINIMAX_M3)
        .auto_by_model_id("minimax", names::MINIMAX_M2)
        .auto_by_model_id("mm-m2", names::MINIMAX_M2)
        .auto_by_model_id("step-5", names::STEP5)
        .auto_by_model_id("step5", names::STEP5)
        .auto_by_model_id("seed-oss", names::SEED_OSS)
        .auto_by_model_id("seedoss", names::SEED_OSS)
        .auto_by_model_id("zaya", names::ZAYA);
}

impl ToolParserRegistry {
    /// Register `create` under `name`: a parser type's `create` function, or a
    /// closure for a parser built with captured configuration or of a type
    /// chosen at construction.
    pub fn register(
        &mut self,
        name: &str,
        create: impl Fn(ToolParserContext<'_>) -> vllm_parser::tool::Result<Box<dyn ToolParser>>
        + Send
        + Sync
        + 'static,
    ) -> &mut Self {
        self.insert(name, Arc::new(create))
    }

    /// Construct a parser from an exact name.
    pub fn create(
        &self,
        name: &str,
        tools: &[ChatTool],
        tokenizer: DynTokenizer,
    ) -> crate::Result<Box<dyn ToolParser>> {
        create(name, registered(self, "tool", name)?, tools, tokenizer)
    }
}

/// Build a tool parser with the creator resolved for `name`.
pub(crate) fn create(
    name: &str,
    creator: &ToolParserCreator,
    tools: &[ChatTool],
    tokenizer: DynTokenizer,
) -> crate::Result<Box<dyn ToolParser>> {
    creator.as_ref()(ToolParserContext { tools, tokenizer }).map_err(|error| {
        crate::Error::ParserInitialization {
            kind: "tool",
            name: name.to_string(),
            error: error.into(),
        }
    })
}

#[cfg(test)]
mod tests;
