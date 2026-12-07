// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Kimi: the K3 renderer, the `kimi_k3` unified parser, and the K2 tool and
//! reasoning parsers.

use vllm_chat::ModelRegistry;
use vllm_parser::reasoning::{KimiK2ReasoningParser, KimiReasoningParser};
use vllm_parser::tool::KimiK2ToolParser;
use vllm_parser::unified::KimiK3UnifiedParser;

use self::renderer::{KIMI_K31_MODEL_TYPE, KimiK3ChatRenderer};

mod renderer;

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .renderers
        .register("kimi_k3", KimiK3ChatRenderer::create)
        .auto_by_model_type("kimi_k3", "kimi_k3")
        .auto_by_model_type(KIMI_K31_MODEL_TYPE, "kimi_k3");
    registry
        .tool_parsers
        .register("kimi_k2", KimiK2ToolParser::create)
        .auto_by_model_id("kimi-k2", "kimi_k2");
    registry
        .reasoning_parsers
        .register("kimi", KimiReasoningParser::create)
        .register("kimi_k2", KimiK2ReasoningParser::create)
        .auto_by_model_id("kimi-k2", "kimi_k2")
        .auto_by_model_id("kimi", "kimi");
    registry
        .unified_parsers
        .register("kimi_k3", KimiK3UnifiedParser::create)
        .auto_by_model_id("kimi-k3", "kimi_k3")
        .auto_by_model_id("kimi_k3", "kimi_k3");
    registry
        .multimodal
        // Kimi K3.1 ships K3's vision tower and preprocessing unchanged.
        .alias_model_type("kimi_k31", "kimi_k3");
}
