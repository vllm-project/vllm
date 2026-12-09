// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Kimi: the K3 renderer, the `kimi_k3` unified parser, and the K2 tool and
//! reasoning parsers.

use vllm_chat::ModelRegistry;

use self::reasoning::kimi::KimiReasoningParser;
use self::reasoning::kimi_k2::KimiK2ReasoningParser;
use self::renderer::{KIMI_K31_MODEL_TYPE, KimiK3ChatRenderer};
use self::tool::kimi_k2::KimiK2ToolParser;
use self::unified::kimi_k3::KimiK3UnifiedParser;

mod reasoning {
    pub(super) mod kimi;
    pub(super) mod kimi_k2;
}
mod renderer;
mod tool {
    pub(super) mod kimi_k2;
}
mod unified {
    pub(super) mod kimi_k3;
}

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
