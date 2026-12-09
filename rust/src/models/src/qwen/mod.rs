// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Qwen: the Qwen4 renderer, the Qwen tool and reasoning parsers, and the
//! multimodal entries of the Qwen-VL lineage.

use vllm_chat::ModelRegistry;
use vllm_chat::multimodal::MmModality;

use self::reasoning::qwen3::Qwen3ReasoningParser;
use self::reasoning::qwen4::Qwen4ReasoningParser;
use self::renderer::Qwen4ChatRenderer;
use self::tool::qwen::Qwen3JsonToolParser;

// The Qwen Coder XML tool format, exported to the families that adopt it with
// their own markers (MiMo, Seed-OSS, Step 5).
pub(crate) use self::tool::qwen_coder::{Qwen3CoderToolParser, QwenCoderConfig};

mod reasoning {
    pub(super) mod qwen3;
    pub(super) mod qwen4;
}
mod renderer;
mod tool {
    pub(super) mod qwen;
    pub(super) mod qwen_coder;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .renderers
        .register("qwen4", Qwen4ChatRenderer::create)
        .auto_by_model_type("qwen4_moe", "qwen4");
    registry
        .tool_parsers
        .register("qwen3_coder", Qwen3CoderToolParser::create)
        .register("qwen3_xml", Qwen3CoderToolParser::create)
        .register("qwen4", Qwen3CoderToolParser::create)
        .register("qwen3_json", Qwen3JsonToolParser::create)
        // Qwen4 MoE checkpoints are `Qwen4-*`; Qwen4Exp ones are `Qwen3.x-*`.
        .auto_by_model_id("qwen4", "qwen4")
        .auto_by_model_id("qwen3-coder", "qwen3_coder")
        .auto_by_model_id("qwen3.5", "qwen3_coder")
        .auto_by_model_id("qwq", "qwen3_json")
        .auto_by_model_id("qwen2.5", "qwen3_json")
        .auto_by_model_id("qwen3", "qwen3_json");
    registry
        .reasoning_parsers
        .register("qwen3", Qwen3ReasoningParser::create)
        .register("qwen4", Qwen4ReasoningParser::create)
        // QwQ uses DeepSeek-R1's format, under the `deepseek` family's name.
        .auto_by_model_id("qwq", "deepseek_r1")
        .auto_by_model_id("qwen4", "qwen4")
        .auto_by_model_id("qwen3", "qwen3");
    registry
        .multimodal
        // Qwen4 MoE ships Qwen4Exp's vision tower and preprocessing unchanged.
        .alias_model_type("qwen4_moe", "qwen4_exp");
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
        registry.multimodal.set_default_item_limit(model_type, MmModality::Video, 32);
    }
}
