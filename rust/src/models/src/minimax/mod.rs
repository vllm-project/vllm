// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! MiniMax M2 and M3: the tool and reasoning parsers.

use vllm_chat::ModelRegistry;

use self::reasoning::minimax_m2::MiniMaxM2ReasoningParser;
use self::reasoning::minimax_m3::MiniMaxM3ReasoningParser;
use self::tool::minimax_m2::MinimaxM2ToolParser;
use self::tool::minimax_m3::MinimaxM3ToolParser;

mod reasoning {
    pub(super) mod minimax_m2;
    pub(super) mod minimax_m3;
}
mod tool {
    pub(super) mod minimax_m2;
    pub(super) mod minimax_m3;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register("minimax_m2", MinimaxM2ToolParser::create)
        .register("minimax_m3", MinimaxM3ToolParser::create)
        .auto_by_model_id("minimax-m3", "minimax_m3")
        .auto_by_model_id("mm-m3", "minimax_m3")
        .auto_by_model_id("minimax", "minimax_m2")
        .auto_by_model_id("mm-m2", "minimax_m2");
    registry
        .reasoning_parsers
        .register("minimax_m2", MiniMaxM2ReasoningParser::create)
        .register("minimax_m3", MiniMaxM3ReasoningParser::create)
        .auto_by_model_id("minimax-m3", "minimax_m3")
        .auto_by_model_id("mm-m3", "minimax_m3")
        .auto_by_model_id("minimax", "minimax_m2")
        .auto_by_model_id("mm-m2", "minimax_m2");
}
