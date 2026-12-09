// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! GLM: the GLM-5.3 renderer, and the GLM-4.5 and GLM-4.7 tool and reasoning
//! parsers.

use vllm_chat::ModelRegistry;
use vllm_parser::reasoning::{Glm45ReasoningParser, Glm47ReasoningParser};
use vllm_parser::tool::{Glm45MoeToolParser, Glm47MoeToolParser};

use self::renderer::{GLM5_NEXT_MODEL_TYPE, Glm5NextChatRenderer};

mod renderer;

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .renderers
        // GLM-5.3 shares `glm_moe_dsa` with GLM-5 through GLM-5.2, whose
        // templates differ, so only its multimodal `glm5_next` maps here.
        .register("glm5_next", Glm5NextChatRenderer::create)
        .auto_by_model_type(GLM5_NEXT_MODEL_TYPE, "glm5_next");
    registry
        .tool_parsers
        .register("glm45", Glm45MoeToolParser::create)
        .register("glm47", Glm47MoeToolParser::create)
        .auto_by_model_id("glm-5", "glm47")
        .auto_by_model_id("glm-4.7", "glm47")
        .auto_by_model_id("glm-4.6", "glm45")
        .auto_by_model_id("glm-4.5", "glm45");
    registry
        .reasoning_parsers
        .register("glm45", Glm45ReasoningParser::create)
        .register("glm47", Glm47ReasoningParser::create)
        .auto_by_model_id("glm-5", "glm47")
        .auto_by_model_id("glm-4.7", "glm47")
        .auto_by_model_id("glm-4.6", "glm45")
        .auto_by_model_id("glm-4.5", "glm45");
}
