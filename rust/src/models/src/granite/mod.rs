// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Granite 4: the `granite4` tool parser.

use vllm_chat::ModelRegistry;

use self::tool::granite4::Granite4ToolParser;

mod tool {
    pub(super) mod granite4;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register("granite4", Granite4ToolParser::create)
        .auto_by_model_id("granite-4", "granite4");
}
