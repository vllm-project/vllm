// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! InternLM2: the `internlm` tool parser.

use vllm_chat::ModelRegistry;

use self::tool::internlm2::Internlm2ToolParser;

mod tool {
    pub(super) mod internlm2;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        // Python's name for its InternLM2 parser.
        .register("internlm", Internlm2ToolParser::create)
        // `internlm2` only: InternLM v1 and v3 checkpoints use the Llama format,
        // and Intern-S1 has its own parser.
        .auto_by_model_id("internlm2", "internlm");
}
