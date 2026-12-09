// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Hermes: the `hermes` tool parser, which fine-tunes of other base models
//! reuse by name.

use vllm_chat::ModelRegistry;

use self::tool::hermes::HermesToolParser;

mod tool {
    pub(super) mod hermes;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register("hermes", HermesToolParser::create)
        .auto_by_model_id("hermes", "hermes");
}
