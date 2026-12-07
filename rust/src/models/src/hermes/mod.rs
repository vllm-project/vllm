// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Hermes: the `hermes` tool parser, which fine-tunes of other base models
//! reuse by name.

use vllm_chat::ModelRegistry;
use vllm_parser::tool::HermesToolParser;

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register("hermes", HermesToolParser::create)
        .auto_by_model_id("hermes", "hermes");
}
