// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Llama 3 and 4: the JSON tool parsers.

use vllm_chat::ModelRegistry;
use vllm_parser::tool::Llama3JsonToolParser;

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register("llama3_json", Llama3JsonToolParser::create)
        .register("llama4_json", Llama3JsonToolParser::create)
        .auto_by_model_id("llama-4", "llama4_json")
        .auto_by_model_id("llama-3.2", "llama3_json")
        .auto_by_model_id("llama-3.1", "llama3_json");
}
