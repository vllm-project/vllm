// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Mistral: the `mistral` tool and reasoning parsers.

use vllm_chat::ModelRegistry;
use vllm_parser::reasoning::MistralReasoningParser;
use vllm_parser::tool::MistralToolParser;

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register("mistral", MistralToolParser::create)
        .auto_by_model_id("mistral-", "mistral")
        .auto_by_model_id("mixtral-", "mistral");
    registry.reasoning_parsers.register("mistral", MistralReasoningParser::create);
}
