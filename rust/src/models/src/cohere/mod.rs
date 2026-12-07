// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Cohere Command: the `cohere_cmd` reasoning parser.

use vllm_chat::ModelRegistry;
use vllm_parser::reasoning::CohereCmdReasoningParser;

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .reasoning_parsers
        .register("cohere_cmd", CohereCmdReasoningParser::create)
        .auto_by_model_id("cohere", "cohere_cmd")
        .auto_by_model_id("command", "cohere_cmd");
}
