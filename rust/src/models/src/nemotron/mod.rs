// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Nemotron 3: the `nemotron_v3` reasoning parser.

use vllm_chat::ModelRegistry;
use vllm_parser::reasoning::NemotronV3ReasoningParser;

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .reasoning_parsers
        .register("nemotron_v3", NemotronV3ReasoningParser::create)
        .auto_by_model_id("nano", "nemotron_v3")
        .auto_by_model_id("nemotron", "nemotron_v3");
}
