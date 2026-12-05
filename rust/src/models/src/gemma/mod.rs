// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Gemma 4: the `gemma4` unified parser.

use vllm_chat::ModelRegistry;

use self::unified::gemma4::Gemma4UnifiedParser;

mod unified {
    pub(super) mod gemma4;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .unified_parsers
        .register("gemma4", Gemma4UnifiedParser::create)
        .auto_by_model_id("gemma-4", "gemma4")
        .auto_by_model_id("gemma4", "gemma4");
}
