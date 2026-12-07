// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Ergo: the `ergo` renderer and unified parser.

use vllm_chat::ModelRegistry;
use vllm_parser::unified::ErgoUnifiedParser;

use self::renderer::ErgoChatRenderer;

mod renderer;

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .renderers
        .register("ergo", ErgoChatRenderer::create)
        .auto_by_model_type("ergo", "ergo");
    registry
        .unified_parsers
        .register("ergo", ErgoUnifiedParser::create)
        .auto_by_model_id("amazon-fmr/ergo", "ergo");
}
