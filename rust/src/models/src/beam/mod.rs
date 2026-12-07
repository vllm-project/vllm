// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Beam: the `beam` unified parser.

use vllm_chat::ModelRegistry;
use vllm_parser::unified::BeamUnifiedParser;

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry.unified_parsers.register("beam", BeamUnifiedParser::create);
}
