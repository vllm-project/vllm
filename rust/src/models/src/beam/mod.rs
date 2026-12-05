// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Beam: the `beam` unified parser.

use vllm_chat::ModelRegistry;

use self::unified::beam::BeamUnifiedParser;

mod unified {
    pub(super) mod beam;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry.unified_parsers.register("beam", BeamUnifiedParser::create);
}
