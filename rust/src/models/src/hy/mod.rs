// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! HY: the HY3 and HY4 unified parsers and the HY4-VL multimodal spec.

use vllm_chat::ModelRegistry;
use vllm_parser::unified::{HyV3UnifiedParser, HyV4UnifiedParser};

mod multimodal {
    pub(super) mod hy_v4_vl;
    #[cfg(test)]
    mod tests;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .unified_parsers
        .register("hy_v3", HyV3UnifiedParser::create)
        .register("hy_v4", HyV4UnifiedParser::create)
        .auto_by_model_id("hy3", "hy_v3")
        .auto_by_model_id("hy4", "hy_v4");
    registry.multimodal.register(&multimodal::hy_v4_vl::Hy4VLSpec);
}
