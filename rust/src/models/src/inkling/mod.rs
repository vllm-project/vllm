// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Inkling: the `inkling` renderer and unified parser, and the Inkling2
//! multimodal spec.

use vllm_chat::ModelRegistry;

use self::renderer::{INKLING2_LOOP_MODEL_TYPE, INKLING2_MODEL_TYPE, InklingChatRenderer};
use self::unified::inkling::InklingUnifiedParser;

mod multimodal {
    pub(super) mod inkling2;
}
mod renderer;
mod unified {
    pub(super) mod inkling;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .renderers
        .register("inkling", InklingChatRenderer::create)
        .auto_by_model_type("inkling_mm_model", "inkling")
        .auto_by_model_type(INKLING2_MODEL_TYPE, "inkling")
        .auto_by_model_type(INKLING2_LOOP_MODEL_TYPE, "inkling");
    registry
        .unified_parsers
        .register("inkling", InklingUnifiedParser::create)
        .auto_by_model_id("inkling", "inkling");
    registry.multimodal.register(&multimodal::inkling2::Inkling2Spec);
}
