// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Step: the Step3, Step3.5, and Step5 reasoning parsers, the `step5` tool
//! parser, and the Step3-VL multimodal spec.

use vllm_chat::ModelRegistry;
use vllm_parser::reasoning::{
    DeepSeekV3ReasoningParser, Step3ReasoningParser, Step3p5ReasoningParser,
};

use self::tool::step5::Step5ToolParser;

mod multimodal {
    pub(super) mod step3_vl;
    #[cfg(test)]
    mod tests;
}
mod tool {
    pub(super) mod step5;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register("step5", Step5ToolParser::create)
        .auto_by_model_id("step-5", "step5")
        .auto_by_model_id("step5", "step5");
    registry
        .reasoning_parsers
        .register("step3", Step3ReasoningParser::create)
        .register("step3p5", Step3p5ReasoningParser::create)
        .register("step5", DeepSeekV3ReasoningParser::create)
        // step3p5 patterns must precede `step3`: substring matching would
        // otherwise route step3p5 IDs to step3.
        .auto_by_model_id("step-3p5", "step3p5")
        .auto_by_model_id("step3p5", "step3p5")
        .auto_by_model_id("step-3.5", "step3p5")
        .auto_by_model_id("step3", "step3")
        .auto_by_model_id("step-5", "step5")
        .auto_by_model_id("step5", "step5");
    registry.multimodal.register(&multimodal::step3_vl::Step3VLVisionSpec);
}
