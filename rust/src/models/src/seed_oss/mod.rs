// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Seed-OSS: the `seed_oss` tool and reasoning parsers.

use vllm_chat::ModelRegistry;

use self::reasoning::seed_oss::SeedOssReasoningParser;
use self::tool::seed_oss::SeedOssToolParser;

mod reasoning {
    pub(super) mod seed_oss;
}
mod tool {
    pub(super) mod seed_oss;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register("seed_oss", SeedOssToolParser::create)
        .auto_by_model_id("seed-oss", "seed_oss")
        .auto_by_model_id("seedoss", "seed_oss");
    registry
        .reasoning_parsers
        .register("seed_oss", SeedOssReasoningParser::create)
        .auto_by_model_id("seed-oss", "seed_oss")
        .auto_by_model_id("seedoss", "seed_oss");
}
