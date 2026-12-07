// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Seed-OSS: the `seed_oss` tool and reasoning parsers.

use vllm_chat::ModelRegistry;
use vllm_parser::reasoning::SeedOssReasoningParser;
use vllm_parser::tool::SeedOssToolParser;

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
