// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Muse Spark: the `muse` unified parser and the Muse Spark multimodal spec.

use vllm_chat::ModelRegistry;

use self::unified::muse::MuseUnifiedParser;

mod multimodal {
    pub(super) mod muse_spark;
    #[cfg(test)]
    mod tests;
}
mod unified {
    pub(super) mod muse;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .unified_parsers
        .register("muse", MuseUnifiedParser::create)
        // The parser name of the original Muse Spark plugin.
        .alias("musespark", "muse")
        .auto_by_model_id("muse-spark", "muse");
    registry.multimodal.register(&multimodal::muse_spark::MuseSparkSpec);
}
