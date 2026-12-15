// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! vLLM's own per-model serving defaults.

use super::{MmModality, MultimodalRegistry};

/// Register the default item limits.
pub(crate) fn register_builtin(registry: &mut MultimodalRegistry) {
    // The video limit of Python's `Qwen3VLProcessingInfo`, for the model types
    // it serves.
    for model_type in [
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
        "qwen4_moe",
    ] {
        registry.set_default_item_limit(model_type, MmModality::Video, 32);
    }
}
