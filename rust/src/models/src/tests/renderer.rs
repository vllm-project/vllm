// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_chat::{RendererRegistry, RendererSelection};

fn builtin() -> RendererRegistry {
    crate::registry().renderers
}

fn resolved_name(registry: &RendererRegistry, selection: &str, model_type: &str) -> String {
    let selection = selection.parse().unwrap();
    match registry.resolve(&selection, model_type, "test-model").unwrap() {
        Some((name, _)) => name.to_string(),
        None => RendererSelection::HF_LITERAL.to_string(),
    }
}

#[test]
fn auto_resolves_glm5_next_from_model_type_only() {
    // GLM-5.3 shares `glm_moe_dsa` with GLM-5 through GLM-5.2, whose
    // templates differ, so it needs an explicit `glm5_next`.
    assert_eq!(resolved_name(&builtin(), "auto", "glm5_next"), "glm5_next");
    assert_eq!(resolved_name(&builtin(), "auto", "glm_moe_dsa"), "hf");
}

#[test]
fn auto_resolves_looped_inkling2_to_inkling() {
    assert_eq!(
        resolved_name(&builtin(), "auto", "inkling2_loop"),
        "inkling"
    );
}

#[test]
fn auto_resolves_ergo_from_model_type() {
    assert_eq!(resolved_name(&builtin(), "auto", "ergo"), "ergo");
}
