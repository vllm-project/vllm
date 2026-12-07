// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_chat::ParserSelection;

use crate::registry;

#[test]
fn validate_parser_overrides_accepts_registered_names() {
    registry()
        .validate_parser_overrides(
            &ParserSelection::Explicit("llama3_json".to_string()),
            &ParserSelection::Explicit("qwen3".to_string()),
        )
        .unwrap();
}

#[test]
fn validate_parser_overrides_accepts_explicit_kimi_k3() {
    let selection = ParserSelection::Explicit("kimi_k3".to_string());
    registry().validate_parser_overrides(&selection, &selection).unwrap();
}
