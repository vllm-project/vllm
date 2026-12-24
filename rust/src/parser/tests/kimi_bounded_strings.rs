// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Verifies Kimi K3 bounded-string XTML output grammars against the real
//! XGrammar compiler and matcher.

use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;

use serde_json::json;
use vllm_parser::output_grammar::{OutputGrammarContext, ToolStrictLevel};
use vllm_parser::tool::Tool;
use vllm_parser::unified::{KimiK3UnifiedParser, UnifiedParser as _};
use vllm_tokenizer::test_utils::TestTokenizer;
use xgrammar_structural_tag::ToolChoice;

const ARG_CLOSE: &str = "<|close|>argument<|sep|>";
const CALL_CLOSE: &str = "<|close|>call<|sep|>";

fn tokenizer() -> Arc<TestTokenizer> {
    Arc::new(
        TestTokenizer::new()
            .with_special_token("<|open|>", 256)
            .with_special_token("<|close|>", 257)
            .with_special_token("<|sep|>", 258)
            .with_special_token("<|end_of_msg|>", 259),
    )
}

fn build_grammar(property: serde_json::Value) -> xgrammar_structural_tag::format::Format {
    let tools = vec![Tool {
        name: "get_weather".to_string(),
        description: None,
        parameters: json!({
            "type": "object",
            "properties": {"value": property},
            "required": ["value"],
            "additionalProperties": false
        }),
        strict: Some(true),
        defer_loading: None,
    }];
    let parser = KimiK3UnifiedParser::new(&tools, tokenizer()).unwrap();
    let choice = ToolChoice::required();
    parser
        .build_output_grammar(&OutputGrammarContext {
            tools: &tools,
            tool_choice: &choice,
            tool_strict_level: ToolStrictLevel::Function,
            parallel_tool_calls: true,
            answer: None,
            commentary: None,
        })
        .unwrap()
        .unwrap()
        .format
}

#[test]
fn xgrammar_enforces_kimi_bounded_strings() {
    let values = [
        "",
        "5",
        "abcde",
        "abcdef",
        "a",
        "ab",
        "abcd",
        "é🙂",
        "日本",
        "a\nb",
        "a < b",
        "<<<<a",
        "abc",
        "abcabc",
        " ",
        "A",
        "a<|close|>argument<|sep|>",
        "a<|close|>call<|sep|>",
    ];
    let mut cases = Vec::new();
    for (name, min, max, pattern) in [
        ("empty", 0, Some(0), None),
        ("five", 5, Some(5), None),
        ("unicode", 2, Some(4), None),
        ("lower", 3, None, None),
        ("pattern", 1, Some(4), Some("^[a-z]+$")),
        ("pattern_100", 1, Some(100), Some("^[a-z]+$")),
        ("non_prefix_pattern", 1, Some(5), Some("^(abc)+$")),
    ] {
        let mut schema = json!({"type": "string", "minLength": min});
        if let Some(max) = max {
            schema["maxLength"] = json!(max);
        }
        if let Some(pattern) = pattern {
            schema["pattern"] = json!(pattern);
        }
        for union in [false, true] {
            let property = if union {
                json!({"anyOf": [schema, {"type": "null"}]})
            } else {
                schema.clone()
            };
            let format = build_grammar(property);
            let mut checks = values
                .iter()
                .map(|value| {
                    let len = value.chars().count();
                    let pattern_ok = match pattern {
                        Some("^[a-z]+$") => {
                            !value.is_empty() && value.bytes().all(|b| b.is_ascii_lowercase())
                        }
                        Some("^(abc)+$") => {
                            !value.is_empty() && value.replace("abc", "").is_empty()
                        }
                        _ => true,
                    };
                    let no_close = !value.contains(ARG_CLOSE) && !value.contains(CALL_CLOSE);
                    json!([
                        value,
                        len >= min && max.is_none_or(|max| len <= max) && pattern_ok && no_close
                    ])
                })
                .collect::<Vec<_>>();
            if name == "pattern_100" {
                checks.push(json!(["a".repeat(100), true]));
                checks.push(json!(["a".repeat(101), false]));
            }
            cases.push(json!({"name": name, "format": format, "values": checks}));
        }
    }

    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/kimi_bounded_strings.py");
    let mut child = Command::new(&script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|error| panic!("failed to execute {:?}: {error}", script));
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&cases).unwrap())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "kimi bounded string check failed: status={:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}
