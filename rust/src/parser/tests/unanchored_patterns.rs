// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Verifies that unanchored JSON Schema `pattern` constraints behave as
//! substring matches under XGrammar across both JSON Schema and raw-string
//! tool-argument output grammars.

use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;

use serde_json::json;
use vllm_parser::output_grammar::{BuiltOutputGrammar, OutputGrammarContext, ToolStrictLevel};
use vllm_parser::tool::Tool;
use vllm_parser::unified::{KimiK3UnifiedParser, UnifiedParser as _};
use vllm_tokenizer::test_utils::TestTokenizer;
use xgrammar_structural_tag::ToolChoice;
use xgrammar_structural_tag::format::Format;

const TOOLS_OPEN: &str = "<|open|>tools<|sep|>";
const TOOLS_CLOSE: &str = "<|close|>tools<|sep|>";
const CALL_OPEN: &str = r#"<|open|>call tool="search" index="1"<|sep|>"#;
const ARG_OPEN: &str = r#"<|open|>argument key="query" type="string"<|sep|>"#;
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

fn kimi_tool_grammar(pattern: &str) -> Format {
    let tools = vec![Tool {
        name: "search".to_string(),
        description: None,
        parameters: json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "pattern": pattern }
            },
            "required": ["query"],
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
            parallel_tool_calls: false,
            answer: None,
            commentary: None,
        })
        .unwrap()
        .unwrap()
        .format
}

fn json_schema_grammar(pattern: &str) -> Format {
    BuiltOutputGrammar::final_output_only(Format::json_schema(json!({
        "type": "object",
        "properties": {
            "query": { "type": "string", "pattern": pattern }
        },
        "required": ["query"],
        "additionalProperties": false
    })))
    .format
}

fn wrap_xtml(value: &str) -> String {
    format!("{TOOLS_OPEN}{CALL_OPEN}{ARG_OPEN}{value}{ARG_CLOSE}{CALL_CLOSE}{TOOLS_CLOSE}")
}

fn wrap_json(value: &str) -> String {
    serde_json::to_string(&json!({ "query": value })).unwrap()
}

struct PatternSpec {
    name: &'static str,
    pattern: &'static str,
    values: &'static [(&'static str, bool)],
}

#[test]
fn xgrammar_treats_unanchored_patterns_as_substring_matches() {
    let specs = [
        PatternSpec {
            name: "non_whitespace",
            pattern: r"\S",
            values: &[("消", true), ("消耗", true), ("   ", false), ("", false)],
        },
        PatternSpec {
            name: "substring_literal",
            pattern: "foo",
            values: &[("foo", true), ("xfooy", true), ("bar", false)],
        },
        PatternSpec {
            name: "anchored_exact",
            pattern: "^[a-z]+$",
            values: &[("abc", true), ("Abc", false), ("a1", false)],
        },
        PatternSpec {
            name: "mixed_branch_anchors",
            pattern: "^a|b$",
            values: &[
                ("a", true),
                ("a1", true),
                ("b", true),
                ("1b", true),
                ("1a1", false),
                ("1b1", false),
            ],
        },
        PatternSpec {
            name: "both_branches_anchored",
            pattern: "^a$|^b$",
            values: &[("a", true), ("b", true), ("ab", false), ("xa", false)],
        },
        PatternSpec {
            name: "escaped_class_first",
            pattern: r"[\d]{4}",
            values: &[("2026", true), ("INV-2026-A", true), ("INV-20-A", false)],
        },
        PatternSpec {
            name: "grouped_non_capturing_anchors",
            pattern: "(?:^foo|bar$)",
            values: &[
                ("foo", true),
                ("fooy", true),
                ("bar", true),
                ("xbar", true),
                ("xfooy", false),
                ("xbarz", false),
            ],
        },
        PatternSpec {
            name: "grouped_capturing_anchors",
            pattern: "(^foo|bar$)",
            values: &[
                ("foo", true),
                ("fooy", true),
                ("bar", true),
                ("xbar", true),
                ("xfooy", false),
                ("xbarz", false),
            ],
        },
    ];

    let mut cases = Vec::new();
    for spec in &specs {
        let json_inputs: Vec<_> =
            spec.values.iter().map(|&(value, ok)| json!([wrap_json(value), ok])).collect();
        cases.push(json!({
            "name": format!("json_schema_{}", spec.name),
            "format": json_schema_grammar(spec.pattern),
            "inputs": json_inputs,
        }));

        let xtml_inputs: Vec<_> =
            spec.values.iter().map(|&(value, ok)| json!([wrap_xtml(value), ok])).collect();
        cases.push(json!({
            "name": format!("xtml_{}", spec.name),
            "format": kimi_tool_grammar(spec.pattern),
            "inputs": xtml_inputs,
        }));
    }

    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/unanchored_patterns.py");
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
        "unanchored pattern check failed: status={:?}\nstdout:\n{}\nstderr:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}
