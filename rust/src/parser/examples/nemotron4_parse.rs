// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Exercise the native output parser with a real checkpoint tokenizer, without an engine.
//! Run `cargo run -p vllm-parser --example nemotron4_parse -- /path/to/tokenizer.json`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};
use vllm_parser::tool::Tool;
use vllm_parser::unified::{
    Nemotron4UnifiedParser, UnifiedParser, UnifiedParserEvent, UnifiedParserOutput,
};
use vllm_tokenizer::{DynTokenizer, HuggingFaceTokenizer};

fn parse(tok: &DynTokenizer, ids: &[u32], chunk: usize) -> Value {
    let tools = [Tool {
        name: "f".into(),
        description: None,
        parameters: json!({"type":"object","properties":{"cmd":{"type":"string"}}}),
        strict: None,
        defer_loading: None,
    }];
    let prompt = [tok.token_to_id("<think>").expect("think token")];
    let mut parser = Nemotron4UnifiedParser::new(&tools, tok.clone()).unwrap();
    parser.initialize(&prompt).unwrap();
    let mut decoder = tok.create_decode_stream(&prompt, false, 0);
    let mut output = UnifiedParserOutput::default();
    for group in ids.chunks(chunk) {
        for id in group {
            decoder.push_token(*id).unwrap();
        }
        if let Some(delta) = decoder.next_chunk() {
            parser.parse_into(delta, &mut output).unwrap();
        }
    }
    if let (Some(delta), _) = decoder.flush(None).unwrap() {
        parser.parse_into(delta, &mut output).unwrap();
    }
    output.append(parser.finish().unwrap());
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut calls: BTreeMap<usize, (String, String)> = BTreeMap::new();
    for event in output.events {
        match event {
            UnifiedParserEvent::Reasoning(dt) => reasoning.push_str(&dt.text),
            UnifiedParserEvent::Text(text) => content.push_str(&text),
            UnifiedParserEvent::ToolCall(call) => {
                let entry = calls.entry(call.tool_index).or_default();
                if let Some(name) = call.name {
                    entry.0.push_str(&name);
                }
                entry.1.push_str(&call.arguments);
            }
        }
    }
    let calls: Vec<_> = calls
        .into_values()
        .map(|(name, args)| json!([name, serde_json::from_str::<Value>(&args).unwrap()]))
        .collect();
    json!([reasoning, content, calls])
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: nemotron4_parse TOKENIZER_JSON");
    let tok: DynTokenizer = Arc::new(HuggingFaceTokenizer::new_hf(Path::new(&path)).unwrap());
    let call = "<tool_call>\n<function=f>\n<parameter=cmd>\necho ok\n</parameter>\n</function>\n</tool_call>";
    let cases = [
        (
            "trailing call",
            tok.encode(&format!("Plan.{call}"), false).unwrap(),
            json!(["Plan.","",[["f",{"cmd":"echo ok"}]]]),
        ),
        (
            "draft call",
            tok.encode(&format!("Plan.{call} A draft.</think>Final."), false).unwrap(),
            json!([format!("Plan.{call} A draft."), "Final.", []]),
        ),
        (
            "quoted call",
            {
                let mut ids = tok.encode("Plan.</think>", false).unwrap();
                ids.extend(tok.encode_ordinary(call).unwrap());
                ids
            },
            json!(["Plan.", call, []]),
        ),
    ];
    for (name, ids, expected) in cases {
        for chunk in [1, 3, ids.len()] {
            assert_eq!(parse(&tok, &ids, chunk), expected, "{name}, chunk {chunk}");
        }
    }
    println!("3 protocol cases x 3 chunk sizes passed with the checkpoint tokenizer");
}
