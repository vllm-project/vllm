// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Helpers for testing tool parsers.

use std::sync::Arc;

use serde_json::json;
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{DecodedText, DynTokenizer, Tokenizer};

use super::{ToolParser, ToolParserContext, ToolParserOutput};
use crate::tool::Tool;

/// Build a reusable set of function tools for parser unit tests.
pub fn test_tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "get_weather".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "location": { "type": "string" },
                    "city": { "type": "string" },
                    "state": { "type": "string" },
                    "unit": { "type": "string" },
                    "date": { "type": "string" },
                    "days": { "type": "integer" }
                }
            }),
            strict: None,
            defer_loading: None,
        },
        Tool {
            name: "add".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "x": { "type": "integer" },
                    "y": { "type": "integer" }
                }
            }),
            strict: None,
            defer_loading: None,
        },
        Tool {
            name: "convert".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "whole": { "type": "number" },
                    "flag": { "type": "boolean" },
                    "payload": { "type": "object" },
                    "items": { "type": "array" },
                    "empty": { "type": "string" }
                }
            }),
            strict: None,
            defer_loading: None,
        },
        Tool {
            name: "calculate_area".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "shape": { "type": "string" },
                    "dimensions": { "type": "object" },
                    "precision": { "type": "integer" }
                }
            }),
            strict: None,
            defer_loading: None,
        },
        Tool {
            name: "update_record".to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": {
                    "data": {
                        "anyOf": [
                            { "type": "object" },
                            { "type": "null" }
                        ]
                    }
                }
            }),
            strict: None,
            defer_loading: None,
        },
    ]
}

/// A tokenizer for parsers that do not resolve any tokens.
pub fn test_tokenizer() -> DynTokenizer {
    Arc::new(TestTokenizer::new())
}

/// Push chunks through a streaming parser and coalesce its tool-call deltas.
///
/// Panics if there are any parsing errors along the way.
pub fn collect_stream<T: ToolParser + ?Sized>(parser: &mut T, chunks: &[&str]) -> ToolParserOutput {
    let mut output = ToolParserOutput::default();
    for chunk in chunks {
        parser.parse_into(DecodedText::unattributed(*chunk), &mut output).unwrap();
    }
    output.append(parser.finish().unwrap());
    output.coalesce()
}

/// Run token IDs through the real incremental decoder to obtain attributed
/// output, as the frontend does.
pub fn decode_ids(tokenizer: &dyn Tokenizer, ids: &[u32]) -> DecodedText {
    let mut decoder = tokenizer.create_decode_stream(&[], false, 0);
    for &id in ids {
        decoder.push_token(id).unwrap();
    }
    decoder.flush(None).unwrap().1
}

/// Push chunks through a streaming parser as the frontend delivers them, and
/// coalesce its tool-call deltas.
///
/// The concatenated chunks are encoded with the added tokens of `tokenizer`
/// and decoded once, then split at the chunk boundaries, so a marker split
/// across chunks keeps its token anchor.
///
/// Panics if there are any parsing errors along the way.
pub fn collect_attributed_stream<T: ToolParser + ?Sized>(
    parser: &mut T,
    tokenizer: &dyn Tokenizer,
    chunks: &[&str],
) -> ToolParserOutput {
    let mut rest = decode_ids(
        tokenizer,
        &tokenizer.encode(&chunks.concat(), false).unwrap(),
    );
    let mut output = ToolParserOutput::default();
    for chunk in chunks {
        parser.parse_into(rest.drain_prefix(chunk.len()), &mut output).unwrap();
    }
    output.append(parser.finish().unwrap());
    output.coalesce()
}

/// Split text into chunks containing at most `chunk_chars` Unicode scalar
/// values.
pub fn split_by_chars(text: &str, chunk_chars: usize) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut count = 0;

    for (index, _) in text.char_indices() {
        if count == chunk_chars {
            chunks.push(&text[start..index]);
            start = index;
            count = 0;
        }
        count += 1;
    }

    if start < text.len() {
        chunks.push(&text[start..]);
    }

    chunks
}

/// Assert that `P` consumes the template `framing` before `call` together with
/// the call, keeps the whitespace of the text before it, at every split of the
/// wire, and leaves text that only starts like a call as text.
pub fn assert_tool_framing_preserves_body_whitespace(
    create: impl Fn(ToolParserContext<'_>) -> super::Result<Box<dyn ToolParser>>,
    framing: &str,
    call: &str,
) {
    assert_tool_framing_preserves_body_whitespace_with(create, TestTokenizer::new(), framing, call);
}

/// [`assert_tool_framing_preserves_body_whitespace`] for a parser that resolves
/// marker tokens from `tokenizer`, fed attributed output.
pub fn assert_tool_framing_preserves_body_whitespace_with(
    create: impl Fn(ToolParserContext<'_>) -> super::Result<Box<dyn ToolParser>>,
    tokenizer: TestTokenizer,
    framing: &str,
    call: &str,
) {
    let tokenizer: DynTokenizer = Arc::new(tokenizer);
    let collect_stream = |parser: &mut dyn ToolParser, chunks: &[&str]| {
        collect_attributed_stream(parser, tokenizer.as_ref(), chunks)
    };
    let body = "  before\n";
    let wire = format!("{body}{framing}{call}");
    for split in wire.char_indices().map(|(i, _)| i).chain(std::iter::once(wire.len())) {
        let mut parser = create(ToolParserContext {
            tools: &test_tools(),
            tokenizer: tokenizer.clone(),
        })
        .unwrap();
        let output = collect_stream(&mut *parser, &[&wire[..split], &wire[split..]]);
        assert_eq!(output.normal_text(), body, "split {split}");
        assert_eq!(output.calls().len(), 1, "split {split}");
        assert_eq!(output.calls()[0].name.as_deref(), Some("get_weather"));
    }
    let plain = "  no tool\n\n<to";
    let mut parser = create(ToolParserContext {
        tools: &test_tools(),
        tokenizer: tokenizer.clone(),
    })
    .unwrap();
    assert_eq!(collect_stream(&mut *parser, &[plain]).normal_text(), plain);
}
