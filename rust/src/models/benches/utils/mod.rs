// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// This module is shared by multiple benchmark targets.
// There could be false positives for unused code or imports, and fixing them would lead to some other benchmarks failing to compile.
#![allow(dead_code)]
#![allow(unused_imports)]

mod unified;

use std::sync::LazyLock;

pub(super) use unified::{attributed_chunks, feed_unified_parser};
use vllm_chat::ModelRegistry;
use vllm_parser::tool::test_utils::collect_stream;
use vllm_parser::tool::{Tool, ToolParser, ToolParserContext, ToolParserOutput};
use vllm_parser::unified::{HfTemplateError, UnifiedParser, UnifiedParserContext};
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{DecodedText, DynTokenizer};

/// The registry with every built-in family. Family parser types are private
/// to `vllm-models`, so benches construct parsers by registered name.
static REGISTRY: LazyLock<ModelRegistry> = LazyLock::new(vllm_models::registry);

/// Create the tool parser registered as `name`.
pub(super) fn create_tool_parser(
    name: &str,
    ctx: ToolParserContext<'_>,
) -> vllm_parser::tool::Result<Box<dyn ToolParser>> {
    let create = REGISTRY.tool_parsers.get(name).expect("registered tool parser");
    create(ctx)
}

/// Create the unified parser registered as `name`, for a model without a
/// `response_template`.
pub(super) fn create_unified_parser(
    name: &str,
    tools: &[Tool],
    tokenizer: DynTokenizer,
) -> vllm_parser::unified::Result<Box<dyn UnifiedParser>> {
    let create = REGISTRY.unified_parsers.get(name).expect("registered unified parser");
    create(UnifiedParserContext {
        tools,
        tokenizer,
        response_template: &Err(HfTemplateError::Missing),
    })
}

/// A tokenizer for parsers that do not resolve any tokens.
pub(super) fn test_tokenizer() -> DynTokenizer {
    std::sync::Arc::new(TestTokenizer::new())
}

pub(super) fn feed_parser(parser: &mut dyn ToolParser, chunks: &[&str]) -> (String, usize) {
    let result = collect_stream(parser, chunks);
    (result.normal_text(), result.calls().len())
}

/// Feed token-attributed chunks (see [`attributed_chunks`]) through a tool
/// parser and return its normal text and call count.
pub(super) fn feed_attributed_parser(
    parser: &mut dyn ToolParser,
    chunks: Vec<DecodedText>,
) -> (String, usize) {
    let mut output = ToolParserOutput::default();
    for chunk in chunks {
        parser.parse_into(chunk, &mut output).expect("chunk should parse");
    }
    output.append(parser.finish().expect("stream should finish"));
    let output = output.coalesce();
    (output.normal_text(), output.calls().len())
}
