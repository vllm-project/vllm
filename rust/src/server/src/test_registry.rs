// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The model registry of the server tests: stand-in parsers built from
//! `vllm-parser` building blocks, registered under the names and model-ID
//! rules the tests select. The server tests exercise generic behavior, so
//! they do not depend on the model families of `vllm-models`.

use vllm_chat::ModelRegistry;
use vllm_parser::output_grammar::{self, OutputGrammarContext};
use vllm_parser::reasoning::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta, ReasoningParser,
    ReasoningParserContext,
};
use vllm_parser::tool::json::{JsonToolCallConfig, JsonToolCallParser, JsonToolCallWhitespace};
use vllm_parser::tool::{StructuralTagBuilder, ToolParser, ToolParserEvent, ToolParserOutput};
use vllm_tokenizer::DecodedText;
use xgrammar_structural_tag::Model;
use xgrammar_structural_tag::format::Format;

/// JSON tool calls wrapped in `<tool_call>` tags, one call per tag, with
/// optional whitespace around the JSON body.
const COMPACT_JSON_CONFIG: JsonToolCallConfig = JsonToolCallConfig {
    parser_name: "test JSON",
    start_marker: "<tool_call>",
    framed_start_marker: None,
    end_marker: "</tool_call>",
    marker_whitespace: JsonToolCallWhitespace::Optional,
    delimiter: None,
    name_key: "name",
    arguments_key: &["arguments"],
};

/// JSON tool calls wrapped in `<tool_call>` tags on their own lines, the
/// framing chat templates emit after visible text.
const FRAMED_JSON_CONFIG: JsonToolCallConfig = JsonToolCallConfig {
    parser_name: "test framed JSON",
    framed_start_marker: Some("\n<tool_call>"),
    marker_whitespace: JsonToolCallWhitespace::Exact("\n"),
    ..COMPACT_JSON_CONFIG
};

/// A JSON tool parser with the structural tag of a matching format.
struct JsonToolParser {
    inner: JsonToolCallParser,
    structural_tag: Model,
    /// IDs of the calls seen so far, `functions.{name}:{index}`, when the
    /// parser reports IDs the way models that generate their own do.
    ids: Option<Vec<String>>,
}

impl JsonToolParser {
    fn new(config: JsonToolCallConfig, structural_tag: Model, report_ids: bool) -> Self {
        Self {
            inner: JsonToolCallParser::new(config),
            structural_tag,
            ids: report_ids.then(Vec::new),
        }
    }

    fn clear_ids(&mut self) {
        if let Some(ids) = &mut self.ids {
            ids.clear();
        }
    }

    fn record_ids(&mut self, events: &[ToolParserEvent]) {
        let Some(ids) = &mut self.ids else {
            return;
        };
        for event in events {
            if let ToolParserEvent::ToolCall(call) = event
                && let Some(name) = &call.name
            {
                ids.push(format!("functions.{name}:{}", call.tool_index));
            }
        }
    }
}

impl ToolParser for JsonToolParser {
    fn structural_tag_builder(&self) -> Option<&dyn StructuralTagBuilder> {
        Some(self.structural_tag.builder())
    }

    fn tool_call_id(&self, tool_index: usize) -> Option<&str> {
        self.ids.as_ref()?.get(tool_index).map(String::as_str)
    }

    fn parse_into(
        &mut self,
        chunk: DecodedText,
        output: &mut ToolParserOutput,
    ) -> vllm_parser::tool::Result<()> {
        let start = output.events.len();
        self.inner.parse_into(chunk, output)?;
        self.record_ids(&output.events[start..]);
        Ok(())
    }

    /// Like `reset`, a successful `finish` ends the turn and forgets the IDs.
    fn finish(&mut self) -> vllm_parser::tool::Result<ToolParserOutput> {
        let output = self.inner.finish()?;
        self.clear_ids();
        Ok(output)
    }

    fn reset(&mut self) -> String {
        self.clear_ids();
        self.inner.reset()
    }
}

/// Reasoning between `<think>` and `</think>`, each on its own line.
struct ThinkReasoningParser {
    inner: DelimitedReasoningParser,
}

impl ThinkReasoningParser {
    fn create(
        ctx: ReasoningParserContext,
    ) -> vllm_parser::reasoning::Result<Box<dyn ReasoningParser>> {
        Ok(Box::new(Self {
            inner: DelimitedReasoningParserBuilder::new(ctx.tokenizer, "<think>", "</think>")
                .with_after_start("\n")
                .with_before_end("\n")
                .with_after_end("\n\n")
                .build()?,
        }))
    }
}

impl ReasoningParser for ThinkReasoningParser {
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> vllm_parser::reasoning::Result<()> {
        self.inner.initialize(prompt_token_ids)
    }

    fn wrap_visible_format(
        &self,
        _ctx: &OutputGrammarContext<'_>,
        visible: &Format,
    ) -> output_grammar::Result<Option<Format>> {
        Ok(Some(self.inner.wrap_visible_format(visible)))
    }

    fn push(&mut self, delta: DecodedText) -> vllm_parser::reasoning::Result<ReasoningDelta> {
        Ok(self.inner.push(delta))
    }

    fn finish(&mut self) -> vllm_parser::reasoning::Result<ReasoningDelta> {
        Ok(self.inner.finish())
    }
}

/// The generic registry plus the stand-in parsers.
pub(crate) fn test_registry() -> ModelRegistry {
    let json = |config, structural_tag, report_ids| {
        move |_ctx: vllm_parser::tool::ToolParserContext<'_>| {
            let parser = JsonToolParser::new(config, structural_tag, report_ids);
            Ok(Box::new(parser) as Box<dyn ToolParser>)
        }
    };

    let mut registry = ModelRegistry::new();
    registry
        .tool_parsers
        .register("hermes", json(COMPACT_JSON_CONFIG, Model::Hermes, false))
        .register("qwen3_json", json(FRAMED_JSON_CONFIG, Model::Qwen3, false))
        .register(
            "json_with_ids",
            json(COMPACT_JSON_CONFIG, Model::Hermes, true),
        )
        .auto_by_model_id("tool-call-ids", "json_with_ids")
        .auto_by_model_id("qwen3", "qwen3_json");
    registry
        .reasoning_parsers
        .register("qwen3", ThinkReasoningParser::create)
        .auto_by_model_id("qwen3", "qwen3");
    registry
}
