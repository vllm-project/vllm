// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Streaming tool parsers for chat completions.

#[macro_use]
pub(crate) mod error;
mod arguments;
mod deepseek_dsml;
pub(crate) mod deepseek_json;
mod glm_xml;
mod hy;
pub(crate) mod json;
mod kimi_k2;
mod mimo;
mod minimax_m2;
mod minimax_m3;
mod mistral;
mod parameters;
mod qwen_coder;
mod seed_oss;
mod step5;
#[cfg(any(test, feature = "test-util"))]
pub mod test_utils;
use std::collections::{BTreeMap, btree_map};

pub use arguments::JsonStyle;
pub(crate) use arguments::OpenToolCall;
use auto_impl::auto_impl;
pub use deepseek_dsml::{DeepSeekV4ToolParser, DeepSeekV32ToolParser, DeepSeekV41ToolParser};
pub use deepseek_json::{DeepSeekV3ToolParser, DeepSeekV31ToolParser};
pub use error::{Result, ToolParserError};
pub use glm_xml::{Glm45MoeToolParser, Glm47MoeToolParser};
pub(crate) use hy::{HyDialect, HyToolMarkers, HyToolParser};
pub use json::{
    Granite4ToolParser, HermesToolParser, Internlm2ToolParser, Llama3JsonToolParser,
    Qwen3JsonToolParser,
};
pub use kimi_k2::KimiK2ToolParser;
pub use mimo::MiMoToolParser;
pub use minimax_m2::MinimaxM2ToolParser;
pub use minimax_m3::MinimaxM3ToolParser;
pub use mistral::MistralToolParser;
pub(crate) use parameters::{ToolSchemas, convert_integer_text, convert_number_text};
pub use qwen_coder::Qwen3CoderToolParser;
pub use seed_oss::SeedOssToolParser;
use serde::{Deserialize, Serialize};
use serde_json::Value;
pub use step5::Step5ToolParser;
use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::ToolChoice;
pub use xgrammar_structural_tag::builders::StructuralTagBuilder;
use xgrammar_structural_tag::format::Format;
use xgrammar_structural_tag::tool::{AllowedToolsMode, ToolChoiceValue};

use crate::output_grammar::{self, OutputGrammarContext, ToolStrictLevel};
use crate::utils;

/// One function-style tool made available to the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Value,
    pub strict: Option<bool>,
    /// Whether the tool's schema is loaded on demand (tool search). Only chat
    /// templates consume it; the tool stays callable for parsing and grammars.
    pub defer_loading: Option<bool>,
}

/// One tool-call update emitted while parsing assistant text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallDelta {
    /// Stable parser-local tool index for this call within one assistant turn.
    pub tool_index: usize,
    /// Function name, present on the first update for one tool call.
    pub name: Option<String>,
    /// Arguments text contributed by this update.
    pub arguments: String,
}

/// One ordered event emitted while parsing assistant text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolParserEvent {
    /// Plain assistant text that is not part of any tool call, with the
    /// attributions of the generated tokens that produced it.
    Text(DecodedText),
    /// A tool-call update extracted from assistant text.
    ToolCall(ToolCallDelta),
    /// The parser saw the end of a complete call.
    ToolCallEnd {
        tool_index: usize,
        /// Replace the accumulated arguments when a parameter occurred twice.
        arguments: Option<String>,
    },
}

/// Result of advancing tool parsing with one assistant-text input.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolParserOutput {
    /// Ordered parser events committed by this input.
    pub events: Vec<ToolParserEvent>,
}

impl ToolParserOutput {
    /// Append one visible text event if its text is non-empty.
    pub fn push_text(&mut self, delta: DecodedText) {
        if delta.text.is_empty() {
            return;
        }
        if let Some(ToolParserEvent::Text(last_text)) = self.events.last_mut() {
            last_text.append(delta);
            return;
        }
        self.events.push(ToolParserEvent::Text(delta));
    }

    /// Append the prefix `[0, len)` of `text` as one visible text event if it
    /// is non-empty, copying it into the last text event when possible.
    pub fn push_text_prefix(&mut self, text: &DecodedText, len: usize) {
        if len == 0 {
            return;
        }
        if let Some(ToolParserEvent::Text(last_text)) = self.events.last_mut() {
            last_text.append_prefix(text, len);
            return;
        }
        self.events.push(ToolParserEvent::Text(text.prefix(len)));
    }

    /// Append one tool-call update event.
    pub fn push_call(&mut self, call: ToolCallDelta) {
        self.events.push(ToolParserEvent::ToolCall(call));
    }

    /// Return all plain assistant text committed by this output.
    ///
    /// Texts before and after tool calls will be concatenated into a single string. To preserve
    /// the original order of the text and tool-call events, directly access `events` instead.
    pub fn normal_text(&self) -> String {
        self.events
            .iter()
            .filter_map(|event| match event {
                ToolParserEvent::Text(piece) => Some(piece.text.as_str()),
                ToolParserEvent::ToolCall(_) | ToolParserEvent::ToolCallEnd { .. } => None,
            })
            .collect()
    }

    /// Return all tool-call updates committed by this output.
    pub fn calls(&self) -> Vec<&ToolCallDelta> {
        self.events
            .iter()
            .filter_map(|event| match event {
                ToolParserEvent::Text(_) | ToolParserEvent::ToolCallEnd { .. } => None,
                ToolParserEvent::ToolCall(call) => Some(call),
            })
            .collect()
    }

    /// Append another parser output onto this one.
    ///
    /// Note that this keeps events exactly as they arrive. Call `coalesce()`
    /// after if final text and tool-call fragments should be flattened.
    pub fn append(&mut self, other: Self) {
        for event in other.events {
            match event {
                ToolParserEvent::Text(text) => self.push_text(text),
                ToolParserEvent::ToolCall(call) => self.push_call(call),
                event @ ToolParserEvent::ToolCallEnd { .. } => self.events.push(event),
            }
        }
    }

    /// Flatten text and merge deltas for the same tool call.
    ///
    /// All text events are concatenated into one leading text event. Tool-call
    /// events follow that text event in first-seen tool index order, with
    /// argument fragments for the same tool call concatenated together.
    ///
    /// This is primarily used by the default `parse_complete()` implementation,
    /// which delegates through the incremental parser lifecycle and then
    /// needs to collapse streaming-style argument fragments into one final
    /// tool call.
    pub fn coalesce(self) -> Self {
        let mut merged = BTreeMap::<usize, ToolCallDelta>::new();
        let mut order = Vec::new();
        let mut normal_text = DecodedText::default();

        for event in self.events {
            let call = match event {
                ToolParserEvent::Text(text) => {
                    normal_text.append(text);
                    continue;
                }
                ToolParserEvent::ToolCall(call) => call,
                ToolParserEvent::ToolCallEnd {
                    tool_index,
                    arguments,
                } => {
                    if let Some(arguments) = arguments
                        && let Some(call) = merged.get_mut(&tool_index)
                    {
                        call.arguments = arguments;
                    }
                    continue;
                }
            };
            match merged.entry(call.tool_index) {
                btree_map::Entry::Vacant(entry) => {
                    order.push(call.tool_index);
                    entry.insert(call);
                }
                btree_map::Entry::Occupied(mut entry) => {
                    let existing = entry.get_mut();
                    if existing.name.is_none() {
                        existing.name = call.name;
                    }
                    existing.arguments.push_str(&call.arguments);
                }
            }
        }

        let mut output = Self::default();
        output.push_text(normal_text);
        for call in order.into_iter().filter_map(|tool_index| merged.remove(&tool_index)) {
            output.push_call(call);
        }
        output
    }
}

/// Inputs for building one request's tool parser.
///
/// A registry builds each registered parser from this, once per request
/// stream, with the `create` function it was registered with: by
/// convention the parser type's inherent
/// `create(ctx) -> Result<Box<dyn ToolParser>>`.
/// [`ToolParser`] has only the per-stream methods, so internal components
/// need not be constructible from a context.
pub struct ToolParserContext<'a> {
    /// The request's tools.
    pub tools: &'a [Tool],
    /// The model's tokenizer, for parsers that resolve the IDs of their marker
    /// tokens.
    pub tokenizer: DynTokenizer,
}

/// Incremental parser that extracts tool calls from assistant output.
#[auto_impl(Box)]
pub trait ToolParser: Send {
    /// Take the source of a call that emitted deltas but never completed.
    /// On failure the final message can recover this prefix before the unconsumed
    /// text from `Self::reset`. Parsers that commit calls immediately return `None`.
    fn take_unfinished_tool_call(&mut self) -> Option<String> {
        None
    }

    /// Return whether decoded output must preserve tokenizer special tokens.
    ///
    /// Some model families emit tool-call sentinels as special tokens. Those
    /// parsers need `skip_special_tokens = false` while parsing is enabled.
    fn preserve_special_tokens(&self) -> bool {
        false
    }

    /// Return the tool strict level applied when the operator leaves
    /// `--tool-strict-level` unset.
    fn default_tool_strict_level(&self) -> ToolStrictLevel {
        ToolStrictLevel::Auto
    }

    /// Build the language of everything the model may emit after reasoning
    /// ends for the context's tool choice: visible text plus tool calls. `None`
    /// means no tool grammar applies.
    ///
    /// The default forwards to [`Self::structural_tag_builder`] with reasoning
    /// disabled, which is exactly today's strict-tool-calling grammar.
    fn build_call_format(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<Format>> {
        output_grammar::visible_format_from_builder(self.structural_tag_builder(), ctx, false)
    }

    /// Build the visible language with the request's answer constraint
    /// composed in, as the Python frontend does: an optional call becomes
    /// `Or[calls built as required, answer]`, and a tool choice that obliges a
    /// call admits only the calls, per the visible-text contract of
    /// [`UnifiedParser::build_output_grammar`](crate::unified::UnifiedParser::build_output_grammar).
    /// Parsers override [`Self::build_call_format`] instead.
    fn build_visible_format(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<Format>> {
        let Some(answer) = ctx.answer else {
            return self.build_call_format(ctx);
        };
        match call_required(ctx.tool_choice) {
            // Calls built from the optional choice would also admit free text
            // in place of the answer.
            Some(tool_choice) => {
                let calls = self.build_call_format(&OutputGrammarContext {
                    tool_choice: &tool_choice,
                    ..*ctx
                })?;
                Ok(calls.map(|calls| Format::or(vec![calls, answer.clone()])))
            }
            None => self.build_call_format(ctx),
        }
    }

    /// Return the xgrammar structural-tag builder used for strict tool calling.
    ///
    /// To be deprecated: this only exists to back the default
    /// [`Self::build_call_format`]. New parsers should override that method
    /// directly instead of exposing a builder.
    fn structural_tag_builder(&self) -> Option<&dyn StructuralTagBuilder> {
        None
    }

    /// Return the ID a tool call must carry, by index: one the model emitted,
    /// or one the parser assigned because its chat format accepts no other
    /// form. `None` leaves the ID to the caller.
    fn tool_call_id(&self, _tool_index: usize) -> Option<&str> {
        None
    }

    /// Feed one decoded text delta into the parser, appending committed output
    /// into `output`.
    ///
    /// The delta carries the attributions of the generated tokens that produced
    /// it. Parsers that match markers by spelling alone read only `chunk.text`,
    /// but buffer and emit text as `DecodedText` pieces so the attributions
    /// follow the text they cover.
    ///
    /// If this returns an error, any output already appended to `output`
    /// remains committed parser output. The parser must keep its uncommitted
    /// buffer intact so callers may recover it with `reset()`.
    fn parse_into(&mut self, chunk: DecodedText, output: &mut ToolParserOutput) -> Result<()>;

    /// Flush any buffered partial state at end of stream.
    ///
    /// This operation is atomic: on error no partial output is returned and the
    /// parser's buffered state is left intact.
    fn finish(&mut self) -> Result<ToolParserOutput>;

    /// Clear parser state and return currently uncommitted buffered text.
    ///
    /// Callers may use this to recover any text that failed to parse after an error
    /// and output it as normal text.
    fn reset(&mut self) -> DecodedText;
}

/// The tool choice with an optional call made obligatory, or `None` when the
/// choice forbids or already obliges a call.
fn call_required(tool_choice: &ToolChoice) -> Option<ToolChoice> {
    let mut required = tool_choice.clone();
    match &mut required {
        ToolChoice::Value(value @ ToolChoiceValue::Auto) => *value = ToolChoiceValue::Required,
        ToolChoice::AllowedTools(choice) if choice.allowed_tools.mode == AllowedToolsMode::Auto => {
            choice.allowed_tools.mode = AllowedToolsMode::Required;
        }
        ToolChoice::FlatAllowedTools(choice) if choice.mode == AllowedToolsMode::Auto => {
            choice.mode = AllowedToolsMode::Required;
        }
        _ => return None,
    }
    Some(required)
}

/// Extension methods for easily testing `ToolParser` implementations.
///
/// These helpers do not handle partial parsing or error recovery, so they are
/// not intended for use in production code paths.
#[cfg(any(test, feature = "test-util"))]
#[easy_ext::ext(ToolParserTestExt)]
impl<T: ToolParser + ?Sized> T {
    /// Feed one unattributed text delta and return only if the whole chunk
    /// parses.
    ///
    /// If parsing fails, partial committed output is discarded by this helper.
    /// Prefer `parse_into` for more fine-grained control in error recovery.
    pub fn parse_chunk(&mut self, chunk: &str) -> Result<ToolParserOutput> {
        let mut output = ToolParserOutput::default();
        self.parse_into(DecodedText::unattributed(chunk), &mut output)?;
        Ok(output)
    }

    /// Parse complete tool calls from final output.
    ///
    /// This default implementation reuses the incremental parser lifecycle by
    /// feeding the full output through `parse_chunk()` and then calling `finish()`.
    ///
    /// If parsing fails, partial committed output is discarded by this helper.
    /// Prefer `parse_into` for more fine-grained control in error recovery.
    pub fn parse_complete(&mut self, text: &str) -> Result<ToolParserOutput> {
        let mut output = self.parse_chunk(text)?;
        output.append(self.finish()?);
        Ok(output.coalesce())
    }
}

#[cfg(test)]
mod tests;
