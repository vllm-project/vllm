// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Unified parser for Ergo reasoning and tool calls.
//!
//! An Ergo assistant turn, after the `<ctrl0><ctrl1>` opening of the prompt:
//!
//! ```text
//! ...reasoning...<ctrl2>content<ctrl3>{"name":"f","arguments":{...}}<ctrl4>
//! ```
//!
//! Stray CONTROL tokens are dropped, and a `<ctrl1>` in content reopens
//! reasoning. Port of `vllm/parser/ergo.py`.
//!
//! Every marker is one special token, so markers are found by the token IDs
//! attributed to the decoded text, never by spelling: text the model writes
//! with ordinary tokens stays text. A tool call streams its name once the
//! payload spells it, and its arguments once the call closes.
//!
//! Where the Python engine's streaming and non-streaming results differ, this
//! parser follows the non-streaming one for arguments (a payload whose
//! `arguments` is not an object) and the streaming one for content after a
//! call, which non-streaming Python drops.

use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value, json};
use thiserror_ext::AsReport as _;
use vllm_tokenizer::{DecodedText, DynTokenizer, TokenAnchor};
use xgrammar_structural_tag::NormalizedToolChoice;
use xgrammar_structural_tag::format::{
    Format, JsonSchemaFormat, TagFormat, TokenBoundary, TokenTriggeredTagsFormat, TokenValue,
};
use xgrammar_structural_tag::tool::{BuilderToolChoice, FunctionToolParam};

use super::{
    Result, UnifiedParser, UnifiedParserError, UnifiedParserOutput, parsing_failed, token_id,
};
use crate::output_grammar::{
    self, BuiltOutputGrammar, OutputGrammarContext, ToolStrictLevel, normalize_tool_choice,
};
use crate::tool::fix_arg_types::fix_arg_types;
use crate::tool::{JsonStyle, Tool, ToolCallDelta};

const INTERACTION_START: &str = "<ctrl0>";
const REASONING_START: &str = "<ctrl1>";
const REASONING_END: &str = "<ctrl2>";
const FUNCTION_START: &str = "<ctrl3>";
const FUNCTION_END: &str = "<ctrl4>";
const INTERACTION_END: &str = "<ctrl100>";
/// The SentencePiece EOS piece, a stop token like `<ctrl100>`.
const EOS: &str = "<eos>";

/// The first `"name": "…"` member in a tool-call payload, as the Python
/// parser engine finds the name before the payload is complete.
static NAME_PATTERN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#""name"\s*:\s*"([^"]*)""#).expect("valid regex"));

/// Token IDs of the CONTROL pieces the parser acts on.
#[derive(Debug, Clone, Copy)]
struct ErgoMarkers {
    interaction_start: u32,
    reasoning_start: u32,
    reasoning_end: u32,
    function_start: u32,
    function_end: u32,
    interaction_end: u32,
}

#[derive(Debug)]
enum ErgoMode {
    Reasoning,
    Content,
    /// Inside `<ctrl3>…<ctrl4>`, buffering the JSON payload.
    ToolCall {
        payload: String,
        /// Index and name of the call once its name has been emitted.
        call: Option<(usize, String)>,
    },
}

/// Unified parser for Ergo CONTROL-token framed output.
pub struct ErgoUnifiedParser {
    tokenizer: DynTokenizer,
    markers: ErgoMarkers,
    /// Every special token ID, for the output grammar.
    special_token_ids: Vec<u32>,
    eos_token_id: Option<u32>,
    /// Top-level `properties` of each tool's parameters, for argument types.
    tool_properties: HashMap<String, Map<String, Value>>,
    buffer: DecodedText,
    mode: ErgoMode,
    emitted_tool_count: usize,
}

impl ErgoUnifiedParser {
    /// Create an Ergo parser.
    pub fn new(tools: &[Tool], tokenizer: DynTokenizer) -> Result<Self> {
        let special = |token: &str| {
            let id = token_id(tokenizer.as_ref(), token)?;
            if !tokenizer.is_special_id(id) {
                return Err(UnifiedParserError::MissingToken {
                    token: token.to_string(),
                });
            }
            Ok(id)
        };
        let markers = ErgoMarkers {
            interaction_start: special(INTERACTION_START)?,
            reasoning_start: special(REASONING_START)?,
            reasoning_end: special(REASONING_END)?,
            function_start: special(FUNCTION_START)?,
            function_end: special(FUNCTION_END)?,
            interaction_end: special(INTERACTION_END)?,
        };
        let special_token_ids = tokenizer
            .added_vocab()
            .iter()
            .map(|&(_, id)| id)
            .filter(|&id| tokenizer.is_special_id(id))
            .collect();
        let eos_token_id = tokenizer.token_to_id(EOS);
        let tool_properties = tools
            .iter()
            .filter_map(|tool| match tool.parameters.get("properties") {
                Some(Value::Object(properties)) => Some((tool.name.clone(), properties.clone())),
                _ => None,
            })
            .collect();

        Ok(Self {
            tokenizer,
            markers,
            special_token_ids,
            eos_token_id,
            tool_properties,
            buffer: DecodedText::default(),
            mode: ErgoMode::Reasoning,
            emitted_tool_count: 0,
        })
    }

    /// The first special token in the buffer, as its byte offset and ID.
    fn next_special_token(&self) -> Option<(usize, u32)> {
        self.buffer
            .attributions
            .iter()
            .find_map(|attribution| match attribution.anchor {
                TokenAnchor::Visible { byte_offset }
                    if self.tokenizer.is_special_id(attribution.token_id) =>
                {
                    Some((byte_offset as usize, attribution.token_id))
                }
                _ => None,
            })
    }

    /// Emit `piece` as text of the current mode.
    fn push_piece(&mut self, piece: DecodedText, output: &mut UnifiedParserOutput) {
        match &mut self.mode {
            ErgoMode::Reasoning => output.push_reasoning(piece),
            ErgoMode::Content => output.push_text(piece.text),
            ErgoMode::ToolCall { payload, call } => {
                payload.push_str(&piece.text);
                if call.is_none()
                    && let Some(name) = payload_name(payload)
                {
                    let index = self.emitted_tool_count;
                    self.emitted_tool_count += 1;
                    *call = Some((index, name.clone()));
                    output.push_call(ToolCallDelta {
                        tool_index: index,
                        name: Some(name),
                        arguments: String::new(),
                    });
                }
            }
        }
    }

    /// Apply the special token `token_id`, spelled `spelling`, to the mode.
    fn apply_special_token(
        &mut self,
        token_id: u32,
        spelling: String,
        output: &mut UnifiedParserOutput,
    ) {
        let markers = self.markers;
        let is_marker = [
            markers.reasoning_start,
            markers.reasoning_end,
            markers.function_start,
        ]
        .contains(&token_id);
        match self.mode {
            ErgoMode::Reasoning if token_id == markers.reasoning_end => {
                self.mode = ErgoMode::Content;
            }
            ErgoMode::Content if token_id == markers.reasoning_start => {
                self.mode = ErgoMode::Reasoning;
            }
            ErgoMode::Content if token_id == markers.function_start => {
                self.mode = ErgoMode::ToolCall {
                    payload: String::new(),
                    call: None,
                };
            }
            ErgoMode::ToolCall { .. } if token_id == markers.function_end => {
                let ErgoMode::ToolCall { payload, call } =
                    std::mem::replace(&mut self.mode, ErgoMode::Content)
                else {
                    unreachable!("matched a tool call");
                };
                self.close_call(&payload, call, output);
            }
            // The Python engine has no transition for these markers inside a
            // call, so their spelling joins the payload.
            ErgoMode::ToolCall { .. } if is_marker => {
                self.push_piece(DecodedText::unattributed(spelling), output);
            }
            // Any other special token is dropped: a stray marker, a turn
            // boundary (`<ctrl0>`, `<ctrl100>`), or another CONTROL piece.
            ErgoMode::Reasoning | ErgoMode::Content | ErgoMode::ToolCall { .. } => {}
        }
    }

    /// Emit the arguments of a closed call, corrected by the tool's schema
    /// like the Python engine's `_fix_arg_types`. A payload that never spelled
    /// a name has no call to complete and is dropped, as the Python engine does.
    fn close_call(
        &self,
        payload: &str,
        call: Option<(usize, String)>,
        output: &mut UnifiedParserOutput,
    ) {
        let Some((tool_index, name)) = call else {
            return;
        };
        let arguments = call_arguments(payload);
        let arguments = self
            .tool_properties
            .get(&name)
            .and_then(|properties| fix_arg_types(&arguments, properties))
            .unwrap_or(arguments);
        output.push_call(ToolCallDelta {
            tool_index,
            name: None,
            arguments,
        });
    }

    /// The tool-call grammar the Python `ergo` structural tag builds.
    fn calls_format(
        &self,
        function_tools: &[FunctionToolParam],
        at_least_one: bool,
        parallel_tool_calls: bool,
    ) -> Format {
        let markers = self.markers;
        let token = |id: u32| TokenBoundary::new(TokenValue::Id(id.into()));
        let tags = function_tools
            .iter()
            .map(|tool| {
                let function = &tool.function;
                // A non-strict tool, or one without parameters, still takes an object.
                let schema = match &function.parameters {
                    Some(parameters)
                        if function.strict == Some(true)
                            && parameters.as_object().is_some_and(|object| !object.is_empty()) =>
                    {
                        parameters.clone()
                    }
                    _ => json!({"type": "object"}),
                };
                let name = Value::from(function.name.as_str());
                TagFormat::new(
                    token(markers.function_start),
                    Format::sequence(vec![
                        Format::const_string(format!("{{\"name\":{name},\"arguments\":")),
                        Format::JsonSchema(
                            JsonSchemaFormat::new(schema)
                                .with_any_order(true)
                                .with_max_whitespace_cnt(Some(4)),
                        ),
                        Format::const_string("}"),
                    ]),
                    token(markers.function_end),
                )
            })
            .collect();
        // Between calls the turn may only open a call or end.
        let allowed = [
            Some(markers.function_start),
            Some(markers.interaction_end),
            self.eos_token_id,
        ];
        let exclude_tokens = self
            .special_token_ids
            .iter()
            .filter(|&&id| !allowed.contains(&Some(id)))
            .map(|&id| TokenValue::Id(id.into()))
            .collect();
        Format::TokenTriggeredTags(TokenTriggeredTagsFormat {
            trigger_tokens: vec![TokenValue::Id(markers.function_start.into())],
            tags,
            exclude_tokens,
            at_least_one,
            stop_after_first: !parallel_tool_calls,
        })
    }
}

impl UnifiedParser for ErgoUnifiedParser {
    fn create(tools: &[Tool], tokenizer: DynTokenizer) -> Result<Box<dyn UnifiedParser>>
    where
        Self: Sized + 'static,
    {
        Self::new(tools, tokenizer).map(|parser| Box::new(parser) as Box<dyn UnifiedParser>)
    }

    /// Start in reasoning unless the newest reasoning marker or turn boundary
    /// of the prompt is `<ctrl2>`: thinking off and a continued final message
    /// both leave the prompt after a closed reasoning block.
    fn initialize(&mut self, prompt_token_ids: &[u32]) -> Result<()> {
        let markers = self.markers;
        let boundaries = [
            markers.reasoning_start,
            markers.reasoning_end,
            markers.interaction_start,
            markers.interaction_end,
        ];
        let newest = prompt_token_ids.iter().rev().find(|id| boundaries.contains(id));
        self.buffer.clear();
        self.emitted_tool_count = 0;
        self.mode = if newest == Some(&markers.reasoning_end) {
            ErgoMode::Content
        } else {
            ErgoMode::Reasoning
        };
        Ok(())
    }

    fn preserve_special_tokens(&self) -> bool {
        true
    }

    /// Calls are framed by CONTROL tokens, so `auto` holds them to a declared
    /// tool even without a strict tool; arguments stay free unless the tool is
    /// strict.
    fn default_tool_strict_level(&self) -> ToolStrictLevel {
        ToolStrictLevel::Function
    }

    /// The Python `ergo` structural tag: calls to the declared tools between
    /// free text that may hold no other special token. It covers the output
    /// after reasoning, which the engine's `ergo` reasoning parser finds.
    ///
    /// With `tool_choice=auto` and an answer constraint, the output is either
    /// tool calls or the answer. A required or named tool choice ignores the
    /// answer constraint, as Python does.
    fn build_output_grammar(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
        let Some(NormalizedToolChoice {
            function_tools,
            choice,
            ..
        }) = normalize_tool_choice(ctx)?
        else {
            return Ok(None);
        };
        let answer = ctx.answer.filter(|_| choice == BuilderToolChoice::Auto);
        let calls = self.calls_format(
            &function_tools,
            choice != BuilderToolChoice::Auto || answer.is_some(),
            ctx.parallel_tool_calls,
        );
        let format = match answer {
            Some(answer) => Format::or(vec![calls, answer.clone()]),
            None => calls,
        };
        Ok(Some(BuiltOutputGrammar::final_output_only(format)))
    }

    fn parse_into(&mut self, delta: DecodedText, output: &mut UnifiedParserOutput) -> Result<()> {
        self.buffer.append(delta);
        loop {
            let Some((at, token_id)) = self.next_special_token() else {
                let text = self.buffer.take();
                self.push_piece(text, output);
                return Ok(());
            };
            let text = self.buffer.drain_prefix(at);
            self.push_piece(text, output);
            let spelling = self.tokenizer.decode(&[token_id], false).map_err(|error| {
                parsing_failed!(
                    "cannot decode special token {token_id}: {}",
                    error.as_report()
                )
            })?;
            if !self.buffer.text.starts_with(&spelling) {
                if spelling.starts_with(&self.buffer.text) {
                    // The rest of the token's text arrives with the next delta.
                    return Ok(());
                }
                return Err(parsing_failed!(
                    "special token {token_id} does not decode to its spelling {spelling:?}"
                ));
            }
            let _ = self.buffer.drain_prefix(spelling.len());
            self.apply_special_token(token_id, spelling, output);
        }
    }

    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        let mut output = UnifiedParserOutput::default();
        let text = self.buffer.take();
        self.push_piece(text, &mut output);
        if matches!(self.mode, ErgoMode::ToolCall { .. }) {
            return Err(UnifiedParserError::IncompleteToolCall { parser: "Ergo" });
        }
        Ok(output)
    }

    fn reset(&mut self) -> String {
        let mut uncommitted = match std::mem::replace(&mut self.mode, ErgoMode::Content) {
            ErgoMode::ToolCall { payload, .. } => payload,
            ErgoMode::Reasoning | ErgoMode::Content => String::new(),
        };
        uncommitted.push_str(&self.buffer.take().text);
        self.emitted_tool_count = 0;
        uncommitted
    }
}

/// The call name the payload spells, once its `"name"` member is complete.
fn payload_name(payload: &str) -> Option<String> {
    let name = NAME_PATTERN.captures(payload)?.get(1)?.as_str();
    (!name.is_empty()).then(|| name.to_string())
}

/// The OpenAI `arguments` of a closed call: its `arguments` object
/// re-serialized with `json.dumps` separators, like the reference.
///
/// A payload whose `arguments` is not an object, or not valid JSON, falls back
/// to the Python engine's non-streaming extraction.
fn call_arguments(payload: &str) -> String {
    let spaced = |value: &Value| JsonStyle::Spaced.to_string(value).expect("JSON values serialize");
    match json_member_object(payload, "arguments") {
        MemberObject::Absent => return "{}".to_string(),
        MemberObject::Object(span) => {
            if let Ok(arguments) = serde_json::from_str::<Value>(span) {
                return spaced(&arguments);
            }
        }
        MemberObject::NotObject => {}
    }

    // Only reached with a top-level `arguments` member, so the parsed object
    // has one.
    let payload = payload.trim();
    let Ok(Value::Object(payload_object)) = serde_json::from_str::<Value>(payload) else {
        return payload.to_string();
    };
    match payload_object.get("arguments") {
        Some(Value::String(arguments)) => arguments.clone(),
        Some(arguments) => spaced(arguments),
        None => "{}".to_string(),
    }
}

/// The top-level member of a JSON object wrapper, as Python's
/// `extract_json_member_object` finds it.
#[derive(Debug, PartialEq, Eq)]
enum MemberObject<'a> {
    /// The member's value has not started.
    Absent,
    /// The raw text of the member's object value, possibly unterminated.
    Object(&'a str),
    /// The member's value is not an object.
    NotObject,
}

/// Find the object value of the top-level member `key` in a possibly
/// incomplete `{...}` JSON wrapper, scanning strings and escapes so a matching
/// literal inside another value cannot mislead it.
fn json_member_object<'a>(raw: &'a str, key: &str) -> MemberObject<'a> {
    let bytes = raw.as_bytes();
    let mut depth = 0_i32;
    let mut in_string = false;
    let mut escape = false;
    let mut string_start = 0;
    let mut last_string: Option<&str> = None;
    for (index, &byte) in bytes.iter().enumerate() {
        if escape {
            escape = false;
            continue;
        }
        if in_string {
            match byte {
                b'\\' => escape = true,
                b'"' => {
                    in_string = false;
                    if depth == 1 {
                        last_string = Some(&raw[string_start + 1..index]);
                    }
                }
                _ => {}
            }
            continue;
        }
        match byte {
            b'"' => {
                in_string = true;
                string_start = index;
            }
            b':' if depth == 1 && last_string == Some(key) => {
                let value = raw[index + 1..].trim_start_matches([' ', '\t', '\r', '\n']);
                if value.is_empty() {
                    return MemberObject::Absent;
                }
                if !value.starts_with('{') {
                    return MemberObject::NotObject;
                }
                return MemberObject::Object(
                    &value[..json_object_end(value).unwrap_or(value.len())],
                );
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            _ => {}
        }
    }
    MemberObject::Absent
}

/// The end of the JSON object that starts `raw`, or `None` while it is
/// unterminated.
fn json_object_end(raw: &str) -> Option<usize> {
    let mut depth = 0_i32;
    let mut in_string = false;
    let mut escape = false;
    for (index, &byte) in raw.as_bytes().iter().enumerate() {
        if escape {
            escape = false;
            continue;
        }
        if in_string {
            match byte {
                b'\\' => escape = true,
                b'"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(index + 1);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests;
