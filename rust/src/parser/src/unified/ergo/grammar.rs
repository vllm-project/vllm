// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Output grammar for Ergo generations.
//!
//! The grammar covers the whole output: the rest of the reasoning block the
//! prompt left open, if any, then text and calls, or the answer constraint
//! when the request asks for no tool grammar. Free text excludes every special
//! token but its channel's boundary, `<ctrl2>` and the stop tokens.

use serde_json::Value;
use xgrammar_structural_tag::NormalizedToolChoice;
use xgrammar_structural_tag::format::{
    AnyTokensFormat, Format, TagFormat, TokenBoundary, TokenTriggeredTagsFormat, TokenValue,
};
use xgrammar_structural_tag::tool::{BuilderToolChoice, FunctionToolParam};

use super::{ErgoMode, Markers, token_id};
use crate::output_grammar::{
    self, BuiltOutputGrammar, OutputGrammarContext, normalize_tool_choice,
};
use crate::schema::{JsonType, narrow};
use crate::utils::Marker;

/// Build the grammar of everything generated after a prompt that left the
/// parser in `mode`, or `None` when the request asks for no tool grammar and
/// has no answer constraint.
pub(super) fn build_output_grammar(
    mode: &ErgoMode,
    markers: &Markers,
    special_ids: &[u32],
    ctx: &OutputGrammarContext<'_>,
) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
    let builder = Builder {
        markers,
        special_ids,
    };
    let visible = match (normalize_tool_choice(ctx)?, ctx.answer) {
        (Some(normalized), _) => builder.calls(normalized, ctx),
        (None, Some(answer)) => answer.clone(),
        (None, None) => return Ok(None),
    };
    let format = match mode {
        ErgoMode::Reasoning => Format::sequence(vec![builder.reasoning(), visible]),
        ErgoMode::Content => visible,
        ErgoMode::Call(_) | ErgoMode::Done => {
            unreachable!("initialization leaves the parser in reasoning or content")
        }
    };
    Ok(Some(BuiltOutputGrammar::from_token_zero(format)))
}

/// The framing tokens and special IDs the grammar refers to.
struct Builder<'a> {
    markers: &'a Markers,
    /// Every special token ID of the tokenizer, sorted.
    special_ids: &'a [u32],
}

impl Builder<'_> {
    /// Text and calls under the normalized tool choice. Free text surrounds
    /// calls only where the model may answer instead (`auto`), and the
    /// request's answer constraint, if any, replaces that text.
    fn calls(
        &self,
        NormalizedToolChoice {
            function_tools,
            choice,
            ..
        }: NormalizedToolChoice,
        ctx: &OutputGrammarContext<'_>,
    ) -> Format {
        // An allowed-tools choice may leave no tool to call.
        if function_tools.is_empty() {
            return ctx.answer.cloned().unwrap_or_else(|| {
                Format::AnyTokens(AnyTokensFormat {
                    exclude_tokens: self.special_tokens_except(&[]),
                    ..Default::default()
                })
            });
        }
        let single_call = choice.is_forced() || !ctx.parallel_tool_calls;
        let tags = function_tools.iter().map(|tool| self.call_tag(tool)).collect();
        match (choice, ctx.answer) {
            (BuilderToolChoice::Auto, None) => {
                Format::TokenTriggeredTags(TokenTriggeredTagsFormat {
                    trigger_tokens: vec![token(&self.markers.function_start)],
                    tags,
                    exclude_tokens: self.special_tokens_except(&[&self.markers.function_start]),
                    at_least_one: false,
                    // Like the structural-tag builders, a single call ends the output.
                    stop_after_first: single_call,
                })
            }
            (BuilderToolChoice::Auto, Some(answer)) => Format::or(vec![
                answer.clone(),
                Format::tags_with_separator(tags, "", true, single_call),
            ]),
            (BuilderToolChoice::Required | BuilderToolChoice::Forced, _) => {
                Format::tags_with_separator(tags, "", true, single_call)
            }
        }
    }

    /// `<ctrl3>{"name":NAME,"arguments":ARGUMENTS}<ctrl4>`, with the arguments
    /// under the tool's schema when the tool or the strict level pins it.
    fn call_tag(&self, tool: &FunctionToolParam) -> TagFormat {
        let name = serde_json::to_string(&tool.function.name).expect("a string serializes");
        // The parser requires an object, which the renderer always writes; a
        // strict schema keeps its constraints under an object root.
        let arguments = match (&tool.function.parameters, tool.function.strict) {
            (Some(Value::Object(schema)), Some(true)) => {
                Value::Object(narrow(schema, JsonType::Object).into_owned())
            }
            _ => JsonType::Object.any_schema(),
        };
        TagFormat::new(
            TokenBoundary::new(token(&self.markers.function_start)),
            Format::sequence(vec![
                Format::const_string(format!("{{\"name\":{name},\"arguments\":")),
                // Properties follow the schema order (no `any_order`), like the
                // structural-tag builders.
                Format::json_schema(arguments),
                Format::const_string("}"),
            ]),
            TokenBoundary::new(token(&self.markers.function_end)),
        )
    }

    /// The rest of the reasoning block the prompt opened, through `<ctrl2>`.
    fn reasoning(&self) -> Format {
        Format::Tag(TagFormat::new(
            "",
            Format::AnyTokens(AnyTokensFormat {
                exclude_tokens: self.special_tokens_except(&[]),
                ..Default::default()
            }),
            TokenBoundary::new(token(&self.markers.reasoning_end)),
        ))
    }

    /// The special tokens that free text excludes: all but the channel's
    /// `boundaries`, `<ctrl2>` and the stop tokens.
    fn special_tokens_except(&self, boundaries: &[&Marker]) -> Vec<TokenValue> {
        let allowed = [
            &self.markers.reasoning_end,
            &self.markers.interaction_end,
            &self.markers.eos,
        ];
        self.special_ids
            .iter()
            .copied()
            .filter(|&id| !boundaries.iter().chain(&allowed).any(|&marker| token_id(marker) == id))
            .map(|id| TokenValue::Id(id.into()))
            .collect()
    }
}

/// A framing token by ID.
fn token(marker: &Marker) -> TokenValue {
    TokenValue::Id(token_id(marker).into())
}
