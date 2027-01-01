// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Full-output grammar for Harmony generations, in the shape of Python's
//! `harmony` structural tag (`get_harmony_structural_tag`, `_assemble_tag`, and
//! `_adjust_output_format` in `vllm/parser/harmony.py`).
//!
//! The generation starts after the prompt's `<|start|>assistant`, or writes it
//! first when the prompt has no generation prompt. Any number of `analysis`
//! messages and, for tool calls, `commentary` preambles may come first, each
//! closed by `<|end|><|start|>assistant`; then one final message:
//!
//! | Tool choice | Final message                                    |
//! | ----------- | ------------------------------------------------ |
//! | `auto`      | a call to any tool, or a free `final` answer     |
//! | `required`  | a call to any tool                               |
//! | named       | a call to that tool                              |
//!
//! A call may use either header order, a `json` or `<|constrain|>json` content
//! type, and the `commentary`, `analysis`, or `final` channel. The user's
//! answer constraint replaces the free `final` answer: with `auto` it is the
//! alternative to the calls, and without a callable tool it is the only final
//! message. A choice that obliges a call keeps it, unlike Python, which
//! ignores the answer constraint there. Harmony's stop tokens `<|return|>` and
//! `<|call|>` end the final message as the empty end: XGrammar accepts a stop
//! token only where the grammar may end.
//!
//! The parser returns a recipient-less `commentary` message as visible text,
//! so under an answer constraint commentary preambles follow the
//! visible-text contract of
//! [`UnifiedParser::build_output_grammar`](crate::unified::UnifiedParser::build_output_grammar).
//!
//! Python's tag allows at most one `analysis` message and then at most one
//! `commentary` preamble. Python's own Harmony lowering of a tool-call turn in
//! the history writes the preamble before the reasoning, so the grammar allows
//! the messages in any order and number, as the parser does.
//!
//! Like Python's tag, the grammar matches the markers by spelling.
// TODO: match the markers as tokens once XGrammar's token formats cover tag
// boundaries of several tokens; the parser already requires the special
// tokens.

use xgrammar_structural_tag::NormalizedToolChoice;
use xgrammar_structural_tag::format::Format;
use xgrammar_structural_tag::tool::{BuilderToolChoice, FunctionToolParam, function_parameters};

use super::{CHANNEL, END, MESSAGE};
use crate::output_grammar::{
    self, BuiltOutputGrammar, OutputGrammarContext, normalize_tool_choice,
};

/// The start of an assistant message the model writes.
const START_ASSISTANT: &str = "<|start|>assistant";
/// Content types the model writes before JSON content.
const JSON_CONSTRAINS: [&str; 2] = [" json", " <|constrain|>json"];
/// Channels a tool call may be written to.
const TOOL_CALL_CHANNELS: [&str; 3] = ["commentary", "analysis", "final"];

/// Build the grammar of everything generated after the prompt, which ends with
/// `<|start|>assistant` unless `prompt_ended_message`, or `None` when the
/// request asks for no tool grammar and has no answer constraint.
pub(super) fn build_output_grammar(
    ctx: &OutputGrammarContext<'_>,
    prompt_ended_message: bool,
) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
    let calls = normalize_tool_choice(ctx)?;
    let format = match (ctx.answer, ctx.commentary) {
        (Some(answer), None) => constrained(answer, calls),
        (answer, commentary) => {
            // Free without an answer constraint, and in the route's format
            // when it labels commentary apart from the answer.
            let free_commentary = Format::any_text();
            let commentary = commentary.unwrap_or(&free_commentary);
            let content = match (calls, answer.map(self::answer)) {
                (None, None) => return Ok(None),
                (None, Some(answer)) => answer,
                (
                    Some(NormalizedToolChoice {
                        function_tools,
                        choice,
                        ..
                    }),
                    answer,
                ) => {
                    let calls = function_tools.iter().flat_map(call_tags);
                    match (choice, answer) {
                        (BuilderToolChoice::Auto, None) => {
                            let free_answers = [JSON_CONSTRAINS[0], JSON_CONSTRAINS[1], ""]
                                .map(|constrain| final_tag(constrain, Format::any_text()));
                            Format::or(calls.chain(free_answers).collect())
                        }
                        (BuilderToolChoice::Auto, Some(answer)) => {
                            Format::or(calls.chain([answer]).collect())
                        }
                        (BuilderToolChoice::Required | BuilderToolChoice::Forced, _) => {
                            Format::or(calls.collect())
                        }
                    }
                }
            };
            assemble(commentary, content)
        }
    };

    // Without the generation prompt, the model opens its first message.
    let format = if prompt_ended_message {
        Format::sequence(vec![Format::const_string(START_ASSISTANT), format])
    } else {
        format
    };
    Ok(Some(BuiltOutputGrammar::from_token_zero(format)))
}

/// Any number of `analysis` messages and `commentary` preambles in the format
/// `commentary`, then `content`. Python's `_assemble_tag`.
fn assemble(commentary: &Format, content: Format) -> Format {
    let messages = Format::or(vec![
        message("analysis", Format::any_text()),
        message("commentary", commentary.clone()),
    ]);
    Format::sequence(vec![Format::star(messages), content])
}

/// The output under the answer constraint `answer` on a route that labels no
/// commentary, with the calls `calls` allows, if any: any number of
/// `analysis` messages, then the answer, or at most one `commentary` preamble
/// holding the answer format among them and then a call.
fn constrained(answer: &Format, calls: Option<NormalizedToolChoice>) -> Format {
    let reasoning = || Format::star(message("analysis", Format::any_text()));
    let answer_output = Format::sequence(vec![reasoning(), self::answer(answer)]);
    // An `allowed_tools` choice that lists no tool allows no call.
    let Some(NormalizedToolChoice {
        function_tools,
        choice,
        ..
    }) = calls.filter(|calls| !calls.function_tools.is_empty())
    else {
        return answer_output;
    };
    let call_output = Format::sequence(vec![
        reasoning(),
        Format::optional(Format::sequence(vec![
            message("commentary", answer.clone()),
            reasoning(),
        ])),
        Format::or(function_tools.iter().flat_map(call_tags).collect()),
    ]);
    match choice {
        BuilderToolChoice::Auto => Format::or(vec![call_output, answer_output]),
        BuilderToolChoice::Required | BuilderToolChoice::Forced => call_output,
    }
}

/// A message on `channel` holding `content`, then the start of the next one.
fn message(channel: &str, content: Format) -> Format {
    Format::sequence(vec![
        Format::tag(format!("{CHANNEL}{channel}{MESSAGE}"), content, END),
        Format::const_string(START_ASSISTANT),
    ])
}

/// The tags of one call to `tool`, in both header orders, with either JSON
/// content type, on every channel a call may use.
fn call_tags(tool: &FunctionToolParam) -> Vec<Format> {
    let name = &tool.function.name;
    let arguments = Format::json_schema(function_parameters(&tool.function));

    let mut tags = Vec::new();
    for channel_first in [false, true] {
        for constrain in JSON_CONSTRAINS {
            for channel in TOOL_CALL_CHANNELS {
                let header = if channel_first {
                    format!("{CHANNEL}{channel} to=functions.{name}{constrain}{MESSAGE}")
                } else {
                    format!(" to=functions.{name}{CHANNEL}{channel}{constrain}{MESSAGE}")
                };
                tags.push(Format::tag(header, arguments.clone(), end_tag()));
            }
        }
    }
    tags
}

/// The `final` message constrained to `answer`. Python's
/// `_adjust_output_format`: a JSON answer follows a JSON content type.
fn answer(answer: &Format) -> Format {
    match answer {
        Format::JsonSchema(_) => {
            Format::or(JSON_CONSTRAINS.map(|constrain| final_tag(constrain, answer.clone())).into())
        }
        _ => final_tag("", answer.clone()),
    }
}

/// The `final` message with content type `constrain`.
fn final_tag(constrain: &str, content: Format) -> Format {
    Format::tag(
        format!("{CHANNEL}final{constrain}{MESSAGE}"),
        content,
        end_tag(),
    )
}

/// The end of the last message: `<|end|>`, or nothing before a stop token.
fn end_tag() -> Vec<String> {
    vec![END.to_string(), String::new()]
}

#[cfg(test)]
mod tests;
