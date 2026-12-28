// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Full-output grammar for Muse generations.
//!
//! The generation starts after the prompt's `<|start|>assistant`, or writes it
//! first when the prompt ended a message. Any number of `to=self` reasoning
//! messages and, where commentary is allowed, `to=commentary` messages come
//! first, each closed by `<|eom|><|start|>assistant`; then:
//!
//! | Tool choice                   | Then                    |
//! | ----------------------------- | ----------------------- |
//! | `none`, or no callable tool   | the answer              |
//! | `auto`                        | calls, or the answer    |
//! | `required`                    | calls                   |
//! | named                         | one call to that tool   |
//!
//! The answer is a `to=user` message holding the user's answer constraint, or
//! free text without one. A call is a ` to=NAME<|message|>` message holding
//! one ATEM block with a single invoke, as the Muse Glimmer 1.5 and Muse Spark
//! templates ask; the parser still reads several invokes in one block. Calls
//! are joined by `<|eom|><|start|>assistant`, with reasoning messages, and
//! commentary where allowed, between them, unless `parallel_tool_calls` is
//! off or the choice names a tool, which allows one call.
//!
//! The parser returns `to=commentary` bodies as visible text, like `to=user`
//! ones, so commentary is free without an answer constraint and follows the
//! visible-text contract of
//! [`UnifiedParser::build_output_grammar`](crate::unified::UnifiedParser::build_output_grammar)
//! under one.
//!
//! The turn ends with the `<|eot|>` stop token, which XGrammar accepts only
//! where the grammar may end. The grammar writes neither a recipient-less
//! header nor a `to=developer` message, which the parser only tolerates.
//!
//! The grammar writes `<|start|>`, `<|message|>`, and `<|eom|>` as their
//! special tokens: matched by spelling, XGrammar also lets the model spell
//! them in ordinary tokens, which steers it off the format. Free text
//! excludes their spelling, which also bars the special tokens that the
//! parser reads as structure.

use xgrammar_structural_tag::NormalizedToolChoice;
use xgrammar_structural_tag::format::{Format, TagFormat, TokenBoundary};
use xgrammar_structural_tag::tool::{BuilderToolChoice, FunctionToolParam, function_parameters};

use super::{
    ATEM_CLOSE, ATEM_OPEN, EOM, INVOKE_CLOSE, INVOKE_OPEN, MESSAGE, PARAMETER_CLOSE,
    PARAMETER_OPEN, START,
};
use crate::output_grammar::arguments::{
    self, ArgumentOptions, ArgumentSyntax, ParameterKey, ValueOption, untyped_value,
};
use crate::output_grammar::{
    self, BuiltOutputGrammar, OutputGrammarContext, normalize_tool_choice,
};

/// Text that ends a parameter value in the parser.
const VALUE_TERMINATORS: [&str; 2] = [PARAMETER_CLOSE, INVOKE_CLOSE];
/// Markers the parser reads as structure in a message body.
const BODY_MARKERS: [&str; 3] = [EOM, START, MESSAGE];

/// Token IDs of the markers the grammar writes.
pub(super) struct MarkerIds {
    pub start: u32,
    pub message: u32,
    pub eom: u32,
}

/// Build the grammar of everything generated after the prompt, which ends with
/// `<|start|>assistant` unless `prompt_ended_message`, or `None` when the
/// request asks for no tool grammar and has no answer constraint.
pub(super) fn build_output_grammar(
    ctx: &OutputGrammarContext<'_>,
    markers: &MarkerIds,
    prompt_ended_message: bool,
) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
    let (call, choice) = match normalize_tool_choice(ctx)? {
        None if ctx.answer.is_none() => return Ok(None),
        // An `allowed_tools` choice that lists no tool allows no call.
        Some(NormalizedToolChoice {
            function_tools,
            choice,
            ..
        }) if !function_tools.is_empty() => (
            Some(Format::or(
                function_tools.iter().map(|tool| markers.call(tool)).collect(),
            )),
            choice,
        ),
        _ => (None, BuilderToolChoice::Auto),
    };
    // The calls the choice allows, joined by `between` when it allows several.
    let calls = |between: &Format| {
        call.clone().map(|call| {
            if ctx.parallel_tool_calls && !choice.is_forced() {
                Format::sequence(vec![
                    call.clone(),
                    Format::star(Format::sequence(vec![
                        Format::token(i64::from(markers.eom)),
                        markers.start_assistant(),
                        between.clone(),
                        call,
                    ])),
                ])
            } else {
                call
            }
        })
    };
    let output = |calls: Option<Format>, answer: Format| match calls {
        None => answer,
        Some(calls) => match choice {
            BuilderToolChoice::Auto => Format::or(vec![calls, answer]),
            BuilderToolChoice::Required | BuilderToolChoice::Forced => calls,
        },
    };

    let format = match (ctx.answer, ctx.commentary) {
        // The answer constraint governs commentary on a route that labels
        // none.
        (Some(answer), None) => {
            let reasoning = markers.messages(None);
            let calls = calls(&reasoning).map(|calls| {
                Format::sequence(vec![
                    reasoning.clone(),
                    Format::optional(Format::sequence(vec![
                        markers.message("commentary", answer.clone()),
                        reasoning.clone(),
                    ])),
                    calls,
                ])
            });
            let answer = Format::sequence(vec![reasoning, markers.answer(answer.clone())]);
            output(calls, answer)
        }
        // Free without an answer constraint, and in the route's format when
        // it labels commentary apart from the answer.
        (answer, commentary) => {
            let free_commentary = Format::any_text();
            let messages = markers.messages(Some(commentary.unwrap_or(&free_commentary)));
            let answer = markers.answer(answer.cloned().unwrap_or_else(free_answer));
            Format::sequence(vec![messages.clone(), output(calls(&messages), answer)])
        }
    };

    // Without the generation prompt, the model opens its first message.
    let format = if prompt_ended_message {
        Format::sequence(vec![markers.start_assistant(), format])
    } else {
        format
    };
    Ok(Some(BuiltOutputGrammar::from_token_zero(format)))
}

impl MarkerIds {
    /// `<|start|>assistant`, which opens an assistant message.
    fn start_assistant(&self) -> Format {
        Format::sequence(vec![
            Format::token(i64::from(self.start)),
            Format::const_string("assistant"),
        ])
    }

    /// ` to=RECIPIENT<|message|>`, the header of a message.
    fn header(&self, recipient: &str) -> Format {
        Format::sequence(vec![
            Format::const_string(format!(" to={recipient}")),
            Format::token(i64::from(self.message)),
        ])
    }

    /// A message to `recipient` holding `content`, followed by the start of
    /// the next message.
    fn message(&self, recipient: &str, content: Format) -> Format {
        Format::sequence(vec![
            self.header(recipient),
            Format::Tag(TagFormat::new(
                "",
                excluding_body_markers(content),
                TokenBoundary::new(i64::from(self.eom)),
            )),
            self.start_assistant(),
        ])
    }

    /// Any number of `to=self` messages and, if `commentary` gives their
    /// format, `to=commentary` messages.
    fn messages(&self, commentary: Option<&Format>) -> Format {
        let reasoning = self.message("self", Format::any_text());
        Format::star(match commentary {
            Some(commentary) => Format::or(vec![
                reasoning,
                self.message("commentary", commentary.clone()),
            ]),
            None => reasoning,
        })
    }

    /// The `to=user` message holding `content`, which the stop token ends.
    fn answer(&self, content: Format) -> Format {
        Format::sequence(vec![self.header("user"), content])
    }

    /// The message of one call to `tool`: its header and one ATEM block with a
    /// single invoke, as the templates render it.
    fn call(&self, tool: &FunctionToolParam) -> Format {
        let name = &tool.function.name;
        let options = ArgumentOptions {
            excludes: VALUE_TERMINATORS.map(str::to_string).to_vec(),
            ..ArgumentOptions::default()
        };
        Format::sequence(vec![
            self.header(name),
            Format::const_string(format!("{ATEM_OPEN}\n{INVOKE_OPEN} name=\"{name}\">\n")),
            arguments::arguments(
                &function_parameters(&tool.function),
                &AtemArguments,
                &options,
            ),
            Format::const_string(format!("{INVOKE_CLOSE}\n{ATEM_CLOSE}")),
        ])
    }
}

/// `format`, free text in a message body, without the markers the parser
/// reads as structure there.
fn excluding_body_markers(format: Format) -> Format {
    match format {
        Format::AnyText(mut text) => {
            text.excludes.extend(BODY_MARKERS.map(str::to_string));
            Format::AnyText(text)
        }
        format => format,
    }
}

/// A free answer, which opens no other message: the parser would read one
/// after `<|eom|>`, `<|start|>`, or `<|message|>`.
fn free_answer() -> Format {
    Format::any_text_excluding(&BODY_MARKERS)
}

/// ATEM parameters: `<atem:parameter name="KEY">VALUE</atem:parameter>`, each
/// followed by a newline.
///
/// The parser keeps the raw text of a value whose schema admits only a string
/// and decodes any other value as JSON, so string options are raw text and
/// every other option is JSON.
struct AtemArguments;

impl ArgumentSyntax for AtemArguments {
    fn separator(&self) -> Option<Format> {
        None
    }

    fn parameter(&self, key: ParameterKey<'_>, options: &[ValueOption<'_>]) -> Option<Format> {
        // The request excludes the terminators from every value.
        untyped_value(options, &[]).map(|value| {
            key.tag(
                &format!("{PARAMETER_OPEN} name=\""),
                "\">",
                value,
                format!("{PARAMETER_CLOSE}\n"),
            )
        })
    }
}

#[cfg(test)]
mod tests;
