// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use expect_test::{Expect, expect};
use serde_json::json;
use xgrammar_structural_tag::ToolChoice;
use xgrammar_structural_tag::format::Format;

use super::{MarkerIds, build_output_grammar};
use crate::output_grammar::test_utils::outline;
use crate::output_grammar::{GrammarCoverage, OutputGrammarContext, ToolStrictLevel};
use crate::tool::Tool;

fn tools() -> Vec<Tool> {
    vec![Tool {
        name: "get_weather".to_string(),
        description: None,
        parameters: json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" },
                "days": { "type": "integer" },
            },
            "required": ["city"],
        }),
        strict: None,
        defer_loading: None,
    }]
}

fn answer() -> Format {
    Format::json_schema(json!({ "type": "object" }))
}

/// The grammar for `tool_choice`, with the answer constraint `answer` and
/// the route's `commentary` format.
struct Request<'a> {
    tool_choice: ToolChoice,
    tool_strict_level: ToolStrictLevel,
    parallel_tool_calls: bool,
    answer: Option<&'a Format>,
    commentary: Option<&'a Format>,
    prompt_ended_message: bool,
}

impl<'a> Request<'a> {
    fn new(tool_choice: ToolChoice) -> Self {
        Self {
            tool_choice,
            tool_strict_level: ToolStrictLevel::Parameter,
            parallel_tool_calls: true,
            answer: None,
            commentary: None,
            prompt_ended_message: false,
        }
    }

    fn build(&self) -> Option<Format> {
        let grammar = build_output_grammar(
            &OutputGrammarContext {
                tools: &tools(),
                tool_choice: &self.tool_choice,
                tool_strict_level: self.tool_strict_level,
                parallel_tool_calls: self.parallel_tool_calls,
                answer: self.answer,
                commentary: self.commentary,
            },
            &MarkerIds {
                start: 200022,
                message: 200023,
                eom: 200007,
            },
            self.prompt_ended_message,
        )
        .unwrap()?;
        assert_eq!(grammar.coverage, GrammarCoverage::FromTokenZero);
        Some(grammar.format)
    }

    fn check(&self, expected: Expect) {
        expected.assert_eq(&outline(&self.build().expect("grammar")));
    }
}

#[test]
fn no_grammar_without_tool_constraint_or_answer() {
    let mut request = Request::new(ToolChoice::auto());
    request.tool_strict_level = ToolStrictLevel::Auto;
    assert!(request.build().is_none());
    assert!(Request::new(ToolChoice::none()).build().is_none());
}

#[test]
fn auto_allows_single_invoke_calls_or_a_free_answer() {
    Request::new(ToolChoice::auto()).check(expect![[r#"
        sequence
          star
            or
              sequence
                sequence
                  ` to=self`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
              sequence
                sequence
                  ` to=commentary`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
          or
            sequence
              or
                sequence
                  sequence
                    ` to=get_weather`
                    token 200023
                  `<atem:function_calls>\n<atem:invoke name="get_weather">\n`
                  sequence
                    tag `<atem:parameter name="city">` text excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                    optional tag `<atem:parameter name="days">` json(integer) excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                  `</atem:invoke>\n</atem:function_calls>`
              star
                sequence
                  token 200007
                  sequence
                    token 200022
                    `assistant`
                  star
                    or
                      sequence
                        sequence
                          ` to=self`
                          token 200023
                        tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                        sequence
                          token 200022
                          `assistant`
                      sequence
                        sequence
                          ` to=commentary`
                          token 200023
                        tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                        sequence
                          token 200022
                          `assistant`
                  or
                    sequence
                      sequence
                        ` to=get_weather`
                        token 200023
                      `<atem:function_calls>\n<atem:invoke name="get_weather">\n`
                      sequence
                        tag `<atem:parameter name="city">` text excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                        optional tag `<atem:parameter name="days">` json(integer) excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                      `</atem:invoke>\n</atem:function_calls>`
            sequence
              sequence
                ` to=user`
                token 200023
              text excluding [`<|eom|>`, `<|start|>`, `<|message|>`]
    "#]]);
}

#[test]
fn an_answer_constraint_governs_the_answer_and_one_preamble_before_calls() {
    let answer = answer();
    let mut request = Request::new(ToolChoice::none());
    request.answer = Some(&answer);
    request.check(expect![[r#"
        sequence
          star
            sequence
              sequence
                ` to=self`
                token 200023
              tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
              sequence
                token 200022
                `assistant`
          sequence
            sequence
              ` to=user`
              token 200023
            json(object)
    "#]]);
    request.tool_choice = ToolChoice::auto();
    request.check(expect![[r#"
        or
          sequence
            star
              sequence
                sequence
                  ` to=self`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
            optional
              sequence
                sequence
                  sequence
                    ` to=commentary`
                    token 200023
                  tag `` json(object) token 200007
                  sequence
                    token 200022
                    `assistant`
                star
                  sequence
                    sequence
                      ` to=self`
                      token 200023
                    tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                    sequence
                      token 200022
                      `assistant`
            sequence
              or
                sequence
                  sequence
                    ` to=get_weather`
                    token 200023
                  `<atem:function_calls>\n<atem:invoke name="get_weather">\n`
                  sequence
                    tag `<atem:parameter name="city">` text excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                    optional tag `<atem:parameter name="days">` json(integer) excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                  `</atem:invoke>\n</atem:function_calls>`
              star
                sequence
                  token 200007
                  sequence
                    token 200022
                    `assistant`
                  star
                    sequence
                      sequence
                        ` to=self`
                        token 200023
                      tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                      sequence
                        token 200022
                        `assistant`
                  or
                    sequence
                      sequence
                        ` to=get_weather`
                        token 200023
                      `<atem:function_calls>\n<atem:invoke name="get_weather">\n`
                      sequence
                        tag `<atem:parameter name="city">` text excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                        optional tag `<atem:parameter name="days">` json(integer) excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                      `</atem:invoke>\n</atem:function_calls>`
          sequence
            star
              sequence
                sequence
                  ` to=self`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
            sequence
              sequence
                ` to=user`
                token 200023
              json(object)
    "#]]);
}

#[test]
fn a_route_that_labels_commentary_keeps_it_next_to_an_answer_constraint() {
    let answer = answer();
    let commentary = Format::any_text();
    let mut request = Request::new(ToolChoice::none());
    request.answer = Some(&answer);
    request.commentary = Some(&commentary);
    request.check(expect![[r#"
        sequence
          star
            or
              sequence
                sequence
                  ` to=self`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
              sequence
                sequence
                  ` to=commentary`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
          sequence
            sequence
              ` to=user`
              token 200023
            json(object)
    "#]]);
    request.tool_choice = ToolChoice::required();
    request.check(expect![[r#"
        sequence
          star
            or
              sequence
                sequence
                  ` to=self`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
              sequence
                sequence
                  ` to=commentary`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
          sequence
            or
              sequence
                sequence
                  ` to=get_weather`
                  token 200023
                `<atem:function_calls>\n<atem:invoke name="get_weather">\n`
                sequence
                  tag `<atem:parameter name="city">` text excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                  optional tag `<atem:parameter name="days">` json(integer) excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                `</atem:invoke>\n</atem:function_calls>`
            star
              sequence
                token 200007
                sequence
                  token 200022
                  `assistant`
                star
                  or
                    sequence
                      sequence
                        ` to=self`
                        token 200023
                      tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                      sequence
                        token 200022
                        `assistant`
                    sequence
                      sequence
                        ` to=commentary`
                        token 200023
                      tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                      sequence
                        token 200022
                        `assistant`
                or
                  sequence
                    sequence
                      ` to=get_weather`
                      token 200023
                    `<atem:function_calls>\n<atem:invoke name="get_weather">\n`
                    sequence
                      tag `<atem:parameter name="city">` text excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                      optional tag `<atem:parameter name="days">` json(integer) excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                    `</atem:invoke>\n</atem:function_calls>`
    "#]]);
}

#[test]
fn one_call_without_parallel_calls_or_for_a_named_tool() {
    let mut request = Request::new(ToolChoice::required());
    request.parallel_tool_calls = false;
    request.check(expect![[r#"
        sequence
          star
            or
              sequence
                sequence
                  ` to=self`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
              sequence
                sequence
                  ` to=commentary`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
          or
            sequence
              sequence
                ` to=get_weather`
                token 200023
              `<atem:function_calls>\n<atem:invoke name="get_weather">\n`
              sequence
                tag `<atem:parameter name="city">` text excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                optional tag `<atem:parameter name="days">` json(integer) excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
              `</atem:invoke>\n</atem:function_calls>`
    "#]]);
    Request::new(ToolChoice::function("get_weather")).check(expect![[r#"
        sequence
          star
            or
              sequence
                sequence
                  ` to=self`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
              sequence
                sequence
                  ` to=commentary`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
          or
            sequence
              sequence
                ` to=get_weather`
                token 200023
              `<atem:function_calls>\n<atem:invoke name="get_weather">\n`
              sequence
                tag `<atem:parameter name="city">` text excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
                optional tag `<atem:parameter name="days">` json(integer) excluding [`</atem:parameter>`, `</atem:invoke>`] `</atem:parameter>\n`
              `</atem:invoke>\n</atem:function_calls>`
    "#]]);
}

#[test]
fn a_prompt_that_ended_a_message_opens_the_first_one() {
    let answer = answer();
    let mut request = Request::new(ToolChoice::none());
    request.answer = Some(&answer);
    request.prompt_ended_message = true;
    request.check(expect![[r#"
        sequence
          sequence
            token 200022
            `assistant`
          sequence
            star
              sequence
                sequence
                  ` to=self`
                  token 200023
                tag `` text excluding [`<|eom|>`, `<|start|>`, `<|message|>`] token 200007
                sequence
                  token 200022
                  `assistant`
            sequence
              sequence
                ` to=user`
                token 200023
              json(object)
    "#]]);
}
