// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Structural-tag grammar for HY XML-style tool calls.

use xgrammar_structural_tag::NormalizedToolChoice;
use xgrammar_structural_tag::format::{Format, TagFormat, TriggeredTagsFormat};
use xgrammar_structural_tag::tool::{BuilderToolChoice, FunctionToolParam, function_parameters};

use super::{HyDialect, HyToolMarkers};
use crate::output_grammar::arguments::{
    self, ArgumentOptions, ArgumentSyntax, ParameterKey, ToolGrammarBudget, ValueOption,
    untyped_value,
};
use crate::output_grammar::{self, OutputGrammarContext};

/// Build the tool-call block for the context's tool choice, or `None` when no
/// tool grammar applies.
pub(super) fn call_format(
    markers: &HyToolMarkers,
    dialect: HyDialect,
    ctx: &OutputGrammarContext<'_>,
) -> output_grammar::Result<Option<Format>> {
    let Some(NormalizedToolChoice {
        function_tools,
        choice,
        ..
    }) = output_grammar::normalize_tool_choice(ctx)?
    else {
        return Ok(None);
    };
    // An `auto` allowed-tools choice may list no tool.
    if function_tools.is_empty() {
        return Ok(None);
    }

    let syntax = HyArguments { markers, dialect };
    let options = ArgumentOptions {
        excludes: markers.iter().map(str::to_string).collect(),
        ..ArgumentOptions::default()
    };
    let separator = dialect.separator();
    let single_call = choice.is_forced() || !ctx.parallel_tool_calls;
    let mut budget = ToolGrammarBudget::default();
    let calls = Format::tags_with_separator(
        function_tools
            .iter()
            .map(|tool| syntax.call_tag(tool, &options, &mut budget))
            .collect::<output_grammar::Result<Vec<_>>>()?,
        separator,
        true,
        single_call,
    );
    let begin = format!("{}{separator}", markers.tool_calls_start);
    let end = format!("{separator}{}", markers.tool_calls_end);

    Ok(Some(match choice {
        // The parser ignores everything after the first block.
        BuilderToolChoice::Auto => Format::TriggeredTags(
            TriggeredTagsFormat::new(
                &[&markers.tool_calls_start],
                vec![TagFormat::new(begin, calls, end)],
            )
            .with_stop_after_first(true),
        ),
        BuilderToolChoice::Required | BuilderToolChoice::Forced => Format::sequence(vec![
            Format::const_string(begin),
            calls,
            Format::const_string(end),
        ]),
    }))
}

/// HY arguments: `<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>`, each
/// with a line of its own in HY3, where a newline also separates the key from
/// the value and the first argument from the call header.
///
/// The chat template writes string values verbatim and every other value as
/// JSON, and the parser converts each value by its schema type, so string
/// options are raw text and every other option is JSON. The options exclude
/// every HY marker, which covers the value terminator, so values pass no
/// terminators of their own.
struct HyArguments<'a> {
    markers: &'a HyToolMarkers,
    dialect: HyDialect,
}

impl HyArguments<'_> {
    /// Build the tag for one call to `tool`.
    fn call_tag(
        &self,
        tool: &FunctionToolParam,
        options: &ArgumentOptions,
        budget: &mut ToolGrammarBudget,
    ) -> output_grammar::Result<TagFormat> {
        let markers = self.markers;
        let tool_sep = markers.tool_sep.as_deref().unwrap_or_default();
        Ok(TagFormat::new(
            format!(
                "{}{}{tool_sep}",
                markers.tool_call_start, tool.function.name
            ),
            arguments::arguments(&function_parameters(&tool.function), self, options, budget)?,
            markers.tool_call_end.as_str(),
        ))
    }
}

impl ArgumentSyntax for HyArguments<'_> {
    fn separator(&self) -> Option<Format> {
        let separator = self.dialect.separator();
        (!separator.is_empty()).then(|| Format::const_string(separator))
    }

    fn parameter(&self, key: ParameterKey<'_>, options: &[ValueOption<'_>]) -> Option<Format> {
        let value = untyped_value(options, &[])?;
        let markers = self.markers;
        let after_key = format!(
            "{}{}{}",
            markers.arg_key_end,
            self.dialect.separator(),
            markers.arg_value_start
        );
        Some(match key {
            ParameterKey::Declared(key) => Format::tag(
                format!("{}{key}{after_key}", markers.arg_key_start),
                value,
                markers.arg_value_end.as_str(),
            ),
            // The parser takes any key text, so free keys are not limited to
            // the identifiers of `ParameterKey::FREE_PATTERN`.
            ParameterKey::Free => Format::sequence(vec![
                Format::const_string(&markers.arg_key_start),
                Format::any_text_excluding(&markers.iter().collect::<Vec<_>>()),
                Format::const_string(after_key),
                value,
                Format::const_string(&markers.arg_value_end),
            ]),
        })
    }
}

#[cfg(test)]
mod tests {
    use expect_test::{Expect, expect};
    use serde_json::{Value, json};
    use xgrammar_structural_tag::ToolChoice;

    use crate::output_grammar::test_utils::outline;
    use crate::output_grammar::{OutputGrammarContext, ToolStrictLevel};
    use crate::tool::{HyDialect, HyToolParser, Tool, ToolParser};

    fn tool(name: &str, parameters: Value, strict: Option<bool>) -> Tool {
        Tool {
            name: name.to_string(),
            description: None,
            parameters,
            strict,
            defer_loading: None,
        }
    }

    fn weather(strict: Option<bool>) -> Tool {
        tool(
            "get_weather",
            json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "days": { "type": "integer" }
                },
                "required": ["city"]
            }),
            strict,
        )
    }

    /// Context options besides the tools and tool choice.
    #[derive(Clone, Copy)]
    struct Options {
        tool_strict_level: ToolStrictLevel,
        parallel_tool_calls: bool,
    }

    impl Default for Options {
        fn default() -> Self {
            Self {
                tool_strict_level: ToolStrictLevel::Auto,
                parallel_tool_calls: true,
            }
        }
    }

    fn build(
        dialect: HyDialect,
        suffix: &str,
        tools: &[Tool],
        tool_choice: ToolChoice,
        options: Options,
    ) -> String {
        let format = HyToolParser::new(tools, suffix, dialect)
            .build_call_format(&OutputGrammarContext {
                tools,
                tool_choice: &tool_choice,
                tool_strict_level: options.tool_strict_level,
                parallel_tool_calls: options.parallel_tool_calls,
                answer: None,
                commentary: None,
            })
            .unwrap()
            .expect("tool grammar");
        outline(&format)
    }

    fn check(dialect: HyDialect, tools: &[Tool], tool_choice: ToolChoice, expected: Expect) {
        expected.assert_eq(&build(dialect, "", tools, tool_choice, Options::default()));
    }

    #[test]
    fn strict_tool_types_declared_hy3_arguments() {
        expect![[r#"
            sequence
              `<tool_calls:opensource>\n`
              tags_with_separator `\n` at_least_one
                tag `<tool_call:opensource>get_weather<tool_sep:opensource>` .. `</tool_call:opensource>`
                  sequence
                    `\n`
                    sequence
                      tag `<arg_key:opensource>city</arg_key:opensource>\n<arg_value:opensource>` text excluding [`<tool_calls:opensource>`, `</tool_calls:opensource>`, `<tool_call:opensource>`, `</tool_call:opensource>`, `<tool_sep:opensource>`, `<arg_key:opensource>`, `</arg_key:opensource>`, `<arg_value:opensource>`, `</arg_value:opensource>`] `</arg_value:opensource>`
                      `\n`
                    optional
                      sequence
                        tag `<arg_key:opensource>days</arg_key:opensource>\n<arg_value:opensource>` json(integer) excluding [`<tool_calls:opensource>`, `</tool_calls:opensource>`, `<tool_call:opensource>`, `</tool_call:opensource>`, `<tool_sep:opensource>`, `<arg_key:opensource>`, `</arg_key:opensource>`, `<arg_value:opensource>`, `</arg_value:opensource>`] `</arg_value:opensource>`
                        `\n`
              `\n</tool_calls:opensource>`
        "#]]
        .assert_eq(&build(
            HyDialect::V3,
            ":opensource",
            &[weather(Some(true))],
            ToolChoice::required(),
            Options::default(),
        ));
    }

    #[test]
    fn strict_tool_types_declared_compact_hy4_arguments() {
        expect![[r#"
            sequence
              `<tool_calls:opensource>`
              tags_with_separator `` at_least_one
                tag `<tool_call:opensource>get_weather` .. `</tool_call:opensource>`
                  sequence
                    tag `<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>` text excluding [`<tool_calls:opensource>`, `</tool_calls:opensource>`, `<tool_call:opensource>`, `</tool_call:opensource>`, `<arg_key:opensource>`, `</arg_key:opensource>`, `<arg_value:opensource>`, `</arg_value:opensource>`] `</arg_value:opensource>`
                    optional tag `<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>` json(integer) excluding [`<tool_calls:opensource>`, `</tool_calls:opensource>`, `<tool_call:opensource>`, `</tool_call:opensource>`, `<arg_key:opensource>`, `</arg_key:opensource>`, `<arg_value:opensource>`, `</arg_value:opensource>`] `</arg_value:opensource>`
              `</tool_calls:opensource>`
        "#]]
        .assert_eq(&build(
            HyDialect::V4,
            ":opensource",
            &[weather(Some(true))],
            ToolChoice::required(),
            Options::default(),
        ));
    }

    #[test]
    fn non_strict_tool_takes_any_arguments() {
        let non_strict = |strict| {
            build(
                HyDialect::V4,
                "",
                &[weather(strict)],
                ToolChoice::required(),
                Options::default(),
            )
        };
        assert_eq!(non_strict(Some(false)), non_strict(None));
        expect![[r#"
            sequence
              `<tool_calls>`
              tags_with_separator `` at_least_one
                tag `<tool_call>get_weather` .. `</tool_call>`
                  star
                    sequence
                      `<arg_key>`
                      text excluding [`<tool_calls>`, `</tool_calls>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                      `</arg_key><arg_value>`
                      text excluding [`<tool_calls>`, `</tool_calls>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                      `</arg_value>`
              `</tool_calls>`
        "#]].assert_eq(&non_strict(None));

        // The `parameter` level pins the schema of a tool that is not strict.
        let strict = build(
            HyDialect::V4,
            "",
            &[weather(Some(true))],
            ToolChoice::required(),
            Options::default(),
        );
        let parameter_level = build(
            HyDialect::V4,
            "",
            &[weather(None)],
            ToolChoice::required(),
            Options {
                tool_strict_level: ToolStrictLevel::Parameter,
                ..Options::default()
            },
        );
        assert_eq!(parameter_level, strict);
    }

    #[test]
    fn strict_arguments_follow_referenced_and_additional_property_schemas() {
        let tools = [
            tool(
                "search",
                json!({
                    "$ref": "#/$defs/query",
                    "$defs": {
                        "query": {
                            "type": "object",
                            "properties": { "q": { "type": "string" } },
                            "required": ["q"]
                        }
                    }
                }),
                Some(true),
            ),
            tool(
                "tally",
                json!({
                    "type": "object",
                    "additionalProperties": { "type": "integer" }
                }),
                Some(true),
            ),
        ];
        check(
            HyDialect::V4,
            &tools,
            ToolChoice::required(),
            expect![[r#"
                sequence
                  `<tool_calls>`
                  tags_with_separator `` at_least_one
                    tag `<tool_call>search` tag `<arg_key>q</arg_key><arg_value>` text excluding [`<tool_calls>`, `</tool_calls>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`] `</arg_value>` `</tool_call>`
                    tag `<tool_call>tally` .. `</tool_call>`
                      star
                        sequence
                          `<arg_key>`
                          text excluding [`<tool_calls>`, `</tool_calls>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                          `</arg_key><arg_value>`
                          json(integer) excluding [`<tool_calls>`, `</tool_calls>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                          `</arg_value>`
                  `</tool_calls>`
            "#]],
        );
    }

    #[test]
    fn only_unconstrained_values_collapse_to_free_text() {
        let tools = [tool(
            "annotate",
            json!({
                "type": "object",
                "properties": {
                    "note": {},
                    "id": { "anyOf": [{ "type": "string" }, { "type": "integer" }] }
                },
                "required": ["note", "id"]
            }),
            Some(true),
        )];
        check(
            HyDialect::V4,
            &tools,
            ToolChoice::required(),
            expect![[r#"
                sequence
                  `<tool_calls>`
                  tags_with_separator `` at_least_one
                    tag `<tool_call>annotate` .. `</tool_call>`
                      sequence
                        tag `<arg_key>note</arg_key><arg_value>` text excluding [`<tool_calls>`, `</tool_calls>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`] `</arg_value>`
                        tag `<arg_key>id</arg_key><arg_value>` .. `</arg_value>`
                          or
                            text excluding [`<tool_calls>`, `</tool_calls>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                            json(integer) excluding [`<tool_calls>`, `</tool_calls>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                  `</tool_calls>`
            "#]],
        );
    }

    #[test]
    fn parameterless_strict_tool_matches_the_template_body() {
        let tools = [tool(
            "get_current_date",
            json!({ "type": "object", "properties": {} }),
            Some(true),
        )];
        check(
            HyDialect::V3,
            &tools,
            ToolChoice::function("get_current_date"),
            expect![[r#"
                sequence
                  `<tool_calls>\n`
                  tags_with_separator `\n` at_least_one stop_after_first
                    tag `<tool_call>get_current_date<tool_sep>` `\n` `</tool_call>`
                  `\n</tool_calls>`
            "#]],
        );
        check(
            HyDialect::V4,
            &tools,
            ToolChoice::function("get_current_date"),
            expect![[r#"
                sequence
                  `<tool_calls>`
                  tags_with_separator `` at_least_one stop_after_first
                    tag `<tool_call>get_current_date` `` `</tool_call>`
                  `</tool_calls>`
            "#]],
        );
    }

    #[test]
    fn auto_block_may_follow_text_and_ends_the_output() {
        let tools = [tool(
            "get_current_date",
            json!({ "type": "object", "properties": {} }),
            Some(true),
        )];
        check(
            HyDialect::V3,
            &tools,
            ToolChoice::auto(),
            expect![[r#"
                triggered_tags [`<tool_calls>`] stop_after_first
                  tag `<tool_calls>\n` .. `\n</tool_calls>`
                    tags_with_separator `\n` at_least_one
                      tag `<tool_call>get_current_date<tool_sep>` `\n` `</tool_call>`
            "#]],
        );
    }

    #[test]
    fn single_call_requests_stop_after_the_first_call() {
        let tools = [weather(None)];
        // The `function` level constrains `auto` with parallel calls too.
        let parallel_calls = Options {
            tool_strict_level: ToolStrictLevel::Function,
            ..Options::default()
        };
        let single_call = Options {
            parallel_tool_calls: false,
            ..parallel_calls
        };
        for tool_choice in [ToolChoice::auto(), ToolChoice::required()] {
            let parallel = build(
                HyDialect::V4,
                "",
                &tools,
                tool_choice.clone(),
                parallel_calls,
            );
            let single = build(HyDialect::V4, "", &tools, tool_choice, single_call);
            // Only the list of calls changes.
            assert_eq!(
                single,
                parallel.replacen("at_least_one\n", "at_least_one stop_after_first\n", 1),
            );
            assert_ne!(single, parallel);
        }
    }
}
