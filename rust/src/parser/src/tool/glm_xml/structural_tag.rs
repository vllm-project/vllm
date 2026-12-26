// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Structural-tag grammar for GLM-4.7 XML-style tool calls.

use serde_json::{Map, Value, json};
use xgrammar_structural_tag::builders::{
    ReasoningMode, StructuralTagBuilder, StructuralTagContext, StructuralTagOptions,
};
use xgrammar_structural_tag::format::{
    Format, JsonSchemaFormat, JsonSchemaStyle, StructuralTag, TagFormat, TriggeredTagsFormat,
};
use xgrammar_structural_tag::tool::{BuilderToolChoice, FunctionToolParam};
use xgrammar_structural_tag::{Model, Result};

use crate::output_grammar::arguments::one_of;

use super::{
    ARG_KEY_END, ARG_KEY_START, ARG_VALUE_END, ARG_VALUE_START, TOOL_CALL_END, TOOL_CALL_START,
};

const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";

/// Markers a free-text value or the reasoning body must not contain.
const VALUE_EXCLUDES: &[&str] = &[
    THINK_START,
    THINK_END,
    TOOL_CALL_START,
    TOOL_CALL_END,
    ARG_KEY_START,
    ARG_KEY_END,
    ARG_VALUE_START,
    ARG_VALUE_END,
];

/// Only scalar values are pinned as bare JSON. Array and object values stay raw
/// text: a JSON grammar there admits only JSON escapes after a backslash, so text
/// the model writes with bare backslashes (a Windows path) is forced into escapes
/// the model gives near-zero probability. The parser keeps the raw text when such
/// a value is not valid JSON.
const JSON_SCALAR_TYPES: &[&str] = &["integer", "number", "boolean", "null"];

/// GLM-4.7 structural-tag builder that constrains non-strict tools by their keys
/// and scalar value types, like the Python `glm_4_7` structural tag.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Glm47StructuralTagBuilder;

impl StructuralTagBuilder for Glm47StructuralTagBuilder {
    fn build(&self, ctx: StructuralTagContext<'_>) -> Result<StructuralTag> {
        let tools = ctx.function_tools;
        let options = ctx.options;
        // Strict-only requests stay identical to the xgrammar builtin.
        if !tools.is_empty() && tools.iter().all(is_strict) {
            return Model::Glm47.builder().build(ctx);
        }

        let tags = tools
            .iter()
            .map(|tool| {
                if is_strict(tool) {
                    strict_tool_tag(tool, options)
                } else {
                    tool_tag(tool, options)
                }
            })
            .collect::<Vec<_>>();
        let single = !options.parallel_tool_calls;
        let calls = match ctx.tool_choice {
            // Keep the trigger itself out of the excludes so tag dispatch works.
            BuilderToolChoice::Auto => {
                let excludes = text_excludes(options)
                    .iter()
                    .copied()
                    .filter(|marker| *marker != TOOL_CALL_START)
                    .collect::<Vec<_>>();
                Format::TriggeredTags(
                    TriggeredTagsFormat::new(&[TOOL_CALL_START], tags)
                        .with_excludes(&excludes)
                        .with_stop_after_first(single),
                )
            }
            BuilderToolChoice::Required => Format::tags_with_separator(tags, "", true, single),
            BuilderToolChoice::Forced => Format::tags_with_separator(tags, "", true, true),
        };

        let reasoning = match options.reasoning {
            ReasoningMode::Disabled => None,
            ReasoningMode::Enabled => Some(reasoning_block("", options)),
            ReasoningMode::Auto => Some(Format::optional(reasoning_block(THINK_START, options))),
        };
        Ok(StructuralTag::new(match reasoning {
            Some(reasoning) => Format::sequence(vec![reasoning, calls]),
            None => calls,
        }))
    }

    fn marker_tokens(&self) -> Option<&'static [&'static str]> {
        Model::Glm47.builder().marker_tokens()
    }
}

fn is_strict(tool: &FunctionToolParam) -> bool {
    tool.function.strict == Some(true)
}

/// Markers excluded from free text outside argument values, as in the xgrammar builtin.
fn text_excludes(options: StructuralTagOptions) -> &'static [&'static str] {
    if options.exclude_special_tokens {
        VALUE_EXCLUDES
    } else {
        &[]
    }
}

/// The reasoning block before the visible output, from `begin` through `</think>`.
fn reasoning_block(begin: &str, options: StructuralTagOptions) -> Format {
    Format::tag(
        begin,
        Format::any_text_excluding(text_excludes(options)),
        THINK_END,
    )
}

/// Schema-pinned tag matching the xgrammar builtin's strict content.
fn strict_tool_tag(tool: &FunctionToolParam, options: StructuralTagOptions) -> TagFormat {
    let parameters = tool.function.parameters.clone().unwrap_or(json!(true));
    call_tag(tool, glm_xml_schema(parameters, options))
}

/// Shallow tag for a non-strict tool: keys and scalar value types pinned.
fn tool_tag(tool: &FunctionToolParam, options: StructuralTagOptions) -> TagFormat {
    let Some(properties) = tool.function.parameters.as_ref().and_then(plain_properties) else {
        return call_tag(tool, glm_xml_schema(json!(true), options));
    };
    let pairs = properties
        .iter()
        .map(|(key, property)| {
            Format::sequence(vec![
                Format::const_string(format!(
                    "{ARG_KEY_START}{key}{ARG_KEY_END}{ARG_VALUE_START}"
                )),
                value_format(property),
                Format::const_string(ARG_VALUE_END),
            ])
        })
        .collect::<Vec<_>>();
    call_tag(tool, Format::star(one_of(pairs)))
}

fn call_tag(tool: &FunctionToolParam, content: Format) -> TagFormat {
    TagFormat::new(
        format!("{TOOL_CALL_START}{}", tool.function.name),
        content,
        TOOL_CALL_END,
    )
}

/// GLM XML schema content with the request's JSON schema options, as in the xgrammar builtin.
fn glm_xml_schema(schema: Value, options: StructuralTagOptions) -> Format {
    Format::JsonSchema(
        JsonSchemaFormat::new(schema)
            .with_style(JsonSchemaStyle::GlmXml)
            .with_any_order(options.any_order)
            .with_max_whitespace_cnt(options.max_whitespace_cnt),
    )
}

/// `properties` when the schema is a plain object schema with at least one key.
fn plain_properties(parameters: &Value) -> Option<&Map<String, Value>> {
    let properties = parameters.get("properties")?.as_object()?;
    let composed = ["$ref", "allOf", "anyOf", "oneOf", "patternProperties"]
        .iter()
        .any(|key| parameters.get(key).is_some());
    let open = parameters.get("additionalProperties") == Some(&Value::Bool(true));
    (!properties.is_empty() && !composed && !open).then_some(properties)
}

/// One argument value: an enum's literal spellings, a bare JSON scalar, or raw text.
fn value_format(property: &Value) -> Format {
    if let Some(values) = property
        .get("enum")
        .and_then(Value::as_array)
        .filter(|values| !values.is_empty())
    {
        return one_of(
            values
                .iter()
                .map(|value| match value {
                    Value::String(value) => Format::const_string(value.as_str()),
                    value => Format::const_string(value.to_string()),
                })
                .collect(),
        );
    }
    let types = match property.get("type") {
        Some(Value::Array(types)) => types.iter().collect(),
        types => vec![types.unwrap_or(&Value::Null)],
    };
    let scalar = |value: &&Value| value.as_str().is_some_and(|ty| JSON_SCALAR_TYPES.contains(&ty));
    if types.is_empty() || !types.iter().all(scalar) {
        return Format::any_text_excluding(VALUE_EXCLUDES);
    }
    one_of(types.into_iter().map(|ty| Format::json_schema(json!({ "type": ty }))).collect())
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use serde_json::{Value, json};
    use xgrammar_structural_tag::builders::StructuralTagOptions;
    use xgrammar_structural_tag::{
        FunctionDefinition, FunctionToolParam, Model, ToolChoice, ToolParam, build_structural_tag,
    };

    use super::Glm47StructuralTagBuilder;
    use crate::output_grammar::test_utils::outline;

    fn tool(name: &str, parameters: Value, strict: bool) -> ToolParam {
        ToolParam::Function(FunctionToolParam::new(
            FunctionDefinition::new(name).with_parameters(parameters).with_strict(strict),
        ))
    }

    fn weather(strict: bool) -> ToolParam {
        tool(
            "get_weather",
            json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "days": { "type": "integer" },
                    "unit": { "enum": ["c", "f"] },
                    "hours": { "type": "array" }
                },
                "required": ["city"]
            }),
            strict,
        )
    }

    fn options(parallel: bool) -> StructuralTagOptions {
        StructuralTagOptions::default()
            .with_reasoning(false)
            .with_parallel_tool_calls(parallel)
    }

    fn build_with(
        tools: &[ToolParam],
        choice: ToolChoice,
        options: StructuralTagOptions,
    ) -> String {
        let tag = build_structural_tag(Glm47StructuralTagBuilder, tools, choice, options).unwrap();
        outline(&tag.format)
    }

    fn build(tools: &[ToolParam], choice: ToolChoice, parallel: bool) -> String {
        build_with(tools, choice, options(parallel))
    }

    #[test]
    fn required_pins_keys_and_scalar_types_of_non_strict_tools() {
        expect![[r#"
            tags_with_separator `` at_least_one
              tag `<tool_call>get_weather` .. `</tool_call>`
                star
                  or
                    sequence
                      `<arg_key>city</arg_key><arg_value>`
                      text excluding [`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                      `</arg_value>`
                    sequence
                      `<arg_key>days</arg_key><arg_value>`
                      json(integer)
                      `</arg_value>`
                    sequence
                      `<arg_key>unit</arg_key><arg_value>`
                      or
                        `c`
                        `f`
                      `</arg_value>`
                    sequence
                      `<arg_key>hours</arg_key><arg_value>`
                      text excluding [`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                      `</arg_value>`
        "#]].assert_eq(&build(&[weather(false)], ToolChoice::required(), true));
    }

    #[test]
    fn auto_without_parallel_calls_triggers_on_the_call_opener_and_stops_after_one_call() {
        let lookup = tool("lookup", json!({ "type": "object" }), false);
        let tools = [weather(false), lookup];
        expect![[r#"
            triggered_tags [`<tool_call>`] excluding [`<think>`, `</think>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`] stop_after_first
              tag `<tool_call>get_weather` .. `</tool_call>`
                star
                  or
                    sequence
                      `<arg_key>city</arg_key><arg_value>`
                      text excluding [`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                      `</arg_value>`
                    sequence
                      `<arg_key>days</arg_key><arg_value>`
                      json(integer)
                      `</arg_value>`
                    sequence
                      `<arg_key>unit</arg_key><arg_value>`
                      or
                        `c`
                        `f`
                      `</arg_value>`
                    sequence
                      `<arg_key>hours</arg_key><arg_value>`
                      text excluding [`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                      `</arg_value>`
              tag `<tool_call>lookup` glm_xml(any) `</tool_call>`
        "#]].assert_eq(&build(&tools, ToolChoice::auto(), false));
    }

    #[test]
    fn named_tool_choice_allows_one_call_even_with_parallel_calls() {
        let lookup = tool("lookup", json!({ "type": "object" }), false);
        expect![[r#"
            tags_with_separator `` at_least_one stop_after_first
              tag `<tool_call>lookup` glm_xml(any) `</tool_call>`
        "#]]
        .assert_eq(&build(
            &[weather(false), lookup],
            ToolChoice::function("lookup"),
            true,
        ));
    }

    #[test]
    fn request_options_reach_schema_content_and_free_text_like_the_builtin() {
        let lookup = tool(
            "lookup",
            json!({ "type": "object", "properties": { "q": { "type": "string" } } }),
            true,
        );
        let options = options(true)
            .with_any_order(true)
            .with_max_whitespace_cnt(Some(2))
            .with_exclude_special_tokens(false);
        expect![[r#"
            triggered_tags [`<tool_call>`]
              tag `<tool_call>lookup` glm_xml({ q?: string }) any_order max_whitespace=2 `</tool_call>`
              tag `<tool_call>other` glm_xml(any) any_order max_whitespace=2 `</tool_call>`
        "#]]
        .assert_eq(&build_with(
            &[lookup, tool("other", json!({ "type": "object" }), false)],
            ToolChoice::auto(),
            options,
        ));
    }

    #[test]
    fn mixed_strictness_pins_only_strict_schemas() {
        let lookup = tool(
            "lookup",
            json!({ "type": "object", "properties": { "q": { "type": "string" } } }),
            true,
        );
        expect![[r#"
            tags_with_separator `` at_least_one
              tag `<tool_call>get_weather` .. `</tool_call>`
                star
                  or
                    sequence
                      `<arg_key>city</arg_key><arg_value>`
                      text excluding [`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                      `</arg_value>`
                    sequence
                      `<arg_key>days</arg_key><arg_value>`
                      json(integer)
                      `</arg_value>`
                    sequence
                      `<arg_key>unit</arg_key><arg_value>`
                      or
                        `c`
                        `f`
                      `</arg_value>`
                    sequence
                      `<arg_key>hours</arg_key><arg_value>`
                      text excluding [`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`]
                      `</arg_value>`
              tag `<tool_call>lookup` glm_xml({ q?: string }) `</tool_call>`
        "#]].assert_eq(&build(
            &[weather(false), lookup],
            ToolChoice::required(),
            true,
        ));
    }

    #[test]
    fn strict_only_tools_use_the_xgrammar_builtin() {
        let tools = [weather(true)];
        for choice in [ToolChoice::auto(), ToolChoice::required()] {
            let builtin = build_structural_tag(
                Model::Glm47.builder(),
                &tools,
                choice.clone(),
                StructuralTagOptions::default().with_reasoning(false),
            )
            .unwrap();
            assert_eq!(build(&tools, choice, true), outline(&builtin.format));
        }
    }
}
