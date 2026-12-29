// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Output grammar construction shared by reasoning and tool parsers.

use std::{fmt, str::FromStr};

use serde::Serialize;
use serde_json::{Map, Value, json};
use serde_with::{DeserializeFromStr, SerializeDisplay};
use thiserror::Error;
use xgrammar_structural_tag::builders::{StructuralTagBuilder, StructuralTagOptions};
use xgrammar_structural_tag::format::{
    EndBoundary, Format, JsonSchemaStyle, TagBoundary, TagFormat,
};
use xgrammar_structural_tag::tool::ToolChoiceValue;
use xgrammar_structural_tag::{
    FunctionDefinition, FunctionToolParam, NormalizedToolChoice, ToolChoice, ToolParam,
    bind_marker_tokens, build_structural_tag,
};

use crate::tool::Tool;

pub mod arguments;
#[cfg(any(test, feature = "test-util"))]
pub mod test_utils;

/// Result alias for output grammar construction.
pub type Result<T> = std::result::Result<T, OutputGrammarError>;

/// How much of the generated stream an output grammar covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GrammarCoverage {
    /// The grammar covers reasoning and advances from the first generated token.
    FromTokenZero,
    /// The grammar covers only output emitted after reasoning ends.
    FinalOutputOnly,
}

/// One parser-built output grammar and its generated-stream coverage.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BuiltOutputGrammar {
    /// Typed XGrammar structural-tag format.
    pub format: Format,
    /// Portion of the generated stream covered by `format`.
    pub coverage: GrammarCoverage,
}

impl BuiltOutputGrammar {
    /// A grammar that covers reasoning and everything after it.
    pub fn from_token_zero(format: Format) -> Self {
        Self {
            format,
            coverage: GrammarCoverage::FromTokenZero,
        }
    }

    /// A grammar that covers only the output emitted after reasoning ends.
    pub fn final_output_only(format: Format) -> Self {
        Self {
            format,
            coverage: GrammarCoverage::FinalOutputOnly,
        }
    }
}

/// Server-side floor for tool-call structural tags (`--tool-strict-level`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Default,
    DeserializeFromStr,
    SerializeDisplay,
)]
pub enum ToolStrictLevel {
    /// Derive tool constraints from the request's tool choice and per-tool strictness.
    #[default]
    Auto,
    /// Constrain the tool-call envelope for every request with tools.
    Function,
    /// Additionally pin argument schemas, as if every tool were `strict: true`.
    Parameter,
}

impl ToolStrictLevel {
    pub const AUTO_LITERAL: &str = "auto";
    pub const FUNCTION_LITERAL: &str = "function";
    pub const PARAMETER_LITERAL: &str = "parameter";
}

impl FromStr for ToolStrictLevel {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case(Self::AUTO_LITERAL) {
            Ok(Self::Auto)
        } else if value.eq_ignore_ascii_case(Self::FUNCTION_LITERAL) {
            Ok(Self::Function)
        } else if value.eq_ignore_ascii_case(Self::PARAMETER_LITERAL) {
            Ok(Self::Parameter)
        } else {
            Err(format!(
                "unknown tool strict level {value:?}; expected one of {}, {}, {}",
                Self::AUTO_LITERAL,
                Self::FUNCTION_LITERAL,
                Self::PARAMETER_LITERAL
            ))
        }
    }
}

impl fmt::Display for ToolStrictLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => Self::AUTO_LITERAL,
            Self::Function => Self::FUNCTION_LITERAL,
            Self::Parameter => Self::PARAMETER_LITERAL,
        })
    }
}

/// Request facts available while an initialized parser builds an output grammar.
pub struct OutputGrammarContext<'a> {
    /// Effective tools available for this generation.
    pub tools: &'a [Tool],
    /// Effective tool-choice policy.
    pub tool_choice: &'a ToolChoice,
    /// Server-side floor for tool-call constraints.
    pub tool_strict_level: ToolStrictLevel,
    /// Whether the request permits more than one tool call.
    pub parallel_tool_calls: bool,
    /// The user's constraint on the answer text, such as a `response_format`
    /// JSON schema, normalized to a format. A builder that composes it keeps
    /// the visible-text contract of
    /// [`UnifiedParser::build_output_grammar`](crate::unified::UnifiedParser::build_output_grammar);
    /// `None` leaves the answer free.
    pub answer: Option<&'a Format>,
    /// The format of commentary the route labels apart from the answer, such
    /// as Responses messages with `phase: commentary`; `None` on routes that
    /// cannot label it. A builder that composes it keeps the visible-text
    /// contract of
    /// [`UnifiedParser::build_output_grammar`](crate::unified::UnifiedParser::build_output_grammar).
    pub commentary: Option<&'a Format>,
}

/// Errors produced while building an output grammar.
#[derive(Debug, Error)]
pub enum OutputGrammarError {
    /// A model-specific structural-tag builder rejected its inputs.
    #[error("failed to build output grammar")]
    Build(#[from] xgrammar_structural_tag::Error),
    /// A model-specific parser could not project a builder format to its
    /// visible-output language.
    #[error("unexpected output grammar shape from `{builder}` builder")]
    UnexpectedBuilderFormat {
        /// Builder whose output did not match the parser's known shape.
        builder: &'static str,
    },
    /// The request asks for a grammar the model's protocol cannot express.
    #[error("{0}")]
    UnsupportedRequest(&'static str),
}

/// Build the visible (post-reasoning) language from a crate structural-tag
/// builder, or `None` when the request does not ask for strict tool calling.
///
/// This is the pre-existing strict-tool-calling grammar: the builder runs with
/// `reasoning = false`, so the result describes only what follows the reasoning
/// phase. It backs the default `ToolParser::build_visible_format` and the
/// native unified parsers that have not yet grown their own builder.
///
/// `token_markers` binds the builder's declared marker strings to their
/// dedicated tokens, for parsers that recognize those markers by token ID.
pub(crate) fn visible_format_from_builder(
    builder: Option<&dyn StructuralTagBuilder>,
    ctx: &OutputGrammarContext<'_>,
    token_markers: bool,
) -> Result<Option<Format>> {
    let Some(builder) = builder else {
        return Ok(None);
    };

    format_from_builder(
        builder,
        ctx,
        StructuralTagOptions::default()
            .with_reasoning(false)
            .with_token_markers(token_markers),
    )
}

fn format_from_builder(
    builder: &dyn StructuralTagBuilder,
    ctx: &OutputGrammarContext<'_>,
    options: StructuralTagOptions,
) -> Result<Option<Format>> {
    if !tool_grammar_applies(ctx) {
        return Ok(None);
    }

    // Rewrite the plain-text tags first, then bind marker tokens like
    // `build_structural_tag` would, so the rewrite sees the builder's strings.
    let token_markers = options.token_markers;
    let structural_tag = build_structural_tag(
        builder,
        &tool_params(ctx.tools, ctx.tool_strict_level),
        ctx.tool_choice.clone(),
        options
            .with_parallel_tool_calls(ctx.parallel_tool_calls)
            .with_token_markers(false),
    )?;
    let mut format = structural_tag.format;
    allow_qwen_xml_empty_calls(&mut format);
    if token_markers {
        let markers = builder
            .marker_tokens()
            .ok_or(xgrammar_structural_tag::Error::TokenMarkersUnsupported)?;
        format = bind_marker_tokens(format, markers)?;
    }

    Ok(Some(format))
}

const QWEN_XML_CALL_BEGIN: &str = "<tool_call>\n<function=";
const QWEN_XML_CALL_END: &str = "\n</function>\n</tool_call>";
const QWEN_XML_EMPTY_CALL_END: &str = "</function>\n</tool_call>";

/// Keywords whose effect on `{}` this check does not evaluate; a schema using
/// any of them keeps the builder's grammar.
const UNCHECKED_SCHEMA_KEYWORDS: &[&str] = &[
    "anyOf",
    "oneOf",
    "allOf",
    "not",
    "if",
    "$ref",
    "dependentRequired",
    "enum",
    "const",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmptyCallKind {
    /// The schema accepts only `{}`: the call has no parameters.
    Only,
    /// The schema accepts `{}` and also some parameters.
    Optional,
}

/// Whether a tool's argument schema accepts `{}`, and whether only `{}`.
///
/// Mirrors Python's `_empty_call_kind`. Without a JSON-schema validator this
/// decides `Optional` from the schema's structure, so schemas that need one
/// (combinators, `$ref`, `enum`/`const`) return `None` and stay unchanged.
fn empty_call_kind(schema: &Value) -> Option<EmptyCallKind> {
    let schema = match schema {
        Value::Bool(true) => return Some(EmptyCallKind::Optional),
        Value::Object(schema) => schema,
        _ => return None,
    };
    if UNCHECKED_SCHEMA_KEYWORDS.iter().any(|key| schema.contains_key(*key)) {
        return None;
    }
    let object_type = match schema.get("type") {
        None => true,
        Some(Value::String(kind)) => kind == "object",
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind == "object"),
        Some(_) => false,
    };
    let no_required = match schema.get("required") {
        None => true,
        Some(Value::Array(required)) => required.is_empty(),
        Some(_) => false,
    };
    let no_min_properties =
        schema.get("minProperties").and_then(Value::as_f64).is_none_or(|min| min <= 0.0);
    if !(object_type && no_required && no_min_properties) {
        return None;
    }
    let only = schema.get("type").is_none_or(|kind| kind == "object")
        && schema.get("properties").and_then(Value::as_object).is_some_and(Map::is_empty)
        && schema
            .get("patternProperties")
            .is_none_or(|patterns| patterns.as_object().is_some_and(Map::is_empty))
        && matches!(
            schema.get("additionalProperties"),
            None | Some(Value::Bool(false))
        );
    Some(if only {
        EmptyCallKind::Only
    } else {
        EmptyCallKind::Optional
    })
}

/// Let Qwen XML tool calls whose schema accepts `{}` close right after the
/// function header, the way the Qwen chat templates render them:
/// `<tool_call>\n<function=NAME>\n</function>\n</tool_call>`.
///
/// The crate's Qwen XML tags end in `\n</function>` after the arguments, and
/// an empty argument grammar only takes whitespace there, so the template's own
/// zero-argument form was rejected; the model could only continue with an
/// invented `<parameter=...>` (vllm-project/vllm#50989). Mirrors Python's
/// `_allow_qwen_xml_empty_call` (vllm-project/vllm#69963); other tags are left
/// unchanged.
fn allow_qwen_xml_empty_calls(format: &mut Format) {
    match format {
        Format::Tag(tag) => allow_qwen_xml_empty_call(tag),
        Format::TriggeredTags(triggered) => {
            triggered.tags.iter_mut().for_each(allow_qwen_xml_empty_call)
        }
        Format::TokenTriggeredTags(triggered) => {
            triggered.tags.iter_mut().for_each(allow_qwen_xml_empty_call);
        }
        Format::TagsWithSeparator(tags) => tags.tags.iter_mut().for_each(allow_qwen_xml_empty_call),
        Format::Sequence(sequence) => {
            sequence.elements.iter_mut().for_each(allow_qwen_xml_empty_calls)
        }
        Format::Or(or) => or.elements.iter_mut().for_each(allow_qwen_xml_empty_calls),
        Format::Optional(optional) => allow_qwen_xml_empty_calls(&mut optional.content),
        Format::Plus(plus) => allow_qwen_xml_empty_calls(&mut plus.content),
        Format::Star(star) => allow_qwen_xml_empty_calls(&mut star.content),
        Format::Repeat(repeat) => allow_qwen_xml_empty_calls(&mut repeat.content),
        Format::Dispatch(dispatch) => {
            dispatch.rules.iter_mut().for_each(|(_, rule)| allow_qwen_xml_empty_calls(rule))
        }
        Format::TokenDispatch(dispatch) => {
            dispatch.rules.iter_mut().for_each(|(_, rule)| allow_qwen_xml_empty_calls(rule))
        }
        _ => {}
    }
}

fn allow_qwen_xml_empty_call(tag: &mut TagFormat) {
    let is_qwen_xml_call = matches!(&tag.begin, TagBoundary::Text(begin) if begin.starts_with(QWEN_XML_CALL_BEGIN))
        && matches!(&tag.end, EndBoundary::Text(end) if end == QWEN_XML_CALL_END);
    let kind = match &*tag.content {
        Format::JsonSchema(content)
            if is_qwen_xml_call && content.style == JsonSchemaStyle::QwenXml =>
        {
            empty_call_kind(&content.json_schema)
        }
        _ => {
            allow_qwen_xml_empty_calls(&mut tag.content);
            return;
        }
    };
    let Some(kind) = kind else {
        return;
    };
    let arguments = std::mem::replace(&mut *tag.content, Format::const_string(""));
    *tag.content = match kind {
        EmptyCallKind::Only => Format::optional(Format::const_string("\n")),
        EmptyCallKind::Optional => Format::or(vec![
            Format::sequence(vec![arguments, Format::const_string("\n")]),
            Format::const_string(""),
        ]),
    };
    tag.end = EndBoundary::Text(QWEN_XML_EMPTY_CALL_END.to_string());
}

#[cfg(test)]
pub(crate) fn full_format_from_builder_for_test(
    builder: &dyn StructuralTagBuilder,
    ctx: &OutputGrammarContext<'_>,
    reasoning: xgrammar_structural_tag::builders::ReasoningMode,
) -> Result<Option<Format>> {
    format_from_builder(
        builder,
        ctx,
        StructuralTagOptions::default().with_reasoning(reasoning),
    )
}

/// Tools as builder inputs, strict when the tool or the server floor asks for it.
pub(crate) fn tool_params(tools: &[Tool], strict_level: ToolStrictLevel) -> Vec<ToolParam> {
    tools
        .iter()
        .map(|tool| {
            ToolParam::Function(FunctionToolParam::new(FunctionDefinition {
                name: tool.name.clone(),
                description: tool.description.clone(),
                // A missing (`Null`) or empty schema still constrains the arguments
                // to a JSON object, like Python's forced-tool path
                // (`_params_or_empty_object`): such a function takes `{}`.
                parameters: Some(match &tool.parameters {
                    schema if schema.is_null() || schema.as_object().is_some_and(Map::is_empty) => {
                        json!({"type": "object", "properties": {}})
                    }
                    schema => schema.clone(),
                }),
                strict: Some(
                    strict_level >= ToolStrictLevel::Parameter || tool.strict == Some(true),
                ),
            }))
        })
        .collect()
}

/// Normalize the request tools the way `build_structural_tag` does before
/// calling a crate builder, for model-owned grammar builders. Returns `None`
/// when the request asks for no tool grammar.
pub(crate) fn normalize_tool_choice(
    ctx: &OutputGrammarContext<'_>,
) -> Result<Option<NormalizedToolChoice>> {
    if !tool_grammar_applies(ctx) {
        return Ok(None);
    }

    let tools = tool_params(ctx.tools, ctx.tool_strict_level);
    let normalized =
        xgrammar_structural_tag::normalize_tool_choice(&tools, ctx.tool_choice.clone())?;
    Ok(Some(normalized))
}

/// Refuse a request whose answer constraint must be composed with tool calls,
/// for a parser that builds no tool grammar: the answer alone would make every
/// call impossible.
pub(crate) fn refuse_answer_without_tool_grammar(ctx: &OutputGrammarContext<'_>) -> Result<()> {
    // An `allowed_tools` choice that lists no tool allows no call.
    let allows_calls = match ctx.tool_choice {
        ToolChoice::AllowedTools(choice) => !choice.allowed_tools.tools.is_empty(),
        _ => true,
    };
    if ctx.answer.is_some() && allows_calls && tool_grammar_applies(ctx) {
        return Err(OutputGrammarError::UnsupportedRequest(
            "the tool parser builds no tool-call grammar, so `response_format` or \
             `structured_outputs` cannot be combined with tool calls; set `tool_choice` \
             to \"none\" or drop the constraint",
        ));
    }
    Ok(())
}

/// Whether the request asks for a tool grammar at all.
pub(crate) fn tool_grammar_applies(ctx: &OutputGrammarContext<'_>) -> bool {
    if ctx.tools.is_empty() {
        return false;
    }

    match ctx.tool_choice {
        ToolChoice::Value(ToolChoiceValue::None) => false,
        // With an answer constraint, the grammar must hold the calls `auto`
        // allows, or the answer would exclude them.
        ToolChoice::Value(ToolChoiceValue::Auto) => {
            ctx.tool_strict_level >= ToolStrictLevel::Function
                || ctx.tools.iter().any(|tool| tool.strict == Some(true))
                || ctx.answer.is_some()
                // `parallel_tool_calls = false` caps the model at one call,
                // which needs the call envelope in the grammar, like Python.
                || !ctx.parallel_tool_calls
        }
        ToolChoice::Value(ToolChoiceValue::Required)
        | ToolChoice::NamedFunction(_)
        | ToolChoice::AllowedTools(_)
        | ToolChoice::FlatAllowedTools(_)
        | ToolChoice::Builtin(_) => true,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use xgrammar_structural_tag::builders::Qwen3Builder;

    use super::*;

    fn tool(name: &str, strict: Option<bool>) -> Tool {
        Tool {
            name: name.to_string(),
            description: None,
            parameters: json!({
                "type": "object",
                "properties": { "query": { "type": "string" } },
                "required": ["query"]
            }),
            strict,
            defer_loading: None,
        }
    }

    fn build(tools: &[Tool], tool_choice: &ToolChoice) -> Option<Format> {
        visible_format_from_builder(
            Some(&Qwen3Builder),
            &OutputGrammarContext {
                tools,
                tool_choice,
                tool_strict_level: ToolStrictLevel::Auto,
                parallel_tool_calls: true,
                answer: None,
                commentary: None,
            },
            false,
        )
        .unwrap()
    }

    #[test]
    fn tool_grammar_requires_tools_and_a_constraining_choice() {
        let non_strict = [tool("search", None)];
        assert!(build(&non_strict, &ToolChoice::none()).is_none());
        assert!(build(&non_strict, &ToolChoice::auto()).is_none());
        assert!(build(&non_strict, &ToolChoice::required()).is_some());
        assert!(build(&non_strict, &ToolChoice::function("search")).is_some());

        // `auto` only constrains once at least one tool is strict.
        let strict = [tool("search", Some(true)), tool("lookup", None)];
        assert!(build(&strict, &ToolChoice::auto()).is_some());
    }

    fn build_at_level(tool_choice: ToolChoice, tools: Vec<Tool>, level: ToolStrictLevel) -> Format {
        visible_format_from_builder(
            Some(&Qwen3Builder),
            &OutputGrammarContext {
                tools: &tools,
                tool_choice: &tool_choice,
                tool_strict_level: level,
                parallel_tool_calls: true,
                answer: None,
                commentary: None,
            },
            false,
        )
        .unwrap()
        .unwrap()
    }

    fn tag_string(format: &Format) -> String {
        serde_json::to_string(format).unwrap()
    }

    fn qwen_xml_tool(name: &str, parameters: Value, strict: Option<bool>) -> Tool {
        Tool {
            name: name.to_string(),
            description: None,
            parameters,
            strict,
            defer_loading: None,
        }
    }

    /// The single-call request that exposed vllm-project/vllm#50989.
    fn build_qwen_xml(tools: &[Tool], token_markers: bool) -> Format {
        visible_format_from_builder(
            Some(&xgrammar_structural_tag::Model::Qwen3Coder),
            &OutputGrammarContext {
                tools,
                tool_choice: &ToolChoice::auto(),
                tool_strict_level: ToolStrictLevel::Auto,
                parallel_tool_calls: false,
                answer: None,
                commentary: None,
            },
            token_markers,
        )
        .unwrap()
        .unwrap()
    }

    fn collect_tags<'a>(format: &'a Format, tags: &mut Vec<&'a TagFormat>) {
        match format {
            Format::Tag(tag) => tags.push(tag),
            Format::TriggeredTags(triggered) => tags.extend(&triggered.tags),
            Format::TokenTriggeredTags(triggered) => tags.extend(&triggered.tags),
            Format::TagsWithSeparator(separated) => tags.extend(&separated.tags),
            Format::Sequence(sequence) => {
                sequence.elements.iter().for_each(|f| collect_tags(f, tags))
            }
            Format::Or(or) => or.elements.iter().for_each(|f| collect_tags(f, tags)),
            _ => {}
        }
    }

    fn call_tag<'a>(format: &'a Format, name: &str) -> &'a TagFormat {
        let mut tags = Vec::new();
        collect_tags(format, &mut tags);
        tags.into_iter()
            .find(|tag| serde_json::to_string(tag).unwrap().contains(&format!("<function={name}>")))
            .unwrap_or_else(|| panic!("no call tag for {name} in {}", tag_string(format)))
    }

    fn no_parameters() -> Value {
        json!({"type": "object", "properties": {}, "required": [], "additionalProperties": false})
    }

    fn is_empty_or_arguments(content: &Format) -> bool {
        matches!(content, Format::Or(or) if or.elements.len() == 2
            && matches!(&or.elements[0], Format::Sequence(s) if matches!(s.elements[0], Format::JsonSchema(_)))
            && or.elements[1] == Format::const_string(""))
    }

    #[test]
    fn non_strict_zero_argument_call_may_close_after_the_header() {
        // A non-strict tool's arguments are unconstrained (`true`), so the
        // single-call envelope must also accept the template's empty call.
        let tools = [qwen_xml_tool("activate_revision", no_parameters(), None)];
        let format = build_qwen_xml(&tools, false);
        let tag = call_tag(&format, "activate_revision");

        assert_eq!(
            tag.begin,
            TagBoundary::Text("<tool_call>\n<function=activate_revision>\n".into())
        );
        assert!(
            is_empty_or_arguments(&tag.content),
            "{}",
            tag_string(&format)
        );
        assert_eq!(
            tag.end,
            EndBoundary::Text("</function>\n</tool_call>".into())
        );
    }

    #[test]
    fn strict_zero_argument_call_closes_after_the_header() {
        let tools = [qwen_xml_tool(
            "activate_revision",
            no_parameters(),
            Some(true),
        )];
        let format = build_qwen_xml(&tools, false);
        let tag = call_tag(&format, "activate_revision");

        assert_eq!(*tag.content, Format::optional(Format::const_string("\n")));
        assert_eq!(
            tag.end,
            EndBoundary::Text("</function>\n</tool_call>".into())
        );
    }

    #[test]
    fn zero_argument_call_keeps_marker_tokens() {
        let tools = [qwen_xml_tool(
            "activate_revision",
            no_parameters(),
            Some(true),
        )];
        let format = build_qwen_xml(&tools, true);
        let tag = call_tag(&format, "activate_revision");
        let tag_json = serde_json::to_value(tag).unwrap();

        assert_eq!(tag_json["begin"]["token"], "<tool_call>");
        assert_eq!(tag_json["end"]["token"], "</tool_call>");
        let Format::Sequence(content) = &*tag.content else {
            panic!("expected the header, empty body and close in sequence: {tag_json}");
        };
        assert!(content.elements.contains(&Format::optional(Format::const_string("\n"))));
        assert_eq!(
            content.elements.last(),
            Some(&Format::const_string("</function>\n"))
        );
        assert!(!tag_string(&format).contains("<parameter="));
    }

    #[test]
    fn strict_call_with_required_arguments_is_unchanged() {
        let tools = [tool("search", Some(true))];
        let format = build_qwen_xml(&tools, false);
        let tag = call_tag(&format, "search");

        assert!(matches!(&*tag.content, Format::JsonSchema(_)));
        assert_eq!(
            tag.end,
            EndBoundary::Text("\n</function>\n</tool_call>".into())
        );
    }

    #[test]
    fn strict_call_with_optional_arguments_allows_both_forms() {
        let tools = [qwen_xml_tool(
            "list_files",
            json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            Some(true),
        )];
        let format = build_qwen_xml(&tools, false);
        let tag = call_tag(&format, "list_files");

        assert!(
            is_empty_or_arguments(&tag.content),
            "{}",
            tag_string(&format)
        );
        assert_eq!(
            tag.end,
            EndBoundary::Text("</function>\n</tool_call>".into())
        );
    }

    #[test]
    fn other_builders_are_untouched() {
        // Qwen3's JSON tags do not use the XML call shape.
        let tools = [qwen_xml_tool(
            "activate_revision",
            no_parameters(),
            Some(true),
        )];
        let format = visible_format_from_builder(
            Some(&Qwen3Builder),
            &OutputGrammarContext {
                tools: &tools,
                tool_choice: &ToolChoice::auto(),
                tool_strict_level: ToolStrictLevel::Auto,
                parallel_tool_calls: false,
                answer: None,
                commentary: None,
            },
            false,
        )
        .unwrap()
        .unwrap();
        assert!(!tag_string(&format).contains("</function>"));
        assert!(tag_string(&format).contains("activate_revision"));
    }

    #[test]
    fn empty_call_kind_follows_the_schema() {
        use EmptyCallKind::{Only, Optional};
        let cases = [
            (json!({"type": "object", "properties": {}}), Some(Only)),
            (no_parameters(), Some(Only)),
            (
                json!({"type": "object", "properties": {"a": {"type": "string"}}}),
                Some(Optional),
            ),
            (
                json!({"type": "object", "properties": {}, "additionalProperties": true}),
                Some(Optional),
            ),
            (
                json!({"type": ["object", "null"], "properties": {}}),
                Some(Optional),
            ),
            (json!(true), Some(Optional)),
            (
                json!({"type": "object", "properties": {"a": {}}, "required": ["a"]}),
                None,
            ),
            (
                json!({"type": "object", "properties": {}, "minProperties": 1}),
                None,
            ),
            (json!({"type": "string"}), None),
            (json!({"anyOf": [{"type": "object"}]}), None),
            (json!({"type": "object", "enum": [{}]}), None),
            (json!(false), None),
        ];
        for (schema, expected) in cases {
            assert_eq!(empty_call_kind(&schema), expected, "{schema}");
        }
    }

    #[test]
    fn parallel_tool_calls_false_constrains_auto_to_one_call() {
        // Limiting the call count needs the call envelope in the grammar, so a
        // single-call request constrains `auto` even without strict tools.
        let tools = [tool("search", None)];
        let build = |parallel_tool_calls| {
            visible_format_from_builder(
                Some(&Qwen3Builder),
                &OutputGrammarContext {
                    tools: &tools,
                    tool_choice: &ToolChoice::auto(),
                    tool_strict_level: ToolStrictLevel::Auto,
                    parallel_tool_calls,
                    answer: None,
                    commentary: None,
                },
                false,
            )
            .unwrap()
        };

        assert!(build(true).is_none());
        let single = build(false).expect("auto grammar limited to one call");
        let unlimited = build_at_level(
            ToolChoice::auto(),
            tools.to_vec(),
            ToolStrictLevel::Function,
        );
        assert_ne!(tag_string(&single), tag_string(&unlimited));
    }

    #[test]
    fn function_level_constrains_auto_without_strict_tools() {
        let request = build_at_level(
            ToolChoice::auto(),
            vec![tool("search", None)],
            ToolStrictLevel::Function,
        );

        assert!(tag_string(&request).contains("search"));
    }

    #[test]
    fn absent_strict_is_non_strict() {
        let unset = build_at_level(
            ToolChoice::required(),
            vec![tool("search", None)],
            ToolStrictLevel::Auto,
        );
        let non_strict = build_at_level(
            ToolChoice::required(),
            vec![tool("search", Some(false))],
            ToolStrictLevel::Auto,
        );
        let strict = build_at_level(
            ToolChoice::required(),
            vec![tool("search", Some(true))],
            ToolStrictLevel::Auto,
        );

        assert_eq!(tag_string(&unset), tag_string(&non_strict));
        assert_ne!(tag_string(&unset), tag_string(&strict));
    }

    #[test]
    fn strict_tool_does_not_pin_its_neighbour() {
        let mixed = build_at_level(
            ToolChoice::auto(),
            vec![tool("weather", Some(true)), tool("search", None)],
            ToolStrictLevel::Auto,
        );
        let explicit = build_at_level(
            ToolChoice::auto(),
            vec![tool("weather", Some(true)), tool("search", Some(false))],
            ToolStrictLevel::Auto,
        );

        assert_eq!(tag_string(&mixed), tag_string(&explicit));
    }

    #[test]
    fn parameter_level_pins_argument_schemas() {
        let pinned = build_at_level(
            ToolChoice::auto(),
            vec![tool("search", None)],
            ToolStrictLevel::Parameter,
        );
        let strict = build_at_level(
            ToolChoice::auto(),
            vec![tool("search", Some(true))],
            ToolStrictLevel::Auto,
        );
        let envelope_only = build_at_level(
            ToolChoice::auto(),
            vec![tool("search", None)],
            ToolStrictLevel::Function,
        );

        assert_eq!(tag_string(&pinned), tag_string(&strict));
        assert_ne!(tag_string(&pinned), tag_string(&envelope_only));
    }

    #[test]
    fn strict_tool_without_parameters_takes_an_empty_object() {
        let with_parameters = |parameters, strict| Tool {
            parameters,
            ..tool("get_time", strict)
        };
        let empty_object = build_at_level(
            ToolChoice::required(),
            vec![with_parameters(
                json!({"type": "object", "properties": {}}),
                Some(true),
            )],
            ToolStrictLevel::Auto,
        );

        // An omitted `parameters` deserializes to `Null`, which is not a schema.
        for parameters in [Value::Null, json!({})] {
            for (strict, level) in [
                (Some(true), ToolStrictLevel::Auto),
                (None, ToolStrictLevel::Parameter),
            ] {
                let pinned = build_at_level(
                    ToolChoice::required(),
                    vec![with_parameters(parameters.clone(), strict)],
                    level,
                );
                assert_eq!(
                    tag_string(&pinned),
                    tag_string(&empty_object),
                    "parameters: {parameters}, strict: {strict:?}, level: {level:?}"
                );
            }
        }
    }

    #[test]
    fn tool_strict_level_parses_case_insensitively() {
        assert_eq!("AUTO".parse::<ToolStrictLevel>(), Ok(ToolStrictLevel::Auto));
        assert_eq!(
            "PARAMETER".parse::<ToolStrictLevel>(),
            Ok(ToolStrictLevel::Parameter)
        );
        assert_eq!(
            "function".parse::<ToolStrictLevel>(),
            Ok(ToolStrictLevel::Function)
        );
        assert_eq!(ToolStrictLevel::default(), ToolStrictLevel::Auto);
        assert_eq!(
            serde_json::to_value(ToolStrictLevel::Auto).unwrap(),
            json!("auto")
        );
        assert_eq!(
            serde_json::from_value::<ToolStrictLevel>(json!("auto")).unwrap(),
            ToolStrictLevel::Auto
        );
        "off".parse::<ToolStrictLevel>().unwrap_err();
        "strict".parse::<ToolStrictLevel>().unwrap_err();
    }
}
