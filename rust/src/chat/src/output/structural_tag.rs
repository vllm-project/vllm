// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Applies parser-built xgrammar structural-tag constraints.

use std::sync::Once;

use serde::Deserialize;
use serde_json::{Value, json};
use tracing::warn;
use vllm_engine_core_client::protocol::structured_outputs::{
    StructuredOutputConstraint, StructuredOutputsParams, check_xgrammar_supported,
};
use vllm_parser::output_grammar::{BuiltOutputGrammar, GrammarCoverage};
use vllm_text::TextRequest;
use xgrammar_structural_tag::StructuralTag;
use xgrammar_structural_tag::format::{Format, GrammarSyntax, TagFormat};

use crate::{Error, Result};

static ANSWER_GRAMMAR_SKIPPED_ONCE: Once = Once::new();

/// Normalize the user's structured-output constraint to the answer format a
/// parser may compose into its output grammar.
///
/// Like Python's `structured_outputs_to_format`, this ignores the request's
/// options: no backend reads them per request, only from the engine config.
///
/// Returns `None` when the constraint must stay on its own wire field, so the
/// request keeps today's behavior: a JSON schema string or a structural tag
/// that does not parse.
pub(crate) fn answer_format(params: &StructuredOutputsParams) -> Option<Format> {
    Some(match &params.constraint {
        StructuredOutputConstraint::Json(Value::String(schema)) => {
            Format::json_schema(serde_json::from_str(schema).ok()?)
        }
        StructuredOutputConstraint::Json(schema) => Format::json_schema(schema.clone()),
        StructuredOutputConstraint::JsonObject => Format::json_schema(json!({ "type": "object" })),
        StructuredOutputConstraint::Regex(pattern) => Format::regex(pattern),
        StructuredOutputConstraint::Choice(choices) => {
            Format::or(choices.iter().map(Format::const_string).collect())
        }
        StructuredOutputConstraint::Grammar(grammar) => {
            let syntax = if grammar_is_likely_lark(grammar) {
                GrammarSyntax::Lark
            } else {
                GrammarSyntax::Ebnf
            };
            Format::grammar(grammar.clone(), syntax)
        }
        StructuredOutputConstraint::StructuralTag(tag) => structural_tag_format(tag)?,
    })
}

/// Check if grammar appears to use Lark syntax: no line outside a `#` or `//`
/// comment defines an EBNF rule with `::=`.
///
/// Port of Python's `grammar_is_likely_lark`, which the engine's xgrammar
/// backend also uses to pick the syntax of a grammar left on its wire field, so
/// a grammar has the same syntax whether it is composed here or compiled there.
fn grammar_is_likely_lark(grammar: &str) -> bool {
    !grammar.is_empty()
        && !grammar.split('\n').any(|line| {
            let code_end = [line.find('#'), line.find("//")].into_iter().flatten().min();
            line[..code_end.unwrap_or(line.len())].contains("::=")
        })
}

/// The legacy structural tag shape: free text with JSON tags behind triggers.
#[derive(Deserialize)]
struct LegacyStructuralTag {
    structures: Vec<LegacyStructure>,
    triggers: Vec<String>,
}

#[derive(Deserialize)]
struct LegacyStructure {
    begin: String,
    schema: Value,
    end: String,
}

/// Read a structural tag in its current (`format`) or legacy
/// (`structures`/`triggers`) shape.
fn structural_tag_format(tag: &str) -> Option<Format> {
    let value: Value = serde_json::from_str(tag).ok()?;
    if value.get("structures").is_none() {
        return Some(serde_json::from_value::<StructuralTag>(value).ok()?.format);
    }
    let legacy: LegacyStructuralTag = serde_json::from_value(value).ok()?;
    let triggers: Vec<&str> = legacy.triggers.iter().map(String::as_str).collect();
    let tags = legacy
        .structures
        .into_iter()
        .map(|structure| {
            TagFormat::new(
                structure.begin,
                Format::json_schema(structure.schema),
                structure.end,
            )
        })
        .collect();
    Some(Format::triggered_tags(&triggers, tags))
}

/// Apply one parser-built output grammar to the prepared text request.
///
/// The parser has already composed the user's answer constraint into the
/// grammar where its protocol allows, so the grammar replaces the request's
/// structured outputs. `None` leaves the request untouched.
///
/// `skip_if_xgrammar_unsupported` is set when EngineCore resolves `auto`: a
/// constraint xgrammar cannot enforce stays on the request and the grammar is
/// skipped, leaving backend selection to EngineCore. Otherwise such a
/// constraint is rejected.
pub(crate) fn apply_output_grammar(
    request: &mut TextRequest,
    built: Option<BuiltOutputGrammar>,
    skip_if_xgrammar_unsupported: bool,
) -> Result<()> {
    let Some(built) = built else {
        return Ok(());
    };
    // Lowering checks only the final constraint shape, so check the user's
    // one before the grammar replaces it. Output grammars are xgrammar
    // structural tags, and a composed schema must be rejected as it is when it
    // is compiled on its own.
    if let Some(params) = &request.sampling_params.structured_outputs {
        if skip_if_xgrammar_unsupported {
            if check_xgrammar_supported(&params.constraint).is_err() {
                ANSWER_GRAMMAR_SKIPPED_ONCE.call_once(|| {
                    // Auto treats a constraint xgrammar cannot enforce like a
                    // non-xgrammar backend: the grammar is not applied.
                    warn!(
                        "auto cannot enforce this request's constraint with xgrammar; \
                         tool calls and composed response formats are not constrained"
                    );
                });
                return Ok(());
            }
        } else {
            check_xgrammar_supported(&params.constraint).map_err(vllm_text::Error::from)?;
        }
    }
    let structural_tag = StructuralTag::new(built.format).to_json_string().map_err(|error| {
        Error::OutputGrammar {
            error: Box::new(error),
        }
    })?;

    // Overwrite any existing structured output settings with the structural tag constraint.
    request.sampling_params.structured_outputs =
        Some(StructuredOutputsParams::structural_tag(structural_tag));
    request.reasoning_ended = match built.coverage {
        GrammarCoverage::FromTokenZero => Some(true),
        GrammarCoverage::FinalOutputOnly => None,
    };

    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputOptions;

    use super::*;

    #[test]
    fn answer_format_normalizes_composable_constraints() {
        let schema = json!({ "type": "object", "properties": { "a": { "type": "integer" } } });
        let cases = [
            (
                StructuredOutputsParams::json(schema.clone()),
                Format::json_schema(schema.clone()),
            ),
            (
                StructuredOutputsParams::json(Value::String(schema.to_string())),
                Format::json_schema(schema),
            ),
            (
                StructuredOutputsParams::json_object(),
                Format::json_schema(json!({ "type": "object" })),
            ),
            (
                StructuredOutputsParams::regex("[a-z]+"),
                Format::regex("[a-z]+"),
            ),
            (
                StructuredOutputsParams::choice(vec!["yes".to_string(), "no".to_string()]),
                Format::or(vec![
                    Format::const_string("yes"),
                    Format::const_string("no"),
                ]),
            ),
            (
                StructuredOutputsParams::grammar("root ::= \"a\""),
                Format::grammar("root ::= \"a\"", GrammarSyntax::Ebnf),
            ),
            (
                StructuredOutputsParams::grammar("# Answer\nroot ::= \"a\" # or \"b\""),
                Format::grammar("# Answer\nroot ::= \"a\" # or \"b\"", GrammarSyntax::Ebnf),
            ),
            (
                StructuredOutputsParams::grammar("start: \"a\""),
                Format::grammar("start: \"a\"", GrammarSyntax::Lark),
            ),
            // Lark, whose comments mention EBNF.
            (
                StructuredOutputsParams::grammar("// Like `root ::= \"a\"` in EBNF.\nstart: \"a\""),
                Format::grammar(
                    "// Like `root ::= \"a\"` in EBNF.\nstart: \"a\"",
                    GrammarSyntax::Lark,
                ),
            ),
            (
                StructuredOutputsParams::grammar("start: \"a\" # not `root ::= \"a\"`"),
                Format::grammar("start: \"a\" # not `root ::= \"a\"`", GrammarSyntax::Lark),
            ),
            (
                StructuredOutputsParams::structural_tag(
                    r#"{"type": "structural_tag", "format": {"type": "const_string", "value": "x"}}"#,
                ),
                Format::const_string("x"),
            ),
            (
                StructuredOutputsParams::structural_tag(
                    r#"{"type": "structural_tag", "structures": [{"begin": "<a>", "schema": {"type": "object"}, "end": "</a>"}], "triggers": ["<a"]}"#,
                ),
                Format::triggered_tags(
                    &["<a"],
                    vec![TagFormat::new(
                        "<a>",
                        Format::json_schema(json!({ "type": "object" })),
                        "</a>",
                    )],
                ),
            ),
            (
                StructuredOutputsParams {
                    options: StructuredOutputOptions {
                        disable_any_whitespace: true,
                        disable_additional_properties: true,
                        whitespace_pattern: Some(" ?".to_string()),
                    },
                    ..StructuredOutputsParams::json_object()
                },
                Format::json_schema(json!({ "type": "object" })),
            ),
        ];
        for (params, expected) in cases {
            assert_eq!(answer_format(&params), Some(expected), "{params:?}");
        }
    }

    #[test]
    fn answer_format_leaves_other_constraints_on_their_wire_field() {
        let cases = [
            StructuredOutputsParams::json(Value::String("{".to_string())),
            StructuredOutputsParams::structural_tag(r#"{"structures": [{"begin": "<a>"}]}"#),
            StructuredOutputsParams::structural_tag(r#"{"format": {"type": "unknown"}}"#),
        ];
        for params in cases {
            assert_eq!(answer_format(&params), None, "{params:?}");
        }
    }

    #[test]
    fn output_grammar_overwrites_answer_constraint() {
        let mut request = TextRequest::for_test();
        request.sampling_params.structured_outputs =
            Some(StructuredOutputsParams::json(json!({ "type": "object" })));

        let built = BuiltOutputGrammar::from_token_zero(Format::const_string("answer"));
        apply_output_grammar(&mut request, Some(built), false).unwrap();

        assert_eq!(request.reasoning_ended, Some(true));
        let params = request.sampling_params.structured_outputs.unwrap();
        let serialized = params.constraint.as_structural_tag().unwrap();
        let value: serde_json::Value = serde_json::from_str(serialized).unwrap();
        assert_eq!(value["type"], "structural_tag");
        assert_eq!(value["format"]["type"], "const_string");
        assert_eq!(value["format"]["value"], "answer");
    }
}
