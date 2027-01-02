// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use minijinja::value::{Kwargs, Serde};
use minijinja::{Error as MinijinjaError, ErrorKind, Value};
use serde::ser::Error as _;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value as JsonValue;
use serde_json::value::RawValue;
use serde_json_fmt::{JsonFormat, JsonSyntaxError};
use thiserror_ext::AsReport;

use crate::renderer::python_json::float_text;

/// Hugging Face-compatible `tojson` filter for chat templates.
///
/// We cannot use MiniJinja's built-in filter directly because HF relies on
/// Python `json.dumps` semantics:
/// - no HTML escaping
/// - extra kwargs such as `ensure_ascii`, `separators`, and `sort_keys`
/// - Python-style `indent` handling
/// - Python's spelling of floats (see [`super::float`])
pub(super) fn hf_tojson_filter(
    Serde(value): Serde<JsonValue>,
    kwargs: Kwargs,
) -> std::result::Result<Value, MinijinjaError> {
    let ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let indent =
        parse_indent(kwargs.get::<Option<Serde<IndentArg>>>("indent")?.map(|value| value.0))?;
    let separators = parse_separators(
        kwargs.get::<Option<Serde<SeparatorsArg>>>("separators")?.map(|value| value.0),
        indent.is_some(),
    );
    let sort_keys = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);

    kwargs.assert_all_used()?;

    let json_str = {
        let value_to_serialize = if sort_keys {
            &sort_json_keys(&value)
        } else {
            &value
        };

        build_json_format(indent, separators.0, separators.1, ensure_ascii)?
            .format_to_string(&PythonFloats(value_to_serialize))
            .map_err(|e| {
                MinijinjaError::new(
                    ErrorKind::InvalidOperation,
                    format!("Failed to serialize JSON: {}", e.as_report()),
                )
            })?
    };

    Ok(Value::from_safe_string(json_str))
}

/// Serializes like the value, with floats spelled as in Python.
struct PythonFloats<'a>(&'a JsonValue);

impl Serialize for PythonFloats<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            JsonValue::Number(number) if number.is_f64() => {
                RawValue::from_string(float_text(number))
                    .map_err(S::Error::custom)?
                    .serialize(serializer)
            }
            JsonValue::Array(items) => serializer.collect_seq(items.iter().map(PythonFloats)),
            JsonValue::Object(map) => {
                serializer.collect_map(map.iter().map(|(key, item)| (key, PythonFloats(item))))
            }
            value => value.serialize(serializer),
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum IndentArg {
    // Python `json.dumps` accepts bool, int, and string indentation styles.
    Bool(bool),
    Integer(i64),
    String(String),
}

/// Upper bound on whitespace allocated for `tojson(indent=...)`.
///
/// Chat templates only need small indents (typically 2 or 4). Without a cap,
/// a caller-controlled integer creates a single allocation proportional to
/// `indent` that is not covered by the MiniJinja fuel budget.
const MAX_TOJSON_INDENT: usize = 16;

fn parse_indent(value: Option<IndentArg>) -> Result<Option<String>, MinijinjaError> {
    let Some(value) = value else {
        return Ok(None);
    };
    match value {
        IndentArg::Bool(indent) => Ok(Some(if indent {
            " ".to_owned()
        } else {
            String::new()
        })),
        IndentArg::Integer(indent) => {
            if indent <= 0 {
                return Ok(Some(String::new()));
            }
            let indent = usize::try_from(indent).map_err(|_| {
                MinijinjaError::new(
                    ErrorKind::InvalidOperation,
                    format!("tojson indent {indent} exceeds the maximum of {MAX_TOJSON_INDENT}"),
                )
            })?;
            if indent > MAX_TOJSON_INDENT {
                return Err(MinijinjaError::new(
                    ErrorKind::InvalidOperation,
                    format!("tojson indent {indent} exceeds the maximum of {MAX_TOJSON_INDENT}"),
                ));
            }
            Ok(Some(" ".repeat(indent)))
        }
        IndentArg::String(indent) => {
            if indent.len() > MAX_TOJSON_INDENT {
                return Err(MinijinjaError::new(
                    ErrorKind::InvalidOperation,
                    format!(
                        "tojson indent length {} exceeds the maximum of {MAX_TOJSON_INDENT}",
                        indent.len()
                    ),
                ));
            }
            Ok(Some(indent))
        }
    }
}

#[derive(Deserialize)]
struct SeparatorsArg((String, String));

fn parse_separators(value: Option<SeparatorsArg>, pretty: bool) -> (String, String) {
    let Some(SeparatorsArg((item_separator, key_separator))) = value else {
        let default_item_separator = if pretty { "," } else { ", " };
        let default_key_separator = ": ";

        return (
            default_item_separator.to_owned(),
            default_key_separator.to_owned(),
        );
    };

    (item_separator, key_separator)
}

fn build_json_format(
    indent: Option<String>,
    item_separator: String,
    key_separator: String,
    ensure_ascii: bool,
) -> std::result::Result<JsonFormat, MinijinjaError> {
    JsonFormat::new()
        .indent(indent)
        .map_err(map_json_syntax_error("indent"))?
        .comma(item_separator)
        .map_err(map_json_syntax_error("separators (item)"))?
        .colon(key_separator)
        .map_err(map_json_syntax_error("separators (key)"))
        .map(|format| format.ascii(ensure_ascii))
}

fn map_json_syntax_error(
    field: &'static str,
) -> impl FnOnce(JsonSyntaxError) -> MinijinjaError + Copy {
    move |error| {
        MinijinjaError::new(
            ErrorKind::InvalidOperation,
            format!("invalid {field} value for tojson: {error}"),
        )
    }
}

/// Recursively sort all object keys in a JSON value.
fn sort_json_keys(value: &JsonValue) -> JsonValue {
    match value {
        JsonValue::Object(map) => {
            let mut sorted: serde_json::Map<String, JsonValue> = serde_json::Map::new();
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort();
            for key in keys {
                sorted.insert(key.clone(), sort_json_keys(&map[key]));
            }
            JsonValue::Object(sorted)
        }
        JsonValue::Array(arr) => JsonValue::Array(arr.iter().map(sort_json_keys).collect()),
        _ => value.clone(),
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use minijinja::Environment;
    use serde_json::json;
    use thiserror_ext::AsReport;

    use super::{Serde, hf_tojson_filter};

    fn render(template: &str, payload: serde_json::Value) -> String {
        let mut env = Environment::new();
        env.add_filter("tojson", hf_tojson_filter);
        env.render_str(template, Serde(json!({ "payload": payload }))).unwrap()
    }

    fn render_error(template: &str, payload: serde_json::Value) -> minijinja::Error {
        let mut env = Environment::new();
        env.add_filter("tojson", hf_tojson_filter);
        env.render_str(template, Serde(json!({ "payload": payload }))).unwrap_err()
    }

    #[test]
    fn tojson_does_not_html_escape_like_minijinja_builtin() {
        let rendered = render("{{ payload|tojson }}", json!("<tag>&'"));
        assert_eq!(rendered, "\"<tag>&'\"");
    }

    #[test]
    fn tojson_supports_sort_keys_recursively() {
        let rendered = render(
            "{{ payload|tojson(sort_keys=true) }}",
            json!({
                "z": {"b": 1, "a": 2},
                "a": 0
            }),
        );

        assert_eq!(rendered, "{\"a\": 0, \"z\": {\"a\": 2, \"b\": 1}}");
    }

    #[test]
    fn tojson_supports_indent() {
        let rendered = render("{{ payload|tojson(indent=2) }}", json!([1, 2]));

        assert_eq!(rendered, "[\n  1,\n  2\n]");
    }

    #[test]
    fn tojson_supports_ensure_ascii_false() {
        let rendered = render("{{ payload|tojson(ensure_ascii=false) }}", json!("中文"));
        assert_eq!(rendered, "\"中文\"");
    }

    #[test]
    fn tojson_supports_ensure_ascii_true() {
        let rendered = render("{{ payload|tojson(ensure_ascii=true) }}", json!("中文"));
        assert_eq!(rendered, "\"\\u4e2d\\u6587\"");
    }

    #[test]
    fn tojson_supports_separators() {
        let rendered = render(
            "{{ payload|tojson(separators=[',', ':']) }}",
            json!({
                "x": [1, 2]
            }),
        );

        assert_eq!(rendered, "{\"x\":[1,2]}");
    }

    #[test]
    fn tojson_spells_numbers_like_python() {
        let payload =
            serde_json::from_str(r#"{"x":2,"y":1.00,"z":[0.00001,{"w":6.02e23}],"e":[]}"#).unwrap();
        let rendered = render("{{ payload|tojson }}", payload);

        // TODO: we cannot preserve the original number precision by enabling `serde_json`'s
        // `arbitrary_precision` feature, otherwise the following test
        // `serialized_json_numbers_do_not_leak_serde_private_representation` will fail.
        // See issue: https://github.com/mitsuhiko/minijinja/issues/641
        assert_eq!(
            rendered,
            r#"{"x": 2, "y": 1.0, "z": [1e-05, {"w": 6.02e+23}], "e": []}"#
        );
    }

    #[test]
    fn serialized_json_numbers_do_not_leak_serde_private_representation() {
        let payload: serde_json::Value = serde_json::from_str(r#"{"x":2,"y":1.00}"#).unwrap();
        let rendered = render("{{ payload }}", payload);

        // TODO: we cannot preserve the original number precision by enabling `serde_json`'s
        // `arbitrary_precision` feature, otherwise this will fail.
        // See issue: https://github.com/mitsuhiko/minijinja/issues/641
        assert!(!rendered.contains("$serde_json::private::Number"));
        assert_eq!(rendered, "{'x': 2, 'y': 1.0}");
    }

    #[test]
    fn tojson_supports_negative_indent_as_newline_only() {
        let rendered = render("{{ payload|tojson(indent=-1) }}", json!([1, 2]));
        assert_eq!(rendered, "[\n1,\n2\n]");
    }

    #[test]
    fn tojson_supports_string_indent() {
        let rendered = render("{{ payload|tojson(indent='  ') }}", json!([1, 2]));
        assert_eq!(rendered, "[\n  1,\n  2\n]");
    }

    #[test]
    fn tojson_supports_boolean_indent() {
        let rendered_true = render("{{ payload|tojson(indent=true) }}", json!([1, 2]));
        assert_eq!(rendered_true, "[\n 1,\n 2\n]");

        let rendered_false = render("{{ payload|tojson(indent=false) }}", json!([1, 2]));
        assert_eq!(rendered_false, "[\n1,\n2\n]");
    }

    #[test]
    fn tojson_combines_indent_sort_keys_separators_and_ensure_ascii() {
        let rendered = render(
            "{{ payload|tojson(ensure_ascii=true, sort_keys=true, separators=[',', ':'], indent='  ') }}",
            json!({
                "b": "<中>",
                "a": [1, 2]
            }),
        );

        assert_eq!(
            rendered,
            "{\n  \"a\":[\n    1,\n    2\n  ],\n  \"b\":\"<\\u4e2d>\"\n}"
        );
    }

    #[test]
    fn tojson_rejects_invalid_indent() {
        let error = render_error("{{ payload|tojson(indent='-->') }}", json!({"a": 1}));
        expect!["invalid operation: invalid indent value for tojson: string contains unexpected character '-' (in <string>:1)"]
            .assert_eq(&error.to_report_string());
    }

    #[test]
    fn tojson_rejects_excessive_integer_indent() {
        let error = render_error("{{ payload|tojson(indent=100000000) }}", json!([]));
        expect![
            "invalid operation: tojson indent 100000000 exceeds the maximum of 16 (in <string>:1)"
        ]
        .assert_eq(&error.to_report_string());
    }

    #[test]
    fn tojson_rejects_excessive_string_indent() {
        let indent = " ".repeat(17);
        let error = render_error(
            &format!("{{{{ payload|tojson(indent='{indent}') }}}}"),
            json!([1, 2]),
        );
        expect![
            "invalid operation: tojson indent length 17 exceeds the maximum of 16 (in <string>:1)"
        ]
        .assert_eq(&error.to_report_string());
    }

    #[test]
    fn tojson_accepts_max_integer_indent() {
        let rendered = render("{{ payload|tojson(indent=16) }}", json!([1]));
        assert_eq!(rendered, "[\n                1\n]");
    }

    #[test]
    fn tojson_rejects_invalid_separator_shape() {
        let error = render_error("{{ payload|tojson(separators=':,') }}", json!({"a": 1}));
        expect!["cannot deserialize: invalid type: string \":,\", expected a tuple of size 2 (in <string>:1)"]
            .assert_eq(&error.to_report_string());
    }

    #[test]
    fn tojson_rejects_invalid_key_separator() {
        let error = render_error(
            "{{ payload|tojson(separators=[',', '=>']) }}",
            json!({"a": 1}),
        );
        expect!["invalid operation: invalid separators (key) value for tojson: string contains unexpected character '=' (in <string>:1)"]
            .assert_eq(&error.to_report_string());
    }
}
