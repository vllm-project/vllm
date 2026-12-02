// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Schema-aware correction of complete JSON tool-call arguments, as the Python
//! parser engine's `_fix_arg_types` applies it to each finished call.
//!
//! Each top-level argument with a property schema is corrected by the types
//! the schema names (`extract_types_from_schema`): a string converts to the
//! first type it parses as (`coerce_to_schema_type`), an object or array
//! recurses through `properties` or `items`, and any other value converts
//! through its JSON text, e.g. `1` becomes `"1"` for a string property and
//! `2.0` becomes `2` for a number property.

use serde_json::{Map, Value};

use super::{
    JsonStyle, convert_integer_text, convert_number_text, convert_whole_number_text,
    try_convert_boolean,
};
use crate::schema::JsonType;

/// Types in the order a string tries them.
const TYPE_PRIORITY: [JsonType; 7] = [
    JsonType::Null,
    JsonType::Integer,
    JsonType::Number,
    JsonType::Boolean,
    JsonType::Object,
    JsonType::Array,
    JsonType::String,
];

/// `arguments` corrected by the tool's top-level `properties`, re-serialized
/// with `json.dumps` separators; `None` when nothing changes or `arguments` is
/// not a JSON object.
pub(crate) fn fix_arg_types(arguments: &str, properties: &Map<String, Value>) -> Option<String> {
    if properties.is_empty() {
        return None;
    }
    let Ok(Value::Object(mut arguments)) = serde_json::from_str(arguments) else {
        return None;
    };
    coerce_object(&mut arguments, properties)
        .then(|| JsonStyle::Spaced.to_string(&arguments).expect("JSON values serialize"))
}

/// Correct each member with an object schema in `properties`.
fn coerce_object(object: &mut Map<String, Value>, properties: &Map<String, Value>) -> bool {
    let mut changed = false;
    for (key, value) in object.iter_mut() {
        if let Some(schema @ Value::Object(_)) = properties.get(key) {
            changed |= coerce_value(value, schema);
        }
    }
    changed
}

/// Correct `value` by `schema`, an object; return whether it changed.
fn coerce_value(value: &mut Value, schema: &Value) -> bool {
    match value {
        Value::String(text) => match coerce_text(text, &schema_types(schema)) {
            Some(coerced) => {
                *value = coerced;
                true
            }
            None => false,
        },
        Value::Object(object) => match schema.get("properties") {
            Some(Value::Object(properties)) => coerce_object(object, properties),
            _ => false,
        },
        Value::Array(items) => match schema.get("items") {
            Some(items_schema @ Value::Object(_)) => {
                items.iter_mut().fold(false, |changed, item| {
                    coerce_value(item, items_schema) | changed
                })
            }
            _ => false,
        },
        Value::Null | Value::Bool(_) | Value::Number(_) => {
            let text = value.to_string();
            let coerced = coerce_text(&text, &schema_types(schema)).unwrap_or(Value::String(text));
            // Integers and floats differ as JSON values, as Python compares types.
            let changed = coerced != *value;
            *value = coerced;
            changed
        }
    }
}

/// The types `schema` names, `None` for an unknown name: `type` (a name or a
/// list), the kinds of `enum` values, and the types of `anyOf`/`oneOf`/`allOf`
/// alternatives. A schema naming none takes strings.
fn schema_types(schema: &Value) -> Vec<Option<JsonType>> {
    let Value::Object(schema) = schema else {
        return vec![Some(JsonType::String)];
    };
    let mut types = Vec::new();
    match schema.get("type") {
        Some(Value::String(name)) => types.push(JsonType::parse(name)),
        Some(Value::Array(names)) => {
            types.extend(names.iter().filter_map(Value::as_str).map(JsonType::parse));
        }
        _ => {}
    }
    if let Some(Value::Array(values)) = schema.get("enum") {
        types.extend(values.iter().map(|value| Some(JsonType::of_value(value))));
    }
    for key in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(choices)) = schema.get(key) {
            types.extend(choices.iter().flat_map(schema_types));
        }
    }
    if types.is_empty() {
        types.push(Some(JsonType::String));
    }
    types
}

/// Convert `text` to the first of `types` it parses as, then to any JSON it
/// spells; `None` keeps the text as a string.
fn coerce_text(text: &str, types: &[Option<JsonType>]) -> Option<Value> {
    for ty in TYPE_PRIORITY.into_iter().filter(|ty| types.contains(&Some(*ty))) {
        let coerced = match ty {
            JsonType::Null => (text.to_lowercase() == "null").then_some(Value::Null),
            JsonType::String => return None,
            JsonType::Integer => convert_integer_text(text),
            JsonType::Number => convert_integer_text(text)
                .or_else(|| convert_whole_number_text(text))
                .or_else(|| convert_number_text(text)),
            JsonType::Boolean => try_convert_boolean(text),
            // Any JSON, not only an object or array, as in Python's
            // `coerce_to_schema_type`.
            JsonType::Object | JsonType::Array => serde_json::from_str(text).ok(),
        };
        if coerced.is_some() {
            return coerced;
        }
    }
    serde_json::from_str(text).ok()
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, Value, json};

    use super::fix_arg_types;

    fn properties(value: Value) -> Map<String, Value> {
        let Value::Object(properties) = value else {
            panic!("properties are an object");
        };
        properties
    }

    /// Expectations from Python's `ParserEngine._fix_arg_types`.
    #[test]
    fn coerces_like_the_python_parser_engine() {
        let properties = properties(json!({
            "s": {"type": "string"},
            "i": {"type": "integer"},
            "n": {"type": "number"},
            "b": {"type": "boolean"},
            "o": {"type": "object", "properties": {"k": {"type": "integer"}}},
            "a": {"type": "array", "items": {"type": "number"}},
            "u": {"description": "no type"},
            "e": {"enum": [1, 2]},
            "x": {"anyOf": [{"type": "null"}, {"type": "integer"}]},
            "w": {"type": "weird"},
        }));
        for (arguments, expected) in [
            (r#"{"s": 1}"#, Some(r#"{"s": "1"}"#)),
            (r#"{"s": true, "i": "7"}"#, Some(r#"{"s": "true", "i": 7}"#)),
            (
                r#"{"i": "1_000", "n": "2.0"}"#,
                Some(r#"{"i": 1000, "n": 2}"#),
            ),
            (r#"{"n": 2.0}"#, Some(r#"{"n": 2}"#)),
            (
                r#"{"n": "1.5", "b": "0"}"#,
                Some(r#"{"n": 1.5, "b": false}"#),
            ),
            (r#"{"b": 1}"#, Some(r#"{"b": true}"#)),
            (
                r#"{"o": {"k": "3", "z": "4"}}"#,
                Some(r#"{"o": {"k": 3, "z": "4"}}"#),
            ),
            (r#"{"a": ["1", 2, "x"]}"#, Some(r#"{"a": [1, 2, "x"]}"#)),
            (r#"{"u": 5}"#, Some(r#"{"u": "5"}"#)),
            (r#"{"e": "2"}"#, Some(r#"{"e": 2}"#)),
            (
                r#"{"x": "null", "i": "seven"}"#,
                Some(r#"{"x": null, "i": "seven"}"#),
            ),
            // An unknown type name falls back to any JSON the text spells.
            (r#"{"w": "[1]"}"#, Some(r#"{"w": [1]}"#)),
            // Values that already match, unknown keys, and non-objects stay.
            (r#"{"s":"1","i":7,"n":1.5,"other":1}"#, None),
            ("[1]", None),
            ("raw", None),
        ] {
            assert_eq!(
                fix_arg_types(arguments, &properties).as_deref(),
                expected,
                "{arguments}"
            );
        }
        assert_eq!(fix_arg_types(r#"{"s": 1}"#, &Map::new()), None);
    }
}
