// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! CPython spelling of the floats a chat template prints, directly or through
//! `tojson`.
//!
//! A deliberate exception to not emulating Python's floats in prompts: models
//! mostly write a tool-call argument as `1e-05`, and printing it as `0.00001`
//! in the next turn's history loses the prefix cache from there on. The hooks
//! see only values, so other floats a template prints, such as those in a tool
//! schema, are spelled the same way.

use std::fmt;

use minijinja::value::ValueKind;
use minijinja::{Error, Output, State, Value, escape_formatter};
use serde_json::Number;

/// Formatter for `{{ value }}`.
pub(super) fn format_value(
    out: &mut Output,
    state: &mut State,
    value: &Value,
) -> Result<(), Error> {
    match python_text(value) {
        Some(text) => escape_formatter(out, state, &Value::from(text)),
        None => escape_formatter(out, state, value),
    }
}

/// Jinja's `string` filter.
pub(super) fn string(state: &State, value: &Value) -> Result<Value, Error> {
    // Also charges the template's fuel for the text of a container.
    let text = minijinja::filters::string(state, value)?;
    Ok(python_text(value).map_or(text, Value::from))
}

/// Python's `str` of a float, which `json.dumps` also writes.
///
/// `serde_json` picks the same digits as Python. Rust's own formatting, and
/// with it MiniJinja's `'%s' | format`, does not when two shortest spellings
/// are equally close: `1.0000076293945312` becomes `1.0000076293945313`.
pub(super) fn float_text(number: &Number) -> String {
    let text = number.to_string();
    // Python pads the exponent to two digits and always signs it.
    if let Some((mantissa, exponent)) = text.split_once('e') {
        let (sign, digits) = match exponent.strip_prefix('-') {
            Some(digits) => ('-', digits),
            None => ('+', exponent.trim_start_matches('+')),
        };
        return format!("{mantissa}e{sign}{digits:0>2}");
    }
    // Python switches to an exponent below 1e-4, `serde_json` below 1e-5.
    let (sign, digits) = text.strip_prefix('-').map_or(("", &*text), |digits| ("-", digits));
    if let Some(digits) = digits.strip_prefix("0.0000") {
        let (first, rest) = digits.split_at(1);
        let point = if rest.is_empty() { "" } else { "." };
        return format!("{sign}{first}{point}{rest}e-05");
    }
    text
}

/// The text of a value that is or contains a float.
fn python_text(value: &Value) -> Option<String> {
    contains_float(value).then(|| format!("{:?}", PythonRepr(value.clone())))
}

fn contains_float(value: &Value) -> bool {
    match value.kind() {
        ValueKind::Number => !value.is_integer(),
        ValueKind::Seq => value.try_iter().into_iter().flatten().any(|item| contains_float(&item)),
        ValueKind::Map => map_items(value).any(|(_, item)| contains_float(&item)),
        _ => false,
    }
}

fn map_items(map: &Value) -> impl Iterator<Item = (Value, Value)> {
    map.as_object().and_then(|map| map.try_iter_pairs()).into_iter().flatten()
}

/// Prints like the `Debug` of the value, except for floats.
struct PythonRepr(Value);

impl fmt::Debug for PythonRepr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self(value) = self;
        match value.kind() {
            ValueKind::Number if !value.is_integer() => {
                match f64::try_from(value.clone()).ok().and_then(Number::from_f64) {
                    Some(number) => f.write_str(&float_text(&number)),
                    // Infinity or NaN.
                    None => fmt::Debug::fmt(value, f),
                }
            }
            ValueKind::Seq if !value.is_tuple() => f
                .debug_list()
                .entries(value.try_iter().into_iter().flatten().map(PythonRepr))
                .finish(),
            ValueKind::Map => f
                .debug_map()
                .entries(map_items(value).map(|(key, item)| (key, PythonRepr(item))))
                .finish(),
            _ => fmt::Debug::fmt(value, f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_like_python() {
        // `repr` of each value in CPython.
        for (value, expected) in [
            (1.0, "1.0"),
            (-0.0, "-0.0"),
            (0.1, "0.1"),
            (300000000.0, "300000000.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (0.00001234, "1.234e-05"),
            (0.000099999, "9.9999e-05"),
            (1.0000076293945312, "1.0000076293945312"),
            (-0.00000001, "-1e-08"),
            (9007199254740993.0, "9007199254740992.0"),
            (1e16, "1e+16"),
            (6.02214076e23, "6.02214076e+23"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
        ] {
            assert_eq!(python_text(&Value::from(value)).as_deref(), Some(expected));
        }
        assert_eq!(python_text(&Value::from(3)), None);
    }
}
