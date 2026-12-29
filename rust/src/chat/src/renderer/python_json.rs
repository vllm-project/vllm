// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! JSON in prompts as Python's `json.dumps(value, ensure_ascii=False)` writes
//! it, which is how the reference encoders write tool schemas and tool-call
//! arguments.
//!
//! Spelling floats as Python does is a deliberate exception to not emulating
//! it in prompts: where a model writes a tool-call argument as its reference
//! encoder does, `1e-05`, printing it as `0.00001` in the next turn's history
//! loses the prefix cache from there on.

use std::io::{self, Write};

use serde::Serialize;
use serde_json::Number;
use serde_json::ser::{Formatter, Serializer};

const DEFAULT_SEPARATORS: Separators = Separators {
    item: ", ",
    key: ": ",
};

/// `json.dump(value, writer, ensure_ascii=False)`.
pub(super) fn dump<T: Serialize>(value: &T, writer: impl Write) -> serde_json::Result<()> {
    value.serialize(&mut Serializer::with_formatter(writer, DEFAULT_SEPARATORS))
}

/// `json.dumps(value, ensure_ascii=False)`.
pub(super) fn dumps<T: Serialize>(value: &T) -> String {
    format(value, DEFAULT_SEPARATORS)
}

/// `json.dumps(value, ensure_ascii=False, separators=(",", ":"))`.
pub(super) fn dumps_compact<T: Serialize>(value: &T) -> String {
    format(
        value,
        Separators {
            item: ",",
            key: ":",
        },
    )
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

fn format<T: Serialize>(value: &T, separators: Separators) -> String {
    let mut out = Vec::new();
    value
        .serialize(&mut Serializer::with_formatter(&mut out, separators))
        .expect("prompt JSON has string keys and is written to memory");
    String::from_utf8(out).expect("JSON serializer must write UTF-8")
}

struct Separators {
    item: &'static str,
    key: &'static str,
}

impl Formatter for Separators {
    fn begin_array_value<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            return Ok(());
        }
        writer.write_all(self.item.as_bytes())
    }

    fn begin_object_key<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_array_value(writer, first)
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(self.key.as_bytes())
    }

    fn write_f64<W: ?Sized + Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        let number = Number::from_f64(value).expect("serde_json writes a non-finite float as null");
        writer.write_all(float_text(&number).as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn matches_python_json_dumps() {
        // `json.dumps` of the same value in CPython.
        let value = json!({
            "learning_rate": 0.00001,
            "nested": {"values": [1e-7, 0.0001, 1.0, 1e16, -0.000025, 1.0000076293945312, 3]},
            "text": "0.00001 \"城市\"\n",
            "empty": [{}, [], null, true],
        });
        assert_eq!(
            dumps(&value),
            r#"{"learning_rate": 1e-05, "nested": {"values": [1e-07, 0.0001, 1.0, 1e+16, -2.5e-05, 1.0000076293945312, 3]}, "text": "0.00001 \"城市\"\n", "empty": [{}, [], null, true]}"#
        );
        assert_eq!(
            dumps_compact(&value),
            r#"{"learning_rate":1e-05,"nested":{"values":[1e-07,0.0001,1.0,1e+16,-2.5e-05,1.0000076293945312,3]},"text":"0.00001 \"城市\"\n","empty":[{},[],null,true]}"#
        );
    }
}
