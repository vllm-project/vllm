// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Reads JSON data written the way Python prints it: `{'a': [True, None]}`.
//!
//! A chat template that prints a list or an object without `tojson` shows the
//! model this spelling in the history (Seed-OSS prints every argument so), and
//! the model writes its next call the same way.

use serde_json::Value;

/// Parse Python's `str` of a JSON value.
///
/// Only strings, `True`, `False` and `None` are spelled differently from JSON.
/// They are rewritten, and the JSON parser decides about everything else, so
/// Python values that JSON does not have are rejected.
pub(super) fn parse_python_literal(text: &str) -> Option<Value> {
    let mut json = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(ch) = rest.chars().next() {
        if ch == '\'' || ch == '"' {
            let (string, tail) = take_string(&rest[1..], ch)?;
            json.push_str(&Value::from(string).to_string());
            rest = tail;
        } else if ch.is_ascii_alphabetic() {
            let end = rest.find(|ch: char| !ch.is_ascii_alphabetic()).unwrap_or(rest.len());
            json.push_str(match &rest[..end] {
                "True" => "true",
                "False" => "false",
                "None" => "null",
                exponent @ "e" => exponent,
                _ => return None,
            });
            rest = &rest[end..];
        } else {
            json.push(ch);
            rest = &rest[ch.len_utf8()..];
        }
    }
    serde_json::from_str(&json).ok()
}

/// Decode a string up to its closing `quote`, returning it and the text after
/// the quote. The escapes are those Python prints.
fn take_string(text: &str, quote: char) -> Option<(String, &str)> {
    let mut string = String::new();
    let mut chars = text.chars();
    loop {
        let ch = match chars.next()? {
            '\\' => match chars.next()? {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                kind @ ('x' | 'u' | 'U') => {
                    let len = match kind {
                        'x' => 2,
                        'u' => 4,
                        _ => 8,
                    };
                    let (code, tail) = chars.as_str().split_at_checked(len)?;
                    chars = tail.chars();
                    char::from_u32(u32::from_str_radix(code, 16).ok()?)?
                }
                ch @ ('\\' | '\'' | '"') => ch,
                _ => return None,
            },
            ch if ch == quote => return Some((string, chars.as_str())),
            ch => ch,
        };
        string.push(ch);
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::parse_python_literal;

    #[test]
    fn reads_what_python_prints() {
        // `str` of each value in CPython.
        for (text, expected) in [
            ("[]", json!([])),
            ("['left', 'right']", json!(["left", "right"])),
            (
                "{'a': True, 'b': [False, None], 'c': {}}",
                json!({"a": true, "b": [false, null], "c": {}}),
            ),
            (
                "[3, -0.5, 1e-05, 6.02e+23]",
                json!([3, -0.5, 1e-05, 6.02e+23]),
            ),
            (
                r#"["it's", 'say "hi"', 'it\'s "ok"']"#,
                json!(["it's", "say \"hi\"", "it's \"ok\""]),
            ),
            (
                r"['a\\b\n\t\r\x00\u2028\U000e0001', '中😀']",
                json!(["a\\b\n\t\r\0\u{2028}\u{e0001}", "中😀"]),
            ),
            (
                "['True', '1e5', '{', ',']",
                json!(["True", "1e5", "{", ","]),
            ),
        ] {
            assert_eq!(parse_python_literal(text), Some(expected), "{text}");
        }
    }

    #[test]
    fn rejects_what_json_cannot_hold() {
        for text in [
            "(1, 2)",
            "{1, 2}",
            "{1: 'a'}",
            "[b'a']",
            "['a' 'b']",
            "[1 + 2]",
            "[nan]",
            "[f('x')]",
            "['a'",
            "['a]",
            r"['\ud800']",
            r"['\x4']",
            "left",
        ] {
            assert_eq!(parse_python_literal(text), None, "{text}");
        }
    }
}
