// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Grammar-only normalization of JSON Schema `pattern` regular expressions.
//!
//! JSON Schema (ECMA-262) defines `pattern` as an unanchored substring search:
//! a string matches `\S` as long as it contains at least one non-whitespace
//! character. XGrammar compiles regexes and JSON Schema `pattern` constraints
//! as full-string matches, so an unanchored `pattern` such as `\S` otherwise
//! truncates multi-character strings to a single character.
//!
//! This module rewrites unanchored top-level alternation branches into
//! equivalent full-string regexes using `[\s\S]*` while preserving explicit
//! `^` and `$` anchors per branch and leaving already-anchored, malformed, or
//! flag-bearing patterns untouched.

use std::borrow::Cow;

use serde_json::{Map, Value};
use xgrammar_structural_tag::format::Format;

/// Rewrite an ECMA-262 JSON Schema `pattern` into an equivalent full-string
/// regex when any top-level alternation branch is unanchored.
///
/// Returns `Cow::Borrowed(pattern)` untouched when `pattern` is already
/// fully anchored as a single branch, contains unbalanced syntax, starts a
/// branch with inline flags (such as `(?i)`), or contains nested anchors that
/// cannot be lifted to branch boundaries (such as `(?:^foo)+`).
pub(crate) fn normalize_unanchored_pattern(pattern: &str) -> Cow<'_, str> {
    if pattern.is_empty() {
        return Cow::Owned(r"[\s\S]*".to_owned());
    }
    let mut parsed = Vec::new();
    let mut unwrapped = false;
    if collect_anchored_branches(pattern, false, false, 0, &mut parsed, &mut unwrapped).is_none() {
        return Cow::Borrowed(pattern);
    }

    if !unwrapped && parsed.len() == 1 && parsed[0].anchored_start && parsed[0].anchored_end {
        return Cow::Borrowed(pattern);
    }

    if !unwrapped
        && parsed
            .iter()
            .all(|branch| !branch.anchored_start && !branch.anchored_end && !branch.body.is_empty())
    {
        return if parsed.len() == 1 {
            Cow::Owned(format!(r"[\s\S]*{}[\s\S]*", parsed[0].body))
        } else {
            Cow::Owned(format!(r"[\s\S]*(?:{pattern})[\s\S]*"))
        };
    }

    let normalized: Vec<String> = parsed
        .into_iter()
        .map(|branch| {
            if branch.body.is_empty() {
                if branch.anchored_start && branch.anchored_end {
                    String::new()
                } else {
                    r"[\s\S]*".to_owned()
                }
            } else {
                let prefix = if branch.anchored_start {
                    ""
                } else {
                    r"[\s\S]*"
                };
                let suffix = if branch.anchored_end { "" } else { r"[\s\S]*" };
                format!("{prefix}{}{suffix}", branch.body)
            }
        })
        .collect();

    Cow::Owned(normalized.join("|"))
}

/// Normalize JSON Schema `pattern` strings in-place on a grammar-only schema.
///
/// Skips non-schema data keywords (`const`, `enum`, `default`, `examples`) so
/// literal objects containing a `"pattern"` property are never altered.
pub(crate) fn normalize_schema_patterns(schema: &mut Value) {
    match schema {
        Value::Object(map) => normalize_schema_object(map),
        Value::Array(items) => {
            for item in items {
                normalize_schema_patterns(item);
            }
        }
        _ => {}
    }
}

/// Normalize JSON Schema `pattern` strings inside every [`Format::JsonSchema`]
/// contained in `format`. Protocol-level [`Format::Regex`] nodes are left
/// untouched.
pub(crate) fn normalize_format_patterns(format: &mut Format) {
    match format {
        Format::JsonSchema(schema) => normalize_schema_patterns(&mut schema.json_schema),
        Format::ConstString(_)
        | Format::Regex(_)
        | Format::AnyText(_)
        | Format::Grammar(_)
        | Format::Token(_)
        | Format::ExcludeToken(_)
        | Format::AnyTokens(_) => {}
        Format::Sequence(seq) => {
            for element in &mut seq.elements {
                normalize_format_patterns(element);
            }
        }
        Format::Or(or) => {
            for element in &mut or.elements {
                normalize_format_patterns(element);
            }
        }
        Format::Optional(opt) => normalize_format_patterns(&mut opt.content),
        Format::Plus(plus) => normalize_format_patterns(&mut plus.content),
        Format::Star(star) => normalize_format_patterns(&mut star.content),
        Format::Repeat(repeat) => normalize_format_patterns(&mut repeat.content),
        Format::Tag(tag) => normalize_format_patterns(&mut tag.content),
        Format::TriggeredTags(tags) => {
            for tag in &mut tags.tags {
                normalize_format_patterns(&mut tag.content);
            }
        }
        Format::TokenTriggeredTags(tags) => {
            for tag in &mut tags.tags {
                normalize_format_patterns(&mut tag.content);
            }
        }
        Format::TagsWithSeparator(tags) => {
            for tag in &mut tags.tags {
                normalize_format_patterns(&mut tag.content);
            }
        }
        Format::Dispatch(dispatch) => {
            for (_, rule) in &mut dispatch.rules {
                normalize_format_patterns(rule);
            }
        }
        Format::TokenDispatch(dispatch) => {
            for (_, rule) in &mut dispatch.rules {
                normalize_format_patterns(rule);
            }
        }
    }
}

fn normalize_schema_object(map: &mut Map<String, Value>) {
    for (key, value) in map.iter_mut() {
        match key.as_str() {
            "pattern" => {
                if let Value::String(pattern) = value
                    && let Cow::Owned(normalized) = normalize_unanchored_pattern(pattern)
                {
                    *pattern = normalized;
                }
            }
            "const" | "enum" | "default" | "examples" => {}
            "properties" | "$defs" | "definitions" | "patternProperties" | "dependentSchemas" => {
                if let Value::Object(entries) = value {
                    for subschema in entries.values_mut() {
                        normalize_schema_patterns(subschema);
                    }
                }
            }
            _ => normalize_schema_patterns(value),
        }
    }
}

struct AnchoredBranch<'a> {
    anchored_start: bool,
    anchored_end: bool,
    body: &'a str,
}

fn parse_branch_anchors(branch: &str) -> AnchoredBranch<'_> {
    let (anchored_start, rest) = match branch.strip_prefix('^') {
        Some(rest) => (true, rest),
        None => (false, branch),
    };
    let (anchored_end, body) = if ends_with_unescaped_dollar(rest) {
        (true, &rest[..rest.len() - 1])
    } else {
        (false, rest)
    };
    AnchoredBranch {
        anchored_start,
        anchored_end,
        body,
    }
}

fn ends_with_unescaped_dollar(s: &str) -> bool {
    let Some(before) = s.strip_suffix('$') else {
        return false;
    };
    let trailing_backslashes = before.bytes().rev().take_while(|&b| b == b'\\').count();
    trailing_backslashes.is_multiple_of(2)
}

fn starts_with_inline_flag(branch: &str) -> bool {
    let Some(rest) = branch.strip_prefix("(?") else {
        return false;
    };
    matches!(
        rest.as_bytes().first(),
        Some(b'i' | b'm' | b's' | b'u' | b'x' | b'a' | b'-')
    )
}

const MAX_GROUP_UNWRAP_DEPTH: usize = 32;

/// Position within a regex character class `[...]`, used to distinguish a
/// literal leading `]` (`[]a]`, `[^]a]`) from a closing bracket while still
/// closing classes whose first item is an escape (`[\d]`) or caret (`[^^]`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum ClassState {
    Start,
    AfterNegation,
    Body,
}

fn step_class(state: ClassState, ch: char) -> Option<ClassState> {
    match (state, ch) {
        (ClassState::Start, '^') => Some(ClassState::AfterNegation),
        (ClassState::Body, ']') => None,
        _ => Some(ClassState::Body),
    }
}

fn collect_anchored_branches<'a>(
    expr: &'a str,
    outer_start: bool,
    outer_end: bool,
    unwrap_depth: usize,
    out: &mut Vec<AnchoredBranch<'a>>,
    unwrapped: &mut bool,
) -> Option<()> {
    let branches = split_top_level_alternation(expr)?;
    if branches.iter().any(|branch| starts_with_inline_flag(branch)) {
        return None;
    }

    for branch in branches {
        let parsed = parse_branch_anchors(branch);
        let anchored_start = outer_start || parsed.anchored_start;
        let anchored_end = outer_end || parsed.anchored_end;

        if has_unescaped_anchor(parsed.body) {
            if unwrap_depth >= MAX_GROUP_UNWRAP_DEPTH {
                return None;
            }
            let inner = strip_outer_group(parsed.body)?;
            *unwrapped = true;
            collect_anchored_branches(
                inner,
                anchored_start,
                anchored_end,
                unwrap_depth + 1,
                out,
                unwrapped,
            )?;
        } else {
            out.push(AnchoredBranch {
                anchored_start,
                anchored_end,
                body: parsed.body,
            });
        }
    }

    Some(())
}

/// If `s` is a single unquantified capturing, non-capturing, or named group
/// spanning the entire slice, return its inner expression.
fn strip_outer_group(s: &str) -> Option<&str> {
    if !s.starts_with('(') || !s.ends_with(')') {
        return None;
    }
    let mut depth = 0usize;
    let mut class_state = None;
    let mut escaped = false;

    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            if class_state.is_some() {
                class_state = Some(ClassState::Body);
            }
            continue;
        }
        if let Some(state) = class_state {
            class_state = step_class(state, ch);
            continue;
        }
        match ch {
            '[' => class_state = Some(ClassState::Start),
            '(' => depth += 1,
            ')' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 && idx != s.len() - 1 {
                    return None;
                }
            }
            _ => {}
        }
    }
    if escaped || class_state.is_some() || depth != 0 {
        return None;
    }

    let inner = &s[1..s.len() - 1];
    if let Some(after_q) = inner.strip_prefix('?') {
        if let Some(body) = after_q.strip_prefix(':') {
            return Some(body);
        }
        if let Some(after_lt) = after_q.strip_prefix('<') {
            if after_lt.starts_with('=') || after_lt.starts_with('!') {
                return None;
            }
            let gt = after_lt.find('>')?;
            if gt == 0 {
                return None;
            }
            return Some(&after_lt[gt + 1..]);
        }
        return None;
    }
    Some(inner)
}

fn has_unescaped_anchor(s: &str) -> bool {
    let mut class_state = None;
    let mut escaped = false;

    for ch in s.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            if class_state.is_some() {
                class_state = Some(ClassState::Body);
            }
            continue;
        }
        if let Some(state) = class_state {
            class_state = step_class(state, ch);
            continue;
        }
        match ch {
            '[' => class_state = Some(ClassState::Start),
            '^' | '$' => return true,
            _ => {}
        }
    }
    false
}

/// Split `pattern` on unescaped top-level `|` characters outside character
/// classes and parenthesized groups. Returns `None` on unbalanced escapes,
/// character classes, or parentheses.
fn split_top_level_alternation(pattern: &str) -> Option<Vec<&str>> {
    let mut branches = Vec::new();
    let mut start = 0;
    let mut depth = 0usize;
    let mut class_state = None;
    let mut escaped = false;

    for (idx, ch) in pattern.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            if class_state.is_some() {
                class_state = Some(ClassState::Body);
            }
            continue;
        }
        if let Some(state) = class_state {
            class_state = step_class(state, ch);
            continue;
        }
        match ch {
            '[' => class_state = Some(ClassState::Start),
            '(' => depth += 1,
            ')' => depth = depth.checked_sub(1)?,
            '|' if depth == 0 => {
                branches.push(&pattern[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }

    if escaped || class_state.is_some() || depth != 0 {
        return None;
    }
    branches.push(&pattern[start..]);
    Some(branches)
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use xgrammar_structural_tag::format::Format;

    use super::{
        normalize_format_patterns, normalize_schema_patterns, normalize_unanchored_pattern,
    };

    #[test]
    fn unanchored_patterns_expand_to_full_string_matches() {
        assert_eq!(normalize_unanchored_pattern(r"\S"), r"[\s\S]*\S[\s\S]*");
        assert_eq!(
            normalize_unanchored_pattern("[a-z]+"),
            r"[\s\S]*[a-z]+[\s\S]*"
        );
        assert_eq!(
            normalize_unanchored_pattern("foo|bar"),
            r"[\s\S]*(?:foo|bar)[\s\S]*"
        );
        assert_eq!(
            normalize_unanchored_pattern("消耗|测试"),
            r"[\s\S]*(?:消耗|测试)[\s\S]*"
        );
        assert_eq!(normalize_unanchored_pattern(""), r"[\s\S]*");
    }

    #[test]
    fn explicit_anchors_are_preserved_per_branch() {
        assert_eq!(normalize_unanchored_pattern("^[a-z]+$"), "^[a-z]+$");
        assert_eq!(normalize_unanchored_pattern("^$"), "^$");
        assert_eq!(normalize_unanchored_pattern("^foo"), r"foo[\s\S]*");
        assert_eq!(normalize_unanchored_pattern("foo$"), r"[\s\S]*foo");
        assert_eq!(normalize_unanchored_pattern("^a|b$"), r"a[\s\S]*|[\s\S]*b");
        assert_eq!(normalize_unanchored_pattern("^a$|^b$"), "a|b");
        assert_eq!(normalize_unanchored_pattern("^"), r"[\s\S]*");
        assert_eq!(normalize_unanchored_pattern("$"), r"[\s\S]*");
    }

    #[test]
    fn escapes_groups_and_character_classes_are_respected() {
        assert_eq!(
            normalize_unanchored_pattern(r"foo\$"),
            r"[\s\S]*foo\$[\s\S]*"
        );
        assert_eq!(normalize_unanchored_pattern(r"foo\\$"), r"[\s\S]*foo\\");
        assert_eq!(
            normalize_unanchored_pattern(r"[\d]{4}"),
            r"[\s\S]*[\d]{4}[\s\S]*"
        );
        assert_eq!(
            normalize_unanchored_pattern(r"[\]]+"),
            r"[\s\S]*[\]]+[\s\S]*"
        );
        assert_eq!(
            normalize_unanchored_pattern("[^^]+"),
            r"[\s\S]*[^^]+[\s\S]*"
        );
        assert_eq!(
            normalize_unanchored_pattern("[a|b^$]"),
            r"[\s\S]*[a|b^$][\s\S]*"
        );
        assert_eq!(
            normalize_unanchored_pattern("[]a|b]"),
            r"[\s\S]*[]a|b][\s\S]*"
        );
        assert_eq!(
            normalize_unanchored_pattern("[^]a|b]"),
            r"[\s\S]*[^]a|b][\s\S]*"
        );
        assert_eq!(
            normalize_unanchored_pattern("(a|b)"),
            r"[\s\S]*(a|b)[\s\S]*"
        );
    }

    #[test]
    fn grouped_anchors_preserve_branch_boundaries() {
        assert_eq!(
            normalize_unanchored_pattern("(?:^foo|bar$)"),
            r"foo[\s\S]*|[\s\S]*bar"
        );
        assert_eq!(
            normalize_unanchored_pattern("(^foo|bar$)"),
            r"foo[\s\S]*|[\s\S]*bar"
        );
        assert_eq!(
            normalize_unanchored_pattern("((?:^foo)|(?:bar$))"),
            r"foo[\s\S]*|[\s\S]*bar"
        );
        assert_eq!(
            normalize_unanchored_pattern("(?<tok>^foo|bar$)"),
            r"foo[\s\S]*|[\s\S]*bar"
        );
        assert_eq!(normalize_unanchored_pattern("(?:^foo$)"), "foo");
        assert_eq!(
            normalize_unanchored_pattern("^(?:foo|bar)$"),
            "^(?:foo|bar)$"
        );
        assert_eq!(normalize_unanchored_pattern("^(?:^foo|bar)$"), "foo|bar");
    }

    #[test]
    fn malformed_flag_or_nested_anchor_patterns_stay_untouched() {
        for pattern in [
            "[unclosed",
            "(unclosed",
            "unopened)",
            r"trailing\",
            "(?i)abc",
            "(?m)^a$",
            "(?i:^foo|bar$)",
            "(?:^foo|bar$)+",
            "a(?:^foo|bar$)",
        ] {
            assert_eq!(normalize_unanchored_pattern(pattern), pattern);
        }
    }

    #[test]
    fn schema_normalization_skips_data_keywords() {
        let mut schema = json!({
            "type": "object",
            "properties": {
                "keyword": {
                    "type": "string",
                    "pattern": r"\S",
                    "default": { "pattern": "literal" }
                },
                "anchored": {
                    "type": "string",
                    "pattern": "^[0-9]+$"
                }
            },
            "$defs": {
                "tag": { "type": "string", "pattern": "foo" }
            },
            "const": { "pattern": "keep_me" },
            "enum": [{ "pattern": "keep_me_too" }]
        });
        normalize_schema_patterns(&mut schema);

        assert_eq!(
            schema["properties"]["keyword"]["pattern"],
            r"[\s\S]*\S[\s\S]*"
        );
        assert_eq!(
            schema["properties"]["keyword"]["default"]["pattern"],
            "literal"
        );
        assert_eq!(schema["properties"]["anchored"]["pattern"], "^[0-9]+$");
        assert_eq!(schema["$defs"]["tag"]["pattern"], r"[\s\S]*foo[\s\S]*");
        assert_eq!(schema["const"]["pattern"], "keep_me");
        assert_eq!(schema["enum"][0]["pattern"], "keep_me_too");
    }

    #[test]
    fn format_normalization_touches_json_schema_only() {
        let mut format = Format::sequence(vec![
            Format::regex("[1-9][0-9]*"),
            Format::json_schema(json!({
                "type": "object",
                "properties": { "q": { "type": "string", "pattern": r"\S" } }
            })),
        ]);
        normalize_format_patterns(&mut format);

        let Format::Sequence(seq) = format else {
            unreachable!();
        };
        assert_eq!(seq.elements[0], Format::regex("[1-9][0-9]*"));
        let Format::JsonSchema(schema) = &seq.elements[1] else {
            unreachable!();
        };
        assert_eq!(
            schema.json_schema["properties"]["q"]["pattern"],
            r"[\s\S]*\S[\s\S]*"
        );
    }
}
