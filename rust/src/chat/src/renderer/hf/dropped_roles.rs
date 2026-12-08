// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Reject custom-role turns a chat template renders away.
//!
//! Mirrors `assert_chat_template_rendered_messages` in the Python frontend.
//! Templates that do not filter on role are left alone, as are the standard
//! OpenAI roles (`system`, `user`, `assistant`, `tool`, `developer`,
//! `function`): those may be omitted on purpose. Any other non-empty role is
//! probed. One extra render appends a marker to each suspect; a missing
//! marker is a drop only when clearing that text leaves the prompt unchanged.
//! Tool and media parts are stripped in place so echoed text cannot hide them.

use std::collections::HashSet;

use minijinja::machinery::{Token, tokenize};
use uuid::Uuid;

use super::{TemplateContent, TemplateContentPart, TemplateMessage};
use crate::error::{Error, Result};

/// Extra template renders spent confirming a drop. Unresolved turns are kept.
const MAX_EXTRA_RENDERS: u32 = 8;

/// Whether `source` dispatches on role.
///
/// Looks at real Jinja code only: `.role` or a `['role']` subscript next to
/// `==`, `!=`, or `in`, or `selectattr` / `rejectattr` whose attribute
/// argument is `role`. A `{% set %}` or `{% for %}` name copied from a role
/// read counts too, so `{% set role = m.role %}{% if role == 'user' %}` is
/// still a filter. Comments, raw blocks, and string literals do not count.
/// A template that cannot be tokenized falls back to a substring check.
pub(super) fn template_filters_by_role(source: &str) -> bool {
    let tokens = match tokenize(source, false, Default::default(), Default::default())
        .collect::<std::result::Result<Vec<_>, _>>()
    {
        Ok(tokens) => tokens,
        Err(_) => return filters_by_role_substring(source),
    };
    filters_by_role_tokens(&tokens)
}

/// Substring check used when the lexer rejects the template.
fn filters_by_role_substring(source: &str) -> bool {
    let mentions_role =
        source.contains(".role") || source.contains("['role']") || source.contains("[\"role\"]");
    let compares = source.contains("==") || source.contains("!=") || source.contains(" in ");
    if mentions_role && compares {
        return true;
    }
    (source.contains("selectattr") || source.contains("rejectattr"))
        && (source.contains("'role'") || source.contains("\"role\""))
}

fn filters_by_role_tokens(tokens: &[(Token<'_>, minijinja::machinery::Span)]) -> bool {
    let segments = code_segments(tokens);
    let mut aliases = HashSet::new();
    loop {
        let mut grew = false;
        for segment in &segments {
            for name in aliases_assigned(segment, &aliases) {
                if aliases.insert(name) {
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    segments.iter().any(|segment| segment_filters_by_role(segment, &aliases))
}

fn code_segments<'a>(
    tokens: &'a [(Token<'a>, minijinja::machinery::Span)],
) -> Vec<Vec<&'a Token<'a>>> {
    let mut segments = Vec::new();
    let mut segment = Vec::new();
    let mut in_code = false;
    for (token, _) in tokens {
        match token {
            Token::BlockStart | Token::VariableStart => {
                in_code = true;
                segment.clear();
            }
            Token::BlockEnd | Token::VariableEnd => {
                if in_code {
                    segments.push(std::mem::take(&mut segment));
                }
                in_code = false;
            }
            Token::TemplateData(_) => {}
            token if in_code => segment.push(token),
            _ => {}
        }
    }
    segments
}

/// Names bound by `{% set name = <role> %}` or `{% for name in <role> %}`.
fn aliases_assigned(tokens: &[&Token<'_>], aliases: &HashSet<String>) -> Vec<String> {
    let mut found = Vec::new();
    let is_set = matches!(tokens.first(), Some(Token::Ident(name)) if *name == "set");
    if is_set
        && let Some(assign_at) = tokens.iter().position(|token| matches!(token, Token::Assign))
        && rhs_reads_role(&tokens[assign_at + 1..], aliases)
    {
        found.extend(bound_names(&tokens[..assign_at]));
    }
    let is_for = matches!(tokens.first(), Some(Token::Ident(name)) if *name == "for");
    if is_for
        && let Some(in_at) = tokens
            .iter()
            .position(|token| matches!(token, Token::Ident(name) if *name == "in"))
        && rhs_reads_role(&tokens[in_at + 1..], aliases)
    {
        found.extend(bound_names(&tokens[1..in_at]));
    }
    found
}

fn bound_names(tokens: &[&Token<'_>]) -> Vec<String> {
    tokens
        .iter()
        .filter_map(|token| match token {
            Token::Ident(name) if *name != "set" && *name != "for" => Some((*name).to_owned()),
            _ => None,
        })
        .collect()
}

fn rhs_reads_role(tokens: &[&Token<'_>], aliases: &HashSet<String>) -> bool {
    contains_role_access(tokens)
        || tokens
            .iter()
            .any(|token| matches!(token, Token::Ident(name) if aliases.contains(*name)))
}

fn contains_role_access(tokens: &[&Token<'_>]) -> bool {
    (0..tokens.len()).any(|index| role_access_end(tokens, index, &HashSet::new()).is_some())
}

fn segment_filters_by_role(tokens: &[&Token<'_>], aliases: &HashSet<String>) -> bool {
    attr_filter_on_role(tokens) || role_access_compared(tokens, aliases)
}

fn attr_filter_on_role(tokens: &[&Token<'_>]) -> bool {
    tokens.iter().enumerate().any(|(index, token)| {
        let Token::Ident(name) = token else {
            return false;
        };
        (*name == "selectattr" || *name == "rejectattr")
            && first_string_arg_is_role(tokens, index + 1)
    })
}

/// `selectattr('role', ...)` / `rejectattr("role", ...)`.
fn first_string_arg_is_role(tokens: &[&Token<'_>], mut index: usize) -> bool {
    if !matches!(tokens.get(index), Some(Token::ParenOpen)) {
        return false;
    }
    index += 1;
    let mut depth = 1i32;
    while index < tokens.len() && depth > 0 {
        match tokens[index] {
            Token::ParenOpen => depth += 1,
            Token::ParenClose => {
                depth -= 1;
                if depth == 0 {
                    return false;
                }
            }
            token if depth == 1 && is_string(token) => return is_role_string(token),
            _ => {}
        }
        index += 1;
    }
    false
}

/// `.role`, `['role']`, or a name copied from one of those, next to a comparison.
fn role_access_compared(tokens: &[&Token<'_>], aliases: &HashSet<String>) -> bool {
    let mut index = 0;
    while index < tokens.len() {
        let Some(end) = role_access_end(tokens, index, aliases) else {
            index += 1;
            continue;
        };
        if comparison_after(tokens, end) || comparison_before(tokens, index) {
            return true;
        }
        index = end;
    }
    false
}

/// Index just past a role access starting at `start`.
fn role_access_end(
    tokens: &[&Token<'_>],
    start: usize,
    aliases: &HashSet<String>,
) -> Option<usize> {
    match tokens.get(start)? {
        Token::Ident(name) if aliases.contains(*name) => Some(start + 1),
        Token::Dot => match tokens.get(start + 1)? {
            Token::Ident(name) if *name == "role" => Some(start + 2),
            _ => None,
        },
        Token::BracketOpen
            if tokens.get(start + 1).is_some_and(|token| is_role_string(token))
                && matches!(tokens.get(start + 2), Some(Token::BracketClose)) =>
        {
            Some(start + 3)
        }
        _ => None,
    }
}

fn comparison_after(tokens: &[&Token<'_>], end: usize) -> bool {
    // `(m.role) == 'user'` puts the `)` between the role and the operator.
    let mut index = end;
    while matches!(tokens.get(index), Some(Token::ParenClose)) {
        index += 1;
    }
    match tokens.get(index) {
        Some(token) if is_comparison(token) => true,
        Some(Token::Ident(name)) if *name == "not" => {
            matches!(tokens.get(index + 1), Some(Token::Ident(next)) if *next == "in")
        }
        Some(Token::Ident(name)) if *name == "is" => is_role_test(tokens, index + 1),
        _ => false,
    }
}

/// `is equalto` / `is eq` / `is sameas`, including `is not equalto`.
fn is_role_test(tokens: &[&Token<'_>], mut index: usize) -> bool {
    if matches!(tokens.get(index), Some(Token::Ident(name)) if *name == "not") {
        index += 1;
    }
    match tokens.get(index) {
        Some(Token::Eq | Token::Ne) => true,
        Some(Token::Ident(name)) => {
            matches!(*name, "equalto" | "eq" | "sameas" | "==" | "ne" | "!=")
        }
        _ => false,
    }
}

/// Comparison on the other side of the object, as in `'user' == message.role`.
fn comparison_before(tokens: &[&Token<'_>], start: usize) -> bool {
    let Some(mut index) = start.checked_sub(1) else {
        return false;
    };
    loop {
        match tokens.get(index) {
            Some(Token::BracketClose | Token::ParenClose) => {
                let Some(open_at) = matching_open(tokens, index) else {
                    return false;
                };
                let Some(before) = open_at.checked_sub(1) else {
                    return false;
                };
                index = before;
            }
            Some(Token::Dot) => {
                let Some(before) = index.checked_sub(1) else {
                    return false;
                };
                index = before;
            }
            Some(Token::Ident(_)) => {
                // `'user' == (m.role)` wraps the access in parentheses.
                let mut before = index.checked_sub(1);
                while matches!(before.and_then(|at| tokens.get(at)), Some(Token::ParenOpen)) {
                    before = before.and_then(|at| at.checked_sub(1));
                }
                return is_comparison_at(tokens, before);
            }
            Some(Token::ParenOpen) => {
                let Some(before) = index.checked_sub(1) else {
                    return false;
                };
                index = before;
            }
            Some(_) => return is_comparison_at(tokens, Some(index)),
            None => return false,
        }
    }
}

fn matching_open(tokens: &[&Token<'_>], close_at: usize) -> Option<usize> {
    let brackets = matches!(tokens.get(close_at), Some(Token::BracketClose));
    let mut depth = 0i32;
    for index in (0..=close_at).rev() {
        let close = if brackets {
            matches!(tokens[index], Token::BracketClose)
        } else {
            matches!(tokens[index], Token::ParenClose)
        };
        let open = if brackets {
            matches!(tokens[index], Token::BracketOpen)
        } else {
            matches!(tokens[index], Token::ParenOpen)
        };
        if close {
            depth += 1;
        } else if open {
            depth -= 1;
            if depth == 0 {
                return Some(index);
            }
        }
    }
    None
}

fn is_comparison(token: &Token<'_>) -> bool {
    match token {
        Token::Eq | Token::Ne => true,
        Token::Ident(name) => *name == "in",
        _ => false,
    }
}

fn is_comparison_at(tokens: &[&Token<'_>], index: Option<usize>) -> bool {
    index.is_some_and(|index| tokens.get(index).is_some_and(|token| is_comparison(token)))
}

fn is_string(token: &Token<'_>) -> bool {
    matches!(token, Token::Str(_) | Token::String(_))
}

fn is_role_string(token: &Token<'_>) -> bool {
    match token {
        Token::Str(text) => *text == "role",
        Token::String(text) => text.as_ref() == "role",
        _ => false,
    }
}

/// Raise when a non-empty custom role contributed nothing to `baseline`.
///
/// `render` must apply the same template, tools, and generation options as
/// the render that produced `baseline`. A render that fails is treated as
/// unresolved and the turn is kept.
pub(super) fn reject_dropped_custom_roles<'a>(
    messages: &[TemplateMessage<'a>],
    baseline: &str,
    render: &mut dyn FnMut(&[TemplateMessage<'a>]) -> Option<String>,
) -> Result<()> {
    let mut text_suspects = Vec::new();
    let mut struct_suspects = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        if is_standard_role(message.role) {
            continue;
        }
        if has_nonempty_text(&message.content) {
            text_suspects.push(index);
        }
        if has_structural_payload(&message.content) {
            struct_suspects.push(index);
        }
    }
    if text_suspects.is_empty() && struct_suspects.is_empty() {
        return Ok(());
    }

    let mut budget = MAX_EXTRA_RENDERS;
    let text_missing = if text_suspects.is_empty() {
        HashSet::new()
    } else {
        indexes_missing_text(messages, &text_suspects, baseline, render, &mut budget)
    };
    let struct_missing = if struct_suspects.is_empty() {
        HashSet::new()
    } else {
        dropped_indexes(
            messages,
            &struct_suspects,
            baseline,
            render,
            &mut budget,
            strip_structural_payload,
        )
    };

    let mut roles = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        if is_standard_role(message.role) {
            continue;
        }
        let structural = struct_suspects.contains(&index);
        // A rendered tool call or image keeps the turn, even when its text
        // is absent. A dropped structural payload rejects the turn on its own.
        let dropped = if structural && struct_missing.contains(&index) {
            true
        } else {
            let contributed = structural && !struct_missing.contains(&index);
            text_missing.contains(&index) && !contributed
        };
        if dropped && !roles.iter().any(|role: &String| role == message.role) {
            roles.push(message.role.to_owned());
        }
    }
    if roles.is_empty() {
        return Ok(());
    }

    let noun = if roles.len() == 1 { "role" } else { "roles" };
    let roles = roles.iter().map(|role| format!("'{role}'")).collect::<Vec<_>>().join(", ");
    Err(Error::DroppedChatRole { noun, roles })
}

fn is_standard_role(role: &str) -> bool {
    matches!(
        role,
        "system" | "user" | "assistant" | "tool" | "developer" | "function"
    )
}

fn has_nonempty_text(content: &TemplateContent) -> bool {
    match content {
        TemplateContent::String(text) => !text.trim().is_empty(),
        TemplateContent::OpenAi(parts) => parts.iter().any(
            |part| matches!(part, TemplateContentPart::Text { text } if !text.trim().is_empty()),
        ),
    }
}

fn has_structural_payload(content: &TemplateContent) -> bool {
    match content {
        TemplateContent::String(_) => false,
        TemplateContent::OpenAi(parts) => {
            parts.iter().any(|part| !matches!(part, TemplateContentPart::Text { .. }))
        }
    }
}

fn append_probe(content: &mut TemplateContent, token: &str) -> bool {
    match content {
        TemplateContent::String(text) if !text.trim().is_empty() => {
            text.push_str(token);
            true
        }
        TemplateContent::OpenAi(parts) => {
            let mut injected = false;
            for part in parts {
                if let TemplateContentPart::Text { text } = part
                    && !text.trim().is_empty()
                {
                    text.push_str(token);
                    injected = true;
                }
            }
            injected
        }
        _ => false,
    }
}

fn blank_text(content: &mut TemplateContent) {
    match content {
        TemplateContent::String(text) => text.clear(),
        TemplateContent::OpenAi(parts) => {
            for part in parts {
                if let TemplateContentPart::Text { text } = part {
                    text.clear();
                }
            }
        }
    }
}

fn strip_structural_payload(content: &mut TemplateContent) {
    if let TemplateContent::OpenAi(parts) = content {
        parts.retain(|part| matches!(part, TemplateContentPart::Text { .. }));
    }
}

fn original_text_in_baseline(content: &TemplateContent, baseline: &str) -> bool {
    match content {
        TemplateContent::String(text) => text.trim().is_empty() || baseline.contains(text.as_str()),
        TemplateContent::OpenAi(parts) => parts.iter().all(|part| match part {
            TemplateContentPart::Text { text } => {
                text.trim().is_empty() || baseline.contains(text.as_str())
            }
            _ => true,
        }),
    }
}

fn probe_prefix() -> String {
    let hex = Uuid::new_v4().simple().to_string();
    format!("vllmprobe{}", &hex[..12])
}

/// Suspects whose text is absent from the prompt.
///
/// A missing marker is not enough: the template may keep the original text
/// and clip a suffix. A marker is not enough either: appending it can flip a
/// length or content check and emit a turn the original render dropped. The
/// marker counts only when the original text is already in `baseline`.
/// Anything still unresolved is dropped only when clearing the text leaves
/// `baseline` unchanged.
fn indexes_missing_text<'a>(
    messages: &[TemplateMessage<'a>],
    suspects: &[usize],
    baseline: &str,
    render: &mut dyn FnMut(&[TemplateMessage<'a>]) -> Option<String>,
    budget: &mut u32,
) -> HashSet<usize> {
    if *budget == 0 {
        return HashSet::new();
    }
    let prefix = probe_prefix();
    let mut probed = messages.to_vec();
    let mut tokens = Vec::new();
    for index in suspects {
        let token = format!("{prefix}_{index:06}_");
        if append_probe(&mut probed[*index].content, &token) {
            tokens.push((*index, token));
        }
    }
    if tokens.is_empty() {
        return dropped_indexes(messages, suspects, baseline, render, budget, blank_text);
    }

    *budget -= 1;
    let Some(rendered) = render(&probed) else {
        return HashSet::new();
    };
    let folded = rendered.to_lowercase();
    let missing = tokens
        .into_iter()
        .filter(|(index, token)| {
            let marker_missing = !folded.contains(&token.to_lowercase());
            // The marker can make `content|length` pass. Trust it only when
            // the original text is already in the unprobed prompt.
            marker_missing || !original_text_in_baseline(&messages[*index].content, baseline)
        })
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    if missing.is_empty() {
        return HashSet::new();
    }
    dropped_indexes(messages, &missing, baseline, render, budget, blank_text)
}

/// Indexes whose transformed copy leaves `baseline` unchanged.
///
/// A group that still changes the prompt is split while `budget` lasts.
/// Whatever is left when the budget is spent is kept.
fn dropped_indexes<'a>(
    messages: &[TemplateMessage<'a>],
    suspects: &[usize],
    baseline: &str,
    render: &mut dyn FnMut(&[TemplateMessage<'a>]) -> Option<String>,
    budget: &mut u32,
    transform: fn(&mut TemplateContent),
) -> HashSet<usize> {
    if suspects.is_empty() || *budget == 0 {
        return HashSet::new();
    }
    *budget -= 1;
    let mut altered = messages.to_vec();
    for index in suspects {
        transform(&mut altered[*index].content);
    }
    let Some(alternate) = render(&altered) else {
        return HashSet::new();
    };
    if alternate == baseline {
        return suspects.iter().copied().collect();
    }
    if suspects.len() == 1 {
        return HashSet::new();
    }
    let mid = suspects.len() / 2;
    let mut dropped = dropped_indexes(
        messages,
        &suspects[..mid],
        baseline,
        render,
        budget,
        transform,
    );
    dropped.extend(dropped_indexes(
        messages,
        &suspects[mid..],
        baseline,
        render,
        budget,
        transform,
    ));
    dropped
}

#[cfg(test)]
mod tests {
    use super::template_filters_by_role;

    #[test]
    fn role_tokens_outside_code_are_not_filters() {
        for source in [
            "{# message.role == 'user' and message['role'] in roles #}",
            "{{ \"message.role == 'user' and selectattr('role')\" }}",
            "{% raw %}message.role == 'user' and message['role'] in roles{% endraw %}",
            "{% for message in messages %}{{ message.role }}{% endfor %}",
        ] {
            assert!(!template_filters_by_role(source), "{source}");
        }
    }

    #[test]
    fn real_role_filters_are_detected() {
        for source in [
            "{% if message.role == 'user' %}{% endif %}",
            "{% if message['role'] in ['user', 'assistant'] %}{% endif %}",
            "{% if message[\"role\"] != 'assistant' %}{% endif %}",
            "{% if 'user' == message.role %}{% endif %}",
            "{{ messages|selectattr('role', 'equalto', 'user') }}",
            "{{ messages|rejectattr(\"role\", 'equalto', 'system') }}",
            "{% for m in messages %}{% set role = m.role %}{% if role == 'user' %}{% endif %}{% endfor %}",
            "{% for m in messages %}{% for role in [m.role] %}{% if role == 'user' %}{% endif %}{% endfor %}{% endfor %}",
            "{% set role = m.role %}{% set other = role %}{% if other == 'user' %}",
            "{% if (m.role) == 'user' %}{% endif %}",
            "{% if (m['role']) == 'user' %}{% endif %}",
            "{% if 'user' == (m.role) %}{% endif %}",
            "{% if m.role is equalto 'user' %}{% endif %}",
            "{% if m.role is eq 'user' %}{% endif %}",
            "{% if m.role is sameas 'user' %}{% endif %}",
            "{% if (m.role) is not equalto 'user' %}{% endif %}",
        ] {
            assert!(template_filters_by_role(source), "{source}");
        }
    }

    #[test]
    fn assigning_a_constant_does_not_invent_a_role_filter() {
        let source = "{% set role = 'user' %}{% if role == 'user' %}{{ role }}{% endif %}";
        assert!(!template_filters_by_role(source));
    }

    #[test]
    fn untokenizable_source_uses_the_substring_fallback() {
        assert!(template_filters_by_role("{# message.role == 'user'"));
        assert!(!template_filters_by_role("{# hello"));
    }
}
