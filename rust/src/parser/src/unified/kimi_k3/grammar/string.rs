// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Deterministic raw-string grammar: lengths count Unicode scalars, and no
//! derivation can swallow an XTML delimiter. Large upper bounds on free text
//! use XGrammar's character budget instead of expanding a repetition.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::sync::{LazyLock, Mutex};

use regex_automata::dfa::{Automaton, dense};
use regex_automata::util::primitives::StateID;
use regex_automata::{Anchored, Input};
use regex_syntax::hir::{Class, Hir, HirKind};
use xgrammar_structural_tag::format::{Format, GrammarSyntax};

use crate::output_grammar::{OutputGrammarError, Result};

type CacheKey = (u64, Option<u64>, Option<String>, Vec<String>);
static CACHE: LazyLock<Mutex<HashMap<CacheKey, Format>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub(super) fn bounded_string(
    min: u64,
    max: Option<u64>,
    pattern: Option<&str>,
    excludes: &[&str],
) -> Result<Format> {
    let key = (
        min,
        max,
        pattern.map(str::to_owned),
        excludes.iter().map(|s| (*s).to_owned()).collect(),
    );
    if let Some(format) = CACHE.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(format.clone());
    }
    let format = build(min, max, pattern, excludes)?;
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    // Bounded cache: client-controlled schemas must not retain memory forever.
    if cache.len() == 64 {
        cache.clear();
    }
    cache.insert(key, format.clone());
    Ok(format)
}

fn build(min: u64, max: Option<u64>, pattern: Option<&str>, excludes: &[&str]) -> Result<Format> {
    let invalid = || OutputGrammarError::UnsupportedRequest("unsupported bounded-string schema");
    // Match XGrammar's codepoint-oriented regex semantics. Unicode shorthand
    // classes differ in Rust, so retain the ASCII ECMA character classes.
    let pattern = pattern.map(ecma_classes).unwrap_or_else(|| "(?s:.*)".into());
    let hir = regex_syntax::ParserBuilder::new()
        .dot_matches_new_line(true)
        .build()
        .parse(&pattern)
        .map_err(|_| invalid())?;
    if !unicode_pattern(&hir) {
        return Err(invalid());
    }
    let dfa = dense::Builder::new()
        .configure(dense::Config::new().minimize(true))
        .syntax(regex_automata::util::syntax::Config::new().dot_matches_new_line(true))
        .build(&format!("\\A(?:{pattern})\\z"))
        .map_err(|_| invalid())?;
    let initial = dfa
        .start_state_forward(&Input::new("").anchored(Anchored::Yes))
        .map_err(|_| invalid())?;
    let mut boundaries = BTreeSet::from([0, 0xd800, 0xe000, 0x110000]);
    character_boundaries(&hir, &mut boundaries);
    let mut prefixes = vec![String::new()];
    for exclude in excludes {
        for (end, ch) in exclude.char_indices() {
            boundaries.insert(ch as u32);
            boundaries.insert(ch as u32 + 1);
            if end > 0 && !prefixes.iter().any(|prefix| prefix == &exclude[..end]) {
                prefixes.push(exclude[..end].to_owned());
            }
        }
    }
    let alphabet = boundaries
        .into_iter()
        .collect::<Vec<_>>()
        .windows(2)
        .filter_map(|range| char::from_u32(range[0]).map(|c| (c, range[1] - 1)))
        .collect::<Vec<_>>();
    // A patterned language need not accept at its budget boundary, so enforce
    // its upper bound in the DFA rather than relying on a best-effort budget.
    let min = min.max(minimum_chars(&hir));
    if max.is_some_and(|max| min > max || max > i32::MAX as u64) || min > 4096 {
        return Err(invalid());
    }
    let counted_max = !prefix_closed(&dfa, initial, &alphabet, min);
    if counted_max && max.is_some_and(|max| max > 4096) {
        return Err(invalid());
    }
    type Key = (StateID, usize, u64);
    let mut states = vec![(initial, 0, 0)];
    let mut ids = BTreeMap::from([(states[0], 0)]);
    let budget = if !counted_max {
        max.map(|max| format!("[max_chars={max}]"))
    } else {
        None
    };
    let mut rows = Vec::new();
    let mut idx = 0;
    while idx < states.len() {
        if states.len() > 4096 {
            return Err(OutputGrammarError::UnsupportedRequest(
                "bounded-string grammar exceeds 4096 states",
            ));
        }
        let (state, prefix, count): Key = states[idx];
        let accepting = count >= min && dfa.is_match_state(dfa.next_eoi_state(state));
        let mut groups: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();
        if !(counted_max && max.is_some_and(|max| count >= max)) {
            for &(ch, end) in &alphabet {
                let mut next = state;
                for &byte in ch.encode_utf8(&mut [0; 4]).as_bytes() {
                    next = dfa.next_state(next, byte);
                }
                if dfa.is_dead_state(next) || dfa.is_quit_state(next) {
                    continue;
                }
                let mut suffix = prefixes[prefix].clone();
                suffix.push(ch);
                if excludes.iter().any(|exclude| suffix.ends_with(exclude)) {
                    continue;
                }
                let next_prefix = prefixes
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| suffix.ends_with(p.as_str()))
                    .max_by_key(|(_, p)| p.len())
                    .map(|(idx, _)| idx)
                    .unwrap();
                let count = if counted_max && max.is_some() {
                    count + 1
                } else {
                    (count + 1).min(min)
                };
                let key = (next, next_prefix, count);
                let next_id = *ids.entry(key).or_insert_with(|| {
                    let id = states.len();
                    states.push(key);
                    id
                });
                groups.entry(next_id).or_default().push((ch as u32, end));
            }
        }
        rows.push((accepting, groups));
        idx += 1;
    }
    // Remove paths that cannot finish within a finite patterned bound.
    let mut live = rows.iter().map(|(accepting, _)| *accepting).collect::<Vec<_>>();
    loop {
        let mut changed = false;
        for (idx, (_, groups)) in rows.iter().enumerate().rev() {
            if !live[idx] && groups.keys().any(|&next| live[next]) {
                live[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if !live[0] {
        return Err(invalid());
    }
    let mut grammar = format!("root{} ::= s0\n", budget.unwrap_or_default());
    for (idx, (accepting, groups)) in rows.into_iter().enumerate() {
        if !live[idx] {
            continue;
        }
        let mut alternatives = if accepting {
            vec!["\"\"".to_owned()]
        } else {
            Vec::new()
        };
        for (next_id, ranges) in groups {
            if !live[next_id] {
                continue;
            }
            let mut class = String::from("[");
            let mut merged: Vec<(u32, u32)> = Vec::new();
            for (start, end) in ranges {
                if let Some(previous) = merged.last_mut()
                    && previous.1 + 1 == start
                {
                    previous.1 = end;
                } else {
                    merged.push((start, end));
                }
            }
            for (start, end) in merged {
                write!(class, "\\U{start:08x}").unwrap();
                if start != end {
                    write!(class, "-\\U{end:08x}").unwrap();
                }
            }
            alternatives.push(format!("{class}] s{next_id}"));
        }
        writeln!(grammar, "s{idx} ::= {}", alternatives.join(" | ")).unwrap();
    }
    Ok(Format::grammar(grammar, GrammarSyntax::Ebnf))
}

/// A character budget is exact only when every reachable body state can end
/// after the minimum. Otherwise retain a finite counter in the DFA.
fn prefix_closed(
    dfa: &dense::DFA<Vec<u32>>,
    initial: StateID,
    alphabet: &[(char, u32)],
    min: u64,
) -> bool {
    let mut pending = vec![(initial, 0)];
    let mut seen = BTreeSet::from([(initial, 0)]);
    while let Some((state, count)) = pending.pop() {
        if count == min && !dfa.is_match_state(dfa.next_eoi_state(state)) {
            return false;
        }
        for &(ch, _) in alphabet {
            let mut next = state;
            for &byte in ch.encode_utf8(&mut [0; 4]).as_bytes() {
                next = dfa.next_state(next, byte);
            }
            if dfa.is_dead_state(next) || dfa.is_quit_state(next) {
                continue;
            }
            let pair = (next, (count + 1).min(min));
            if seen.insert(pair) {
                pending.push(pair);
            }
            if seen.len() > 4096 {
                return false;
            }
        }
    }
    true
}

/// Byte-mode regexes and word-boundary lookarounds do not have the
/// codepoint alphabet used by the generated grammar.
fn unicode_pattern(hir: &Hir) -> bool {
    match hir.kind() {
        HirKind::Literal(literal) => std::str::from_utf8(&literal.0).is_ok(),
        HirKind::Class(Class::Bytes(_)) => false,
        HirKind::Look(look) => matches!(
            look,
            regex_syntax::hir::Look::Start | regex_syntax::hir::Look::End
        ),
        _ => hir.kind().subs().iter().all(unicode_pattern),
    }
}

fn minimum_chars(hir: &Hir) -> u64 {
    match hir.kind() {
        HirKind::Literal(literal) => {
            std::str::from_utf8(&literal.0).unwrap().chars().count() as u64
        }
        HirKind::Class(_) => 1,
        HirKind::Capture(capture) => minimum_chars(&capture.sub),
        HirKind::Repetition(repetition) => {
            minimum_chars(&repetition.sub).saturating_mul(repetition.min as u64)
        }
        HirKind::Concat(children) => {
            children.iter().map(minimum_chars).fold(0, u64::saturating_add)
        }
        HirKind::Alternation(children) => children.iter().map(minimum_chars).min().unwrap_or(0),
        _ => 0,
    }
}

fn character_boundaries(hir: &Hir, boundaries: &mut BTreeSet<u32>) {
    match hir.kind() {
        HirKind::Class(Class::Unicode(class)) => {
            for range in class.iter() {
                boundaries.insert(range.start() as u32);
                boundaries.insert(range.end() as u32 + 1);
            }
        }
        HirKind::Literal(literal) => {
            if let Ok(text) = std::str::from_utf8(&literal.0) {
                for ch in text.chars() {
                    boundaries.insert(ch as u32);
                    boundaries.insert(ch as u32 + 1);
                }
            }
        }
        _ => {
            for child in hir.kind().subs() {
                character_boundaries(child, boundaries);
            }
        }
    }
}

fn ecma_classes(pattern: &str) -> String {
    // Same WhiteSpace + LineTerminator set as XGrammar's ECMAScript converter.
    const WS: &str = r"\f\n\r\t\x0b\u{0020}\u{00a0}\u{1680}\u{2000}-\u{200a}\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}\u{feff}";
    let mut output = String::new();
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            output.push(ch);
            continue;
        }
        match chars.next() {
            Some('d') => output.push_str("[0-9]"),
            Some('D') => output.push_str("[^0-9]"),
            Some('w') => output.push_str("[a-zA-Z0-9_]"),
            Some('W') => output.push_str("[^a-zA-Z0-9_]"),
            Some('u') if chars.peek() != Some(&'{') => {
                let digits = chars.by_ref().take(4).collect::<String>();
                write!(output, "\\u{{{digits}}}").unwrap();
            }
            Some('v') => output.push_str(r"\x0b"),
            Some('s') => {
                write!(output, "[{WS}]").unwrap();
            }
            Some('S') => {
                write!(output, "[^{WS}]").unwrap();
            }
            Some(c) => {
                output.push('\\');
                output.push(c);
            }
            None => output.push('\\'),
        }
    }
    output
}
