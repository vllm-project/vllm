// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Liquid d1's text prompt and single-token spellings for each answer.

use std::ops::Range;
use std::sync::LazyLock;

use regex::Regex;
use vllm_text::tokenizer::Tokenizer;

use super::questions::{Question, QuestionType};
use crate::error::{ApiError, bail_invalid_request, text_request_error};

/// A prompt, the requested token IDs, and each option's range within those IDs.
type LiquidRead = (String, Vec<u32>, Vec<Range<usize>>);

pub(super) fn prepare(
    tokenizer: &dyn Tokenizer,
    state: &str,
    q: &Question,
) -> Result<LiquidRead, ApiError> {
    // Python's str.isalpha() uses the Unicode Letter categories.
    static LETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A\p{L}\z").unwrap());
    let mut ids = Vec::new();
    let mut groups = Vec::new();
    let mut add_label = |forms: &[&str]| -> Result<(), ApiError> {
        let start = ids.len();
        for (i, &form) in forms.iter().enumerate() {
            let tokens = tokenizer
                .encode(form, false)
                .map_err(|e| text_request_error("failed to tokenize a decision label", e.into()))?;
            match tokens.as_slice() {
                [id] if ids[start..].contains(id) => {}
                [id] if !ids.contains(id) => ids.push(*id),
                tokens if tokens.len() != 1 && i > 0 => {}
                _ => bail_invalid_request!(
                    "label {:?} is not one distinct token for this model",
                    forms[0]
                ),
            }
        }
        groups.push(start..ids.len());
        Ok(())
    };
    let mut content = match state {
        "" => q.instructions.clone(),
        _ => format!("{state}\n\n\nQUESTION:\n{}", q.instructions),
    };
    match q.question_type {
        QuestionType::Choice => {
            let named = q.options.iter().all(|o| LETTER.is_match(o.name.trim()));
            content.push_str("\n\nOptions:");
            for (&label, o) in q.labels().iter().zip(&q.options) {
                let code = if named { o.name.trim() } else { label };
                add_label(&[code, &format!(" {code}")])?;
                let description = o.description.as_deref().filter(|s| !s.is_empty());
                let text = description.map_or_else(|| o.name.replace('_', " "), str::to_owned);
                content.push_str(&format!("\n{code} {text}"));
            }
            content.push_str("\n\nReply with the option code only.");
        }
        QuestionType::Noul => {
            add_label(&["yes", "Yes", "YES"])?;
            add_label(&["no", "No", "NO"])?;
            let [yes, no] = [0, 1].map(|i| q.options[i].description.as_deref());
            if [yes, no].into_iter().flatten().any(|s| !s.is_empty()) {
                let (yes, no) = (yes.unwrap_or("None"), no.unwrap_or("None"));
                content.push_str(&format!("\nYes: {yes}\nNo: {no}"));
            }
            content.push_str("\n\nReply with yes or no only.");
        }
        QuestionType::Score => {
            content.push('\n');
            for (&label, o) in q.labels().iter().zip(&q.options) {
                add_label(&[label])?;
                content.push_str(&format!("\n{label} {}", o.name));
                if let Some(desc) = o.description.as_deref().filter(|s| !s.is_empty()) {
                    content.push_str(&format!(" - {desc}"));
                }
            }
            let last = q.options.len() - 1;
            content.push_str(&format!("\n\nReply with a single digit 0-{last} only."));
        }
    }
    Ok((content, ids, groups))
}
