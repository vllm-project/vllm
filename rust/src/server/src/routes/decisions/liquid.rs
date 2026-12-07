// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Liquid d1's text prompt and label aliases, matching Python's `LiquidStrategy`.

use std::sync::LazyLock;

use regex::Regex;
use vllm_text::tokenizer::Tokenizer;

use super::next_token::LabelTokens;
use super::questions::{Question, QuestionType};
use crate::error::{ApiError, bail_invalid_request, text_request_error};

// Python's single-character str.isalpha() uses the Unicode Letter categories.
static LETTER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A\p{L}\z").unwrap());

fn add_label(
    labels: &mut LabelTokens,
    tokenizer: &dyn Tokenizer,
    forms: &[&str],
) -> Result<(), ApiError> {
    let start = labels.ids.len();
    for (i, &form) in forms.iter().enumerate() {
        let tokens = tokenizer
            .encode(form, false)
            .map_err(|e| text_request_error("failed to tokenize a decision label", e.into()))?;
        let [id] = tokens.as_slice() else {
            if i == 0 {
                bail_invalid_request!("label {form:?} is not one distinct token for this model");
            }
            continue;
        };
        if labels.ids[..start].contains(id) {
            bail_invalid_request!(
                "label {:?} is not one distinct token for this model",
                forms[0]
            );
        }
        if !labels.ids[start..].contains(id) {
            labels.ids.push(*id);
        }
    }
    labels.groups.push(start..labels.ids.len());
    Ok(())
}

pub(super) fn prepare(
    tokenizer: &dyn Tokenizer,
    state: &str,
    question: &Question,
) -> Result<(String, LabelTokens), ApiError> {
    let mut labels = LabelTokens::default();
    let mut content = if state.is_empty() {
        String::new()
    } else {
        format!("{state}\n\n\nQUESTION:\n")
    };
    content.push_str(&question.instructions);
    let options = &question.options;
    match question.question_type {
        QuestionType::Choice => {
            let named_codes = options.iter().all(|o| LETTER.is_match(o.name.trim()));
            content.push_str("\n\nOptions:");
            for (label, option) in question.labels().iter().zip(options) {
                let code = if named_codes {
                    option.name.trim()
                } else {
                    label
                };
                add_label(&mut labels, tokenizer, &[code, &format!(" {code}")])?;
                let text = option
                    .description
                    .as_deref()
                    .filter(|d| !d.is_empty())
                    .map_or_else(|| option.name.replace('_', " "), str::to_owned);
                content.push_str(&format!("\n{code} {text}"));
            }
            content.push_str("\n\nReply with the option code only.");
        }
        QuestionType::Noul => {
            add_label(&mut labels, tokenizer, &["yes", "Yes", "YES"])?;
            add_label(&mut labels, tokenizer, &["no", "No", "NO"])?;
            let yes = options[0].description.as_deref();
            let no = options[1].description.as_deref();
            if !yes.unwrap_or_default().is_empty() || !no.unwrap_or_default().is_empty() {
                content.push_str(&format!(
                    "\nYes: {}\nNo: {}",
                    yes.unwrap_or("None"),
                    no.unwrap_or("None")
                ));
            }
            content.push_str("\n\nReply with yes or no only.");
        }
        QuestionType::Score => {
            content.push('\n');
            for (label, option) in question.labels().iter().zip(options) {
                add_label(&mut labels, tokenizer, &[label])?;
                content.push_str(&format!("\n{label} {}", option.name));
                if let Some(desc) = option.description.as_deref().filter(|d| !d.is_empty()) {
                    content.push_str(" - ");
                    content.push_str(desc);
                }
            }
            content.push_str(&format!(
                "\n\nReply with a single digit 0-{} only.",
                options.len() - 1
            ));
        }
    }
    Ok((content, labels))
}
