// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Control tokens of a checkpoint.

use thiserror_ext::AsReport as _;
use vllm_text::tokenizer::Tokenizer;

use super::template::template_literal_text;
use crate::error::{Error, Result};

/// The control tokens of `templates`, as Transformers' `_get_control_tokens`
/// selects them: the special added tokens, plus the added tokens listed in
/// `chat_control_tokens`, or else the non-whitespace added tokens the
/// templates write.
pub(crate) fn select_control_tokens<'t>(
    tokenizer: &dyn Tokenizer,
    chat_control_tokens: Option<&[String]>,
    templates: impl IntoIterator<Item = &'t str>,
) -> Result<Vec<(String, u32)>> {
    let template_text = match chat_control_tokens {
        Some(_) => String::new(),
        None => templates
            .into_iter()
            .map(template_literal_text)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|error| Error::ChatTemplate(error.to_report_string()))?
            .join("\0"),
    };
    Ok(tokenizer
        .added_vocab()
        .iter()
        .filter(|(token, id)| {
            tokenizer.is_special_id(*id)
                || match chat_control_tokens {
                    Some(listed) => listed.contains(token),
                    None => !token.trim().is_empty() && template_text.contains(token.as_str()),
                }
        })
        .cloned()
        .collect())
}
