// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prompt token IDs a prefill stage forwarded in `kv_transfer_params`, which
//! chat routes submit in place of rendering, like Python's
//! `_reused_prompt_token_ids`.

use std::collections::HashMap;
use std::sync::Once;

use itertools::Itertools as _;
use serde_json::Value;
use tracing::{debug, warn};
use vllm_chat::ChatRequest;

use crate::error::ApiError;

static FORWARDED_PROMPT_TOKEN_IDS_IGNORED_ONCE: Once = Once::new();

/// Remove both pre-rendered keys from `kv_transfer_params`, so they never
/// reach the engine, and return the forwarded prompt token IDs.
pub(super) fn take_forwarded_prompt_token_ids(
    kv_transfer_params: Option<&mut HashMap<String, Value>>,
) -> Option<Value> {
    let params = kv_transfer_params?;
    // Forwarded features only have meaning together with the ids.
    params.remove("prompt_features");
    params.remove("prompt_token_ids").filter(|token_ids| !token_ids.is_null())
}

/// Submit `token_ids` from [`take_forwarded_prompt_token_ids`] in place of
/// rendering `request`, unless its messages must be rendered instead.
pub(super) fn reuse_forwarded_prompt_token_ids(
    request: &mut ChatRequest,
    token_ids: Option<Value>,
    echo: bool,
    trusted: bool,
) -> Result<(), ApiError> {
    let Some(token_ids) = token_ids else {
        return Ok(());
    };
    if echo {
        debug!(
            "Ignoring kv_transfer_params['prompt_token_ids']: \
             echo is set, so messages are rendered instead."
        );
        return Ok(());
    }
    if request.return_prompt_text {
        debug!(
            "Ignoring kv_transfer_params['prompt_token_ids']: \
             return_prompt_text is set, so messages are rendered instead."
        );
        return Ok(());
    }
    if request.has_multimodal() {
        debug!(
            "Ignoring kv_transfer_params['prompt_token_ids']: \
             messages have non-text content and are rendered instead."
        );
        return Ok(());
    }
    // Without a connector, accepting forwarded ids would skip chat templating
    // and tokenization on any client-supplied text.
    if !trusted {
        FORWARDED_PROMPT_TOKEN_IDS_IGNORED_ONCE.call_once(|| {
            warn!(
                "Ignoring kv_transfer_params['prompt_token_ids']: the server has no KV \
                 transfer connector configured for prompt id reuse and \
                 --enable-prompt-token-ids is not set, so messages are rendered instead. \
                 Set --enable-prompt-token-ids to keep reusing ids forwarded by a trusted \
                 caller."
            );
        });
        return Ok(());
    }
    let invalid = || {
        ApiError::invalid_request(
            "`kv_transfer_params['prompt_token_ids']` must be a non-empty list of \
             non-negative integers.",
            Some("kv_transfer_params.prompt_token_ids"),
        )
    };
    let token_ids = token_ids.as_array().filter(|ids| !ids.is_empty()).ok_or_else(invalid)?;
    request.forwarded_prompt_token_ids = Some(
        token_ids
            .iter()
            .map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok()).ok_or_else(invalid))
            .try_collect()?,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use vllm_chat::{ChatContent, ChatContentPart, ChatMessage};

    use super::*;

    /// Both pre-rendered keys leave `kv_transfer_params`, and other keys stay.
    #[test]
    fn take_forwarded_prompt_token_ids_drops_features() {
        let mut params = HashMap::from([
            ("prompt_token_ids".to_string(), json!([1, 2])),
            ("prompt_features".to_string(), json!({})),
            ("do_remote_prefill".to_string(), json!(true)),
        ]);
        assert_eq!(
            take_forwarded_prompt_token_ids(Some(&mut params)),
            Some(json!([1, 2]))
        );
        assert_eq!(
            params,
            HashMap::from([("do_remote_prefill".to_string(), json!(true))])
        );
    }

    /// Messages with media are rendered so the model sees the media, even on a
    /// trusted server.
    #[test]
    fn reuse_forwarded_prompt_token_ids_ignores_media() {
        let reuse = |messages| {
            let mut request = ChatRequest {
                messages,
                ..ChatRequest::for_test()
            };
            reuse_forwarded_prompt_token_ids(&mut request, Some(json!([1, 2])), false, true)
                .unwrap();
            request.forwarded_prompt_token_ids
        };

        assert_eq!(reuse(vec![ChatMessage::user("hello")]), Some(vec![1, 2]));
        let image = ChatContent::Parts(vec![ChatContentPart::image_url("https://x/a.png")]);
        assert_eq!(reuse(vec![ChatMessage::user(image)]), None);
    }
}
