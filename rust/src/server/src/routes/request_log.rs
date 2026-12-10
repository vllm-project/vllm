// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde::Serialize;
use tracing::Level;
use vllm_tracing::LogLevel;

use crate::config::ApiServerOptions;

impl ApiServerOptions {
    /// Log the parsed request at `VLLM_REQUEST_BODY_LOG_LEVEL`.
    pub(crate) fn log_request_body(&self, request_id: &str, request: &impl Serialize) {
        if !self.enable_log_requests {
            return;
        }

        macro_rules! log_at {
            ($level:expr) => {
                if tracing::event_enabled!($level)
                    && let Ok(json) = serde_json::to_string(request)
                {
                    let body = json_prefix(&json, self.log_outputs.max_log_len);
                    tracing::event!($level, request_id, body, "Request JSON body");
                }
            };
        }

        match self.request_body_log_level {
            Some(LogLevel::Critical | LogLevel::Error) => log_at!(Level::ERROR),
            Some(LogLevel::Warning) => log_at!(Level::WARN),
            Some(LogLevel::Info) => log_at!(Level::INFO),
            Some(LogLevel::Debug) => log_at!(Level::DEBUG),
            // Python logging suppresses events emitted at NOTSET (level 0).
            Some(LogLevel::Notset) | None => {}
        }
    }
}

fn json_prefix(json: &str, max_log_len: Option<usize>) -> &str {
    match max_log_len.and_then(|limit| json.char_indices().nth(limit)) {
        Some((end, _)) => &json[..end],
        None => json,
    }
}

#[cfg(test)]
mod tests {
    use serde::{Serialize, Serializer};

    use super::{ApiServerOptions, json_prefix};

    #[test]
    fn log_length_counts_unicode_characters() {
        let json = r#""中文""#;
        assert_eq!(json_prefix(json, Some(2)), "\"中");
        assert_eq!(json_prefix(json, Some(0)), "");
        assert_eq!(json_prefix(json, None), json);
    }

    #[test]
    fn request_body_is_not_serialized_when_body_log_is_disabled() {
        struct NeverSerialize;

        impl Serialize for NeverSerialize {
            fn serialize<S: Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
                panic!("disabled request body log must not serialize the request")
            }
        }

        let options = ApiServerOptions::default();
        let subscriber = tracing_subscriber::fmt().with_max_level(tracing::Level::INFO).finish();
        tracing::subscriber::with_default(subscriber, || {
            options.log_request_body("test", &NeverSerialize);
            ApiServerOptions {
                enable_log_requests: true,
                ..options
            }
            .log_request_body("test", &NeverSerialize);
        });
    }
}
