// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::borrow::Cow;
use std::sync::LazyLock;

use axum::extract::rejection::{BytesRejection, FailedToBufferBody, JsonRejection, QueryRejection};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use regex::Regex;
use thiserror_ext::{AsReport as _, Construct, Macro};
use vllm_engine_core_client::protocol::output::RequestError;

use crate::routes::openai::utils::types::{ErrorDetail, ErrorResponse};
use crate::utils::Json;
use crate::utils::json::path_segments;

/// Small OpenAI-style error family used by the minimal HTTP layer.
#[derive(Debug, Construct, Macro)]
pub enum ApiError {
    /// The request is syntactically valid OpenAI JSON but asks for unsupported
    /// behavior.
    InvalidRequest {
        message: String,
        param: Option<&'static str>,
    },
    /// The requested model name is neither a served base model nor a loaded
    /// LoRA adapter. `served_names` lists the base names, as Python does.
    ModelNotFound {
        model: String,
        served_names: Vec<String>,
    },
    /// A resource other than the model, such as a LoRA adapter, does not exist.
    NotFound { message: String },
    /// The request body could not be parsed as valid JSON; `param` names the
    /// offending field as `body.<path>` for schema/type mismatches.
    JsonParseError {
        message: String,
        param: Option<String>,
    },
    /// The query string could not be deserialized into the route's
    /// parameters; `param` names the offending field as `query.<name>`.
    InvalidQuery {
        message: String,
        param: Option<String>,
    },
    /// The requested operation conflicts with current server state.
    Conflict { message: String },
    /// The request body, encoded or decoded, exceeds the configured limit.
    PayloadTooLarge { message: String },
    /// The request is well-formed but names content that cannot be used,
    /// such as a media URL whose host cannot be reached.
    UnprocessableEntity {
        message: String,
        param: Option<&'static str>,
    },
    /// An unexpected internal failure happened before streaming started.
    ServerError { message: String },
    /// The engine rejected the request with a retryable error.
    ServiceUnavailable { message: String },
    /// An error Python raises as a FastAPI `HTTPException`, whose handler
    /// names the HTTP status as the error `type`.
    HttpException { status: StatusCode, message: String },
}

impl ApiError {
    /// Return the HTTP status code associated with this API error.
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::InvalidRequest { .. } => StatusCode::BAD_REQUEST,
            Self::ModelNotFound { .. } | Self::NotFound { .. } => StatusCode::NOT_FOUND,
            Self::Conflict { .. } => StatusCode::CONFLICT,
            Self::PayloadTooLarge { .. } => StatusCode::PAYLOAD_TOO_LARGE,
            Self::UnprocessableEntity { .. } => StatusCode::UNPROCESSABLE_ENTITY,
            Self::ServerError { .. } => StatusCode::INTERNAL_SERVER_ERROR,
            Self::JsonParseError { .. } | Self::InvalidQuery { .. } => StatusCode::BAD_REQUEST,
            Self::ServiceUnavailable { .. } => StatusCode::SERVICE_UNAVAILABLE,
            Self::HttpException { status, .. } => *status,
        }
    }

    /// Convert this error into the vLLM JSON error payload sent to clients:
    /// `type` names the error class as the Python frontend does, `code` is the
    /// HTTP status, and the message goes through [`sanitize_message`].
    pub fn to_error_response(&self) -> ErrorResponse {
        let mut response = self.to_unsanitized_error_response();
        response.error.message = sanitize_message(&response.error.message);
        response
    }

    /// [`Self::to_error_response`] without [`sanitize_message`], for server
    /// logs only.
    pub fn to_unsanitized_error_response(&self) -> ErrorResponse {
        let (error_type, message, param) = match self {
            Self::InvalidRequest { message, param } => (
                "BadRequestError",
                message.clone(),
                param.map(str::to_string),
            ),
            Self::ModelNotFound {
                model,
                served_names,
            } => (
                "NotFoundError",
                format!(
                    "The model `{}` does not exist. Valid aliases: {}.",
                    truncate_echoed_model(model),
                    served_names.join(", ")
                ),
                Some("model".to_string()),
            ),
            Self::NotFound { message } => ("NotFoundError", message.clone(), None),
            // Python reports a body or query that fails to parse into the
            // request model through FastAPI's validation handler, which names
            // the HTTP status instead of an error class.
            Self::JsonParseError { message, param } | Self::InvalidQuery { message, param } => {
                ("Bad Request", message.clone(), param.clone())
            }
            // Python has no error class for 409 or 413; like its
            // `HTTPException` handler, name the status.
            Self::Conflict { message } => ("Conflict", message.clone(), None),
            Self::PayloadTooLarge { message } => ("Payload Too Large", message.clone(), None),
            Self::UnprocessableEntity { message, param } => (
                "UnprocessableEntityError",
                message.clone(),
                param.map(str::to_string),
            ),
            Self::ServerError { message } => ("InternalServerError", message.clone(), None),
            Self::ServiceUnavailable { message } => {
                ("ServiceUnavailableError", message.clone(), None)
            }
            Self::HttpException { status, message } => (
                status.canonical_reason().unwrap_or("Unknown"),
                message.clone(),
                None,
            ),
        };

        ErrorResponse {
            error: ErrorDetail {
                message,
                error_type: error_type.to_string(),
                param,
                code: self.status_code().as_u16(),
            },
        }
    }
}

/// Strip memory addresses, traceback frames and file paths from an error
/// message sent to clients, with the patterns of Python's `sanitize_message`
/// in `vllm/entrypoints/serve/exception_handling/utils.py`.
///
/// Errors pass through every layer unredacted, the gRPC hop to a remote worker
/// included; this is the one place that decides what a client sees, for
/// local and remote errors alike.
pub fn sanitize_message(message: &str) -> String {
    static ADDRESS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r" at 0x[0-9a-fA-F]+>").unwrap());
    static TRACEBACK_FRAME: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"\n?\s*File "[^"]+", line \d+, in \S+(\n\s+.*)?"#).unwrap());
    static SYSTEM_PATH: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"/(?:home|usr|opt|var|tmp|root|lib|mnt|srv)(?:/[\w.\-]+)+").unwrap()
    });
    // Python makes the repeated group atomic to bound backtracking; this
    // engine runs in linear time, and the group matches the same text either
    // way, since a segment can only end where `/` or `.` follows.
    static FILE_PATH: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?:/[\w\-]+)+/[\w\-]+\.\w+").unwrap());

    let message = ADDRESS.replace_all(message, ">");
    let message = TRACEBACK_FRAME.replace_all(&message, "");
    let message = SYSTEM_PATH.replace_all(&message, "<path>");
    let message = FILE_PATH.replace_all(&message, "<path>");
    message.trim().to_string()
}

/// Bound the client-supplied model name echoed in an error message to 256
/// characters, like Python.
fn truncate_echoed_model(model: &str) -> Cow<'_, str> {
    const MAX_CHARS: usize = 256;
    match model.char_indices().nth(MAX_CHARS) {
        Some((end, _)) => Cow::Owned(format!("{}...", &model[..end])),
        None => Cow::Borrowed(model),
    }
}

impl From<JsonRejection> for ApiError {
    fn from(error: JsonRejection) -> Self {
        if exceeds_body_limit(&error) {
            return Self::payload_too_large(error.body_text());
        }
        // `crate::utils::Json` deserializes bodies itself, so this is a
        // missing JSON content type or a body that could not be buffered.
        Self::json_parse_error(error.body_text(), None)
    }
}

impl From<QueryRejection> for ApiError {
    fn from(error: QueryRejection) -> Self {
        // Axum deserializes through `serde_path_to_error`; name the failing
        // field like FastAPI's `loc`, and leave `param` unset without one.
        let param = serde_rejection_param::<serde::de::value::Error>("query", &error);
        Self::invalid_query(error.body_text(), param)
    }
}

/// Whether buffering the body hit the request body limit.
///
/// Axum classifies an overrun of the decoded body (`DefaultBodyLimit`) itself.
/// An overrun of the body on the wire (`request_body_layer`) reaches it through
/// the decoder as an unknown body error, with the `LengthLimitError` further
/// down the source chain.
fn exceeds_body_limit(error: &JsonRejection) -> bool {
    matches!(
        error,
        JsonRejection::BytesRejection(BytesRejection::FailedToBufferBody(
            FailedToBufferBody::LengthLimitError(_)
        ))
    ) || std::iter::successors(Some(error as &dyn std::error::Error), |error| {
        error.source()
    })
    .any(|error| error.is::<http_body_util::LengthLimitError>())
}

/// Extract a FastAPI-style `<prefix>.<path>` parameter name from an Axum
/// rejection wrapping `serde_path_to_error::Error<E>`.
fn serde_rejection_param<E: std::error::Error + 'static>(
    prefix: &str,
    error: &(dyn std::error::Error + 'static),
) -> Option<String> {
    let path = std::iter::successors(Some(error), |error| error.source())
        .find_map(|error| error.downcast_ref::<serde_path_to_error::Error<E>>())?
        .path();
    let out: String = path_segments(path).map(|segment| format!(".{segment}")).collect();
    (!out.is_empty()).then(|| format!("{prefix}{out}"))
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut response = (self.status_code(), Json(self.to_error_response())).into_response();
        // For `--log-error-stack`, which logs the message unsanitized.
        response.extensions_mut().insert(self.to_unsanitized_error_response());
        response
    }
}

/// Classify a text-pipeline request failure, wherever it surfaces: while
/// preparing or submitting the request, or from its output stream. Request
/// validation failures are the client's fault and map to HTTP 400, mirroring
/// the Python frontend. A request that cannot be taken now, such as one over a
/// queue limit or one whose remote worker went away, maps to a retryable 503.
/// Everything else stays an internal 500.
pub fn text_request_error(context: &'static str, error: vllm_text::Error) -> ApiError {
    classified_error(context, error.kind(), &error)
}

/// Like [`text_request_error`], for the chat pipeline, which wraps the text
/// errors.
pub fn chat_request_error(context: &'static str, error: vllm_chat::Error) -> ApiError {
    classified_error(context, error.kind(), &error)
}

fn classified_error(
    context: &'static str,
    kind: vllm_text::ErrorKind,
    error: &impl std::error::Error,
) -> ApiError {
    match kind {
        vllm_text::ErrorKind::InvalidRequest { param } => {
            invalid_request!(param = param, "{}", error.as_report())
        }
        vllm_text::ErrorKind::Unprocessable => {
            ApiError::unprocessable_entity(error.to_report_string(), None)
        }
        vllm_text::ErrorKind::Unavailable => ApiError::ServiceUnavailable {
            message: error.to_report_string(),
        },
        vllm_text::ErrorKind::Internal => {
            server_error!("{}: {}", context, error.to_report_string())
        }
    }
}

/// Classify an engine-reported request failure: a validation error (e.g. a
/// constraint the structured-output backend cannot compile) maps to HTTP 400,
/// a retryable error (e.g. a paused engine's rejection) to 503, anything else
/// to a 500.
pub fn engine_error(error: Option<&RequestError>) -> ApiError {
    match error {
        Some(error) if error.is_validation_error() => invalid_request!("{}", error.message),
        Some(error) if error.retryable => ApiError::ServiceUnavailable {
            message: error.message.clone(),
        },
        _ => server_error!("Internal server error"),
    }
}

#[cfg(test)]
mod tests {
    use expect_test::expect;
    use itertools::Itertools as _;

    use super::*;

    /// The echoed model name is cut to 256 characters plus `...`, like
    /// Python; a name of exactly 256 characters is kept whole.
    #[test]
    fn model_not_found_bounds_echoed_model_name() {
        let message = |model: String| {
            ApiError::model_not_found(model, vec!["base".to_string()])
                .to_error_response()
                .error
                .message
        };
        let kept = "é".repeat(256);
        assert_eq!(
            message(kept.clone()),
            format!("The model `{kept}` does not exist. Valid aliases: base.")
        );
        assert_eq!(
            message(format!("{kept}x")),
            format!("The model `{kept}...` does not exist. Valid aliases: base.")
        );
    }

    /// The cases of Python's `test_error_sanitization.py`, plus error chains
    /// as this server writes them; the results match Python's.
    #[test]
    fn sanitize_message_strips_addresses_tracebacks_and_paths() {
        let messages = [
            "cannot identify image file <_io.BytesIO object at 0x7a95e299e750>",
            "<PIL.PngImagePlugin.PngImageFile image mode=RGB size=8x8 at 0x7f3c1a2b4d90>",
            "Error processing <_io.BytesIO object at 0xdeadbeef>: invalid header",
            "<obj at 0xaaa> and <obj at 0xbbb>",
            "1 validation error:\n  {'type': 'list_type', 'loc': ('body', 'messages')}\n\n  File \
             \"/usr/local/lib/python3.12/dist-packages/vllm/entrypoints/serve/utils/api_utils.py\", \
             line 40, in create_chat_completion\n    POST /v1/chat/completions",
            "Error in /home/user/project/vllm/server.py",
            "Error in /app/server.py",
            "Error in /workspace/server.py",
            "<Request at 0x7f123> failed at /usr/local/lib/python3.12/dist-packages/vllm/server.py",
            "failed to open /mnt/models/llama: No such file or directory (os error 2)",
            "POST /v1/chat/completions failed",
            "Invalid value for field 'body.messages'",
            "No adapter found for /not/an/adapter",
            "chat stream failed: remote error: Internal: engine failed during generation",
        ];
        let rendered = messages
            .iter()
            .map(|message| format!("{message:?}\n  => {:?}", sanitize_message(message)))
            .join("\n");
        expect![[r#"
            "cannot identify image file <_io.BytesIO object at 0x7a95e299e750>"
              => "cannot identify image file <_io.BytesIO object>"
            "<PIL.PngImagePlugin.PngImageFile image mode=RGB size=8x8 at 0x7f3c1a2b4d90>"
              => "<PIL.PngImagePlugin.PngImageFile image mode=RGB size=8x8>"
            "Error processing <_io.BytesIO object at 0xdeadbeef>: invalid header"
              => "Error processing <_io.BytesIO object>: invalid header"
            "<obj at 0xaaa> and <obj at 0xbbb>"
              => "<obj> and <obj>"
            "1 validation error:\n  {'type': 'list_type', 'loc': ('body', 'messages')}\n\n  File \"/usr/local/lib/python3.12/dist-packages/vllm/entrypoints/serve/utils/api_utils.py\", line 40, in create_chat_completion\n    POST /v1/chat/completions"
              => "1 validation error:\n  {'type': 'list_type', 'loc': ('body', 'messages')}"
            "Error in /home/user/project/vllm/server.py"
              => "Error in <path>"
            "Error in /app/server.py"
              => "Error in <path>"
            "Error in /workspace/server.py"
              => "Error in <path>"
            "<Request at 0x7f123> failed at /usr/local/lib/python3.12/dist-packages/vllm/server.py"
              => "<Request> failed at <path>"
            "failed to open /mnt/models/llama: No such file or directory (os error 2)"
              => "failed to open <path>: No such file or directory (os error 2)"
            "POST /v1/chat/completions failed"
              => "POST /v1/chat/completions failed"
            "Invalid value for field 'body.messages'"
              => "Invalid value for field 'body.messages'"
            "No adapter found for /not/an/adapter"
              => "No adapter found for /not/an/adapter"
            "chat stream failed: remote error: Internal: engine failed during generation"
              => "chat stream failed: remote error: Internal: engine failed during generation""#]]
        .assert_eq(&rendered);
    }

    /// Python bounds its backtracking on slash-separated input with no file
    /// extension (GHSA-f2g9-pmwr-xwc7); here the input passes through whole.
    #[test]
    fn sanitize_message_keeps_long_slash_runs() {
        let message = "/a".repeat(50_000);
        assert_eq!(sanitize_message(&message), message);
    }

    /// Clients get the sanitized message; `--log-error-stack` reads the
    /// unsanitized one from the response extensions.
    #[tokio::test]
    async fn error_response_sanitizes_body_but_not_logged_message() {
        let response =
            server_error!("failed to load /mnt/models/llama/config.json: <obj at 0xdead>")
                .into_response();
        let logged = response.extensions().get::<ErrorResponse>().unwrap().error.message.clone();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let sent: ErrorResponse = serde_json::from_slice(&body).unwrap();
        assert_eq!(sent.error.message, "failed to load <path>: <obj>");
        assert_eq!(
            logged,
            "failed to load /mnt/models/llama/config.json: <obj at 0xdead>"
        );
    }

    /// Each error class serializes like Python's `ErrorInfo`: the class name
    /// in `type` and the HTTP status as an integer `code`.
    #[test]
    fn error_response_names_error_class_and_status_code() {
        let errors = [
            ApiError::invalid_request("top_p must be in (0, 1].", Some("top_p")),
            ApiError::model_not_found("missing", vec!["base".to_string(), "alias".to_string()]),
            ApiError::not_found("No adapter found for /not/an/adapter"),
            ApiError::json_parse_error("expected value at line 1 column 1", None),
            ApiError::conflict("A profiling session is already active."),
            ApiError::payload_too_large("Failed to buffer the request body: length limit exceeded"),
            ApiError::unprocessable_entity("media fetch failed", None),
            ApiError::server_error("Internal server error"),
            ApiError::service_unavailable("Generation is paused."),
        ];
        let rendered = errors
            .iter()
            .map(|error| serde_json::to_string(&error.to_error_response()).unwrap())
            .join("\n");
        expect![[r#"
            {"error":{"message":"top_p must be in (0, 1].","type":"BadRequestError","param":"top_p","code":400}}
            {"error":{"message":"The model `missing` does not exist. Valid aliases: base, alias.","type":"NotFoundError","param":"model","code":404}}
            {"error":{"message":"No adapter found for /not/an/adapter","type":"NotFoundError","param":null,"code":404}}
            {"error":{"message":"expected value at line 1 column 1","type":"Bad Request","param":null,"code":400}}
            {"error":{"message":"A profiling session is already active.","type":"Conflict","param":null,"code":409}}
            {"error":{"message":"Failed to buffer the request body: length limit exceeded","type":"Payload Too Large","param":null,"code":413}}
            {"error":{"message":"media fetch failed","type":"UnprocessableEntityError","param":null,"code":422}}
            {"error":{"message":"Internal server error","type":"InternalServerError","param":null,"code":500}}
            {"error":{"message":"Generation is paused.","type":"ServiceUnavailableError","param":null,"code":503}}"#]].assert_eq(&rendered);
    }

    /// Reported like Python's renderer length check, whose message clients
    /// match to detect context-window overflows.
    #[test]
    fn prompt_too_long_maps_to_invalid_request() {
        let errors = [
            vllm_text::Error::PromptTooLong {
                max_model_len: 8192,
                prompt_len: 9000,
            },
            vllm_text::Error::PromptFillsContext {
                max_model_len: 8192,
            },
        ];
        let response = errors
            .into_iter()
            .map(|error| {
                let api_error = text_request_error("failed to submit completion request", error);
                assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
                serde_json::to_string(&api_error.to_error_response()).unwrap()
            })
            .join("\n");
        expect![[r#"
            {"error":{"message":"This model's maximum context length is 8192 tokens. However, your prompt contains 9000 input tokens, which exceeds this limit even without any output tokens. Please reduce the length of the input prompt.","type":"BadRequestError","param":"input_tokens","code":400}}
            {"error":{"message":"This model's maximum context length is 8192 tokens. However, your prompt fills it with 8192 input tokens, leaving no room for output tokens. Please reduce the length of the input prompt.","type":"BadRequestError","param":"input_tokens","code":400}}"#]].assert_eq(&response);
    }

    #[test]
    fn invalid_thinking_token_budget_maps_to_invalid_request() {
        let api_error = text_request_error(
            "failed to submit completion request",
            vllm_text::Error::InvalidThinkingTokenBudget,
        );
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        let response = api_error.to_error_response();
        assert_eq!(response.error.error_type, "BadRequestError");
        assert_eq!(
            response.error.param.as_deref(),
            Some("thinking_token_budget")
        );
        assert!(response.error.message.contains("thinking_token_budget"));
    }

    #[test]
    fn min_tokens_above_max_tokens_maps_to_invalid_request() {
        let api_error = text_request_error(
            "failed to submit completion request",
            vllm_text::Error::MinTokensExceedsMaxTokens {
                min_tokens: 5,
                max_tokens: 4,
            },
        );
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        let response = api_error.to_error_response();
        assert_eq!(response.error.error_type, "BadRequestError");
        assert_eq!(response.error.param, None);
        assert!(response.error.message.contains("min_tokens=5"));
        assert!(response.error.message.contains("max_tokens=4"));
    }

    #[test]
    fn sampling_params_validation_maps_to_invalid_request() {
        let api_error = text_request_error(
            "failed to submit completion request",
            vllm_text::Error::SamplingParams(vllm_text::SamplingParamsError::OutOfRange {
                parameter: "top_p",
                value: 0.0,
                expected: "(0, 1]",
            }),
        );
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        let response = api_error.to_error_response();
        assert_eq!(response.error.error_type, "BadRequestError");
        assert_eq!(response.error.param.as_deref(), Some("top_p"));
        assert!(response.error.message.contains("top_p"));
    }

    #[test]
    fn chat_wrapped_prompt_too_long_maps_to_invalid_request() {
        let error = vllm_chat::Error::Text(vllm_text::Error::PromptTooLong {
            max_model_len: 8192,
            prompt_len: 9000,
        });
        let api_error = chat_request_error("failed to submit chat request", error);
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        assert_eq!(
            api_error.to_error_response().error.param.as_deref(),
            Some("input_tokens")
        );
    }

    #[test]
    fn invalid_reasoning_parameters_map_to_invalid_request() {
        for error in [
            vllm_chat::Error::InvalidReasoningEffort(
                "DeepSeek V4.1 reasoning_effort must be within [1, 100]".to_string(),
            ),
            vllm_chat::Error::InvalidReasoningControl {
                message: "template kwarg `thinking` must be a boolean".to_string(),
            },
        ] {
            let api_error = chat_request_error("failed to submit chat request", error);
            assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
            assert_eq!(
                api_error.to_error_response().error.error_type,
                "BadRequestError"
            );
        }
    }

    #[test]
    fn chat_template_throw_maps_to_invalid_request() {
        let error = vllm_chat::Error::ChatTemplateRender {
            message: "Unexpected reasoning effort high.".to_string(),
        };
        let api_error = chat_request_error("failed to submit chat request", error);
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        let response = api_error.to_error_response();
        assert_eq!(response.error.error_type, "BadRequestError");
        assert_eq!(response.error.message, "Unexpected reasoning effort high.");
        assert_eq!(response.error.param, None);
    }

    #[test]
    fn untrusted_request_chat_template_maps_to_invalid_request() {
        let api_error = chat_request_error(
            "tokenize failed",
            vllm_chat::Error::UntrustedRequestChatTemplate,
        );
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        let response = api_error.to_error_response();
        assert_eq!(response.error.param.as_deref(), Some("chat_template"));
        assert_eq!(
            response.error.message,
            "Chat template is passed with request, but --trust-request-chat-template is not set. \
             Refused request with untrusted chat template."
        );
    }

    /// A media URL that cannot be fetched is 422, as in Python; media the
    /// request got wrong stays 400 and a failure on this side stays 500.
    #[test]
    fn media_fetch_failure_maps_to_unprocessable_entity() {
        use std::time::Duration;

        use llm_multimodal::{MediaConnectorError, MultiModalError};

        let errors = [
            MediaConnectorError::UnresolvableHost {
                host: "unreachable.invalid".to_string(),
                source: std::io::Error::other("no such host"),
            },
            MediaConnectorError::Timeout {
                url: "https://example.com/a.png".to_string(),
                budget: Duration::from_secs(5),
            },
            MediaConnectorError::InvalidUrl("relative URL without a base".to_string()),
            MediaConnectorError::DataUrl("missing comma".to_string()),
            MediaConnectorError::DecodeIo(std::io::Error::other("broken pipe")),
        ];
        let rendered = errors
            .into_iter()
            .map(|error| {
                let error = vllm_chat::Error::from(MultiModalError::Media(error));
                let api_error = chat_request_error("failed to submit chat request", error);
                serde_json::to_string(&api_error.to_error_response()).unwrap()
            })
            .join("\n");
        expect![[r#"
            {"error":{"message":"media host 'unreachable.invalid' could not be resolved: no such host","type":"UnprocessableEntityError","param":null,"code":422}}
            {"error":{"message":"media fetch of https://example.com/a.png timed out after 5s","type":"UnprocessableEntityError","param":null,"code":422}}
            {"error":{"message":"invalid media URL: relative URL without a base","type":"UnprocessableEntityError","param":null,"code":422}}
            {"error":{"message":"data URL parse error: missing comma","type":"BadRequestError","param":null,"code":400}}
            {"error":{"message":"failed to submit chat request: I/O error while decoding media: broken pipe","type":"InternalServerError","param":null,"code":500}}"#]].assert_eq(&rendered);
    }

    #[test]
    fn chat_template_failure_stays_internal() {
        let error = vllm_chat::Error::ChatTemplate("render task join error".to_string());
        let api_error = chat_request_error("failed to submit chat request", error);
        assert_eq!(api_error.status_code(), StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[test]
    fn llm_wrapped_empty_prompt_maps_to_invalid_request() {
        let error = vllm_text::Error::Llm(vllm_llm::Error::EmptyPromptTokenIds {
            request_id: "req-1".to_string(),
        });
        let api_error = text_request_error("failed to submit completion request", error);
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
    }

    #[test]
    fn logprobs_validation_maps_to_invalid_request() {
        let error = vllm_text::Error::Logprobs(vllm_text::LogprobsError::TooManyCount {
            parameter: "logprobs",
            requested: 1000,
            max_allowed: 20,
        });
        let api_error = text_request_error("failed to submit completion request", error);
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        let response = api_error.to_error_response();
        assert_eq!(response.error.error_type, "BadRequestError");
        assert_eq!(response.error.param.as_deref(), Some("logprobs"));
        assert!(response.error.message.contains("logprobs"));
    }

    #[test]
    fn chat_wrapped_logprobs_validation_maps_to_invalid_request() {
        let error = vllm_chat::Error::Text(vllm_text::Error::Logprobs(
            vllm_text::LogprobsError::TooManyCount {
                parameter: "prompt_logprobs",
                requested: 1000,
                max_allowed: 20,
            },
        ));
        let api_error = chat_request_error("failed to submit chat request", error);
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        assert_eq!(
            api_error.to_error_response().error.param.as_deref(),
            Some("prompt_logprobs")
        );
    }

    #[test]
    fn out_of_vocab_validation_maps_to_invalid_request() {
        let error = vllm_text::Error::TokenIds(vllm_text::TokenIdsError::OutOfVocab {
            parameter: "logprob_token_ids",
            token_ids: vec![1000],
            vocab_size: 1000,
        });
        let api_error = text_request_error("failed to submit completion request", error);
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        assert_eq!(
            api_error.to_error_response().error.param.as_deref(),
            Some("logprob_token_ids")
        );
    }

    #[test]
    fn empty_allowed_token_ids_maps_to_invalid_request() {
        let error = vllm_text::Error::TokenIds(vllm_text::TokenIdsError::EmptyAllowedTokenIds);
        let api_error = text_request_error("failed to submit completion request", error);
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        let response = api_error.to_error_response();
        assert_eq!(response.error.error_type, "BadRequestError");
        assert_eq!(response.error.param.as_deref(), Some("allowed_token_ids"));
        assert!(response.error.message.contains("allowed_token_ids"));
    }

    #[test]
    fn truncate_exceeds_max_model_len_maps_to_invalid_request() {
        let error = vllm_text::Error::TruncatePromptTokensExceedsMaxModelLen {
            value: 8000,
            max_model_len: 4000,
        };
        let api_error = text_request_error("failed to submit completion request", error);
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        let response = api_error.to_error_response();
        assert_eq!(response.error.error_type, "BadRequestError");
        assert_eq!(
            response.error.param.as_deref(),
            Some("truncate_prompt_tokens")
        );
        assert!(response.error.message.contains("truncate_prompt_tokens=8000"));
        assert!(response.error.message.contains("max_model_len = 4000"));
    }

    #[test]
    fn invalid_truncate_prompt_tokens_maps_to_invalid_request() {
        let error = vllm_text::Error::InvalidTruncatePromptTokens { value: -2 };
        let api_error = text_request_error("failed to submit completion request", error);
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        let response = api_error.to_error_response();
        assert_eq!(response.error.error_type, "BadRequestError");
        assert_eq!(
            response.error.param.as_deref(),
            Some("truncate_prompt_tokens")
        );
        assert!(response.error.message.contains("-2"));
        assert!(response.error.message.contains("must be >= -1"));
    }

    /// A request over a queue limit is retryable, with Python's message.
    #[test]
    fn queue_limit_errors_map_to_service_unavailable() {
        let errors = [
            text_request_error(
                "failed to submit completion request",
                vllm_text::Error::Llm(vllm_llm::Error::QueueFull),
            ),
            chat_request_error(
                "failed to submit chat request",
                vllm_chat::Error::Text(vllm_text::Error::Llm(vllm_llm::Error::PrefillBacklogFull)),
            ),
        ];
        let rendered = errors
            .iter()
            .map(|error| serde_json::to_string(&error.to_error_response()).unwrap())
            .join("\n");
        expect![[r#"
            {"error":{"message":"The engine is currently busy and cannot accept new requests. Please try again later or on a different instance.","type":"ServiceUnavailableError","param":null,"code":503}}
            {"error":{"message":"The engine has reached its prefill token backlog limit. Please try again later or on a different instance.","type":"ServiceUnavailableError","param":null,"code":503}}"#]].assert_eq(&rendered);
    }

    #[test]
    fn other_request_errors_stay_internal() {
        let error = vllm_text::Error::Tokenizer("backend exploded".to_string());
        let api_error = text_request_error("failed to submit completion request", error);
        assert_eq!(api_error.status_code(), StatusCode::INTERNAL_SERVER_ERROR);
        let response = api_error.to_error_response();
        assert!(response.error.message.starts_with("failed to submit completion request:"));
    }
}
