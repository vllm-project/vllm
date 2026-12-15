// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::convert::Infallible;
use std::fmt::{Debug, Display};
use std::str::FromStr;
use std::sync::Once;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use asynk_strim_attr::{TryYielder, try_stream};
use axum::BoxError;
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderValue};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::{Stream, StreamExt as _, pin_mut};
use itertools::Itertools as _;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use thiserror_ext::AsReport;
use tracing::{debug, trace, warn};
use uuid::Uuid;
use vllm_chat::{ChatContent, ChatContentPart};

use crate::error::{ApiError, bail_invalid_request};

mod instrument;
pub(crate) mod json;
mod npy;
pub(crate) use instrument::InstrumentStreamExt;
pub(crate) use json::Json;
pub(crate) use npy::npy_base64;

/// The header line Claude Code puts at the start of system text.
const BILLING_HEADER: &str = "x-anthropic-billing-header:";

/// Drop the billing header line from the start of system text, and return
/// whether any text remains.
///
/// Its `cch` value changes on every request, so a prompt that keeps it misses
/// the prefix cache from the header on.
pub(crate) fn strip_billing_header_line(text: &mut String) -> bool {
    if text.starts_with(BILLING_HEADER) {
        if let Some(header_line_end) = text.find('\n') {
            text.replace_range(..=header_line_end, "");
        } else {
            text.clear();
        }
    }
    !text.is_empty()
}

/// Drop the billing header line from each text part of a system message.
/// Gateways that translate Anthropic requests to OpenAI routes keep the header
/// that `/v1/messages` strips.
///
/// Like Python, a part or string that held only the header leaves no part
/// behind, while other empty parts stay: templates may render each part.
pub(crate) fn strip_system_billing_headers(content: &mut ChatContent) {
    match content {
        ChatContent::Text(text) => {
            if !text.is_empty() && !strip_billing_header_line(text) {
                *content = ChatContent::Parts(Vec::new());
            }
        }
        ChatContent::Parts(parts) => parts.retain_mut(|part| match part {
            ChatContentPart::Text { text } => text.is_empty() || strip_billing_header_line(text),
            _ => true,
        }),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResolvedRequestContext {
    pub request_id: String,
    pub data_parallel_rank: Option<u32>,
    pub priority: Option<i32>,
    pub session_id: Option<String>,
}

/// Return the current Unix timestamp in seconds for OpenAI response objects.
pub fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default()
}

/// Build a streaming SSE response, optionally sending keep-alive comments
/// while the stream is idle.
///
/// With `keep_alive_interval` set, a `: keep-alive` comment is sent whenever no
/// event has been produced for that long (queued, prefill, between tokens, or
/// while a parser buffers a long tool call). SSE parsers ignore comments, but
/// they still count as bytes for read timeouts in reverse proxies and clients.
pub fn sse_response<S, E>(stream: S, keep_alive_interval: Option<Duration>) -> Response
where
    S: Stream<Item = Result<Event, E>> + Send + 'static,
    E: Into<BoxError>,
{
    let sse = Sse::new(stream);
    let mut response = match keep_alive_interval {
        Some(interval) => sse
            .keep_alive(KeepAlive::new().interval(interval).text("keep-alive"))
            .into_response(),
        None => sse.into_response(),
    };
    // axum sends a bare `text/event-stream`. Name the charset like Python
    // (Starlette appends it to every `text/*` type), since clients such as
    // `requests` otherwise decode a `text/*` body as ISO-8859-1.
    response.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    response
}

#[easy_ext::ext(EventExt)]
impl Event {
    /// Set the event's data field to `payload` serialized as compact JSON.
    ///
    /// Writes the same bytes as [`Event::json_data`], which is about 2.5x slower
    /// because it runs axum's newline scan on each of serde_json's small writes.
    pub fn json(self, payload: &impl Serialize) -> Event {
        self.data(serde_json::to_string(payload).expect("SSE payload must serialize to JSON"))
    }
}

/// Convert one chunk stream into OpenAI-style SSE events.
///
/// OpenAI-style streaming errors are encoded as ordinary `data: {"error": ...}`
/// events followed by `data: [DONE]`, so the transport stream itself stays
/// infallible even when generation fails after the HTTP response has started.
#[try_stream]
pub async fn openai_sse_stream<T: Serialize + Debug>(
    stream: impl Stream<Item = Result<T, ApiError>>,
    mut y: TryYielder<Event, Infallible>,
) -> Result<(), Infallible> {
    pin_mut!(stream);

    while let Some(next) = stream.next().await {
        match next {
            Ok(chunk) => {
                trace!(?chunk, "emitting chunk");
                y.yield_ok(Event::default().json(&chunk)).await;
            }
            Err(error) => {
                let response = error.to_error_response();
                trace!(?response, "emitting error");
                y.yield_ok(Event::default().json(&response)).await;
                break;
            }
        }
    }

    trace!("emitting done");
    y.yield_ok(Event::default().data("[DONE]")).await;
    Ok(())
}

/// Construct an API error for a failed utility call to the engine core.
pub fn utility_call_error(method: &str, error: impl AsReport) -> ApiError {
    ApiError::server_error(format!("failed to call {method}: {}", error.as_report()))
}

/// Deserialize a boolean query parameter with the spellings FastAPI accepts.
///
/// Query values are text, and serde's `bool` only takes lowercase `true` and
/// `false`, while clients of the Python server also send others: `requests`
/// encodes Python's `True` as `True`.
pub(crate) fn deserialize_query_bool<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    match value.to_ascii_lowercase().as_str() {
        "true" | "t" | "yes" | "y" | "on" | "1" => Ok(true),
        "false" | "f" | "no" | "n" | "off" | "0" => Ok(false),
        _ => Err(D::Error::custom(format!("invalid boolean value `{value}`"))),
    }
}

/// Merge `kv_transfer_params` into the `vllm_xargs` map, mirroring the Python
/// vLLM behavior where `kv_transfer_params` is injected into `extra_args` for
/// engine-core consumption.
pub fn merge_kv_transfer_params(
    mut xargs: Option<HashMap<String, Value>>,
    kv_transfer_params: Option<&HashMap<String, Value>>,
) -> Option<HashMap<String, Value>> {
    if let Some(kv_params) = kv_transfer_params {
        let map = xargs.get_or_insert_with(HashMap::new);
        map.insert(
            "kv_transfer_params".to_string(),
            // This is safe because we know that `kv_params` is already valid JSON.
            serde_json::to_value(kv_params).unwrap(),
        );
    }
    xargs
}

/// Remove the pre-rendered prompt that a prefill stage forwarded in
/// `kv_transfer_params`, so neither `prompt_token_ids` nor `prompt_features`
/// reaches the engine. Returns the forwarded ids, unvalidated.
pub(crate) fn take_kv_prompt_token_ids(
    kv_transfer_params: Option<&mut HashMap<String, Value>>,
) -> Option<Value> {
    let params = kv_transfer_params?;
    let token_ids = params.remove("prompt_token_ids");
    // Forwarded features only have meaning together with the ids.
    params.remove("prompt_features");
    token_ids.filter(|token_ids| !token_ids.is_null())
}

/// Why a request renders `messages` even when prompt token ids were forwarded.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RenderMessagesReason {
    /// `echo` returns the rendered prompt.
    Echo,
    /// `return_prompt_text` returns the rendered prompt.
    ReturnPromptText,
    /// The messages carry media that the model has to see.
    Media,
}

impl RenderMessagesReason {
    fn describe(self) -> &'static str {
        match self {
            Self::Echo => "echo is set, so messages are rendered instead.",
            Self::ReturnPromptText => {
                "return_prompt_text is set, so messages are rendered instead."
            }
            Self::Media => "messages have non-text content and are rendered instead.",
        }
    }
}

static FORWARDED_PROMPT_TOKEN_IDS_IGNORED_ONCE: Once = Once::new();

/// Decide whether to submit the prompt token ids taken by
/// [`take_kv_prompt_token_ids`] in place of rendering `messages`, like
/// Python's `_reused_prompt_token_ids`.
///
/// Returns `None` when `messages` must be rendered instead: a request with a
/// `render_reason`, or a server that does not trust forwarded ids.
pub(crate) fn resolve_forwarded_prompt_token_ids(
    token_ids: Option<Value>,
    trusted: bool,
    render_reason: Option<RenderMessagesReason>,
) -> Result<Option<Vec<u32>>, ApiError> {
    let Some(token_ids) = token_ids else {
        return Ok(None);
    };
    if let Some(reason) = render_reason {
        debug!(
            "Ignoring kv_transfer_params['prompt_token_ids']: {}",
            reason.describe()
        );
        return Ok(None);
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
        return Ok(None);
    }
    let invalid = || {
        ApiError::invalid_request(
            "`kv_transfer_params['prompt_token_ids']` must be a non-empty list of \
             non-negative integers.",
            Some("kv_transfer_params.prompt_token_ids"),
        )
    };
    let token_ids = token_ids.as_array().filter(|ids| !ids.is_empty()).ok_or_else(invalid)?;
    let token_ids = token_ids
        .iter()
        .map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok()).ok_or_else(invalid))
        .try_collect()?;
    Ok(Some(token_ids))
}

/// Merge `ec_transfer_params` into the `vllm_xargs` map, mirroring the Python
/// vLLM behavior where `ec_transfer_params` is injected into `extra_args` for
/// engine-core consumption.
pub fn merge_ec_transfer_params(
    mut xargs: Option<HashMap<String, Value>>,
    ec_transfer_params: Option<&HashMap<String, Value>>,
) -> Option<HashMap<String, Value>> {
    if let Some(ec_params) = ec_transfer_params {
        let map = xargs.get_or_insert_with(HashMap::new);
        map.insert(
            "ec_transfer_params".to_string(),
            // This is safe because we know that `ec_params` is already valid JSON.
            serde_json::to_value(ec_params).unwrap(),
        );
    }
    xargs
}

pub fn resolve_session_id(
    ctx: &ResolvedRequestContext,
    request_session_id: Option<&str>,
    xargs: Option<&HashMap<String, Value>>,
) -> Option<String> {
    request_session_id
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .or_else(|| ctx.session_id.clone())
        .or_else(|| {
            xargs
                .and_then(|map| map.get("session_id"))
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        })
}

/// Convert OpenAI-style `logit_bias` with string token-ID keys into the
/// internal `HashMap<u32, f32>` representation, validating that every key
/// parses as a `u32`. All invalid keys are reported in one error, like Python.
pub fn convert_logit_bias(
    logit_bias: Option<HashMap<String, f32>>,
) -> Result<Option<HashMap<u32, f32>>, ApiError> {
    let Some(logit_bias) = logit_bias else {
        return Ok(None);
    };

    let mut converted = HashMap::with_capacity(logit_bias.len());
    let mut invalid_keys = Vec::new();
    for (key, value) in logit_bias {
        match key.parse() {
            Ok(token_id) => {
                converted.insert(token_id, value);
            }
            Err(_) => invalid_keys.push(key),
        }
    }
    if !invalid_keys.is_empty() {
        // The JSON object's order is lost in the map, so sort for a stable
        // message.
        invalid_keys.sort_unstable();
        bail_invalid_request!(
            param = "logit_bias",
            "logit_bias contains key(s) that are not valid token IDs: {invalid_keys:?}. \
             Token IDs must be non-negative integers."
        );
    }
    Ok(Some(converted))
}

/// Extract common request metadata from HTTP headers: the external request ID
/// (see [`resolve_request_id`]), session ID, priority, and the optional
/// data-parallel rank used for engine routing.
pub fn resolve_request_context(
    headers: &HeaderMap,
    prefix: &str,
    request_id: Option<&str>,
) -> Result<ResolvedRequestContext, ApiError> {
    Ok(ResolvedRequestContext {
        request_id: resolve_request_id(headers, prefix, request_id)?,
        data_parallel_rank: header_value(headers, "X-data-parallel-rank")?,
        priority: header_value(headers, "X-Vllm-Priority")?,
        session_id: header_value(headers, "X-Session-ID")?,
    })
}

/// Read one request header as `T`: `None` when it is absent or empty, a 400
/// when it is present but not visible ASCII or does not parse, so a malformed
/// value is never silently dropped.
pub(crate) fn header_value<T>(headers: &HeaderMap, name: &str) -> Result<Option<T>, ApiError>
where
    T: FromStr,
    T::Err: Display,
{
    let Some(value) = headers.get(name) else {
        return Ok(None);
    };
    let Ok(value) = value.to_str() else {
        bail_invalid_request!("Invalid {name} header: not a visible ASCII string.");
    };
    let value = value.trim();
    if value.is_empty() {
        return Ok(None);
    }
    match value.parse() {
        Ok(value) => Ok(Some(value)),
        Err(error) => bail_invalid_request!("Invalid {name} header {value:?}: {error}."),
    }
}

/// Resolve the external request ID: the route's `prefix` (such as `chatcmpl-`)
/// followed by the `X-Request-Id` header, the body `request_id`, or a random ID,
/// as Python's routes prefix `_base_request_id`.
pub fn resolve_request_id(
    headers: &HeaderMap,
    prefix: &str,
    request_id: Option<&str>,
) -> Result<String, ApiError> {
    let request_id_header: Option<String> = header_value(headers, "X-Request-Id")?;
    Ok(match request_id_header.as_deref().or(request_id) {
        Some(base) => format!("{prefix}{base}"),
        None => {
            let mut base = Uuid::new_v4().simple().to_string();
            base.truncate(8);
            format!("{prefix}{base}")
        }
    })
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use axum::extract::Query;
    use axum::http::{HeaderName, HeaderValue, Uri};
    use futures::{StreamExt as _, stream};
    use tokio::time::{Instant, sleep};

    use super::*;

    /// The cases of Python's `test_chat_billing_header.py`, plus the part
    /// counts the template sees.
    #[test]
    fn strip_system_billing_headers_drops_only_header_lines() {
        let header = "x-anthropic-billing-header: cc_version=2.1.220.300; cch=7adab;";
        let strip = |mut content: ChatContent| {
            strip_system_billing_headers(&mut content);
            content
        };
        let text = |text: &str| ChatContentPart::Text {
            text: text.to_owned(),
        };

        assert_eq!(
            strip(ChatContent::Text(format!("{header}\nYou are an agent."))),
            ChatContent::Text("You are an agent.".to_owned())
        );
        assert_eq!(
            strip(ChatContent::Parts(vec![
                text(header),
                text("You are an agent.")
            ])),
            ChatContent::Parts(vec![text("You are an agent.")])
        );
        // A header-only string leaves no part, the same as a header-only part.
        assert_eq!(
            strip(ChatContent::Text(header.to_owned())),
            ChatContent::Parts(vec![])
        );
        // Empty parts without the header stay.
        let parts = ChatContent::Parts(vec![text(""), text("body")]);
        assert_eq!(strip(parts.clone()), parts);
        for unchanged in [
            "You are an agent.".to_owned(),
            format!("Quote: {header}"),
            "x-anthropic-billing-header-example stays literal".to_owned(),
        ] {
            assert_eq!(
                strip(ChatContent::Text(unchanged.clone())),
                ChatContent::Text(unchanged)
            );
        }
    }

    /// The spellings FastAPI (pydantic) accepts for a `bool` query parameter,
    /// probed against a live FastAPI app. Everything else is rejected there too.
    #[test]
    fn query_bool_matches_fastapi_spellings() {
        #[derive(Debug, Deserialize)]
        struct Params {
            #[serde(deserialize_with = "deserialize_query_bool")]
            flag: bool,
        }
        let parse = |value: &str| {
            let uri: Uri = format!("/?flag={value}").parse().expect("valid uri");
            Query::<Params>::try_from_uri(&uri).map(|Query(params)| params.flag).ok()
        };

        for value in [
            "true", "True", "TRUE", "tRuE", "t", "T", "yes", "Yes", "YES", "y", "Y", "on", "On",
            "ON", "1",
        ] {
            assert_eq!(parse(value), Some(true), "{value}");
        }
        for value in [
            "false", "False", "FALSE", "f", "F", "no", "No", "NO", "n", "N", "off", "Off", "OFF",
            "0",
        ] {
            assert_eq!(parse(value), Some(false), "{value}");
        }
        for value in [
            "", "%201", "1%20", "%20true", "2", "-1", "1.0", "0.0", "maybe", "truth", "none",
            "null",
        ] {
            assert_eq!(parse(value), None, "{value}");
        }
    }

    /// Every key that is not a token ID is named in one error, in a stable
    /// order, instead of only the first one the map yields.
    #[test]
    fn convert_logit_bias_reports_all_invalid_keys() {
        let logit_bias = HashMap::from([
            ("bad2".to_string(), 20.0),
            ("7".to_string(), 1.0),
            ("bad1".to_string(), 50.0),
            ("-1".to_string(), 5.0),
        ]);
        let error = convert_logit_bias(Some(logit_bias)).expect_err("invalid keys");
        expect_test::expect![[r#"
            InvalidRequest {
                message: "logit_bias contains key(s) that are not valid token IDs: [\"-1\", \"bad1\", \"bad2\"]. Token IDs must be non-negative integers.",
                param: Some(
                    "logit_bias",
                ),
            }
        "#]].assert_debug_eq(&error);
    }

    #[test]
    fn convert_logit_bias_converts_valid_keys() {
        let logit_bias = HashMap::from([("7".to_string(), 1.0), ("42".to_string(), -2.5)]);
        let converted = convert_logit_bias(Some(logit_bias)).expect("valid keys");
        assert_eq!(converted, Some(HashMap::from([(7, 1.0), (42, -2.5)])));
    }

    /// The request ID is the route prefix followed by the `X-Request-Id`
    /// header, else the body `request_id`, else a random ID.
    #[test]
    fn resolve_request_id_prefixes_header_then_body_then_random() {
        let mut headers = HeaderMap::new();
        let id = resolve_request_id(&headers, "tokenize-", Some("body-id")).unwrap();
        assert_eq!(id, "tokenize-body-id");
        let id = resolve_request_id(&headers, "tokenize-", None).unwrap();
        assert!(
            id.starts_with("tokenize-") && id.len() > "tokenize-".len(),
            "{id}"
        );
        headers.insert("X-Request-Id", HeaderValue::from_static("client-req-1"));
        let id = resolve_request_id(&headers, "tokenize-", Some("body-id")).unwrap();
        assert_eq!(id, "tokenize-client-req-1");
    }

    /// A request header is absent (`None`) when missing or empty, parsed when
    /// valid, and a 400 when present but unreadable or unparsable.
    #[test]
    fn resolve_request_context_header_values() {
        let resolve = |name: &str, value: HeaderValue| {
            let mut headers = HeaderMap::new();
            headers.insert(HeaderName::from_bytes(name.as_bytes()).unwrap(), value);
            resolve_request_context(&headers, "", Some("body-id"))
        };

        let context = resolve("X-Vllm-Priority", HeaderValue::from_static(" -5 ")).unwrap();
        assert_eq!(context.priority, Some(-5));
        let context = resolve("X-data-parallel-rank", HeaderValue::from_static("3")).unwrap();
        assert_eq!(context.data_parallel_rank, Some(3));
        for name in [
            "X-Vllm-Priority",
            "X-data-parallel-rank",
            "X-Request-Id",
            "X-Session-ID",
        ] {
            let context = resolve(name, HeaderValue::from_static("")).unwrap();
            assert_eq!(
                context,
                ResolvedRequestContext {
                    request_id: "body-id".to_string(),
                    ..Default::default()
                },
                "{name}"
            );
        }

        let errors = [
            ("X-Vllm-Priority", HeaderValue::from_static("high")),
            ("X-Vllm-Priority", HeaderValue::from_static("1.5")),
            ("X-Vllm-Priority", HeaderValue::from_static("2147483648")),
            ("X-data-parallel-rank", HeaderValue::from_static("-1")),
            ("X-Request-Id", HeaderValue::from_bytes(b"id-\xe9").unwrap()),
            ("X-Session-ID", HeaderValue::from_bytes(b"id-\xe9").unwrap()),
        ]
        .map(|(name, value)| resolve(name, value).unwrap_err().to_error_response().error.message);
        expect_test::expect![[r#"
            [
                "Invalid X-Vllm-Priority header \"high\": invalid digit found in string.",
                "Invalid X-Vllm-Priority header \"1.5\": invalid digit found in string.",
                "Invalid X-Vllm-Priority header \"2147483648\": number too large to fit in target type.",
                "Invalid X-data-parallel-rank header \"-1\": invalid digit found in string.",
                "Invalid X-Request-Id header: not a visible ASCII string.",
                "Invalid X-Session-ID header: not a visible ASCII string.",
            ]
        "#]]
        .assert_debug_eq(&errors);
    }

    /// Collect `(elapsed seconds, frame)` pairs from a response whose event
    /// stream idles for 20 seconds between its two events.
    async fn idle_stream_frames(keep_alive_interval: Option<Duration>) -> Vec<(u64, String)> {
        let events = stream::iter([Ok::<_, Infallible>(Event::default().data("first"))]).chain(
            stream::once(async {
                sleep(Duration::from_secs(20)).await;
                Ok(Event::default().data("second"))
            }),
        );
        let start = Instant::now();
        sse_response(events, keep_alive_interval)
            .into_body()
            .into_data_stream()
            .map(|frame| {
                let frame = frame.expect("read frame");
                (
                    start.elapsed().as_secs(),
                    String::from_utf8(frame.to_vec()).expect("utf-8 frame"),
                )
            })
            .collect()
            .await
    }

    /// An idle gap is filled with `: keep-alive` comments at the configured
    /// interval, and real events still pass through in order.
    #[tokio::test(start_paused = true)]
    async fn sse_response_sends_keep_alive_comments_while_idle() {
        let frames = idle_stream_frames(Some(Duration::from_secs(8))).await;
        expect_test::expect![[r#"
            [
                (
                    0,
                    "data: first\n\n",
                ),
                (
                    8,
                    ": keep-alive\n\n",
                ),
                (
                    16,
                    ": keep-alive\n\n",
                ),
                (
                    20,
                    "data: second\n\n",
                ),
            ]
        "#]]
        .assert_debug_eq(&frames);
    }

    /// Without an interval, an idle gap produces no extra bytes.
    #[tokio::test(start_paused = true)]
    async fn sse_response_without_keep_alive_interval_sends_no_comments() {
        let frames = idle_stream_frames(None).await;
        expect_test::expect![[r#"
            [
                (
                    0,
                    "data: first\n\n",
                ),
                (
                    20,
                    "data: second\n\n",
                ),
            ]
        "#]]
        .assert_debug_eq(&frames);
    }
}
