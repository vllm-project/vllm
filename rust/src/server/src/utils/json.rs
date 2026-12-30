// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! [`Json`], the server's replacement for [`axum::Json`] with Python-style
//! error locations.
//!
//! Axum's `Json` locates a type error with `serde_path_to_error`, which tracks
//! the path by wrapping the deserializer and the maps and sequences it hands
//! out. Serde reads a `#[serde(flatten)]` member from its own buffer of the
//! enclosing object, through a deserializer the tracking never sees, so an
//! error inside the member is located at the enclosing object. [`flattened`]
//! tracks the member's read itself. Serde errors carry only a message, so it
//! records the path in a thread-local, which [`Json::from_bytes`] reads right
//! after the deserialization that failed.

use std::cell::RefCell;

use axum::body::Bytes;
use axum::extract::rejection::{JsonRejection, MissingJsonContentType};
use axum::extract::{FromRequest, OptionalFromRequest, Request};
use axum::http::{HeaderMap, header};
use axum::response::{IntoResponse, Response};
use itertools::Itertools as _;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize};

use crate::error::ApiError;

/// JSON request and response bodies, like [`axum::Json`].
///
/// As an extractor it rejects with an [`ApiError`] whose `param` is the
/// failing field as Python's `loc` names it (`body.tools.0.type`), also inside
/// members read with [`flattened`], and whose message names the same path.
pub(crate) struct Json<T>(pub(crate) T);

impl<T: DeserializeOwned> Json<T> {
    /// Deserialize a JSON body.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, ApiError> {
        use serde_json::error::Category;

        let mut deserializer = serde_json::Deserializer::from_slice(bytes);
        let value = serde_path_to_error::deserialize(&mut deserializer).map_err(|error| {
            let path = path_segments(error.path())
                .chain(FLATTENED_ERROR_PATH.take().into_iter().flatten())
                .join(".");
            let message = if path.is_empty() {
                error.inner().to_string()
            } else {
                format!("{path}: {}", error.inner())
            };
            match error.inner().classify() {
                Category::Data => ApiError::json_parse_error(
                    format!("Failed to deserialize the JSON body into the target type: {message}"),
                    (!path.is_empty()).then(|| format!("body.{path}")),
                ),
                Category::Syntax | Category::Eof | Category::Io => syntax_error(message),
            }
        })?;
        deserializer.end().map_err(syntax_error)?;
        Ok(Self(value))
    }
}

/// A body that is not valid JSON, worded like axum's rejection.
fn syntax_error(error: impl std::fmt::Display) -> ApiError {
    ApiError::json_parse_error(
        format!("Failed to parse the request body as JSON: {error}"),
        None,
    )
}

impl<T: DeserializeOwned, S: Send + Sync> FromRequest<S> for Json<T> {
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        Self::from_bytes(&read_json_body(req, state).await?)
    }
}

/// The body of a request declared as JSON.
async fn read_json_body<S: Send + Sync>(req: Request, state: &S) -> Result<Bytes, ApiError> {
    if !json_content_type(req.headers()) {
        return Err(JsonRejection::from(MissingJsonContentType::default()).into());
    }
    Ok(Bytes::from_request(req, state).await.map_err(JsonRejection::from)?)
}

/// Like FastAPI's optional body: no body when the request has no
/// `Content-Type`, an empty body or a JSON `null`.
impl<T: DeserializeOwned, S: Send + Sync> OptionalFromRequest<S> for Json<T> {
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Option<Self>, Self::Rejection> {
        if req.headers().get(header::CONTENT_TYPE).is_none() {
            return Ok(None);
        }
        let bytes = read_json_body(req, state).await?;
        if bytes.is_empty() {
            return Ok(None);
        }
        let Json(body) = Json::<Option<T>>::from_bytes(&bytes)?;
        Ok(body.map(Json))
    }
}

impl<T: Serialize> IntoResponse for Json<T> {
    fn into_response(self) -> Response {
        axum::Json(self.0).into_response()
    }
}

/// The `Content-Type` check of [`axum::Json`], which axum does not expose.
fn json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|content_type| content_type.to_str().ok())
        .and_then(|value| {
            value.parse::<mime::Mime>().ok().or_else(|| {
                // mime rejects some optional whitespace around the first semicolon.
                let (media, params) = value.split_once(';')?;
                let media = media.trim_end_matches([' ', '\t']);
                let params = params.trim_start_matches([' ', '\t']);
                format!("{media};{params}").parse().ok()
            })
        })
        .is_some_and(|mime| {
            mime.type_() == "application"
                && (mime.subtype() == "json" || mime.suffix().is_some_and(|name| name == "json"))
        })
}

thread_local! {
    /// The path inside the flattened member whose error failed the read.
    static FLATTENED_ERROR_PATH: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

/// Deserialize a `#[serde(flatten)]` member, recording the path of an error
/// in it for [`Json::from_bytes`]. Use as
/// `#[serde(flatten, deserialize_with = "crate::utils::json::flattened")]` on
/// a member whose errors fail the whole read, so that [`Json::from_bytes`]
/// takes every record (not one an untagged enum may catch, which would leave
/// a stale record for the next read on the thread).
pub(crate) fn flattened<'de, D, M>(deserializer: D) -> Result<M, D::Error>
where
    D: Deserializer<'de>,
    M: Deserialize<'de>,
{
    serde_path_to_error::deserialize(deserializer).map_err(|error| {
        let mut path: Vec<String> = path_segments(error.path()).collect();
        FLATTENED_ERROR_PATH.with_borrow_mut(|last| {
            // Recorded by a member flattened inside this one, whose path
            // continues this one's.
            path.extend(last.take().into_iter().flatten());
            *last = Some(path);
        });
        error.into_inner()
    })
}

/// The keys and indices of a deserialization path, as Python's `loc` names
/// them.
pub(crate) fn path_segments(path: &serde_path_to_error::Path) -> impl Iterator<Item = String> + '_ {
    use serde_path_to_error::Segment;

    path.iter().filter_map(|segment| match segment {
        Segment::Map { key } => Some(key.clone()),
        Segment::Seq { index } => Some(index.to_string()),
        // Skip enum variant segments and unknown placeholders, which name no
        // field a client sent.
        Segment::Enum { .. } | Segment::Unknown => None,
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use expect_test::expect;

    use super::*;

    #[test]
    fn json_content_type_preserves_mime_validation_with_whitespace() {
        for (value, expected) in [
            ("application/json;\tcharset=utf-8", true),
            ("application/problem+json\t; charset=utf-8", true),
            ("application/json ; charset", false),
            ("application/jsonx ; charset=utf-8", false),
            ("text/plain ; charset=utf-8", false),
        ] {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, value.parse().unwrap());
            assert_eq!(json_content_type(&headers), expected, "{value:?}");
        }
    }

    // Only deserialized: the tests check which reads fail and where.
    #[derive(Deserialize)]
    #[expect(dead_code)]
    struct Request {
        #[serde(flatten, deserialize_with = "flattened")]
        input: Input,
        max_tokens: u32,
        stream_interval: Option<NonZeroU32>,
        mode: Option<Mode>,
        tool_choice: Option<ToolChoice>,
        #[serde(flatten)]
        unlocated: Unlocated,
    }

    #[derive(Deserialize)]
    #[expect(dead_code)]
    struct Input {
        model: String,
        stop: Option<Vec<String>>,
        #[serde(flatten, deserialize_with = "flattened")]
        sampling: Sampling,
    }

    #[derive(Deserialize)]
    #[expect(dead_code)]
    struct Sampling {
        temperature: Option<f32>,
    }

    #[derive(Deserialize)]
    #[expect(dead_code)]
    enum Mode {
        Nested { limit: u32 },
    }

    #[derive(Deserialize)]
    #[expect(dead_code)]
    struct ToolChoice {
        #[serde(flatten, deserialize_with = "flattened")]
        kind: ToolChoiceKind,
        disable_parallel: Option<bool>,
    }

    #[derive(Deserialize)]
    #[serde(tag = "type", rename_all = "snake_case")]
    #[expect(dead_code)]
    enum ToolChoiceKind {
        Auto,
        Tool { name: String },
    }

    #[derive(Deserialize)]
    #[expect(dead_code)]
    struct Unlocated {
        extra: Option<u32>,
    }

    fn render<T: DeserializeOwned>(bodies: &[&str]) -> String {
        bodies
            .iter()
            .map(|body| match Json::<T>::from_bytes(body.as_bytes()) {
                Ok(_) => format!("{body}\n  ok\n"),
                Err(error) => {
                    let response = error.to_error_response().error;
                    format!(
                        "{body}\n  {} param={:?}: {}\n",
                        error.status_code(),
                        response.param,
                        response.message,
                    )
                }
            })
            .collect()
    }

    #[test]
    fn errors_are_located_through_flattened_members() {
        let rendered = render::<Request>(&[
            r#"{"model": "m", "max_tokens": 1}"#,
            // Flattened at the root, then a member flattened inside it.
            r#"{"model": 1, "max_tokens": 1}"#,
            r#"{"model": "m", "temperature": "hot", "max_tokens": 1}"#,
            r#"{"model": "m", "stop": ["a", 1], "max_tokens": 1}"#,
            // Flattened below the root.
            r#"{"model": "m", "max_tokens": 1, "tool_choice": {"type": "none"}}"#,
            // Known limit: Serde buffers an internally tagged variant too, so a
            // field inside it stops at the enclosing object.
            r#"{"model": "m", "max_tokens": 1, "tool_choice": {"type": "tool", "name": 1}}"#,
            // Outside any flattened member; an externally tagged variant's
            // name is not part of the path.
            r#"{"model": "m", "max_tokens": "1"}"#,
            r#"{"model": "m", "max_tokens": 1, "stream_interval": 0}"#,
            r#"{"model": "m", "max_tokens": 1, "mode": {"Nested": {"limit": "bad"}}}"#,
            // A member flattened without `flattened` is not located.
            r#"{"model": "m", "max_tokens": 1, "extra": "bad"}"#,
            // Errors with no field.
            r#"{"max_tokens": 1}"#,
            r#"[1]"#,
            // Not JSON.
            r#"{"model": "m","#,
            r#"{"model": "m", "max_tokens": 1} x"#,
        ]);
        expect![[r#"
            {"model": "m", "max_tokens": 1}
              ok
            {"model": 1, "max_tokens": 1}
              400 Bad Request param=Some("body.model"): Failed to deserialize the JSON body into the target type: model: invalid type: integer `1`, expected a string at line 1 column 29
            {"model": "m", "temperature": "hot", "max_tokens": 1}
              400 Bad Request param=Some("body.temperature"): Failed to deserialize the JSON body into the target type: temperature: invalid type: string "hot", expected f32 at line 1 column 53
            {"model": "m", "stop": ["a", 1], "max_tokens": 1}
              400 Bad Request param=Some("body.stop.1"): Failed to deserialize the JSON body into the target type: stop.1: invalid type: integer `1`, expected a string at line 1 column 49
            {"model": "m", "max_tokens": 1, "tool_choice": {"type": "none"}}
              400 Bad Request param=Some("body.tool_choice.type"): Failed to deserialize the JSON body into the target type: tool_choice.type: unknown variant `none`, expected `auto` or `tool` at line 1 column 63
            {"model": "m", "max_tokens": 1, "tool_choice": {"type": "tool", "name": 1}}
              400 Bad Request param=Some("body.tool_choice"): Failed to deserialize the JSON body into the target type: tool_choice: invalid type: integer `1`, expected a string at line 1 column 74
            {"model": "m", "max_tokens": "1"}
              400 Bad Request param=Some("body.max_tokens"): Failed to deserialize the JSON body into the target type: max_tokens: invalid type: string "1", expected u32 at line 1 column 32
            {"model": "m", "max_tokens": 1, "stream_interval": 0}
              400 Bad Request param=Some("body.stream_interval"): Failed to deserialize the JSON body into the target type: stream_interval: invalid value: integer `0`, expected a nonzero u32 at line 1 column 52
            {"model": "m", "max_tokens": 1, "mode": {"Nested": {"limit": "bad"}}}
              400 Bad Request param=Some("body.mode.limit"): Failed to deserialize the JSON body into the target type: mode.limit: invalid type: string "bad", expected u32 at line 1 column 66
            {"model": "m", "max_tokens": 1, "extra": "bad"}
              400 Bad Request param=None: Failed to deserialize the JSON body into the target type: invalid type: string "bad", expected u32 at line 1 column 47
            {"max_tokens": 1}
              400 Bad Request param=None: Failed to deserialize the JSON body into the target type: missing field `model` at line 1 column 17
            [1]
              400 Bad Request param=None: Failed to deserialize the JSON body into the target type: invalid type: sequence, expected struct Request at line 1 column 0
            {"model": "m",
              400 Bad Request param=None: Failed to parse the request body as JSON: EOF while parsing a value at line 1 column 14
            {"model": "m", "max_tokens": 1} x
              400 Bad Request param=None: Failed to parse the request body as JSON: trailing characters at line 1 column 33
        "#]].assert_eq(&rendered);
    }
}
