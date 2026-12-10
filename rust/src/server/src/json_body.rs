// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! JSON request bodies read into one or more types, with error locations kept
//! for `#[serde(flatten)]` fields.

use std::cell::RefCell;

use axum::Json;
use axum::body::Bytes;
use axum::extract::rejection::{JsonRejection, MissingJsonContentType};
use axum::extract::{FromRequest, Request};
use axum::http::{HeaderMap, header};
use itertools::Itertools as _;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer};

use crate::error::{ApiError, param_segments};

/// A buffered JSON request body, deserialized on demand.
///
/// Unlike [`Json`], the body can be read into several types from the same
/// object (the render routes read the render options and the route's request
/// apart), and an error inside a [`flattened`] member keeps its path.
pub(crate) struct JsonBody(Bytes);

impl<S: Send + Sync> FromRequest<S> for JsonBody {
    type Rejection = JsonRejection;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        if !json_content_type(req.headers()) {
            return Err(MissingJsonContentType::default().into());
        }
        Ok(Self(Bytes::from_request(req, state).await?))
    }
}

/// The `Content-Type` check of [`Json`], which axum does not expose.
fn json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|content_type| content_type.to_str().ok())
        .and_then(|content_type| content_type.parse::<mime::Mime>().ok())
        .is_some_and(|mime| {
            mime.type_() == "application"
                && (mime.subtype() == "json" || mime.suffix().is_some_and(|name| name == "json"))
        })
}

impl JsonBody {
    /// Deserialize the body as `T`, rejecting it like [`Json`] would, except
    /// that an error inside a member read with [`flattened`] has its path.
    pub(crate) fn parse<T: DeserializeOwned>(&self) -> Result<T, ApiError> {
        FLATTENED_ERROR_PATH.take();
        match Json::<T>::from_bytes(&self.0) {
            Ok(Json(value)) => Ok(value),
            Err(rejection) => Err(locate_flattened(&rejection).unwrap_or_else(|| rejection.into())),
        }
    }
}

type PathError = serde_path_to_error::Error<serde_json::Error>;

thread_local! {
    /// The path inside the flattened member whose error rejected the body.
    static FLATTENED_ERROR_PATH: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

/// Deserialize a `#[serde(flatten)]` member, keeping the path of an error in
/// it for [`JsonBody::parse`]: Serde buffers flattened fields and deserializes
/// the member from that buffer, so only the error reaches the reader, located
/// at the object the member is flattened into. Use as
/// `#[serde(flatten, deserialize_with = "crate::json_body::flattened")]` on a
/// member whose errors reject the body (not one an untagged enum may catch).
pub(crate) fn flattened<'de, D, M>(deserializer: D) -> Result<M, D::Error>
where
    D: Deserializer<'de>,
    M: Deserialize<'de>,
{
    serde_path_to_error::deserialize(deserializer).map_err(|error| {
        let mut path: Vec<String> = param_segments(error.path()).collect();
        FLATTENED_ERROR_PATH.with_borrow_mut(|last| {
            // Recorded by a member flattened inside this one, whose path
            // continues this one's.
            path.extend(last.take().into_iter().flatten());
            *last = Some(path);
        });
        error.into_inner()
    })
}

/// `rejection` as a JSON body error located inside the flattened member that
/// caused it, if one did.
fn locate_flattened(rejection: &JsonRejection) -> Option<ApiError> {
    let JsonRejection::JsonDataError(error) = rejection else {
        return None;
    };
    let inner = FLATTENED_ERROR_PATH.take().filter(|path| !path.is_empty())?;
    let failure =
        std::iter::successors(Some(error as &(dyn std::error::Error + 'static)), |error| {
            error.source()
        })
        .find_map(|error| error.downcast_ref::<PathError>())?;
    let path = param_segments(failure.path()).chain(inner).join(".");
    Some(ApiError::json_parse_error(
        format!(
            "Failed to deserialize the JSON body into the target type: {path}: {}",
            failure.inner()
        ),
        Some(format!("body.{path}")),
    ))
}
