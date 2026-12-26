// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use axum::extract::Request;
use axum::http::HeaderValue;
use axum::http::header::HeaderName;
use axum::middleware::Next;
use axum::response::Response;
use uuid::Uuid;

use crate::utils::header_value;

const X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");

/// Echo the request's `X-Request-Id` on the response, or generate a fresh
/// `uuid4` hex if the request did not provide one. Anthropic clients read
/// the same value from `request-id`.
///
/// Original Python:
/// `vllm.entrypoints.openai.server_utils.XRequestIdMiddleware`.
pub async fn set_request_id_header(mut req: Request, next: Next) -> Response {
    let anthropic = matches!(
        req.uri().path(),
        "/v1/messages" | "/v1/messages/count_tokens"
    );
    let incoming = if anthropic
        && let Ok(id) = header_value::<HeaderValue>(req.headers(), X_REQUEST_ID.as_str())
    {
        id
    } else {
        // Echo malformed Anthropic IDs and let the handler report the error.
        req.headers().get(&X_REQUEST_ID).cloned()
    };
    let value = incoming.unwrap_or_else(|| {
        HeaderValue::from_str(&Uuid::new_v4().simple().to_string())
            .expect("uuid hex is valid header value")
    });
    if anthropic {
        // The handler uses this base ID for the message and its tracing span.
        req.headers_mut().insert(X_REQUEST_ID, value.clone());
    }
    let mut response = next.run(req).await;
    if anthropic {
        response.headers_mut().insert("request-id", value.clone());
    }
    response.headers_mut().insert(X_REQUEST_ID, value);
    response
}
