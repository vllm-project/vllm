// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::header::AUTHORIZATION;
use axum::http::{HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use crate::state::{ApiKeyHash, AppState, hash_api_key};
use crate::utils::Json;

const GUARDED_PREFIXES: &[&str] = &["/v1", "/v2", "/inference"];

/// Authenticate guarded HTTP routes with an OpenAI-compatible bearer token.
///
/// Mirrors Python `AuthenticationMiddleware`: OPTIONS requests and non-guarded
/// helper endpoints such as `/health` are allowed through without a token.
pub async fn authenticate_api_key(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS || !requires_auth(req.uri().path()) {
        return next.run(req).await;
    }

    if verify_token(req.headers().get_all(AUTHORIZATION), state.api_key_hashes()) {
        return next.run(req).await;
    }

    (
        StatusCode::UNAUTHORIZED,
        Json(json!({ "error": "Unauthorized" })),
    )
        .into_response()
}

fn requires_auth(path: &str) -> bool {
    GUARDED_PREFIXES.iter().any(|prefix| path.starts_with(prefix))
}

fn verify_token<'a>(
    authorizations: impl IntoIterator<Item = &'a HeaderValue>,
    api_key_hashes: &[ApiKeyHash],
) -> bool {
    authorizations
        .into_iter()
        .any(|authorization| header_token_matches(authorization, api_key_hashes))
}

fn header_token_matches(authorization: &HeaderValue, api_key_hashes: &[ApiKeyHash]) -> bool {
    let Ok(authorization) = authorization.to_str() else {
        return false;
    };
    let Some((scheme, token)) = authorization.split_once(' ') else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("bearer") {
        return false;
    }

    let token_hash = match hash_api_key(token) {
        Ok(hash) => hash,
        Err(error) => {
            tracing::error!(%error, "failed to hash bearer token");
            return false;
        }
    };
    let mut token_match = false;
    for api_key_hash in api_key_hashes {
        token_match |= constant_time_eq(&token_hash, api_key_hash);
    }
    token_match
}

fn constant_time_eq(left: &ApiKeyHash, right: &ApiKeyHash) -> bool {
    use subtle::ConstantTimeEq;

    bool::from(left.ct_eq(right))
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderMap;
    use axum::http::header::AUTHORIZATION;

    use super::{constant_time_eq, verify_token};
    use crate::state::hash_api_key;

    fn headers(values: &[&str]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for value in values {
            headers.append(AUTHORIZATION, value.parse().unwrap());
        }
        headers
    }

    #[test]
    fn verify_token_accepts_valid_key_in_any_header() {
        let hashes = [hash_api_key("secret")];

        let request = headers(&["Bearer other-service", "Bearer secret"]);
        assert!(verify_token(request.get_all(AUTHORIZATION), &hashes));

        let request = headers(&["Bearer other-service", "Bearer nope"]);
        assert!(!verify_token(request.get_all(AUTHORIZATION), &hashes));

        assert!(!verify_token(
            HeaderMap::new().get_all(AUTHORIZATION),
            &hashes
        ));
    }

    #[test]
    fn constant_time_eq_checks_sha256_digests() {
        let digest = hash_api_key("secret").unwrap();
        assert!(constant_time_eq(&digest, &hash_api_key("secret").unwrap()));
        assert!(!constant_time_eq(&digest, &hash_api_key("secrex").unwrap()));
        assert!(!constant_time_eq(
            &digest,
            &hash_api_key("secret-more").unwrap()
        ));
    }
}
