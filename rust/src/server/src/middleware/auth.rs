// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::extract::{MatchedPath, Request, State};
use axum::http::header::AUTHORIZATION;
use axum::http::{HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use crate::state::{ApiKeyHash, AppState, hash_api_key};
use crate::utils::Json;

const GUARDED_PREFIXES: &[&str] = &["/v1", "/v2", "/inference"];
const GUARDED_PATHS: &[&str] = &[
    "/reset_prefix_cache",
    "/reset_mm_cache",
    "/reset_encoder_cache",
];

/// Authenticate guarded HTTP routes with an OpenAI-compatible bearer token.
///
/// Mirrors Python `AuthenticationMiddleware`: OPTIONS requests and non-guarded
/// helper endpoints such as `/health` are allowed through without a token.
pub async fn authenticate_api_key(
    State(state): State<Arc<AppState>>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS || !requires_auth(&req) {
        return next.run(req).await;
    }

    if verify_token(req.headers().get(AUTHORIZATION), state.api_key_hashes()) {
        return next.run(req).await;
    }

    (
        StatusCode::UNAUTHORIZED,
        Json(json!({ "error": "Unauthorized" })),
    )
        .into_response()
}

fn requires_auth(req: &Request) -> bool {
    req.extensions()
        .get::<MatchedPath>()
        .is_some_and(|path| GUARDED_PATHS.contains(&path.as_str()))
        || GUARDED_PREFIXES.iter().any(|prefix| req.uri().path().starts_with(prefix))
}

fn verify_token(authorization: Option<&HeaderValue>, api_key_hashes: &[ApiKeyHash]) -> bool {
    let Some(authorization) = authorization else {
        return false;
    };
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
    use super::constant_time_eq;
    use crate::state::hash_api_key;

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
