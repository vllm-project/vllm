// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::http::header::AUTHORIZATION;
use axum::http::{HeaderValue, Method, StatusCode};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::{IntoResponse, Response};
use openssl::error::ErrorStack;
use openssl::hash::{MessageDigest, hash};
use serde_json::json;

use crate::utils::Json;

type ApiKeyHash = [u8; 32];
const GUARDED_PREFIXES: &[&str] = &["/v1", "/v2", "/inference"];

#[derive(Clone, Default)]
pub(crate) struct ApiKeyAuth(Arc<[ApiKeyHash]>);

impl ApiKeyAuth {
    pub(crate) fn new(api_keys: &[String]) -> Result<Self, ErrorStack> {
        let hashes = api_keys
            .iter()
            .filter(|key| !key.is_empty())
            .map(|key| hash_api_key(key))
            .collect::<Result<_, _>>()?;
        Ok(Self(hashes))
    }

    pub(crate) fn apply(&self, router: Router) -> Router {
        if self.0.is_empty() {
            return router;
        }
        router.layer(from_fn_with_state(self.clone(), authenticate_api_key))
    }
}

/// Authenticate guarded HTTP routes with an OpenAI-compatible bearer token.
///
/// Mirrors Python `AuthenticationMiddleware`: OPTIONS requests and non-guarded
/// helper endpoints such as `/health` are allowed through without a token.
async fn authenticate_api_key(
    State(auth): State<ApiKeyAuth>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS || !requires_auth(req.uri().path()) {
        return next.run(req).await;
    }

    if verify_token(req.headers().get(AUTHORIZATION), &auth.0) {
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

fn hash_api_key(api_key: &str) -> Result<ApiKeyHash, ErrorStack> {
    let digest = hash(MessageDigest::sha256(), api_key.as_bytes())?;
    let mut api_key_hash = [0; 32];
    api_key_hash.copy_from_slice(&digest);
    Ok(api_key_hash)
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
    use super::{constant_time_eq, hash_api_key};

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
