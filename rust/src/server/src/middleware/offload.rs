// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;
use std::task::{Context, Poll};

use axum::http::{HeaderMap, Request};
use axum::response::{IntoResponse, Response};
use futures::future::BoxFuture;
use tokio_util::task::AbortOnDropHandle;
use tonic::Status;
use tower::Service;
use tower::layer::layer_fn;
use tracing::error;
use vllm_llm::FORWARDED_REQUEST_HEADERS;

use crate::ForwardHeaderName;
use crate::error::{ApiError, server_error};
use crate::state::AppState;

/// Request paths that submit generation on the request runtime.
///
/// These routes can perform CPU-heavy request preparation, including JSON
/// extraction, validation, chat-template rendering, tokenization, request
/// lowering, and engine submission. Lightweight operational routes stay on the
/// HTTP runtime.
const GENERATION_PATHS: &[&str] = &[
    // HTTP routes:
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/inference/v1/generate",
    "/generative_scoring",
    "/v1/decisions",
    "/v1/systemone",
    // gRPC routes:
    "/vllm.Inference/Generate",
    "/vllm.Inference/GenerateStream",
];

/// Return a Tower layer that runs selected data-plane requests on the request runtime,
/// so that we can offset heavy request parsing and preprocessing from the HTTP runtime.
pub(crate) fn request_runtime_layer<S>(
    state: Arc<AppState>,
) -> impl tower::Layer<S, Service = RequestRuntimeService<S>> + Clone {
    layer_fn(move |inner| RequestRuntimeService {
        inner,
        state: state.clone(),
    })
}

/// Service produced by [`request_runtime_layer`].
#[derive(Clone)]
pub(crate) struct RequestRuntimeService<S> {
    inner: S,
    state: Arc<AppState>,
}

impl<S, B> Service<Request<B>> for RequestRuntimeService<S>
where
    S: Service<Request<B>> + Clone + Send + 'static,
    S::Future: Send + 'static,
    S::Response: RequestRuntimeErrorResponse + Send + 'static,
    S::Error: Send + 'static,
    B: Send + 'static,
{
    type Error = S::Error;
    type Future = BoxFuture<'static, Result<Self::Response, Self::Error>>;
    type Response = S::Response;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, req: Request<B>) -> Self::Future {
        let Some(names) =
            request_runtime_headers(req.uri().path(), &self.state.forward_request_headers)
        else {
            return Box::pin(self.inner.call(req));
        };
        let headers = match select_forwarded_headers(req.headers(), names) {
            Ok(headers) => headers,
            Err(message) => return Box::pin(async { Ok(S::Response::invalid_header(message)) }),
        };

        // Axum extractors and route handlers execute inside the inner service,
        // so offloading here moves request parsing and preprocessing off the
        // HTTP runtime without wrapping each handler manually. For streaming
        // HTTP responses, the response body is still polled on the HTTP runtime.
        let clone = self.inner.clone();
        let mut inner = std::mem::replace(&mut self.inner, clone);
        let runtime = self.state.request_runtime();
        let task = if headers.is_empty() {
            runtime.spawn(inner.call(req))
        } else {
            // Scope the submitted future: Tokio task locals are not inherited by spawn.
            runtime.spawn(
                FORWARDED_REQUEST_HEADERS.scope(headers, async move { inner.call(req).await }),
            )
        };
        let task = AbortOnDropHandle::new(task);

        Box::pin(async move {
            match task.await {
                Ok(result) => result,
                Err(error) => {
                    error!(%error, "request runtime task failed");
                    Ok(S::Response::request_runtime_error_response())
                }
            }
        })
    }
}

trait RequestRuntimeErrorResponse {
    fn request_runtime_error_response() -> Self;
    fn invalid_header(message: String) -> Self;
}

impl RequestRuntimeErrorResponse for Response {
    fn invalid_header(message: String) -> Self {
        ApiError::InvalidRequest {
            message,
            param: None,
        }
        .into_response()
    }

    fn request_runtime_error_response() -> Self {
        server_error!("request runtime task failed").into_response()
    }
}

impl RequestRuntimeErrorResponse for axum::http::Response<tonic::body::Body> {
    fn invalid_header(message: String) -> Self {
        Status::invalid_argument(message).into_http()
    }

    fn request_runtime_error_response() -> Self {
        Status::internal("request runtime task failed").into_http()
    }
}

fn select_forwarded_headers(
    headers: &HeaderMap,
    names: &[ForwardHeaderName],
) -> Result<HeaderMap, String> {
    let mut selected = HeaderMap::new();
    for name in names {
        for value in headers.get_all(&name.0) {
            if !value.as_bytes().iter().all(|b| (0x20..=0x7e).contains(b)) {
                return Err(format!(
                    "Invalid {} header: expected printable ASCII",
                    name.0
                ));
            }
            let mut value = value.clone();
            value.set_sensitive(true);
            selected.append(name.0.clone(), value);
        }
    }
    Ok(selected)
}

/// Select the routing headers for an offloaded request, or keep it on the HTTP runtime.
fn request_runtime_headers<'a>(
    path: &str,
    configured: &'a [ForwardHeaderName],
) -> Option<&'a [ForwardHeaderName]> {
    match path {
        "/tokenize" | "/detokenize" => Some(&[]),
        path if GENERATION_PATHS.contains(&path) => Some(configured),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::request_runtime_headers;

    #[test]
    fn offloads_generation_and_tokenization_paths() {
        let names = ["x-route".parse().unwrap()];
        let headers = |path: &str| request_runtime_headers(path, &names);
        let generation = Some(names.as_slice());
        assert_eq!(headers("/v1/chat/completions"), generation);
        assert_eq!(headers("/v1/completions"), generation);
        assert_eq!(headers("/v1/responses"), generation);
        assert_eq!(headers("/tokenize"), Some([].as_slice()));
        assert_eq!(headers("/detokenize"), Some([].as_slice()));
        assert_eq!(headers("/inference/v1/generate"), generation);
        assert_eq!(headers("/generative_scoring"), generation);
        assert_eq!(headers("/v1/decisions"), generation);
        assert_eq!(headers("/v1/systemone"), generation);
        assert_eq!(headers("/vllm.Inference/Generate"), generation);
        assert_eq!(headers("/vllm.Inference/GenerateStream"), generation);
    }

    #[test]
    fn passes_through_lightweight_paths() {
        for path in ["/health", "/metrics", "/v1/models"] {
            assert!(request_runtime_headers(path, &[]).is_none(), "{path}");
        }
    }
}
