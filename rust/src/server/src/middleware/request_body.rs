// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::convert::Infallible;

use axum::extract::{DefaultBodyLimit, Request};
use axum::response::IntoResponse;
use axum::routing::Route;
use tower::{Layer, Service, ServiceBuilder};
use tower_http::decompression::RequestDecompressionLayer;
use tower_http::limit::RequestBodyLimitLayer;
use trait_set::trait_set;

trait_set! {
    /// A service that `Router::layer` accepts in place of a route. The layers in
    /// [`request_body_layer`] wrap the route in a service whose concrete type
    /// `DefaultBodyLimit` does not expose.
    pub(crate) trait RouteService<Resp, Fut> = Service<
        Request,
        Response = Resp,
        Error = Infallible,
        Future = Fut,
    > + Clone + Send + Sync + 'static;
}

/// Cap request bodies at `limit` bytes (`None` removes the cap) and decode
/// bodies sent with a `Content-Encoding` of `gzip`, `deflate`, `br` or `zstd`.
pub(crate) fn request_body_layer(
    limit: Option<usize>,
) -> impl Layer<Route, Service: RouteService<impl IntoResponse, impl Send>> + Clone {
    let limit = limit.unwrap_or(usize::MAX);
    ServiceBuilder::new()
        // Caps the bytes on the wire. Capping the decoded bytes alone is not
        // enough: zstd skippable frames and brotli metadata blocks consume
        // input without producing output. A `Content-Length` over the limit
        // gets a plain-text 413 before the body is read, as OpenAI's edge does.
        .layer(RequestBodyLimitLayer::new(limit))
        .layer(RequestDecompressionLayer::new())
        // Extractors read the decoded body, so this caps the decoded bytes.
        .layer(DefaultBodyLimit::max(limit))
}
