// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::Router;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::Response;
use tonic::metadata::MetadataMap;

use crate::state::AppState;

tokio::task_local! {
    static FORWARDED_REQUEST_HEADERS: HeaderMap;
}

/// Metadata selected for remote generation by the current request's middleware.
pub fn forwarded_request_metadata() -> MetadataMap {
    FORWARDED_REQUEST_HEADERS
        .try_with(|headers| MetadataMap::from_headers(headers.clone()))
        .unwrap_or_default()
}

/// Install inside the request runtime so the generation future runs in the header scope.
pub(crate) fn with_forwarded_headers<S>(
    router: Router<S>,
    state: &Arc<AppState>,
    invalid_header: fn(String) -> Response,
) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    if state.forward_request_headers.is_empty() {
        return router;
    }
    router.route_layer(from_fn_with_state(
        state.clone(),
        move |State(state): State<Arc<AppState>>, req: Request, next: Next| async move {
            // Let the router handle unsupported methods on a generation path.
            if req.method() != Method::POST {
                return next.run(req).await;
            }
            let mut selected = HeaderMap::new();
            for name in &state.forward_request_headers {
                for value in req.headers().get_all(&name.0) {
                    if !value.as_bytes().iter().all(|b| (0x20..=0x7e).contains(b)) {
                        return invalid_header(format!(
                            "Invalid {} header: expected printable ASCII",
                            name.0
                        ));
                    }
                    let mut value = value.clone();
                    value.set_sensitive(true);
                    selected.append(name.0.clone(), value);
                }
            }
            if selected.is_empty() {
                return next.run(req).await;
            }
            FORWARDED_REQUEST_HEADERS.scope(selected, next.run(req)).await
        },
    ))
}
