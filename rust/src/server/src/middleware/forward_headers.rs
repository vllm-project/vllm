// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::HeaderMap;
use axum::middleware::Next;
use axum::response::Response;
use vllm_llm::FORWARDED_REQUEST_HEADERS;

use crate::state::AppState;

/// Install inside the request runtime so the generation future runs in the header scope.
pub(crate) async fn forward_request_headers<F>(
    State((state, invalid_header)): State<(Arc<AppState>, F)>,
    req: Request,
    next: Next,
) -> Response
where
    F: Fn(String) -> Response,
{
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
}
