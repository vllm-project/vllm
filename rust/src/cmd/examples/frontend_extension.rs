// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::process::ExitCode;

use axum::http::HeaderValue;
use axum::middleware::map_response;
use axum::response::Response;
use axum::routing::get;

fn main() -> ExitCode {
    vllm_cmd::run_with_frontend_extension(|_log_level| {
        |server, _shutdown| {
            Ok(server.router_extension(|router| {
                router
                    .route("/extension", get(|| async { "extension ready" }))
                    .layer(map_response(|mut response: Response| async move {
                        response
                            .headers_mut()
                            .insert("x-frontend-extension", HeaderValue::from_static("enabled"));
                        response
                    }))
            }))
        }
    })
}
