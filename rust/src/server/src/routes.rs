// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod anthropic;
mod cache;
mod checkpoint;
mod collective_rpc;
pub(crate) mod decisions;
mod generative_scoring;
mod health;
mod inference;
mod kv_event_sources;
mod load;
mod lora;
mod metrics;
pub(crate) mod openai;
mod output_log;
mod profile;
pub(super) mod render;
mod rl;
mod server_info;
mod sleep;
mod tokenize;
mod version;

use std::sync::Arc;

use axum::Router;
use axum::extract::{MatchedPath, Request};
use axum::http::{Method, StatusCode, Uri};
use axum::middleware::{from_fn, from_fn_with_state};
use axum::routing::{MethodRouter, get, post};
use tower::ServiceExt as _;
use tower_http::trace::TraceLayer;
use tracing::{info, warn};
use vllm_llm::{EngineTask, GenerationTask, PoolingTask};

use crate::middleware;
use crate::routes::openai::utils::types::{ErrorDetail, ErrorResponse};
use crate::routes::rl::{abort_requests, pause, weight_checker, weight_transfer, world_size};
use crate::state::AppState;
use crate::utils::Json;

const SCALE_OUT_DISABLED_MESSAGE: &str =
    "Scale-out endpoints are disabled. Restart vllm serve with --enable-scale-out to enable them.";

/// Scale-out routes that Python registers together with
/// `/inference/v1/generate` but the Rust frontend does not implement yet.
const UNIMPLEMENTED_SCALE_OUT_ROUTES: &[&str] =
    &["/v1/chat/completions/derender", "/v1/completions/derender"];

async fn disabled_scale_out() -> (StatusCode, Json<ErrorResponse>) {
    (
        StatusCode::FORBIDDEN,
        Json(ErrorResponse {
            error: ErrorDetail {
                message: SCALE_OUT_DISABLED_MESSAGE.to_string(),
                error_type: "PermissionDeniedError".to_string(),
                param: None,
                code: StatusCode::FORBIDDEN.as_u16(),
            },
        }),
    )
}

/// Placeholder for a route the Python frontend registers but the Rust frontend
/// does not implement yet. Returning 501 instead of 404 tells clients that the
/// endpoint exists in vLLM and how to reach it.
async fn not_supported(method: Method, path: MatchedPath) -> (StatusCode, Json<ErrorResponse>) {
    not_implemented(format!(
        "{method} {} is not supported by the Rust frontend yet. \
         Set VLLM_USE_RUST_FRONTEND=0 to use the Python frontend.",
        path.as_str()
    ))
}

/// A 501 with `message`, as Python's `NotImplementedError` responses.
fn not_implemented(message: String) -> (StatusCode, Json<ErrorResponse>) {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(ErrorResponse {
            error: ErrorDetail {
                message,
                error_type: "NotImplementedError".to_string(),
                param: None,
                code: 501,
            },
        }),
    )
}

/// Optional route families, each enabled by a CLI flag or an environment
/// variable as in the Python frontend.
#[derive(Debug, Clone, Copy, Default)]
struct RouteGates {
    /// `VLLM_SERVER_DEV_MODE`: development-only routes.
    dev_mode: bool,
    /// `VLLM_ALLOW_RUNTIME_LORA_UPDATING`: LoRA load and unload routes.
    runtime_lora_updating: bool,
    /// `--enable-scale-out`: scale-out routes, which answer 403 when disabled.
    scale_out: bool,
}

impl RouteGates {
    fn resolve(state: &AppState) -> Self {
        Self {
            dev_mode: state.api_server_options.server_dev_mode,
            runtime_lora_updating: (state.engine_core())
                .is_some_and(|engine_core| engine_core.config.allow_runtime_lora_updating),
            scale_out: state.api_server_options.enable_scale_out,
        }
    }
}

/// Build the minimal OpenAI-compatible router for one configured model.
pub fn build_router(state: Arc<AppState>) -> Router {
    let gates = RouteGates::resolve(&state);
    build_router_with_gates(state, gates)
}

fn build_router_with_gates(state: Arc<AppState>, mut gates: RouteGates) -> Router {
    // Admin, LoRA lifecycle, checkpoint, and KV event routes drive the
    // engine-core client directly, so they are only served over an
    // `EngineCoreLlm`.
    let has_engine_core = state.engine_core().is_some();
    gates.dev_mode &= has_engine_core;
    gates.runtime_lora_updating &= has_engine_core;

    let mut router = Router::new()
        // Health & monitoring
        .route("/health", get(health::health))
        .route("/health_generate", get(health::health_generate))
        .route("/metrics", get(metrics::scrape))
        .route("/load", get(load::load))
        .route("/version", get(version::version))
        // OpenAI-compatible endpoints
        .route("/v1/models", get(openai::list_models))
        // vLLM specific endpoints
        .route("/tokenize", post(tokenize::tokenize))
        .route("/detokenize", post(tokenize::detokenize));

    // Without a read strategy Python answers 501 too, so these routes give
    // Python's messages instead of pointing at the Python frontend.
    for (path, handler, unsupported) in [
        (
            "/v1/decisions",
            post(decisions::decisions),
            "The model does not support the Decisions API",
        ),
        (
            "/v1/systemone",
            post(decisions::systemone),
            "The model does not support the structured decision API",
        ),
    ] {
        router = router.route(
            path,
            if state.decisions().is_some() {
                handler
            } else {
                post(move || async move { not_implemented(unsupported.to_owned()) })
            },
        );
    }

    let info = state.llm().info();
    if (info.supported_tasks).contains(&EngineTask::Generation(GenerationTask::Generate)) {
        router = router.merge(generation_routes(&state, gates.scale_out));
    }

    // Like Python, `/v1/embeddings` serves the model's default pooling task,
    // `embed` or `token_embed`. A model that supports `embed` but defaults to
    // another task gets a 501.
    if info.pooling_task == Some(PoolingTask::TokenEmbed) {
        // TODO: implement token embeddings.
        router = router.route("/v1/embeddings", post(not_supported));
    } else if (info.supported_tasks).contains(&EngineTask::Pooling(PoolingTask::Embed)) {
        let handler = match info.pooling_task {
            // Engines that predate the field report no default.
            Some(PoolingTask::Embed) | None => post(openai::embeddings),
            Some(_) => post(|| async {
                not_implemented("The model does not support Embeddings API".to_owned())
            }),
        };
        router = router.route("/v1/embeddings", handler);
    }

    // Process checkpoint lifecycle, which requires sleep mode.
    if has_engine_core
        && (state.engine_core_client().ready_responses().iter())
            .all(|ready| ready.enable_sleep_mode)
    {
        router = router
            .route("/checkpoint/prepare", post(checkpoint::prepare))
            .route("/checkpoint/restore", post(checkpoint::restore))
            .route("/checkpoint/status", get(checkpoint::status));
    }

    if gates.runtime_lora_updating {
        router = router
            .route("/v1/load_lora_adapter", post(lora::load_lora_adapter))
            .route("/v1/unload_lora_adapter", post(lora::unload_lora_adapter));
    }

    if gates.dev_mode {
        warn!(
            "SECURITY WARNING: Development endpoints are enabled! This should NOT be used in \
             production!"
        );
        // Development-only
        router = router
            .route("/reset_prefix_cache", post(cache::reset_prefix_cache))
            .route("/reset_mm_cache", post(cache::reset_mm_cache))
            .route("/reset_encoder_cache", post(cache::reset_encoder_cache))
            .route("/collective_rpc", post(collective_rpc::collective_rpc))
            .route(
                "/init_weight_transfer_engine",
                post(weight_transfer::init_weight_transfer_engine),
            )
            .route(
                "/shutdown_weight_transfer_engine",
                post(weight_transfer::shutdown_weight_transfer_engine),
            )
            .route("/stage_weights", post(weight_transfer::stage_weights))
            .route(
                "/start_weight_update",
                post(weight_transfer::start_weight_update),
            )
            .route(
                "/start_draft_weight_update",
                post(weight_transfer::start_draft_weight_update),
            )
            .route("/update_weights", post(weight_transfer::update_weights))
            .route(
                "/finish_weight_update",
                post(weight_transfer::finish_weight_update),
            )
            .route(
                "/update_weight_version",
                post(weight_transfer::update_weight_version),
            )
            .route("/weight_info", get(weight_transfer::weight_info))
            .route("/weight_checker", post(weight_checker::weight_checker))
            .route("/abort_requests", post(abort_requests::abort_requests))
            .route("/sleep", post(sleep::sleep))
            .route(
                "/release_kv_cache_memory",
                post(sleep::release_kv_cache_memory),
            )
            .route("/wake_up", post(sleep::wake_up))
            .route("/is_sleeping", get(sleep::is_sleeping))
            .route("/pause", post(pause::pause))
            .route("/resume", post(pause::resume))
            .route("/is_paused", get(pause::is_paused))
            .route("/server_info", get(server_info::server_info))
            .route("/get_world_size", get(world_size::get_world_size))
    }

    if has_engine_core {
        router = router.route("/kv_event_sources", get(kv_event_sources::kv_event_sources));
    }

    if let Some(profiler) = state.profiler() {
        warn!(
            mode = profiler,
            "profiler is enabled in the API server; \
             this should only be used for local development",
        );
        router = router
            .route("/start_profile", post(profile::start_profile))
            .route("/stop_profile", post(profile::stop_profile));
    }

    let enable_request_id_headers = state.api_server_options.enable_request_id_headers;
    let log_error_stack = state.api_server_options.log_error_stack;
    let enable_api_key_auth = state.has_api_keys();
    let enable_access_log = state.access_log.enabled;
    let mut router = router
        .with_state(state.clone())
        .layer(middleware::request_body_layer(
            state.api_server_options.request_body_limit_bytes,
        ))
        .layer(middleware::request_runtime_layer(state.clone()))
        .layer(from_fn_with_state(
            state.clone(),
            middleware::track_server_load,
        ))
        .layer(from_fn(middleware::track_http_metrics))
        .layer(middleware::cors_layer(&state.cors))
        .layer(from_fn(middleware::strip_cors_on_no_origin));

    if log_error_stack {
        router = router.layer(from_fn(middleware::log_error_response));
    }

    if enable_api_key_auth {
        router = router.layer(from_fn_with_state(
            state.clone(),
            middleware::authenticate_api_key,
        ));
    }

    // Later layers wrap earlier ones. Keep tracing outside auth so rejected
    // requests are visible, while metrics/load only see authenticated traffic.
    router = router.layer(TraceLayer::new_for_http());

    // Log every response, including rejected and unrouted ones, like Python's
    // uvicorn access log.
    if enable_access_log {
        router = router.layer(from_fn_with_state(state.clone(), middleware::log_access));
    }

    if enable_request_id_headers {
        router = router.layer(from_fn(middleware::set_request_id_header));
    }

    router
}

/// Routes that only a model with the `generate` task serves, the scale-out
/// family included, as in Python.
fn generation_routes(state: &Arc<AppState>, scale_out: bool) -> Router<Arc<AppState>> {
    let orca_layer = from_fn_with_state(state.clone(), middleware::report_orca_load);
    let mut router = Router::new()
        // OpenAI-compatible endpoints
        .route(
            "/v1/completions",
            post(openai::completions).layer(orca_layer.clone()),
        )
        .route(
            "/v1/chat/completions",
            post(openai::chat_completions).layer(orca_layer),
        )
        // TODO: implement batched chat completions.
        .route("/v1/chat/completions/batch", post(not_supported))
        // TODO: implement elastic EP scaling.
        .route("/scale_elastic_ep", post(not_supported))
        .route("/is_scaling_elastic_ep", post(not_supported))
        .route("/v1/responses", post(openai::create_responses))
        .route(
            "/v1/responses/{response_id}",
            get(openai::retrieve_response),
        )
        .route(
            "/v1/responses/{response_id}/cancel",
            post(openai::cancel_response),
        )
        .route(
            "/generative_scoring",
            post(generative_scoring::generative_scoring),
        )
        // Anthropic-compatible endpoints
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens));

    let scale_out_routes: [(&str, MethodRouter<Arc<AppState>>); 6] = [
        ("/inference/v1/generate", post(inference::generate)),
        (
            "/inference/v1/abort_requests",
            post(inference::abort_requests),
        ),
        (
            "/v1/chat/completions/render",
            post(render::render_chat::<AppState>),
        ),
        (
            "/v1/completions/render",
            post(render::render_completion::<AppState>),
        ),
        (
            "/v1/messages/render",
            post(render::render_messages::<AppState>),
        ),
        (
            "/v1/responses/render",
            post(render::render_responses::<AppState>),
        ),
    ];
    if scale_out {
        for (path, handler) in scale_out_routes {
            router = router.route(path, handler);
        }
        // TODO: implement the remaining scale-out routes.
        for path in UNIMPLEMENTED_SCALE_OUT_ROUTES {
            router = router.route(path, post(not_supported));
        }
    } else {
        info!("{SCALE_OUT_DISABLED_MESSAGE}");
        for (path, _) in scale_out_routes {
            router = router.route(path, post(disabled_scale_out));
        }
        for path in UNIMPLEMENTED_SCALE_OUT_ROUTES {
            router = router.route(path, post(disabled_scale_out));
        }
    }

    router
}

/// Also serve every route of `router` under `root_path`, like FastAPI's
/// `root_path`: with `/llm`, both `/llm/v1/models` and `/v1/models` reach
/// `/v1/models`.
///
/// The prefix is stripped before routing, so every layer sees the bare path.
/// Like Starlette's `get_route_path`, it only matches up to a path segment
/// boundary: `/llmx/v1/models` keeps its path.
pub(crate) fn with_root_path(router: Router, root_path: String) -> Router {
    Router::new().fallback_service(
        router.map_request(move |request: Request| strip_root_path(request, &root_path)),
    )
}

fn strip_root_path(mut request: Request, root_path: &str) -> Request {
    let uri = request.uri();
    let path = match uri.path().strip_prefix(root_path) {
        Some("") => "/",
        Some(path) if path.starts_with('/') => path,
        _ => return request,
    };
    let path_and_query = match uri.query() {
        Some(query) => format!("{path}?{query}"),
        None => path.to_owned(),
    };
    let mut parts = uri.clone().into_parts();
    parts.path_and_query =
        Some(path_and_query.parse().expect("a suffix of a valid path is a valid path"));
    *request.uri_mut() = Uri::from_parts(parts).expect("only the path changed");
    request
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod http_client_tests;
