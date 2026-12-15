// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::from_fn;
use axum::response::{IntoResponse as _, Response};
use axum::routing::{get, post};
use http_body::{Frame, SizeHint};
use serde::Deserialize;
use serde_json::Value;
use tokio::sync::OwnedSemaphorePermit;
use vllm_chat::ChatRequest;
use vllm_engine_core_client::protocol::request::ReasoningParserKwargs;
use vllm_metrics::RenderRequestType;
use vllm_text::{PreparedTextRequest, TextRequest};

use crate::DEFAULT_REQUEST_BODY_LIMIT_BYTES;
use crate::error::{
    ApiError, bail_invalid_request, chat_request_error, server_error, text_request_error,
};
use crate::middleware::request_body_layer;
use crate::render::{RenderContext, RenderState};
use crate::routes::anthropic::{MessagesRequest, prepare_messages_request};
use crate::routes::health::HealthGenerateParams;
use crate::routes::inference::generate::{
    GenerateRequest, GenerateSamplingParams, MmPayload, MultiModalFeatures,
    validate_request as validate_generate_request,
};
use crate::routes::openai::responses::prepare_responses_request;
use crate::routes::openai::responses::types::ResponsesRequest;
use crate::routes::openai::utils::types::{
    ListModelsResponse, ModelObject, StreamOptions, StringOrArray,
};
use crate::routes::openai::utils::validate_max_output_tokens;
use crate::routes::openai::{
    ChatCompletionRequest, CompletionRequest, lower_chat_request, lower_completion_request,
};
use crate::utils::{Json, resolve_request_context, unix_timestamp};

pub(crate) fn build_router(state: Arc<RenderState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/health_generate", get(health_generate))
        .route("/ping", get(health).post(health))
        .route("/metrics", get(super::metrics::scrape))
        .route("/v1/models", get(list_models))
        .route(
            "/v1/chat/completions/render",
            post(render_chat::<RenderState>),
        )
        .route(
            "/v1/completions/render",
            post(render_completion::<RenderState>),
        )
        .route("/v1/messages/render", post(render_messages::<RenderState>))
        .route(
            "/v1/responses/render",
            post(render_responses::<RenderState>),
        )
        .with_state(state)
        .layer(request_body_layer(Some(DEFAULT_REQUEST_BODY_LIMIT_BYTES)))
        .layer(from_fn(crate::middleware::track_http_metrics))
}

async fn health() -> StatusCode {
    StatusCode::OK
}

/// A render server has no engine, so it is ready whenever it is up; the query
/// is still validated as on the serve router.
async fn health_generate(
    params: Result<Query<HealthGenerateParams>, QueryRejection>,
) -> Result<StatusCode, ApiError> {
    params?.0.timeout()?;
    Ok(StatusCode::OK)
}

/// Base cards carry `max_model_len` and `root` = model path; LoRA cards carry
/// `root` = adapter path and `parent` = base model.
async fn list_models(State(state): State<Arc<RenderState>>) -> Json<ListModelsResponse> {
    let created = unix_timestamp() as i64;
    let base_cards = state.served_model_names.base_names().iter().map(|model| ModelObject {
        id: model.clone(),
        object: "model".to_string(),
        created,
        owned_by: "vllm".to_string(),
        root: Some(state.model.clone()),
        parent: None,
        max_model_len: state.max_model_len,
    });
    let primary = state.served_model_names.primary().to_string();
    let lora_cards = state.lora_modules.iter().map(|module| ModelObject {
        id: module.name.clone(),
        object: "model".to_string(),
        created,
        owned_by: "vllm".to_string(),
        root: Some(module.path.clone()),
        parent: Some(module.base_model_name.clone().unwrap_or_else(|| primary.clone())),
        max_model_len: None,
    });
    Json(ListModelsResponse {
        object: "list".to_string(),
        data: base_cards.chain(lora_cards).collect(),
    })
}

/// Tokenize and lower one rendered request, which also checks the prompt
/// against the context window.
fn prepare_render_request(
    state: &impl RenderContext,
    text_request: TextRequest,
) -> Result<PreparedTextRequest, ApiError> {
    state
        .text_processor()
        .prepare(text_request)
        .map_err(|error| text_request_error("failed to prepare render request", error))
}

fn lower_render_request(
    prepared: PreparedTextRequest,
    model: String,
    n: Option<u32>,
    stream: bool,
    stream_options: Option<StreamOptions>,
    return_token_ids: Option<bool>,
    mm_payload: MmPayload,
) -> Result<GenerateRequest, ApiError> {
    let token_ids = prepared.generate_request.prompt_token_ids;
    let features = (prepared.generate_request.mm_features)
        .filter(|features| !features.is_empty())
        .map(|features| MultiModalFeatures::from_prepared(features, mm_payload))
        .transpose()?;
    let mut text_request = prepared.text_request;
    let xargs = &mut text_request.sampling_params.vllm_xargs;
    let kv_transfer_params = hoist_transfer_params(xargs, "kv_transfer_params");
    let ec_transfer_params = hoist_transfer_params(xargs, "ec_transfer_params");

    let request = GenerateRequest {
        request_id: Some(text_request.request_id),
        model: Some(model),
        token_ids,
        sampling_params: GenerateSamplingParams {
            n,
            stop: text_request
                .decode_options
                .stop_strings
                .filter(|stops| !stops.is_empty())
                .map(StringOrArray::Array),
            include_stop_str_in_output: text_request
                .decode_options
                .include_stop_str_in_output
                .then_some(true),
            detokenize: None,
            skip_special_tokens: text_request.decode_options.skip_special_tokens,
            trace_decode_token_ids: None,
            inner: text_request.sampling_params,
        },
        stream,
        stream_options,
        cache_salt: text_request.cache_salt,
        priority: text_request.priority,
        kv_transfer_params,
        ec_transfer_params,
        content_parts: None,
        features,
        return_token_ids,
        output_mode: None,
        // Carry what the chat route would pass to the engine, so the engine
        // gates structured outputs the same way on `/inference/v1/generate`.
        reasoning_ended: text_request.reasoning_ended,
        reasoning_parser_kwargs: (text_request.reasoning_parser_kwargs
            != ReasoningParserKwargs::default())
        .then_some(text_request.reasoning_parser_kwargs),
        other: Default::default(),
    };
    validate_generate_request(&request)?;
    Ok(request)
}

/// Move KV/EC transfer params out of `vllm_xargs`.
///
/// Render emits them only as top-level `GenerateRequest` fields, like Python.
/// Generate merges them back into `vllm_xargs` for the engine.
fn hoist_transfer_params(
    xargs: &mut Option<HashMap<String, Value>>,
    key: &str,
) -> Option<HashMap<String, Value>> {
    let map = xargs.as_mut()?;
    let params = match map.remove(key)? {
        Value::Object(params) => params.into_iter().collect(),
        // Only an object fits the top-level field; keep anything else where
        // the request put it.
        other => {
            map.insert(key.to_owned(), other);
            return None;
        }
    };
    if map.is_empty() {
        *xargs = None;
    }
    Some(params)
}

pub(crate) struct LoweredChatRender {
    pub(crate) chat_request: ChatRequest,
    pub(crate) model: String,
}

pub(crate) async fn lower_chat_render_request<S: RenderContext>(
    state: &S,
    body: ChatCompletionRequest,
    headers: &HeaderMap,
) -> Result<LoweredChatRender, ApiError> {
    let requested_model = body.model.as_deref().filter(|model| !model.is_empty());
    let lora_resolution = state.resolve_model(requested_model).await;
    let model = requested_model.unwrap_or(lora_resolution.model_names.primary()).to_string();

    let request_context =
        resolve_request_context(headers, "chatcmpl-", body.request_id.as_deref())?;

    let chat_request = lower_chat_request(body, &lora_resolution, request_context)?;
    validate_max_output_tokens(
        "max_completion_tokens",
        chat_request.sampling_params.max_tokens,
        state.text_processor().max_model_len(),
    )?;

    Ok(LoweredChatRender {
        chat_request,
        model,
    })
}

struct ChatRenderOptions {
    model: String,
    n: Option<u32>,
    stream: bool,
    stream_options: Option<StreamOptions>,
    return_token_ids: Option<bool>,
    mm_payload: MmPayload,
    render_request_type: Option<RenderRequestType>,
    error_context: &'static str,
}

/// Response body wrapper that keeps the multimodal render permit held until
/// the response body is fully streamed or dropped.
struct PermittedBody {
    inner: Body,
    _permit: OwnedSemaphorePermit,
}

impl http_body::Body for PermittedBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

/// Prepare, lower, and serialize a chat-shaped render request, bounding
/// concurrent multimodal preparation, base64 JSON serialization, and response
/// body streaming/retention.
async fn finish_chat_render<S: RenderContext>(
    state: &S,
    chat_request: ChatRequest,
    options: ChatRenderOptions,
) -> Result<Response, ApiError> {
    let render_start = options.render_request_type.map(|_| Instant::now());
    let permit = if chat_request.has_multimodal() {
        Some(
            Arc::clone(state.mm_render_semaphore())
                .acquire_owned()
                .await
                .map_err(|_| server_error!("mm render semaphore closed"))?,
        )
    } else {
        None
    };
    let text_request = state
        .chat_processor()
        // The parallel samples of `n` are the generate request's to fan out;
        // its output grammar is the same for every sample.
        .prepare_for_render(chat_request, NonZeroU32::MIN, state.text_processor())
        .await
        .map_err(|error| chat_request_error(options.error_context, error))?
        .text_request;
    let prepared = prepare_render_request(state, text_request)?;
    if let (Some(request_type), Some(start)) = (options.render_request_type, render_start) {
        state.observe_render_duration(request_type, start);
    }
    let generate_request = lower_render_request(
        prepared,
        options.model,
        options.n,
        options.stream,
        options.stream_options,
        options.return_token_ids,
        options.mm_payload,
    )?;
    let response = Json(generate_request).into_response();
    Ok(match permit {
        Some(permit) => response.map(|inner| {
            Body::new(PermittedBody {
                inner,
                _permit: permit,
            })
        }),
        None => response,
    })
}

/// `/v1/chat/completions/render` on both the render-only server and, with
/// `--enable-scale-out`, the engine-backed server.
pub(crate) async fn render_chat<S: RenderContext>(
    State(state): State<Arc<S>>,
    headers: HeaderMap,
    Json(body): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let n = body.n;
    let stream = body.stream;
    let stream_options = body.stream_options.clone();
    let return_token_ids = body.return_token_ids;
    let mm_payload = resolve_mm_payload(body.mm_payload, body.return_mm_kwargs);
    let LoweredChatRender {
        chat_request,
        model,
    } = lower_chat_render_request(state.as_ref(), body, &headers).await?;
    finish_chat_render(
        state.as_ref(),
        chat_request,
        ChatRenderOptions {
            model,
            n,
            stream,
            stream_options,
            return_token_ids,
            mm_payload,
            render_request_type: Some(RenderRequestType::Chat),
            error_context: "failed to prepare render chat request",
        },
    )
    .await
}

/// Which multimodal payload render returns: `mm_payload`, else the deprecated
/// `return_mm_kwargs` alias (`false` is `none`).
fn resolve_mm_payload(mm_payload: Option<MmPayload>, return_mm_kwargs: Option<bool>) -> MmPayload {
    mm_payload.unwrap_or(match return_mm_kwargs {
        Some(false) => MmPayload::None,
        _ => MmPayload::Tensors,
    })
}

/// A Messages request plus the render options Python's Messages request also
/// carries.
#[derive(Deserialize)]
pub(crate) struct MessagesRenderRequest {
    #[serde(flatten, deserialize_with = "crate::utils::json::flattened")]
    request: MessagesRequest,
    mm_payload: Option<MmPayload>,
    return_mm_kwargs: Option<bool>,
}

/// `/v1/messages/render` on both the render-only server and, with
/// `--enable-scale-out`, the engine-backed server. The body is lowered by the
/// `/v1/messages` route's own conversion, so the tokens are the ones that route
/// prefills. Like Python, which renders the chat request that conversion
/// produces, the request id has the chat prefix and a streamed request asks for
/// usage.
pub(crate) async fn render_messages<S: RenderContext>(
    State(state): State<Arc<S>>,
    headers: HeaderMap,
    Json(MessagesRenderRequest {
        request,
        mm_payload,
        return_mm_kwargs,
    }): Json<MessagesRenderRequest>,
) -> Result<Response, ApiError> {
    let model = request.model().to_string();
    let lora_resolution = state.resolve_model(Some(&model)).await;
    let request_context = resolve_request_context(&headers, "chatcmpl-", None)?;
    let chat_request = prepare_messages_request(request, &lora_resolution, request_context)?;
    validate_max_output_tokens(
        "max_tokens",
        chat_request.sampling_params.max_tokens,
        state.text_processor().max_model_len(),
    )?;
    let stream = chat_request.intermediate;
    // Python renders the chat request the Messages conversion produces.
    finish_chat_render(
        state.as_ref(),
        chat_request,
        ChatRenderOptions {
            model,
            n: None,
            stream,
            stream_options: stream.then_some(StreamOptions {
                include_usage: Some(true),
                continuous_usage_stats: Some(true),
            }),
            return_token_ids: None,
            mm_payload: resolve_mm_payload(mm_payload, return_mm_kwargs),
            render_request_type: Some(RenderRequestType::Chat),
            error_context: "failed to prepare render Messages request",
        },
    )
    .await
}

/// A Responses request plus the render options Python's Responses request also
/// carries.
#[derive(Deserialize)]
pub(crate) struct ResponsesRenderRequest {
    #[serde(flatten, deserialize_with = "crate::utils::json::flattened")]
    request: ResponsesRequest,
    mm_payload: Option<MmPayload>,
    return_mm_kwargs: Option<bool>,
}

/// `/v1/responses/render` on both the render-only server and, with
/// `--enable-scale-out`, the engine-backed server. The body is lowered by the
/// `/v1/responses` route's own conversion, so the tokens are the ones that
/// route prefills. Like Python, the request id has the `resp_` prefix, a
/// streamed request carries no `stream_options`, and `previous_response_id` is
/// a 400 because render is stateless.
pub(crate) async fn render_responses<S: RenderContext>(
    State(state): State<Arc<S>>,
    headers: HeaderMap,
    Json(ResponsesRenderRequest {
        request,
        mm_payload,
        return_mm_kwargs,
    }): Json<ResponsesRenderRequest>,
) -> Result<Response, ApiError> {
    if request.previous_response_id.is_some() {
        bail_invalid_request!(
            param = "previous_response_id",
            "previous_response_id is not supported by the stateless render endpoint."
        );
    }
    let requested_model = request.model.as_deref().filter(|model| !model.is_empty());
    let lora_resolution = state.resolve_model(requested_model).await;
    let model = requested_model.unwrap_or(lora_resolution.model_names.primary()).to_string();
    let request_context =
        resolve_request_context(&headers, "resp_", request.request_id.as_deref())?;
    let chat_request =
        prepare_responses_request(request, &lora_resolution, request_context)?.chat_request;
    validate_max_output_tokens(
        "max_output_tokens",
        chat_request.sampling_params.max_tokens,
        state.text_processor().max_model_len(),
    )?;
    let stream = chat_request.intermediate;
    // Like Python's `render_responses`, this records no render duration.
    finish_chat_render(
        state.as_ref(),
        chat_request,
        ChatRenderOptions {
            model,
            n: None,
            stream,
            stream_options: None,
            return_token_ids: None,
            mm_payload: resolve_mm_payload(mm_payload, return_mm_kwargs),
            render_request_type: None,
            error_context: "failed to prepare render Responses request",
        },
    )
    .await
}

/// `/v1/completions/render` on both the render-only server and, with
/// `--enable-scale-out`, the engine-backed server.
pub(crate) async fn render_completion<S: RenderContext>(
    State(state): State<Arc<S>>,
    headers: HeaderMap,
    Json(body): Json<CompletionRequest>,
) -> Result<Json<Vec<GenerateRequest>>, ApiError> {
    let requested_model = body.model.as_deref().filter(|model| !model.is_empty());
    let lora_resolution = state.resolve_model(requested_model).await;
    let model = requested_model.unwrap_or(lora_resolution.model_names.primary()).to_string();
    let n = body.n;
    let stream = body.stream;
    let stream_options = body.stream_options.clone();
    let return_token_ids = body.return_token_ids;
    let request_context = resolve_request_context(&headers, "cmpl-", body.request_id.as_deref())?;
    let render_start = Instant::now();
    let text_requests =
        lower_completion_request(body, &lora_resolution, request_context, state.as_ref())?;
    for text_request in &text_requests {
        validate_max_output_tokens(
            "max_tokens",
            text_request.sampling_params.max_tokens,
            state.text_processor().max_model_len(),
        )?;
    }
    // Like Python, one generate request per prompt.
    let generate_requests = text_requests
        .into_iter()
        .map(|text_request| {
            lower_render_request(
                prepare_render_request(state.as_ref(), text_request)?,
                model.clone(),
                n,
                stream,
                stream_options.clone(),
                return_token_ids,
                MmPayload::Tensors,
            )
        })
        .collect::<Result<_, _>>()?;
    // Like Python, one render per request, however many prompts it has.
    state.observe_render_duration(RenderRequestType::Completion, render_start);
    Ok(Json(generate_requests))
}
