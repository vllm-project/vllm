// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use asynk_strim_attr::{TryYielder, try_stream};
use futures::{Stream, StreamExt as _, pin_mut};
use thiserror_ext::AsReport as _;
use tonic::{Request, Response, Status};
use tracing::{Span, info, info_span, warn};
use tracing_futures::Instrument as _;
use uuid::Uuid;
use vllm_engine_core_client::protocol::lora::LoraRequest;
use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
use vllm_llm::{EngineTask, PoolingTask, current_unix_timestamp_secs};
use vllm_text::{
    DecodedTextEvent, Prompt, SampledDelta, TextOutputStream, TextOutputStreamExt as _, TextRequest,
};

use super::convert::{self, ResponseOpts};
use super::{InferenceServer, pb};
use crate::state::AppState;

pub(crate) type InferenceGrpcService = InferenceServer<InferenceServiceImpl>;

const DATA_PARALLEL_RANK_METADATA_KEY: &str = "x-data-parallel-rank";

/// gRPC inference service backed by the shared application state.
pub struct InferenceServiceImpl {
    state: Arc<AppState>,
}

struct PreparedGrpcRequest {
    text_request: TextRequest,
    request_span: Span,
    started_at: Instant,
}

/// Keep producer metadata for matching EC items; leave unmatched inputs intact.
fn apply_encoder_cache_placeholders(text_request: &mut TextRequest) {
    let is_decode_kv_consumer = text_request
        .sampling_params
        .vllm_xargs
        .as_ref()
        .and_then(|args| args.get("kv_transfer_params"))
        .and_then(|params| params.get("do_remote_prefill"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let ec_items = text_request
        .sampling_params
        .vllm_xargs
        .as_ref()
        .and_then(|args| args.get("ec_transfer_params"))
        .and_then(|params| params.get("ec_items"))
        .and_then(serde_json::Value::as_array)
        .cloned();

    // Decode uses EC metadata only to prepare the prompt; EngineCore consumes KV.
    if is_decode_kv_consumer && let Some(args) = text_request.sampling_params.vllm_xargs.as_mut() {
        args.remove("ec_transfer_params");
    }

    let Some(ec_items) = ec_items else {
        return;
    };
    let Some(features) = text_request.mm_features.as_mut() else {
        return;
    };
    let ec_items_by_hash: std::collections::HashMap<_, _> = ec_items
        .iter()
        .filter_map(serde_json::Value::as_object)
        .filter_map(|item| {
            item.get("mm_hash")
                .and_then(serde_json::Value::as_str)
                .map(|mm_hash| (mm_hash, item))
        })
        .collect();

    for feature in features.iter_mut() {
        let Some(item) = ec_items_by_hash.get(feature.identifier.as_str()) else {
            continue;
        };
        let Some(data) = feature.data.as_mut() else {
            continue;
        };
        let metadata_keys: Vec<_> = data
            .keys()
            .filter(|key| key.as_str() != "mm_hash" && item.contains_key(key.as_str()))
            .cloned()
            .collect();
        if metadata_keys.is_empty() {
            continue;
        }
        data.retain(|key, _| metadata_keys.contains(key));
    }
}

impl InferenceServiceImpl {
    pub fn new(state: Arc<AppState>) -> Self {
        Self { state }
    }

    async fn prepare_request(
        &self,
        mut proto_request: pb::GenerateRequest,
        data_parallel_rank: Option<u32>,
        stream: bool,
        rpc: &'static str,
    ) -> Result<PreparedGrpcRequest, Status> {
        let started_at = Instant::now();
        let arrival_time = current_unix_timestamp_secs();
        if proto_request.request_id.is_empty() {
            proto_request.request_id = Uuid::new_v4().to_string();
        }
        let request_id = proto_request.request_id.clone();
        let model = if proto_request.model.is_empty() {
            self.state.primary_model_name().to_string()
        } else {
            proto_request.model.clone()
        };
        let lora_name = proto_request.lora_name.clone();
        let media_count = proto_request.media.len();
        let request_span = info_span!(
            "grpc_inference",
            %request_id,
            rpc,
            %model,
            %lora_name,
            media_count,
            ?data_parallel_rank,
        );
        info!(parent: &request_span, "gRPC inference request received");

        let result = async {
            let media = std::mem::take(&mut proto_request.media);
            let media_io_kwargs = proto_request.media_io_kwargs.take();
            let mut text_request =
                convert::to_text_request(proto_request, stream, &self.state.base_model_names())?;
            text_request.arrival_time = Some(arrival_time);
            text_request.data_parallel_rank = data_parallel_rank;

            text_request.lora_request = self.resolve_lora(&lora_name).await?;

            let media = super::media::from_proto(media, media_io_kwargs.as_ref())?;
            if !media.is_empty() {
                let Prompt::TokenIds(mut token_ids) = text_request.prompt else {
                    return Err(Status::invalid_argument(
                        "multimodal gRPC requests must provide token_ids input",
                    ));
                };
                let mm_features = self
                    .state
                    .chat
                    .prepare_media(media, &mut token_ids)
                    .await
                    .map_err(chat_error_to_status)?;
                text_request.prompt = Prompt::TokenIds(token_ids);
                text_request.mm_features = mm_features;
            }
            apply_encoder_cache_placeholders(&mut text_request);

            Ok(text_request)
        }
        .instrument(request_span.clone())
        .await;

        let text_request = match result {
            Ok(text_request) => text_request,
            Err(status) => {
                warn!(
                    parent: &request_span,
                    grpc_code = ?status.code(),
                    elapsed_ms = started_at.elapsed().as_millis() as u64,
                    error = %status.message(),
                    "gRPC inference request preparation failed"
                );
                return Err(status);
            }
        };

        Ok(PreparedGrpcRequest {
            text_request,
            request_span,
            started_at,
        })
    }

    /// Resolve a loaded LoRA adapter by name; empty selects the base model.
    async fn resolve_lora(&self, lora_name: &str) -> Result<Option<LoraRequest>, Status> {
        if lora_name.is_empty() {
            return Ok(None);
        }
        if !self.state.llm().info().supports_lora {
            return Err(Status::failed_precondition(
                "engine was not started with LoRA enabled",
            ));
        }
        let resolution = self.state.resolve_model_with_loras(Some(lora_name)).await;
        let lora_request = resolution.lora_request.ok_or_else(|| {
            Status::not_found(format!("LoRA adapter `{lora_name}` is not loaded"))
        })?;
        Ok(Some(lora_request))
    }
}

fn data_parallel_rank_from_metadata<T>(request: &Request<T>) -> Result<Option<u32>, Status> {
    let Some(value) = request.metadata().get(DATA_PARALLEL_RANK_METADATA_KEY) else {
        return Ok(None);
    };
    let value = value.to_str().map_err(|_| {
        Status::invalid_argument("x-data-parallel-rank metadata must be an unsigned 32-bit integer")
    })?;
    value.trim().parse::<u32>().map(Some).map_err(|_| {
        Status::invalid_argument("x-data-parallel-rank metadata must be an unsigned 32-bit integer")
    })
}

#[tonic::async_trait]
impl pb::inference_server::Inference for InferenceServiceImpl {
    type GenerateStreamStream =
        Pin<Box<dyn Stream<Item = Result<pb::GenerateResponse, Status>> + Send>>;

    /// Unary generate: collect all output and return a single response.
    async fn generate(
        &self,
        request: Request<pb::GenerateRequest>,
    ) -> Result<Response<pb::GenerateResponse>, Status> {
        let data_parallel_rank = data_parallel_rank_from_metadata(&request)?;
        let proto_req = request.into_inner();
        let response_opts = ResponseOpts::from_proto(proto_req.response.as_ref());
        let PreparedGrpcRequest {
            text_request,
            request_span,
            started_at,
        } = self.prepare_request(proto_req, data_parallel_rank, false, "Generate").await?;

        let stream = self
            .state
            .chat
            .text()
            .generate(text_request)
            .instrument(request_span.clone())
            .await
            .map_err(|error| log_text_error(&request_span, started_at, "submission", error))?;

        let collected = stream
            .collect_output()
            .instrument(request_span.clone())
            .await
            .map_err(|error| log_text_error(&request_span, started_at, "collection", error))?;
        // Build the single aggregated response.
        let prompt_info = convert::to_prompt_info(
            &collected.prompt_token_ids,
            collected.prompt_logprobs.as_ref(),
            &response_opts,
        );

        let finish_info = vllm_text::Finished {
            usage: collected.usage,
            finish_reason: collected.finish_reason,
            kv_transfer_params: collected.kv_transfer_params.map(Box::new),
            ec_transfer_params: collected.ec_transfer_params.map(Box::new),
            spec_decode_metrics: collected.spec_decode_metrics,
            weight_versions: collected.weight_versions,
            routed_experts: collected.routed_experts.map(Box::new),
            timestamps: collected.timestamps,
        };

        let outputs = convert::to_sequence_output(
            &collected.text,
            &collected.token_ids,
            collected.logprobs.as_ref(),
            Some(&finish_info),
            collected.sampling_mask.as_ref(),
            &response_opts,
        )?;
        info!(
            parent: &request_span,
            elapsed_ms = started_at.elapsed().as_millis() as u64,
            "gRPC inference request completed"
        );

        Ok(Response::new(pb::GenerateResponse {
            prompt_info: Some(prompt_info),
            outputs: Some(outputs),
        }))
    }

    /// Streaming generate: yield incremental responses as tokens are produced.
    async fn generate_stream(
        &self,
        request: Request<pb::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStreamStream>, Status> {
        let data_parallel_rank = data_parallel_rank_from_metadata(&request)?;
        let proto_req = request.into_inner();
        let response_opts = ResponseOpts::from_proto(proto_req.response.as_ref());
        let PreparedGrpcRequest {
            text_request,
            request_span,
            started_at,
        } = self
            .prepare_request(proto_req, data_parallel_rank, true, "GenerateStream")
            .await?;

        let stream = self
            .state
            .chat
            .text()
            .generate(text_request)
            .instrument(request_span.clone())
            .await
            .map_err(|error| log_text_error(&request_span, started_at, "submission", error))?;

        let response_stream =
            generate_stream_responses(stream, response_opts, request_span.clone(), started_at)
                .instrument(request_span);
        Ok(Response::new(Box::pin(response_stream)))
    }

    /// Unary embed: pool one prompt into one vector.
    async fn embed(
        &self,
        request: Request<pb::EmbedRequest>,
    ) -> Result<Response<pb::EmbedResponse>, Status> {
        // Like the HTTP router, which serves `/v1/embeddings` only for such models.
        let embed_task = EngineTask::Pooling(PoolingTask::Embed);
        if !self.state.llm().info().supported_tasks.contains(&embed_task) {
            return Err(Status::unimplemented(
                "the served model does not support the `embed` task",
            ));
        }
        let data_parallel_rank = data_parallel_rank_from_metadata(&request)?;
        let mut proto_request = request.into_inner();
        let started_at = Instant::now();
        let arrival_time = current_unix_timestamp_secs();
        if proto_request.request_id.is_empty() {
            proto_request.request_id = Uuid::new_v4().to_string();
        }
        let request_span = info_span!(
            "grpc_inference",
            request_id = %proto_request.request_id,
            rpc = "Embed",
            model = %proto_request.model,
            lora_name = %proto_request.lora_name,
            ?data_parallel_rank,
        );
        info!(parent: &request_span, "gRPC inference request received");

        let result: Result<_, Status> = async {
            let lora_request = self.resolve_lora(&proto_request.lora_name).await?;
            let mut embedding_request =
                convert::to_embedding_request(proto_request, &self.state.base_model_names())?;
            embedding_request.lora_request = lora_request;
            embedding_request.data_parallel_rank = data_parallel_rank;
            embedding_request.arrival_time = Some(arrival_time);
            let output = self
                .state
                .chat
                .text()
                .embed(embedding_request)
                .await
                .map_err(text_error_to_status)?;
            Ok(pb::EmbedResponse {
                num_prompt_tokens: output.prompt_token_ids.len() as u32,
                num_cached_tokens: output.cached_token_count as u32,
                embedding: output.embedding,
            })
        }
        .instrument(request_span.clone())
        .await;

        let elapsed_ms = started_at.elapsed().as_millis() as u64;
        match &result {
            Ok(_) => info!(parent: &request_span, elapsed_ms, "gRPC inference request completed"),
            Err(status) => warn!(
                parent: &request_span,
                grpc_code = ?status.code(),
                elapsed_ms,
                error = %status.message(),
                "gRPC inference request failed"
            ),
        }
        result.map(Response::new)
    }
}

/// Convert one decoded text stream into gRPC streaming responses.
///
/// The response body owns the generation stream, so a client disconnect drops
/// it and aborts the request in the engine, even before any output arrives.
#[try_stream]
async fn generate_stream_responses(
    stream: impl TextOutputStream,
    response_opts: ResponseOpts,
    request_span: Span,
    started_at: Instant,
    mut y: TryYielder<pb::GenerateResponse, Status>,
) -> Result<(), Status> {
    pin_mut!(stream);
    // The terminal output carries the whole request's rows.
    let mut sampling_mask: Option<SamplingMask> = None;

    while let Some(event) = stream.next().await {
        let response = match event {
            Err(error) => Err(log_text_error(&request_span, started_at, "stream", error)),
            Ok(DecodedTextEvent::Start {
                prompt_token_ids,
                prompt_logprobs,
                ..
            }) => {
                let prompt_info = convert::to_prompt_info(
                    &prompt_token_ids,
                    prompt_logprobs.as_ref(),
                    &response_opts,
                );
                Ok(pb::GenerateResponse {
                    prompt_info: Some(prompt_info),
                    outputs: None,
                })
            }
            Ok(DecodedTextEvent::TextDelta {
                decoded,
                sampled:
                    SampledDelta {
                        token_ids,
                        logprobs,
                        sampling_mask: delta_sampling_mask,
                        ..
                    },
                finished,
            }) => {
                if let Some(mut mask) = delta_sampling_mask {
                    sampling_mask.get_or_insert_default().rows.append(&mut mask.rows);
                }
                convert::to_sequence_output(
                    &decoded.text,
                    &token_ids,
                    logprobs.as_ref(),
                    finished.as_deref(),
                    sampling_mask.as_ref().filter(|_| finished.is_some()),
                    &response_opts,
                )
                .map(|outputs| pb::GenerateResponse {
                    prompt_info: None,
                    outputs: Some(outputs),
                })
            }
        };
        y.yield_ok(response?).await;
    }
    info!(
        parent: &request_span,
        elapsed_ms = started_at.elapsed().as_millis() as u64,
        "gRPC inference stream closed"
    );
    Ok(())
}

pub(super) fn text_error_to_status(error: vllm_text::Error) -> Status {
    // Like a generation that finishes with an engine error, report the
    // engine's message for errors the client can act on.
    if let vllm_text::Error::Llm(vllm_llm::Error::EngineRequestFailed {
        error: Some(engine_error),
        ..
    }) = &error
        && (engine_error.is_validation_error() || engine_error.retryable)
    {
        return kind_to_status(error.kind(), engine_error.message.clone());
    }
    kind_to_status(error.kind(), error.to_report_string())
}

/// Like [`text_error_to_status`], for the chat pipeline, which wraps the text
/// errors. A media URL that cannot be fetched is the client's, as over HTTP.
pub(super) fn chat_error_to_status(error: vllm_chat::Error) -> Status {
    if error.is_unfetchable_media() {
        return Status::invalid_argument(error.to_report_string());
    }
    kind_to_status(error.kind(), error.to_report_string())
}

fn kind_to_status(kind: vllm_text::ErrorKind, message: String) -> Status {
    match kind {
        vllm_text::ErrorKind::InvalidRequest { .. } => Status::invalid_argument(message),
        vllm_text::ErrorKind::Unavailable => Status::unavailable(message),
        vllm_text::ErrorKind::Internal => Status::internal(message),
    }
}

fn log_text_error(
    request_span: &Span,
    started_at: Instant,
    phase: &'static str,
    error: vllm_text::Error,
) -> Status {
    let status = text_error_to_status(error);
    warn!(
        parent: request_span,
        phase,
        grpc_code = ?status.code(),
        elapsed_ms = started_at.elapsed().as_millis() as u64,
        error = %status.message(),
        "gRPC inference request failed"
    );
    status
}

#[cfg(test)]
mod tests {
    use futures::{TryStreamExt as _, stream};
    use vllm_text::{DecodedText, FinishReason, Finished};

    use super::*;

    #[test]
    fn llm_errors_map_to_status_codes() {
        let code = |error| text_error_to_status(vllm_text::Error::Llm(error)).code();
        let message = "no engine can take the request".to_string();
        assert_eq!(
            code(vllm_llm::Error::Unavailable {
                message: message.clone()
            }),
            tonic::Code::Unavailable
        );
        assert_eq!(
            code(vllm_llm::Error::RemoteInvalidRequest { message }),
            tonic::Code::InvalidArgument
        );
    }

    /// The terminal output carries the sampling-mask rows of every update, and
    /// earlier outputs none.
    #[tokio::test]
    async fn stream_sends_whole_sampling_mask_on_terminal_output() {
        let delta = |token_id: u32, finished: Option<Finished>| DecodedTextEvent::TextDelta {
            decoded: DecodedText::default(),
            sampled: SampledDelta {
                timestamp: 0.0,
                token_ids: vec![token_id],
                logprobs: None,
                sampling_mask: Some(SamplingMask {
                    rows: vec![vec![token_id]],
                }),
            },
            finished: finished.map(Box::new),
        };
        let finished = Finished {
            usage: Default::default(),
            finish_reason: FinishReason::Length,
            kv_transfer_params: None,
            ec_transfer_params: None,
            spec_decode_metrics: None,
            weight_versions: None,
            routed_experts: None,
            timestamps: Default::default(),
        };
        let events = stream::iter([Ok(delta(1, None)), Ok(delta(2, Some(finished)))]);

        let masks: Vec<_> = generate_stream_responses(
            events,
            ResponseOpts::default(),
            Span::none(),
            Instant::now(),
        )
        .map_ok(|response| response.outputs.expect("outputs").sampling_mask)
        .try_collect()
        .await
        .expect("stream");

        assert_eq!(
            masks,
            [
                vec![],
                vec![pb::TokenIds { ids: vec![1] }, pb::TokenIds { ids: vec![2] }]
            ]
        );
    }
}
