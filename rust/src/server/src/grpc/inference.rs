// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use asynk_strim_attr::{TryYielder, try_stream};
use futures::{Stream, StreamExt as _, pin_mut};
use thiserror_ext::AsReport as _;
use tonic::{Request, Response, Status};
use tracing::{Instrument as _, Span, info, info_span, warn};
use uuid::Uuid;
<<<<<<< HEAD
use vllm_engine_core_client::protocol::multimodal::MmModality;
use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
use vllm_engine_core_client::protocol::tensor::{WireArrayData, WireTensor};
use vllm_llm::current_unix_timestamp_secs;
=======
use vllm_chat::multimodal::MmCachePins;
use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
use vllm_llm::{MmInputs, current_unix_timestamp_secs};
>>>>>>> origin/main
use vllm_text::{
    DecodedTextEvent, Prompt, SampledDelta, TextOutputStream, TextOutputStreamExt as _, TextRequest,
};

use super::convert::{self, ResponseOpts};
use super::{InferenceServer, pb};
use crate::state::AppState;
use crate::utils::InstrumentStreamExt as _;

pub(crate) type InferenceGrpcService = InferenceServer<InferenceServiceImpl>;

const DATA_PARALLEL_RANK_METADATA_KEY: &str = "x-data-parallel-rank";

/// gRPC inference service backed by the shared application state.
pub struct InferenceServiceImpl {
    state: Arc<AppState>,
}

struct PreparedGrpcRequest {
    text_request: TextRequest,
    /// `PromptInfo.media`, taken before the features move into the engine
    /// request.
    prompt_media: Vec<pb::MediaItem>,
    /// Keeps the shm cache items of `text_request`'s media until it is submitted.
    mm_cache: Option<MmCachePins>,
    request_span: Span,
    started_at: Instant,
}

impl InferenceServiceImpl {
    pub fn new(state: Arc<AppState>) -> Self {
        Self { state }
    }

    async fn prepare_request(
        &self,
        mut proto_request: pb::GenerateRequest,
        response_opts: &ResponseOpts,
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

        let mm_cache = self.state.chat.mm_cache_pins();
        let result = async {
            let media = std::mem::take(&mut proto_request.media);
            let media_io = super::media::media_io(proto_request.media_io_kwargs.take().as_ref())?;
            let media_options = super::media::options_from_proto(
                proto_request.mm_processor_kwargs.take(),
                &media_io,
            );
            if !self.state.api_server_options.trust_request_mm_kwargs && !media_options.is_empty() {
                return Err(Status::invalid_argument(
                    "per-request mm_processor_kwargs and media_io_kwargs.video.num_frames are \
                     disabled; start the server with --trust-request-mm-kwargs",
                ));
            }
            let mut text_request =
                convert::to_text_request(proto_request, stream, &self.state.base_model_names())?;
            text_request.arrival_time = Some(arrival_time);
            text_request.data_parallel_rank = data_parallel_rank;

            if !lora_name.is_empty() {
                if !self.state.llm().info().supports_lora {
                    return Err(Status::failed_precondition(
                        "engine was not started with LoRA enabled",
                    ));
                }
                let resolution = self.state.resolve_model_with_loras(Some(&lora_name)).await;
                text_request.lora_request = Some(resolution.lora_request.ok_or_else(|| {
                    Status::not_found(format!("LoRA adapter `{lora_name}` is not loaded"))
                })?);
            }

            let media = super::media::from_proto(
                media,
                media_io.fps,
                self.state.llm().info().allow_missing_mm_embeddings,
            )?;
            if !media.is_empty() {
                let Prompt::TokenIds(mut token_ids) = text_request.prompt else {
                    return Err(Status::invalid_argument(
                        "multimodal gRPC requests must provide token_ids input",
                    ));
                };
                let mm_features = self
                    .state
                    .chat
<<<<<<< HEAD
                    .prepare_media_with_options(media, &media_options, &mut token_ids)
                    .await
                    .map_err(|error| {
                        if error.is_request_validation_error() {
                            Status::invalid_argument(error.to_report_string())
                        } else {
                            Status::internal(error.to_report_string())
                        }
                    })?;
=======
                    .prepare_media(media, &mut token_ids, mm_cache.as_ref())
                    .await
                    .map_err(chat_error_to_status)?;
>>>>>>> origin/main
                text_request.prompt = Prompt::TokenIds(token_ids);
                text_request.mm_inputs = mm_features.map(MmInputs::Features);
            }
            let prompt_media = match &text_request.mm_inputs {
                Some(MmInputs::Features(features)) if response_opts.prompt_media => features
                    .iter()
                    .map(|feature| super::media::feature_to_proto(feature.cpu_subset()))
                    .collect::<Result<_, _>>()?,
                _ => Vec::new(),
            };
            Ok((text_request, prompt_media))
        }
        .instrument(request_span.clone())
        .await;

        let (text_request, prompt_media) = match result {
            Ok(prepared) => prepared,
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
            prompt_media,
            mm_cache,
            request_span,
            started_at,
        })
    }
}

fn prompt_placeholders(text_request: &TextRequest) -> Vec<pb::PromptPlaceholder> {
    text_request
        .mm_features
        .iter()
        .flatten()
        .map(|feature| pb::PromptPlaceholder {
            modality: match feature.modality {
                MmModality::Image => pb::Modality::Image,
                MmModality::Audio => pb::Modality::Audio,
                MmModality::Video => pb::Modality::Video,
            } as i32,
            mm_hash: feature
                .mm_hash
                .clone()
                .filter(|hash| !hash.is_empty())
                .unwrap_or_else(|| feature.identifier.clone()),
            offset: u64::try_from(feature.mm_position.offset).unwrap_or(u64::MAX),
            length: u64::try_from(feature.mm_position.length).unwrap_or(u64::MAX),
            is_embed: is_embed_mask(feature.mm_position.is_embed.as_ref()),
            identifier: feature.identifier.clone(),
        })
        .collect()
}

/// An all-true mask is sent as empty, which the consumer reads as "every
/// position takes an embedding".
fn is_embed_mask(mask: Option<&WireTensor>) -> Vec<bool> {
    let Some(WireArrayData::RawView(bytes)) = mask.map(|mask| &mask.data) else {
        return Vec::new();
    };
    if bytes.iter().all(|&byte| byte != 0) {
        return Vec::new();
    }
    bytes.iter().map(|&byte| byte != 0).collect()
}

#[cfg(test)]
mod placeholder_tests {
    use super::*;

    #[test]
    fn all_true_masks_are_sent_empty_and_partial_masks_verbatim() {
        let all = WireTensor::from_bool(vec![2], vec![true, true]).unwrap();
        assert!(is_embed_mask(Some(&all)).is_empty());
        let partial = WireTensor::from_bool(vec![3], vec![false, true, false]).unwrap();
        assert_eq!(is_embed_mask(Some(&partial)), [false, true, false]);
        assert!(is_embed_mask(None).is_empty());
    }
}

fn data_parallel_rank_from_metadata(
    request: &Request<pb::GenerateRequest>,
) -> Result<Option<u32>, Status> {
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
            prompt_media,
            mm_cache,
            request_span,
            started_at,
        } = self
            .prepare_request(
                proto_req,
                &response_opts,
                data_parallel_rank,
                false,
                "Generate",
            )
            .await?;

        let mm_placeholders = prompt_placeholders(&text_request);
        let stream = self
            .state
            .chat
            .text()
            .generate(text_request)
            .instrument(request_span.clone())
            .await
            .map_err(|error| log_text_error(&request_span, started_at, "submission", error))?;
        drop(mm_cache);

        let collected = stream
            .collect_output()
            .instrument(request_span.clone())
            .await
            .map_err(|error| log_text_error(&request_span, started_at, "collection", error))?;
        // Build the single aggregated response.
        let mut prompt_info = convert::to_prompt_info(
            &collected.prompt_token_ids,
            collected.prompt_logprobs.as_ref(),
            collected.usage.prompt_cache_usage,
            prompt_media,
            &response_opts,
        );
        prompt_info.mm_placeholders = mm_placeholders;

        let finish_info = vllm_text::Finished {
            usage: collected.usage,
            finish_reason: collected.finish_reason,
            kv_transfer_params: collected.kv_transfer_params.map(Box::new),
            ec_transfer_params: collected.ec_transfer_params.map(Box::new),
            spec_decode_metrics: collected.spec_decode_metrics,
            weight_versions: collected.weight_versions,
            routed_experts: collected.routed_experts.map(Box::new),
            aux_objects: collected.aux_objects,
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
            prefill_progress: None,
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
            prompt_media,
            mm_cache,
            request_span,
            started_at,
        } = self
            .prepare_request(
                proto_req,
                &response_opts,
                data_parallel_rank,
                true,
                "GenerateStream",
            )
            .await?;

        let mm_placeholders = prompt_placeholders(&text_request);
        let stream = self
            .state
            .chat
            .text()
            .generate(text_request)
            .instrument(request_span.clone())
            .await
            .map_err(|error| log_text_error(&request_span, started_at, "submission", error))?;
        drop(mm_cache);

        let response_stream = generate_stream_responses(
            stream,
            response_opts,
<<<<<<< HEAD
            request_span.clone(),
            started_at,
            mm_placeholders,
        )
        .instrument(request_span);
=======
            prompt_media,
            request_span.clone(),
            started_at,
        )
        .instrument_stream(request_span);
>>>>>>> origin/main
        Ok(Response::new(Box::pin(response_stream)))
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
    mut prompt_media: Vec<pb::MediaItem>,
    request_span: Span,
    started_at: Instant,
    mm_placeholders: Vec<pb::PromptPlaceholder>,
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
                prompt_cache_usage,
                prompt_logprobs,
                ..
            }) => {
                let mut prompt_info = convert::to_prompt_info(
                    &prompt_token_ids,
                    prompt_logprobs.as_ref(),
                    prompt_cache_usage,
                    std::mem::take(&mut prompt_media),
                    &response_opts,
                );
                prompt_info.mm_placeholders = mm_placeholders.clone();
                Ok(pb::GenerateResponse {
                    prompt_info: Some(prompt_info),
                    outputs: None,
                    prefill_progress: None,
                })
            }
            Ok(DecodedTextEvent::PrefillProgress(progress)) => Ok(pb::GenerateResponse {
                prompt_info: None,
                outputs: None,
                prefill_progress: Some(pb::PrefillProgress {
                    remaining_prefill_tokens: progress,
                }),
            }),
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
                    prefill_progress: None,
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
    kind_to_status(error.kind(), error.to_report_string())
}

/// Like [`text_error_to_status`], for the chat pipeline, which wraps the text
/// errors.
pub(super) fn chat_error_to_status(error: vllm_chat::Error) -> Status {
    kind_to_status(error.kind(), error.to_report_string())
}

fn kind_to_status(kind: vllm_text::ErrorKind, message: String) -> Status {
    match kind {
        vllm_text::ErrorKind::InvalidRequest { .. } | vllm_text::ErrorKind::Unprocessable => {
            Status::invalid_argument(message)
        }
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
            aux_objects: None,
            timestamps: Default::default(),
        };
        let events = stream::iter([Ok(delta(1, None)), Ok(delta(2, Some(finished)))]);

        let masks: Vec<_> = generate_stream_responses(
            events,
            ResponseOpts::default(),
            Vec::new(),
            Span::none(),
            Instant::now(),
            Vec::new(),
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
