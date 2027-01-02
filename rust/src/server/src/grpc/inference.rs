// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::num::NonZeroU32;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use asynk_strim_attr::{TryYielder, try_stream};
use futures::{Stream, StreamExt as _, TryStreamExt as _, stream};
use thiserror_ext::AsReport as _;
use tonic::{Request, Response, Status};
use tracing::{Instrument as _, Span, info, info_span, warn};
use uuid::Uuid;
use vllm_chat::multimodal::MmCachePins;
use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
use vllm_llm::{MmInputs, PromptCacheUsage, current_unix_timestamp_secs};
use vllm_text::{
    DecodedPromptLogprobs, DecodedTextEvent, Prompt, SampledDelta, TextOutputStream,
    TextOutputStreamExt as _, TextRequest,
};

use super::convert::{self, ResponseOpts};
use super::{InferenceServer, pb};
use crate::routes::openai::utils::validate_n_limit;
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
    n: NonZeroU32,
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
        let n = proto_request
            .sampling
            .as_ref()
            .and_then(|sampling| NonZeroU32::new(sampling.num_sequences))
            .unwrap_or(NonZeroU32::MIN);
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
            validate_n_limit(n.get(), self.state.api_server_options.max_n_sequences)
                .map_err(Status::invalid_argument)?;
            let media = std::mem::take(&mut proto_request.media);
            let media_io_kwargs = proto_request.media_io_kwargs.take();
            let mut text_request =
                convert::to_text_request(proto_request, stream, &self.state.base_model_names())?;
            // NIXL can free the prefill blocks after the first sequence reads them.
            // Later sequences may then read another request's KV data.
            // TODO(#67065): Once NIXL keeps the blocks valid for all sequences,
            // remove the entire `if` block below and the two `kv_transfer_params`
            // rejection cases in `validates_parallel_sampling_for_both_rpcs`.
            // See gRPC parallel sampling issue #65841 and the review on PR #73770.
            // https://github.com/vllm-project/vllm/pull/73770#issuecomment-7982817812
            if n.get() > 1
                && let Some(args) = &text_request.sampling_params.vllm_xargs
                && args.contains_key("kv_transfer_params")
            {
                return Err(Status::invalid_argument(
                    "num_sequences > 1 is not supported with kv_transfer_params",
                ));
            }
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
                    .prepare_media(media, &mut token_ids, mm_cache.as_ref())
                    .await
                    .map_err(chat_error_to_status)?;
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
            n,
            prompt_media,
            mm_cache,
            request_span,
            started_at,
        })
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
            n,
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

        let streams = self
            .state
            .chat
            .text()
            .generate_n(text_request, n)
            .instrument(request_span.clone())
            .await
            .map_err(|error| log_text_error(&request_span, started_at, "submission", error))?;
        drop(mm_cache);

        // Ordered collection can hold an error behind a pending earlier sequence.
        let mut responses = streams
            .into_iter()
            .enumerate()
            .map(|(index, stream)| {
                collect_sequence_response(
                    stream,
                    index as u32,
                    &response_opts,
                    &request_span,
                    started_at,
                )
            })
            .collect::<stream::FuturesUnordered<_>>()
            .try_collect::<Vec<_>>()
            .instrument(request_span.clone())
            .await?;
        responses.sort_unstable_by_key(|response| response.output.index);
        let cache_usage = responses
            .iter()
            .map(|response| response.cache_usage)
            .min_by_key(|usage| usage.cached_token_count)
            .expect("at least one sequence");
        let (token_ids, logprobs) =
            responses[0].prompt.as_ref().expect("sequence 0 carries the prompt");
        let prompt_info = convert::to_prompt_info(
            token_ids,
            logprobs.as_ref(),
            cache_usage,
            prompt_media,
            &response_opts,
        );
        let sequences: Vec<_> = responses.into_iter().map(|response| response.output).collect();
        info!(
            parent: &request_span,
            elapsed_ms = started_at.elapsed().as_millis() as u64,
            "gRPC inference request completed"
        );

        Ok(Response::new(pb::GenerateResponse {
            prompt_info: Some(prompt_info),
            outputs: Some(sequences[0].clone()),
            sequences,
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
            n,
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

        let streams = self
            .state
            .chat
            .text()
            .generate_n(text_request, n)
            .instrument(request_span.clone())
            .await
            .map_err(|error| log_text_error(&request_span, started_at, "submission", error))?;
        drop(mm_cache);

        let response_stream = generate_stream_responses(
            streams,
            response_opts,
            prompt_media,
            request_span.clone(),
            started_at,
        )
        .instrument_stream(request_span);
        Ok(Response::new(Box::pin(response_stream)))
    }
}

struct SequenceResponse {
    prompt: Option<(Arc<[u32]>, Option<DecodedPromptLogprobs>)>,
    cache_usage: PromptCacheUsage,
    output: pb::SequenceOutput,
}

/// Collect one sequence, converting terminal engine errors before waiting for siblings.
async fn collect_sequence_response(
    stream: impl TextOutputStream,
    index: u32,
    response_opts: &ResponseOpts,
    request_span: &Span,
    started_at: Instant,
) -> Result<SequenceResponse, Status> {
    let collected = stream
        .collect_output()
        .await
        .map_err(|error| log_text_error(request_span, started_at, "collection", error))?;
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
    let mut sequence = convert::to_sequence_output(
        &collected.text,
        &collected.token_ids,
        collected.logprobs.as_ref(),
        Some(&finish_info),
        collected.sampling_mask.as_ref(),
        response_opts,
    )?;
    sequence.index = index;
    Ok(SequenceResponse {
        prompt: (index == 0).then_some((collected.prompt_token_ids, collected.prompt_logprobs)),
        cache_usage: finish_info.usage.prompt_cache_usage,
        output: sequence,
    })
}

/// Merge decoded text streams into indexed gRPC streaming responses.
///
/// The response body owns every stream, so errors and disconnects abort all
/// unfinished sequences, even before any output arrives.
#[try_stream]
async fn generate_stream_responses(
    streams: Vec<impl TextOutputStream>,
    response_opts: ResponseOpts,
    mut prompt_media: Vec<pb::MediaItem>,
    request_span: Span,
    started_at: Instant,
    mut y: TryYielder<pb::GenerateResponse, Status>,
) -> Result<(), Status> {
    let mut sampling_masks: Vec<Option<SamplingMask>> = vec![None; streams.len()];
    let mut events = stream::select_all(
        streams
            .into_iter()
            .enumerate()
            .map(|(index, stream)| stream.map(move |event| (index, event)).boxed()),
    );
    let mut prompt_sent = false;

    while let Some((index, event)) = events.next().await {
        let response = match event {
            Err(error) => Err(log_text_error(&request_span, started_at, "stream", error)),
            Ok(DecodedTextEvent::Start {
                prompt_token_ids,
                prompt_cache_usage,
                prompt_logprobs,
                ..
            }) => {
                if prompt_sent {
                    continue;
                }
                prompt_sent = true;
                let prompt_info = convert::to_prompt_info(
                    &prompt_token_ids,
                    prompt_logprobs.as_ref(),
                    prompt_cache_usage,
                    std::mem::take(&mut prompt_media),
                    &response_opts,
                );
                Ok(pb::GenerateResponse {
                    prompt_info: Some(prompt_info),
                    outputs: None,
                    sequences: vec![],
                    prefill_progress: None,
                })
            }
            Ok(DecodedTextEvent::PrefillProgress(progress)) => Ok(pb::GenerateResponse {
                prompt_info: None,
                outputs: None,
                sequences: vec![],
                prefill_progress: Some(pb::PrefillProgress {
                    remaining_prefill_tokens: progress,
                    index: index as u32,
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
                let sampling_mask: &mut _ = &mut sampling_masks[index];
                if let Some(mut mask) = delta_sampling_mask {
                    sampling_mask.get_or_insert_default().rows.append(&mut mask.rows);
                }
                let final_mask = finished.as_ref().and_then(|_| sampling_mask.take());
                convert::to_sequence_output(
                    &decoded.text,
                    &token_ids,
                    logprobs.as_ref(),
                    finished.as_deref(),
                    final_mask.as_ref(),
                    &response_opts,
                )
                .map(|mut sequence| {
                    sequence.index = index as u32;
                    pb::GenerateResponse {
                        prompt_info: None,
                        outputs: Some(sequence.clone()),
                        sequences: vec![sequence],
                        prefill_progress: None,
                    }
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
            vec![events],
            ResponseOpts::default(),
            Vec::new(),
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
