// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! [`Llm`] over a remote `vllm.Inference` gRPC endpoint.

mod convert;

use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use asynk_strim_attr::{TryYielder, try_stream};
use futures::{Stream, StreamExt, TryStreamExt};
use serde_json::Value;
use thiserror_ext::AsReport as _;
use tokio::sync::watch;
use tokio::time::sleep;
use tokio_util::task::AbortOnDropHandle;
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Status};
use tonic_health::ServingStatus;
use tonic_health::pb::HealthCheckRequest;
use tonic_health::pb::health_client::HealthClient;
use tonic_types::StatusExt as _;
use uuid::Uuid;
use vllm_engine_core_client::protocol::output::{RequestError, StopReason};
use vllm_llm::{
    BoxGenerateOutputStream, Error, FinishReason, GenerateOutput, GeneratePromptInfo,
    GenerateRequest, GenerationTask, Llm, LlmInfo, NotReady, PromptCacheUsage, Result,
    WeightVersions,
};

use vllm_proto as pb;

use self::pb::control_client::ControlClient;
use self::pb::inference_client::InferenceClient;

/// How long `GrpcLlm` waits for the worker's `ModelInfo` when it turns serving.
const MODEL_INFO_TIMEOUT: Duration = Duration::from_secs(5);

/// Prompt logprobs arrive in one message, which can exceed tonic's 4 MiB default.
const MAX_RESPONSE_MESSAGE_BYTES: usize = 1 << 30;

/// Request metadata through which the worker's `vllm.Inference` takes a
/// request's global data-parallel rank; the message has no field for it.
const DATA_PARALLEL_RANK_METADATA_KEY: &str = "x-data-parallel-rank";

/// Token-only client for a vllm.Inference endpoint.
pub struct GrpcLlm {
    readiness: watch::Receiver<bool>,
    _readiness_task: AbortOnDropHandle<()>,
    channel: Channel,
    info: LlmInfo,
    health: watch::Sender<bool>,
    /// Whether the worker matches stop strings, which needs a tokenizer. Read
    /// from its `ModelInfo` whenever it turns serving; `false` while unknown.
    worker_matches_stop_strings: Arc<AtomicBool>,
}

impl GrpcLlm {
    /// Open the generation channel lazily, using the caller's context limit.
    pub fn from_url(
        url: String,
        max_model_len: NonZeroU32,
    ) -> std::result::Result<Self, tonic::transport::Error> {
        Ok(Self::new(
            Endpoint::from_shared(url)?.connect_lazy(),
            max_model_len,
        ))
    }

    /// Generate over `channel`, using the caller's context limit.
    pub fn new(channel: Channel, max_model_len: NonZeroU32) -> Self {
        let info = LlmInfo {
            max_model_len: max_model_len.get(),
            model_dtype: None,
            supports_lora: false,
            allow_missing_mm_embeddings: false,
            is_kv_consumer: false,
            writes_aux_objects: false,
            vllm_version: "unknown".to_owned(),
            fingerprint: None,
            supported_tasks: vec![GenerationTask::Generate.into()],
            pooling_task: None,
        };
        let (ready, readiness) = watch::channel(false);
        let worker_matches_stop_strings = Arc::new(AtomicBool::new(false));
        let matches_stop_strings = Arc::clone(&worker_matches_stop_strings);
        let mut health = HealthClient::new(channel.clone());
        let mut control = ControlClient::new(channel.clone());
        let readiness_task = tokio::spawn(async move {
            let set_ready = |serving| {
                ready.send_if_modified(|current| std::mem::replace(current, serving) != serving);
            };
            loop {
                let request = HealthCheckRequest {
                    service: "vllm.Inference".to_owned(),
                };
                if let Ok(response) = health.watch(request).await {
                    let mut statuses = response.into_inner();
                    while let Some(Ok(status)) = statuses.next().await {
                        let serving = status.status == ServingStatus::Serving as i32;
                        if serving && !*ready.borrow() {
                            let info = tokio::time::timeout(
                                MODEL_INFO_TIMEOUT,
                                control.get_model_info(pb::GetModelInfoRequest {}),
                            )
                            .await
                            .unwrap_or_else(|_| Err(Status::deadline_exceeded("no ModelInfo")));
                            // Readiness follows the worker's health alone; without
                            // `ModelInfo`, the text layer matches stop strings itself.
                            let has_tokenizer = tokenizer_from_model_info(
                                info.map(tonic::Response::into_inner),
                            )
                            .unwrap_or_else(|status| {
                                tracing::warn!(
                                    error = %status.as_report(),
                                    "cannot read the remote worker's ModelInfo; until it turns \
                                     serving again, the frontend matches stop strings itself and \
                                     cancels the request on a match"
                                );
                                false
                            });
                            matches_stop_strings.store(has_tokenizer, Ordering::Relaxed);
                        }
                        set_ready(serving);
                    }
                }
                set_ready(false);
                sleep(Duration::from_secs(1)).await;
            }
        });
        Self {
            channel,
            readiness,
            _readiness_task: AbortOnDropHandle::new(readiness_task),
            info,
            health: watch::channel(true).0,
            worker_matches_stop_strings,
        }
    }
}

#[tonic::async_trait]
impl Llm for GrpcLlm {
    fn info(&self) -> &LlmInfo {
        &self.info
    }

    fn subscribe_health(&self) -> watch::Receiver<bool> {
        self.health.subscribe()
    }

    fn subscribe_readiness(&self) -> watch::Receiver<bool> {
        self.readiness.clone()
    }

    async fn check_health_generate(&self, _timeout: Duration) -> std::result::Result<(), NotReady> {
        // The worker decides, and its `vllm.Inference` health, which this
        // client already watches, is what it publishes.
        match *self.readiness.borrow() {
            true => Ok(()),
            false => Err(NotReady::RemoteNotServing),
        }
    }

    async fn generate_n(
        &self,
        mut request: GenerateRequest,
        n: NonZeroU32,
    ) -> Result<Vec<BoxGenerateOutputStream>> {
        if n.get() != 1 {
            return Err(Error::Unsupported { field: "n > 1" });
        }
        reject_unsupported_fields(&request)?;
        if !self.worker_matches_stop_strings.load(Ordering::Relaxed) {
            // A worker without a tokenizer would reject them, and one not known
            // to have it may. The text layer above matches them instead and
            // drops the stream on a match.
            request.stop_strings = None;
        }
        let external_request_id = std::mem::take(&mut request.request_id);
        let data_parallel_rank = request.data_parallel_rank.take();
        let rpc_request_id = Uuid::new_v4();
        let mut grpc_request =
            tonic::Request::new(convert::to_grpc_request(rpc_request_id, request)?);
        if let Some(rank) = data_parallel_rank {
            // The worker checks the rank against its engines.
            grpc_request.metadata_mut().insert(DATA_PARALLEL_RANK_METADATA_KEY, rank.into());
        }
        let mut client = InferenceClient::new(self.channel.clone())
            .max_decoding_message_size(MAX_RESPONSE_MESSAGE_BYTES);
        let response = client.generate_stream(grpc_request).await.map_err(status_to_llm_error)?;
        let frames = response.into_inner().map_err(status_to_llm_error);
        Ok(vec![
            generate_outputs_from_proto(external_request_id, frames).boxed(),
        ])
    }

    async fn abort(&self, _external_ids: &[String]) -> Result<()> {
        Err(Error::Unsupported {
            field: "abort by request ID",
        })
    }

    async fn shutdown(self: Box<Self>) -> Result<()> {
        Ok(())
    }
}

fn reject_unsupported_fields(request: &GenerateRequest) -> Result<()> {
    if request.mm_features.is_some() {
        return Err(Error::Unsupported {
            field: "multimodal inputs",
        });
    }
    if request.lora_request.is_some() {
        return Err(Error::Unsupported {
            field: "lora_request",
        });
    }
    if request.kv_hints.is_some() {
        return Err(Error::Unsupported { field: "kv_hints" });
    }

    let sampling_params = &request.sampling_params;
    if sampling_params.prompt_logprob_token_ids.is_some() {
        return Err(Error::Unsupported {
            field: "prompt_logprob_token_ids",
        });
    }
    if sampling_params.prompt_logprob_start.is_some_and(|start| start != 0) {
        return Err(Error::Unsupported {
            field: "prompt_logprob_start",
        });
    }
    if sampling_params.routed_experts_prompt_start != 0 {
        return Err(Error::Unsupported {
            field: "routed_experts_prompt_start",
        });
    }

    Ok(())
}

#[try_stream]
async fn generate_outputs_from_proto(
    request_id: String,
    frames: impl Stream<Item = Result<pb::GenerateResponse>> + Send,
    mut y: TryYielder<GenerateOutput, Error>,
) -> Result<()> {
    // Prefill progress is for a router pricing the worker; this client does
    // not forward it, so drop the progress frames before reading the rest.
    let frames = frames.try_filter(|frame| {
        let progress_only = frame.prefill_progress.is_some()
            && frame.prompt_info.is_none()
            && frame.outputs.is_none();
        std::future::ready(!progress_only)
    });
    futures::pin_mut!(frames);
    let first = frames.try_next().await?.ok_or_else(|| remote_error("missing prompt frame"))?;
    let prompt = first.prompt_info.ok_or_else(|| remote_error("missing prompt info"))?;
    if first.outputs.is_some() || prompt.token_ids.len() != prompt.num_prompt_tokens as usize {
        return Err(remote_error("invalid prompt frame"));
    }
    // Every output repeats the prompt frame's counts, which consumers merge by
    // keeping the largest, so one that stops reading early (e.g. on a
    // stop-string match) still gets them. Workers without these counts report
    // the cached count on the terminal frame only.
    let (prompt_cached_tokens, prompt_cache_creation_tokens) =
        (prompt.num_cached_tokens, prompt.num_cache_creation_tokens);
    let mut prompt_logprobs = convert::logprobs_from_proto(
        &prompt.token_ids,
        &prompt.logprobs,
        &prompt.ranks,
        &prompt.candidate_tokens,
    )?;
    if let Some(logprobs) = &mut prompt_logprobs {
        // The first prompt token is unscored, so the worker sends a placeholder for it.
        logprobs.positions.remove(0);
    }
    let mut prompt = Some(Box::new(GeneratePromptInfo {
        prompt_token_ids: prompt.token_ids.into(),
        prompt_logprobs,
        prompt_token_id_logprobs: None,
    }));
    let mut output_tokens = 0u64;
    while let Some(frame) = frames.try_next().await? {
        let out = frame.outputs.ok_or_else(|| remote_error("missing sequence output"))?;
        if frame.prompt_info.is_some()
            || out.index != 0
            || out.token_ids.len() != out.num_tokens as usize
        {
            return Err(remote_error("invalid token delta"));
        }
        let logprobs = convert::logprobs_from_proto(
            &out.token_ids,
            &out.logprobs,
            &out.ranks,
            &out.candidate_tokens,
        )?;
        output_tokens += u64::from(out.num_tokens);
        let terminal = out.finish_info.as_ref();
        let finish_reason = terminal.map(finish_reason_from_proto).transpose()?;
        // A worker can send a terminal message followed by a non-OK RPC status.
        if let Some(info) = terminal {
            if frames.try_next().await?.is_some() {
                return Err(remote_error("output after finish"));
            }
            if u64::from(info.num_output_tokens) != output_tokens {
                return Err(remote_error(format!(
                    "worker reported {} output tokens, streamed token count was {output_tokens}",
                    info.num_output_tokens
                )));
            }
        }
        y.yield_ok(GenerateOutput {
            request_id: request_id.clone(),
            prompt_info: prompt.take(),
            weight_versions: WeightVersions::new(None, out.token_ids.len()),
            token_ids: out.token_ids,
            logprobs,
            finish_reason,
            prompt_cache_usage: PromptCacheUsage {
                cached_token_count: terminal
                    .and_then(|f| f.num_cached_tokens)
                    .or(prompt_cached_tokens)
                    .unwrap_or_default() as usize,
                cache_creation_token_count: prompt_cache_creation_tokens.unwrap_or_default()
                    as usize,
            },
            kv_transfer_params: transfer_params_from_json(
                "kv_transfer_params_json",
                terminal.and_then(|f| f.kv_transfer_params_json.as_deref()),
            )?,
            ec_transfer_params: transfer_params_from_json(
                "ec_transfer_params_json",
                terminal.and_then(|f| f.ec_transfer_params_json.as_deref()),
            )?,
            sampling_mask: None,
            spec_decode_metrics: None,
            routed_experts: Default::default(),
            aux_objects: None,
            remaining_prefill_tokens: None,
            timestamps: Default::default(),
        })
        .await;
        if terminal.is_some() {
            return Ok(());
        }
    }
    Err(remote_error("generation ended without finish info"))
}

fn transfer_params_from_json(field: &str, json: Option<&str>) -> Result<Option<Box<Value>>> {
    json.map(|json| {
        serde_json::from_str(json)
            .map(|params| Box::new(Value::Object(params)))
            .map_err(|error| remote_error(format!("invalid worker {field}: {}", error.as_report())))
    })
    .transpose()
}

fn finish_reason_from_proto(info: &pb::FinishInfo) -> Result<FinishReason> {
    use pb::finish_info::{FinishReason as PbFinishReason, StopReason as PbStopReason};
    let stop_reason = || match &info.stop_reason {
        Some(PbStopReason::StopTokenId(id)) => Some(StopReason::TokenId(*id)),
        Some(PbStopReason::StopString(s)) => Some(StopReason::Text(s.clone())),
        Some(PbStopReason::EosTokenId(_)) | None => None,
    };
    match PbFinishReason::try_from(info.finish_reason) {
        Ok(PbFinishReason::Length) => Ok(FinishReason::Length),
        Ok(PbFinishReason::Repetition) => Ok(FinishReason::Repetition(stop_reason())),
        Ok(PbFinishReason::Aborted) => Ok(FinishReason::Abort),
        Ok(PbFinishReason::Stop) => Ok(FinishReason::Stop(stop_reason())),
        _ => Err(remote_error("invalid worker finish reason")),
    }
}

fn remote_error(message: impl Into<String>) -> Error {
    Error::Remote {
        message: message.into(),
    }
}

/// Whether the worker has the tokenizer that matching stop strings needs, from
/// its answer to `GetModelInfo`, or the error that leaves it unknown.
fn tokenizer_from_model_info(
    info: std::result::Result<pb::ModelInfo, Status>,
) -> std::result::Result<bool, Status> {
    match info {
        Ok(info) => Ok(info.supports_text_input),
        // Workers serve `vllm.Control`. A gateway may not route it or may deny
        // it, and a server that itself generates over gRPC does not serve it.
        // Assume a tokenizer then, so that the worker still ends requests on
        // stop strings; one without a tokenizer would reject them.
        Err(status) if matches!(status.code(), Code::Unimplemented | Code::PermissionDenied) => {
            Ok(true)
        }
        Err(status) => Err(status),
    }
}

fn cache_error_from_status(status: &Status) -> Option<RequestError> {
    let retryable = match status.code() {
        Code::Unavailable => true,
        Code::Internal => false,
        _ => return None,
    };
    let info = status.get_details_error_info()?;
    if info.domain != "vllm.ai" || info.reason != "CACHE_LOAD_FAILED" {
        return None;
    }
    let reasons: Vec<String> = serde_json::from_str(info.metadata.get("reasons")?).ok()?;
    if reasons.is_empty() || reasons.iter().any(String::is_empty) {
        return None;
    }
    Some(RequestError {
        code: RequestError::CACHE_LOAD_FAILED.into(),
        message: status.message().into(),
        retryable,
        reasons,
    })
}

/// Preserve the worker's error chain except for structured cache failures.
fn status_to_llm_error(status: Status) -> Error {
    if let Some(error) = cache_error_from_status(&status) {
        // Keep the generic worker failure in HTTP error reports.
        return Error::RemoteCache {
            message: "Internal: engine failed during generation".into(),
            error: Box::new(error),
        };
    }
    let code = status.code();
    let message = StatusChain(&status).to_report_string();
    match code {
        // The worker's own message, as a local request error would read.
        Code::InvalidArgument | Code::OutOfRange | Code::FailedPrecondition => {
            Error::RemoteInvalidRequest { message }
        }
        Code::Unavailable | Code::ResourceExhausted => Error::Unavailable { message },
        // Every other code becomes an internal error; keep it in the text.
        _ => remote_error(format!("{code:?}: {message}")),
    }
}

/// A gRPC status as an error chain: the status message, then the local
/// transport error, if any, that produced the status. Unlike `Status`'s own
/// `Display`, it leaves out tonic's `code: '...', message: "..."` framing.
/// The message is optional on the wire; without one, the code's description
/// stands in.
#[derive(Debug)]
struct StatusChain<'a>(&'a Status);

impl std::fmt::Display for StatusChain<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.message() {
            "" => f.write_str(self.0.code().description()),
            message => f.write_str(message),
        }
    }
}

impl std::error::Error for StatusChain<'_> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        std::error::Error::source(self.0)
    }
}

#[cfg(test)]
mod tests {
    use tonic_health::server::HealthReporter;
    use vllm_llm::GenerateOutputStreamExt as _;

    use super::*;

    #[test]
    fn stop_finish_preserves_explicit_stop_details_and_omits_eos() {
        use pb::finish_info::StopReason as PbStopReason;

        let cases = [
            (PbStopReason::EosTokenId(42), None),
            (PbStopReason::StopTokenId(42), Some(StopReason::TokenId(42))),
            (
                PbStopReason::StopString("</stop>".into()),
                Some(StopReason::Text("</stop>".into())),
            ),
        ];

        for (wire_detail, expected) in cases {
            let info = pb::FinishInfo {
                finish_reason: pb::finish_info::FinishReason::Stop as i32,
                stop_reason: Some(wire_detail),
                ..Default::default()
            };
            assert_eq!(
                finish_reason_from_proto(&info).unwrap(),
                FinishReason::Stop(expected)
            );
        }
    }

    fn terminal_frames(num_output_tokens: u32) -> [Result<pb::GenerateResponse>; 2] {
        [
            Ok(pb::GenerateResponse {
                prompt_info: Some(pb::PromptInfo::default()),
                ..Default::default()
            }),
            Ok(pb::GenerateResponse {
                prompt_info: None,
                outputs: Some(pb::SequenceOutput {
                    token_ids: vec![17],
                    num_tokens: 1,
                    finish_info: Some(pb::FinishInfo {
                        finish_reason: pb::finish_info::FinishReason::Length as i32,
                        num_output_tokens,
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            }),
        ]
    }

    /// A `vllm.Control` that fails every call with `Internal`.
    #[derive(Clone)]
    struct FailingControl;

    impl tonic::server::NamedService for FailingControl {
        const NAME: &'static str = "vllm.Control";
    }

    impl<B> tonic::codegen::Service<tonic::codegen::http::Request<B>> for FailingControl {
        type Response = tonic::codegen::http::Response<tonic::body::Body>;
        type Error = std::convert::Infallible;
        type Future = std::future::Ready<std::result::Result<Self::Response, Self::Error>>;

        fn poll_ready(
            &mut self,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::result::Result<(), Self::Error>> {
            std::task::Poll::Ready(Ok(()))
        }

        fn call(&mut self, _request: tonic::codegen::http::Request<B>) -> Self::Future {
            std::future::ready(Ok(Status::internal("control failed").into_http()))
        }
    }

    /// A server whose `vllm.Inference` health serves, with `FailingControl`
    /// only with `failing_control`, and a `GrpcLlm` on it.
    async fn serving_remote(
        failing_control: bool,
    ) -> (GrpcLlm, HealthReporter, AbortOnDropHandle<()>) {
        let (reporter, health) = tonic_health::server::health_reporter();
        reporter.set_service_status("vllm.Inference", ServingStatus::Serving).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let incoming = futures::stream::unfold(listener, |listener| async move {
            let stream = listener.accept().await.map(|(stream, _)| stream);
            Some((stream, listener))
        });
        let router = tonic::transport::Server::builder()
            .add_service(health)
            .add_optional_service(failing_control.then_some(FailingControl));
        let server = AbortOnDropHandle::new(tokio::spawn(async move {
            router.serve_with_incoming(incoming).await.unwrap();
        }));
        let llm =
            GrpcLlm::from_url(format!("http://{address}"), NonZeroU32::new(16).unwrap()).unwrap();
        (llm, reporter, server)
    }

    #[tokio::test]
    async fn health_generate_follows_the_remote_inference_health() {
        let (llm, reporter, server) = serving_remote(false).await;
        let mut readiness = llm.subscribe_readiness();
        let timeout = Duration::from_secs(1);

        readiness.wait_for(|ready| *ready).await.unwrap();
        assert_eq!(llm.check_health_generate(timeout).await, Ok(()));
        reporter.set_service_status("vllm.Inference", ServingStatus::NotServing).await;
        readiness.wait_for(|ready| !*ready).await.unwrap();
        assert_eq!(
            llm.check_health_generate(timeout).await,
            Err(NotReady::RemoteNotServing)
        );
        drop(server);
    }

    /// A worker whose `ModelInfo` cannot be read still turns ready, and the
    /// frontend keeps the stop strings, as for a worker without a tokenizer.
    #[tokio::test]
    async fn unreadable_model_info_keeps_stop_strings_in_the_frontend() {
        let (llm, _reporter, server) = serving_remote(true).await;
        tokio::time::timeout(
            Duration::from_secs(5),
            llm.subscribe_readiness().wait_for(|ready| *ready),
        )
        .await
        .expect("the worker turns ready")
        .unwrap();
        assert!(!llm.worker_matches_stop_strings.load(Ordering::Relaxed));
        drop(server);
    }

    /// The worker's `ModelInfo` decides. A server without `vllm.Control` in
    /// front of it counts as having a tokenizer, and any other failure leaves
    /// it unknown.
    #[test]
    fn tokenizer_from_model_info_assumes_one_without_control() {
        let info = |supports_text_input| {
            Ok(pb::ModelInfo {
                supports_text_input,
                ..Default::default()
            })
        };
        let tokenizer = |info| tokenizer_from_model_info(info).ok();
        assert_eq!(tokenizer(info(true)), Some(true));
        assert_eq!(tokenizer(info(false)), Some(false));
        for code in [Code::Unimplemented, Code::PermissionDenied] {
            assert_eq!(tokenizer(Err(Status::new(code, ""))), Some(true));
        }
        for code in [Code::Unavailable, Code::DeadlineExceeded, Code::Internal] {
            assert_eq!(tokenizer(Err(Status::new(code, ""))), None);
        }
    }

    #[tokio::test]
    async fn terminal_count_must_match_streamed_tokens() {
        let frames = futures::stream::iter(terminal_frames(2));
        let mut decoded = generate_outputs_from_proto("test".into(), frames).boxed();
        assert!(
            matches!(decoded.next().await, Some(Err(Error::Remote { message }))
            if message.contains("token count"))
        );
    }

    #[test]
    fn dropping_unpolled_output_releases_worker_stream() {
        let (worker, frames) = futures::channel::mpsc::unbounded();
        let output = generate_outputs_from_proto("test".into(), frames);
        assert!(!worker.is_closed());
        drop(output);
        assert!(worker.is_closed());
    }

    #[tokio::test]
    async fn only_first_output_contains_prompt_info_with_prefill_progress() {
        let [prompt, terminal] = terminal_frames(2);
        let delta = Ok(pb::GenerateResponse {
            outputs: Some(pb::SequenceOutput {
                token_ids: vec![31],
                num_tokens: 1,
                ..Default::default()
            }),
            ..Default::default()
        });
        let progress = |remaining_prefill_tokens| {
            Ok(pb::GenerateResponse {
                prefill_progress: Some(pb::PrefillProgress {
                    remaining_prefill_tokens,
                }),
                ..Default::default()
            })
        };
        let frames = futures::stream::iter([progress(8), prompt, progress(0), delta, terminal]);
        let mut output = generate_outputs_from_proto("test".into(), frames).boxed();
        let first = output.try_next().await.unwrap().unwrap();
        assert!(first.prompt_info.is_some());
        let last = output.try_next().await.unwrap().unwrap();
        assert!(last.prompt_info.is_none());
        assert!(last.finished());
        assert!(output.try_next().await.unwrap().is_none());
    }

    /// The prompt frame's counts reach the first output, for a consumer that
    /// stops reading before the terminal frame.
    #[tokio::test]
    async fn first_output_carries_the_prompt_frame_counts() {
        let [prompt, _] = terminal_frames(1);
        let mut prompt = prompt.unwrap();
        let info = prompt.prompt_info.as_mut().unwrap();
        (info.num_cached_tokens, info.num_cache_creation_tokens) = (Some(2), Some(3));
        let delta = Ok(pb::GenerateResponse {
            outputs: Some(pb::SequenceOutput {
                token_ids: vec![31],
                num_tokens: 1,
                ..Default::default()
            }),
            ..Default::default()
        });
        let frames = futures::stream::iter([Ok(prompt), delta]);
        let mut output = generate_outputs_from_proto("test".into(), frames).boxed();
        let first = output.try_next().await.unwrap().unwrap();
        assert_eq!(
            first.prompt_cache_usage,
            PromptCacheUsage {
                cached_token_count: 2,
                cache_creation_token_count: 3,
            }
        );
    }

    /// A worker without the prompt-frame counts reports the cached count on
    /// the terminal frame only.
    #[tokio::test]
    async fn cached_tokens_fall_back_to_the_terminal_frame() {
        let [prompt, terminal] = terminal_frames(1);
        let mut terminal = terminal.unwrap();
        let finish = terminal.outputs.as_mut().and_then(|out| out.finish_info.as_mut());
        finish.unwrap().num_cached_tokens = Some(3);
        let frames = futures::stream::iter([prompt, Ok(terminal)]);
        let output = generate_outputs_from_proto("test".into(), frames).collect_output().await;
        assert_eq!(
            output.unwrap().usage.prompt_cache_usage,
            PromptCacheUsage {
                cached_token_count: 3,
                cache_creation_token_count: 0,
            }
        );
    }

    #[test]
    fn unrelated_or_malformed_details_leave_unavailable_unchanged() {
        for (domain, reason, reasons) in [
            ("other", "CACHE_LOAD_FAILED", r#"["KV_LOAD_FAILED"]"#),
            ("vllm.ai", "OTHER", r#"["KV_LOAD_FAILED"]"#),
            ("vllm.ai", "CACHE_LOAD_FAILED", "invalid"),
            ("vllm.ai", "CACHE_LOAD_FAILED", "[]"),
        ] {
            let status = Status::with_error_details(
                Code::Unavailable,
                "worker unavailable",
                tonic_types::ErrorDetails::with_error_info(
                    reason,
                    domain,
                    [("reasons".into(), reasons.into())],
                ),
            );
            assert!(matches!(
                status_to_llm_error(status),
                Error::Unavailable { .. }
            ));
        }
    }

    /// The worker's message passes through without tonic's framing, after
    /// the gRPC code when the code has no error kind of its own; a status
    /// without a message reads as its code's description, and one made from a
    /// local transport error keeps that error's chain.
    #[test]
    fn status_errors_carry_the_worker_chain() {
        let mut local = Status::unknown("transport error");
        local.set_source(Arc::new(std::io::Error::other("connection reset by peer")));
        let statuses = [
            Status::internal("failed to collect: engine failed during generation"),
            Status::deadline_exceeded("request timed out"),
            Status::invalid_argument("top_p must be in (0, 1]."),
            Status::unavailable("worker stopped"),
            Status::invalid_argument(""),
            local,
        ];
        let rendered = statuses
            .into_iter()
            .map(|status| status_to_llm_error(status).to_report_string())
            .collect::<Vec<_>>();
        assert_eq!(
            rendered,
            [
                "remote error: Internal: failed to collect: engine failed during generation",
                "remote error: DeadlineExceeded: request timed out",
                "top_p must be in (0, 1].",
                "unavailable: worker stopped",
                "Client specified an invalid argument",
                "remote error: Unknown: transport error: connection reset by peer",
            ]
        );
    }

    #[tokio::test]
    async fn terminal_frame_requires_successful_rpc_status() {
        let frames = futures::stream::iter(terminal_frames(1).into_iter().chain([Err(
            status_to_llm_error(Status::unavailable("worker stopped")),
        )]));
        let mut decoded = generate_outputs_from_proto("test".into(), frames).boxed();
        let error = decoded
            .next()
            .await
            .expect("status")
            .expect_err("terminal frame must wait for status");
        assert!(
            matches!(error, Error::Unavailable { message } if message.contains("worker stopped"))
        );
    }
}
