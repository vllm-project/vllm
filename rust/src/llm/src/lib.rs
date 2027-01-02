// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU32;
use std::sync::{Arc, Once};
use std::time::Duration;

use futures::StreamExt as _;
use futures::stream::BoxStream;
use opentelemetry_sdk::trace::SdkTracer;
use tokio::sync::watch;
use tracing::Span;
use vllm_engine_core_client::protocol::multimodal::MmFeatures;
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;
use vllm_engine_core_client::{EngineCoreClient, EngineCoreOutputStream};
use vllm_metrics::METRICS;
use vllm_mm_cache::MmHandouts;

mod admission;
mod aux_output;
mod encode;
mod error;
mod fingerprint;
mod inflight;
mod log_stats;
mod output;
mod request;
mod request_metrics;
mod request_trace;
mod weight_versions;

pub use admission::AdmissionLimits;
pub use aux_output::AuxOutputRows;
pub use encode::{EncodeOutput, EncodeRequest, PoolingOutput, PoolingParams};
pub use error::{Error, Result};
pub use fingerprint::LlmFingerprint;
pub use output::{
    CollectedGenerateOutput, FinishReason, GenerateOutput, GenerateOutputStream,
    GenerateOutputStreamExt, GeneratePromptInfo, PromptCacheUsage, SpecDecodeChunks, TokenUsage,
};
pub use request::{EncodedImage, GenerateRequest, MmInputFormat, MmInputs, StopStrings};
pub use request_metrics::{RequestTimestamps, current_unix_timestamp_secs};
pub use vllm_engine_core_client::NotReady;
pub use vllm_engine_core_client::protocol::logprobs::{Logprobs, PositionLogprobs, TokenLogprob};
pub use vllm_engine_core_client::protocol::task::{EngineTask, GenerationTask, PoolingTask};
pub use weight_versions::{WeightVersionSpan, WeightVersions};

use crate::admission::{Admission, AdmissionGuard};
use crate::encode::EncodeCollector;
use crate::inflight::{InflightRequests, RequestGuard};
use crate::log_stats::StatsLogger;
use crate::request_metrics::{
    ParallelSamplingStats, RequestMetricHandles, RequestMetricsTracker,
    resolve_request_metric_handles,
};
use crate::request_trace::{RequestTrace, extract_trace_context};

/// Boxed output stream returned by [`Llm::generate`].
pub type BoxGenerateOutputStream = BoxStream<'static, Result<GenerateOutput>>;

/// Facts about the model and engine fixed when an [`Llm`] is created.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmInfo {
    /// Effective context length, after the engine auto-fitted its KV cache.
    pub max_model_len: u32,
    /// The form multimodal inputs are passed in, whether or not the model takes
    /// any.
    pub mm_input_format: MmInputFormat,
    /// Whether the engine was started with LoRA support.
    pub supports_lora: bool,
    /// Whether the engine accepts placeholder metadata without embedding tensors.
    pub allow_missing_mm_embeddings: bool,
    /// Whether the engine receives KV cache transferred from another instance.
    pub is_kv_consumer: bool,
    /// Whether the engine writes each request's auxiliary outputs to an object
    /// store and lists them in [`GenerateOutput::aux_objects`].
    pub writes_aux_objects: bool,
    /// vLLM version of the engine.
    pub vllm_version: String,
    /// Engine configuration used for `system_fingerprint`, when available.
    pub fingerprint: Option<LlmFingerprint>,
    /// Tasks the model supports.
    pub supported_tasks: Vec<EngineTask>,
    /// Pooling task served by default, which selects the `/v1/embeddings`
    /// handler; `None` for generation models.
    pub pooling_task: Option<PoolingTask>,
}

/// Token-level generation: a [`GenerateRequest`] in, a [`GenerateOutput`]
/// stream out.
///
/// This is the Rust counterpart of Python's `EngineClient` generate/abort
/// surface, and the layer below `TextLlm`. [`EngineCoreLlm`] implements it
/// over an engine-core client; other implementations reach a model over the
/// network or route among several. Requests arrive fully lowered (sampling
/// defaults resolved, stop tokens set), and outputs carry raw tokens, so
/// detokenization and stop strings stay with the caller.
///
/// Callers that need engine-core specifics, such as admin routes, downcast to
/// [`EngineCoreLlm`] through [`Any`].
#[async_trait::async_trait]
pub trait Llm: Any + Send + Sync {
    /// Facts fixed when this `Llm` was created.
    fn info(&self) -> &LlmInfo;

    /// Subscribe to health. It changes permanently to `false` once this `Llm`
    /// fails and can never serve again; restarting the process is the remedy.
    fn subscribe_health(&self) -> watch::Receiver<bool>;

    /// Subscribe to whether new requests can be accepted and processed now.
    /// It may change either way, such as while engines are paused or asleep,
    /// or while a remote one is unreachable.
    fn subscribe_readiness(&self) -> watch::Receiver<bool>;

    /// Whether this `Llm` has not failed.
    fn is_healthy(&self) -> bool {
        *self.subscribe_health().borrow()
    }

    /// Check that this `Llm` can run the model now, for a generation
    /// readiness probe, waiting at most `timeout` for an answer.
    // TODO: unify with `subscribe_readiness`: both report whether this `Llm`
    // can serve now, one pushed without a reason, one pulled from a fresh probe.
    async fn check_health_generate(&self, timeout: Duration) -> std::result::Result<(), NotReady>;

    /// Submit one tokenized request and stream its outputs. Dropping the
    /// stream before the terminal output aborts the request.
    async fn generate(&self, request: GenerateRequest) -> Result<BoxGenerateOutputStream> {
        let mut streams = self.generate_n(request, NonZeroU32::MIN).await?;
        Ok(streams.pop().expect("one output stream per sample"))
    }

    /// Submit one tokenized request as `n` parallel samples, returning exactly
    /// `n` output streams in index order. Dropping a stream before its
    /// terminal output aborts that sample; an abort by the request's external
    /// ID reaches every sample.
    async fn generate_n(
        &self,
        request: GenerateRequest,
        n: NonZeroU32,
    ) -> Result<Vec<BoxGenerateOutputStream>>;

    /// Submit one tokenized pooling request and collect its final output.
    /// Dropping the future before it completes aborts the request.
    /// Implementations without pooling keep the default, which rejects it.
    async fn encode(&self, request: EncodeRequest) -> Result<EncodeOutput> {
        let _ = request;
        Err(Error::Unsupported { field: "pooling" })
    }

    /// Abort in-flight requests by their external (user-supplied) request ids.
    /// An empty slice aborts every in-flight request. Returns the number of
    /// engine requests aborted, where each of a request's `n` samples is one.
    async fn abort(&self, external_ids: &[String]) -> Result<usize>;

    /// Shut down and stop background tasks.
    async fn shutdown(self: Box<Self>) -> Result<()>;
}

/// Thin generate-and-abort facade over [`EngineCoreClient`].
///
/// This mirrors the narrow public shape of Python `AsyncLLM.generate()` and
/// `abort()`, but keeps the boundary close to raw engine-core requests and
/// outputs. It tracks an in-flight external→internal request-id index (see
/// [`InflightRequests`]) so that aborts issued against external (user-supplied)
/// ids can be resolved to the internal engine ids that engine-core understands.
pub struct EngineCoreLlm {
    client: EngineCoreClient,
    /// Facts from the engine-core startup handshake.
    info: LlmInfo,
    randomize_request_id: bool,
    stream_interval: NonZeroU32,
    stats_logger: Option<StatsLogger>,
    inflight: InflightRequests,
    admission: Admission,
    /// The shm cache whose handles the engine's workers read.
    mm_handouts: Option<Arc<dyn MmHandouts>>,
    /// Request metric handles per connected engine index, resolved at
    /// construction so the request families export zero-valued series before
    /// the first request.
    request_metric_handles: BTreeMap<u32, Arc<RequestMetricHandles>>,
    /// Exports one `llm_request` span per finished request when set.
    tracer: Option<SdkTracer>,
}

impl EngineCoreLlm {
    /// Create a new minimal LLM facade from an already connected engine-core
    /// client.
    pub fn new(client: EngineCoreClient) -> Self {
        METRICS.request.set_max_model_len(client.max_model_len());
        let request_metric_handles = (client.engine_indices().into_iter())
            .map(|engine| {
                let handles = resolve_request_metric_handles(
                    client.model_name(),
                    engine,
                    client.engine_stats_enabled(),
                );
                (engine, Arc::new(handles))
            })
            .collect();
        // The engine-reported value reflects the post-profiling, auto-fitted
        // KV cache limit used at runtime.
        let info = LlmInfo {
            max_model_len: client.max_model_len(),
            mm_input_format: MmInputFormat::Features {
                dtype: client.model_dtype(),
            },
            supports_lora: client.ready_response().supports_lora,
            allow_missing_mm_embeddings: client.ready_response().allow_missing_mm_embeddings,
            is_kv_consumer: client.ready_response().is_kv_consumer,
            writes_aux_objects: client.ready_response().writes_aux_objects,
            vllm_version: client.vllm_version().to_string(),
            fingerprint: Some(LlmFingerprint::from_engines(
                &client.ready_responses(),
                client.data_parallel_size(),
            )),
            supported_tasks: client.ready_response().supported_tasks.clone(),
            pooling_task: client.ready_response().pooling_task,
        };
        let admission = Admission::new(client.model_name(), AdmissionLimits::default());
        Self {
            client,
            info,
            randomize_request_id: true,
            stream_interval: NonZeroU32::MIN,
            stats_logger: None,
            inflight: InflightRequests::new(),
            admission,
            mm_handouts: None,
            request_metric_handles,
            tracer: None,
        }
    }

    /// Enable periodic stats logging at the given interval, or disable it with
    /// `None`. A zero interval logs as often as the timer allows.
    pub fn with_log_stats(mut self, interval: Option<Duration>) -> Self {
        self.stats_logger = interval.map(|interval| {
            StatsLogger::start(
                self.client.model_name().to_string(),
                self.client.engine_indices(),
                interval,
            )
        });
        self
    }

    /// Export an `llm_request` span for every finished request through
    /// `tracer`, or export nothing with `None`.
    pub fn with_tracer(mut self, tracer: Option<SdkTracer>) -> Self {
        self.tracer = tracer;
        self
    }

    /// Control whether external request ids are randomized before reaching
    /// engine-core.
    pub fn with_request_id_randomization(mut self, enabled: bool) -> Self {
        self.randomize_request_id = enabled;
        self
    }

    /// Set the frontend-level stream interval: the minimum number of newly
    /// generated tokens batched into each streamed output after the first one.
    /// A request's own `stream_interval` can only raise it.
    pub fn with_stream_interval(mut self, stream_interval: NonZeroU32) -> Self {
        self.stream_interval = stream_interval;
        self
    }

    /// Set the queue limits that reject new requests with a retryable error.
    pub fn with_admission_limits(mut self, limits: AdmissionLimits) -> Self {
        self.admission = Admission::new(self.client.model_name(), limits);
        self
    }

    /// Count the handles from `cache` in each engine request sent, as the
    /// engine's workers read them, so the cache keeps each item until read.
    pub fn with_mm_handouts(mut self, cache: Option<Arc<dyn MmHandouts>>) -> Self {
        self.mm_handouts = cache;
        self
    }

    /// Expose the underlying engine-core client for low-level utility/admin
    /// calls.
    pub fn engine_core_client(&self) -> &EngineCoreClient {
        &self.client
    }

    /// Submit one tokenized generate request and return a per-request output
    /// stream.
    pub async fn generate(&self, req: GenerateRequest) -> Result<GenerateOutputStream> {
        let mut streams = self.generate_n(req, NonZeroU32::MIN).await?;
        Ok(streams.pop().expect("one output stream per sample"))
    }

    /// Reject a request for prompt logprobs when an engine does not compute
    /// them (under `--kv-sharing-fast-prefill`).
    fn check_prompt_logprobs_supported(&self, params: &EngineCoreSamplingParams) -> Result<()> {
        if self.client.supports_prompt_logprobs() {
            return Ok(());
        }
        // Python tests `prompt_logprobs` for truthiness, which lets `0`
        // through although those logprobs are just as incorrect.
        let parameter = if params.prompt_logprobs.is_some() {
            "prompt_logprobs"
        } else if params.prompt_logprob_token_ids.is_some() {
            "prompt_logprob_token_ids"
        } else {
            return Ok(());
        };
        Err(Error::PromptLogprobsUnsupported { parameter })
    }

    /// Reject a request whose multimodal items can't fit the engine's encoder
    /// cache together, when the engine must encode them all in one step.
    fn check_mm_embeds_fit(&self, mm_features: Option<&MmFeatures>) -> Result<()> {
        let (Some(max_embeds), Some(features)) =
            (self.client.max_mm_embeds_per_request(), mm_features)
        else {
            return Ok(());
        };
        // A repeated item is encoded once.
        let mut num_embeds_by_id = HashMap::new();
        for feature in features {
            let num_embeds = feature
                .mm_position
                .num_embeds()
                .map_err(|message| Error::InvalidMultimodalInput { message })?;
            num_embeds_by_id.insert(feature.identifier.as_str(), num_embeds as u64);
        }
        let num_embeds = num_embeds_by_id.values().sum();
        if num_embeds > max_embeds {
            return Err(Error::MmEmbedsExceedEncoderCache {
                num_embeds,
                max_embeds,
            });
        }
        Ok(())
    }

    /// Submit one request as `n` parallel samples, returning one output stream
    /// per sample in index order.
    ///
    /// Like Python's `ParentRequest`, each sample is its own engine request:
    /// child `i` gets the internal ID `{i}_{request_id}` and, when the request
    /// is seeded, the seed `seed + i`, while all of them keep the caller's
    /// external ID, so an abort by that ID reaches every sample. With `n = 1`
    /// the request is submitted unchanged.
    ///
    /// Original Python definition:
    /// <https://github.com/vllm-project/vllm/blob/913fccd11847f5b4d4769e3a69c8925f955bc29e/vllm/v1/engine/parallel_sampling.py#L56-L96>
    pub async fn generate_n(
        &self,
        mut req: GenerateRequest,
        n: NonZeroU32,
    ) -> Result<Vec<GenerateOutputStream>> {
        self.check_prompt_logprobs_supported(&req.sampling_params)?;

        // Clamp the request's stream interval to the frontend-level one, like
        // Python. Engine-core ignores it; the client batches deliveries by it.
        let stream_interval = (req.sampling_params.stream_interval)
            .map_or(self.stream_interval, |interval| {
                interval.max(self.stream_interval)
            });
        req.sampling_params.stream_interval =
            (stream_interval > NonZeroU32::MIN).then_some(stream_interval);

        // The span parent when this frontend exports spans. Like Python, trace
        // headers are dropped with a warning when tracing is disabled.
        let trace_headers = req.trace_headers.take();
        let trace_parent = match &self.tracer {
            Some(tracer) => Some((
                tracer,
                trace_headers.as_ref().map(extract_trace_context).unwrap_or_default(),
            )),
            None => {
                if trace_headers.is_some() {
                    static WARN_ONCE: Once = Once::new();
                    WARN_ONCE.call_once(|| {
                        tracing::warn!(
                            "Received a request with trace context but tracing is disabled"
                        );
                    });
                }
                None
            }
        };
        let prepared = req.prepare(self.randomize_request_id)?;
        self.check_mm_embeds_fit(prepared.engine_request.mm_features.as_ref())?;
        let remote_prefill_cached_tokens = prepared.remote_prefill_cached_tokens();
        let prompt_token_ids = prepared.prompt_token_ids;
        let engine_request = prepared.engine_request;
        let trace = |engine_request: &EngineCoreRequest| {
            (trace_parent.as_ref()).map(|(tracer, parent)| {
                RequestTrace::new((*tracer).clone(), parent.clone(), engine_request, n.get())
            })
        };
        // An unsubmitted sample's guard drops with the error, freeing its slot.
        let mut admissions =
            (self.admission).admit(n.get(), prompt_token_ids.len() as u64)?.into_iter();

        if n == NonZeroU32::MIN {
            let stream = self
                .submit(
                    trace(&engine_request),
                    engine_request,
                    &prompt_token_ids,
                    remote_prefill_cached_tokens,
                    None,
                    admissions.next().expect("one admission per sample"),
                )
                .await?;
            return Ok(vec![stream]);
        }

        let parallel_sampling = Arc::new(ParallelSamplingStats::new(n.get()));
        let mut streams = Vec::with_capacity(n.get() as usize);
        for index in 0..n.get() {
            let mut child = engine_request.clone();
            child.request_id = format!("{index}_{}", engine_request.request_id);
            // A seed of `-1` means unseeded, like Python's `SamplingParams`, and
            // stays so for every child.
            if let Some(sampling_params) = child.sampling_params.as_mut()
                && let Some(seed) = sampling_params.seed.filter(|&seed| seed != -1)
            {
                sampling_params.seed = Some(seed.wrapping_add(index.into()));
            }
            // A failed submission drops the earlier streams, which aborts them.
            streams.push(
                self.submit(
                    trace(&child),
                    child,
                    &prompt_token_ids,
                    remote_prefill_cached_tokens,
                    Some(parallel_sampling.clone()),
                    admissions.next().expect("one admission per sample"),
                )
                .await?,
            );
        }
        Ok(streams)
    }

    /// Submit one prepared engine request and track it until its stream drops.
    async fn submit(
        &self,
        trace: Option<RequestTrace>,
        engine_request: EngineCoreRequest,
        prompt_token_ids: &Arc<[u32]>,
        remote_prefill_cached_tokens: Option<usize>,
        parallel_sampling: Option<Arc<ParallelSamplingStats>>,
        admission: AdmissionGuard,
    ) -> Result<GenerateOutputStream> {
        let arrival_time = engine_request.arrival_time;
        let max_tokens_param = (engine_request.sampling_params.as_ref()).map(|p| p.max_tokens);
        let prompt_len = prompt_token_ids.len() as u32;
        let watermark_requested =
            (engine_request.sampling_params.as_ref()).is_some_and(|p| p.watermarking);

        let (stream, guard) = self.call_tracked(engine_request, admission).await?;

        let request_metrics = RequestMetricsTracker::new(
            self.request_metric_handles(stream.engine_index()),
            arrival_time,
            prompt_len,
            max_tokens_param,
            parallel_sampling,
            watermark_requested,
        );

        Ok(GenerateOutputStream::new(
            prompt_token_ids.clone(),
            remote_prefill_cached_tokens,
            stream,
            request_metrics,
            trace,
            guard,
        ))
    }

    /// Submit one tokenized pooling request and collect its final output.
    pub async fn encode(&self, req: EncodeRequest) -> Result<EncodeOutput> {
        let prepared = req.prepare(self.randomize_request_id)?;
        let engine_request = prepared.engine_request;
        let external_request_id = engine_request
            .external_req_id
            .clone()
            .expect("prepare always sets external_req_id");
        let arrival_time = engine_request.arrival_time;
        let prompt_len = prepared.prompt_token_ids.len() as u32;
        let admission = (self.admission).admit(1, prompt_len.into())?.pop();
        let admission = admission.expect("one admission per request");

        let (stream, _guard) = self.call_tracked(engine_request, admission).await?;

        let request_metrics = RequestMetricsTracker::new(
            self.request_metric_handles(stream.engine_index()),
            arrival_time,
            prompt_len,
            None,
            None,
            false,
        );
        EncodeCollector::new(stream, request_metrics)
            .collect(external_request_id, prepared.prompt_token_ids)
            .await
    }

    /// Send one prepared engine request, tracking it for aborts by external ID
    /// until the returned guard drops. The admission slot is held until the
    /// engine request finishes.
    async fn call_tracked(
        &self,
        engine_request: EngineCoreRequest,
        admission: AdmissionGuard,
    ) -> Result<(EngineCoreOutputStream, RequestGuard)> {
        let external_request_id = engine_request
            .external_req_id
            .clone()
            .expect("prepare always sets external_req_id");
        let internal_request_id = engine_request.request_id.clone();

        // Record internal engine-core request ID in the current tracing span.
        Span::current().record("engine_request_id", &internal_request_id);

        // A send that fails after this leaves the handles counted but unread,
        // so their items are kept rather than reclaimed before a read.
        if let (Some(cache), Some(features)) = (&self.mm_handouts, &engine_request.mm_features) {
            cache.hand_out(features).map_err(|error| Error::InvalidMultimodalInput {
                message: error.to_string(),
            })?;
        }
        let stream = self.client.call_observed(engine_request, Box::new(admission)).await?;
        let guard = self.inflight.track(external_request_id, internal_request_id);
        Ok((stream, guard))
    }

    fn request_metric_handles(&self, engine_index: u32) -> Arc<RequestMetricHandles> {
        (self.request_metric_handles.get(&engine_index))
            .expect("requests are routed only to connected engines")
            .clone()
    }

    /// Abort in-flight requests by their external (user-supplied) request ids.
    ///
    /// External ids are resolved to the internal engine ids actually known to
    /// engine-core (one external id may map to several internal ids). Unknown
    /// or already-finished ids resolve to nothing and are a safe no-op. The
    /// tracking entries themselves are removed when the corresponding output
    /// streams are dropped, not here.
    pub async fn abort(&self, external_ids: &[String]) -> Result<usize> {
        // Empty `external_ids` means abort every in-flight request.
        let internal_ids = if external_ids.is_empty() {
            self.inflight.all_internal_ids()
        } else {
            self.inflight.resolve(external_ids)
        };
        if internal_ids.is_empty() {
            return Ok(0);
        }
        Ok(self.client.abort(&internal_ids).await?)
    }

    /// Shut down the underlying engine-core client and its background tasks.
    pub async fn shutdown(self) -> Result<()> {
        self.client.shutdown().await?;
        Ok(())
    }
}

#[async_trait::async_trait]
impl Llm for EngineCoreLlm {
    fn info(&self) -> &LlmInfo {
        &self.info
    }

    fn subscribe_health(&self) -> watch::Receiver<bool> {
        self.client.subscribe_health()
    }

    fn subscribe_readiness(&self) -> watch::Receiver<bool> {
        self.client.subscribe_readiness()
    }

    async fn check_health_generate(&self, timeout: Duration) -> std::result::Result<(), NotReady> {
        self.client.check_health_generate(timeout).await
    }

    async fn generate_n(
        &self,
        request: GenerateRequest,
        n: NonZeroU32,
    ) -> Result<Vec<BoxGenerateOutputStream>> {
        let streams = EngineCoreLlm::generate_n(self, request, n).await?;
        Ok(streams.into_iter().map(|stream| stream.boxed()).collect())
    }

    async fn encode(&self, request: EncodeRequest) -> Result<EncodeOutput> {
        EngineCoreLlm::encode(self, request).await
    }

    async fn abort(&self, external_ids: &[String]) -> Result<usize> {
        EngineCoreLlm::abort(self, external_ids).await
    }

    async fn shutdown(self: Box<Self>) -> Result<()> {
        EngineCoreLlm::shutdown(*self).await
    }
}
