// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

use enum_as_inner::EnumAsInner;
use futures::stream::FusedStream;
use futures::{Stream, StreamExt as _, pin_mut};
use serde::{Deserialize, Serialize};
use vllm_engine_core_client::protocol::logprobs::Logprobs;
use vllm_engine_core_client::protocol::output::{
    AuxObject, EngineCoreFinishReason, RequestError, RequestSpecDecodeMetrics,
    SpecDecodeOutputStats, SpecDecodeStep, StopReason,
};
use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_engine_core_client::{
    AbortCause, EngineCoreOutputStream, EngineCoreStreamDelivery, EngineCoreStreamOutput,
};

use crate::RequestTimestamps;
use crate::aux_output::AuxOutputRows;
use crate::error::Result;
use crate::inflight::RequestGuard;
use crate::request_metrics::{RequestMetricsTracker, current_unix_timestamp_secs};
use crate::weight_versions::{WeightVersionSpan, WeightVersions};

/// Token usage metadata for one request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenUsage {
    /// Number of prompt tokens sent to the engine.
    pub prompt_token_count: usize,
    /// Number of output tokens generated.
    pub output_token_count: usize,
    /// Prompt-cache accounting reported by the engine.
    pub prompt_cache_usage: PromptCacheUsage,
}

/// Prompt-cache accounting for one request, reported by the engine's prefill
/// stats.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PromptCacheUsage {
    /// Number of prompt tokens served from cache.
    pub cached_token_count: usize,
    /// Number of prompt tokens newly written to the local prefix cache.
    pub cache_creation_token_count: usize,
}

impl PromptCacheUsage {
    /// Fold in the accounting carried by a later output of the same request.
    ///
    /// Prefill stats arrive on one output only and the other outputs carry
    /// zero, so each count keeps the largest value seen.
    pub fn merge(&mut self, later: Self) {
        self.cached_token_count = self.cached_token_count.max(later.cached_token_count);
        self.cache_creation_token_count =
            self.cache_creation_token_count.max(later.cache_creation_token_count);
    }
}

/// Final raw token output plus terminal stream metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectedGenerateOutput {
    pub request_id: String,
    /// The original prompt IDs, or empty for embedding prompts.
    pub prompt_token_ids: Vec<u32>,
    pub prompt_logprobs: Option<Logprobs>,
    pub prompt_token_id_logprobs: Option<WireNdArray>,
    pub token_ids: Vec<u32>,
    pub logprobs: Option<Logprobs>,
    pub finish_reason: FinishReason,
    pub usage: TokenUsage,
    /// Connector-specific KV transfer parameters for disaggregated serving.
    pub kv_transfer_params: Option<serde_json::Value>,
    /// Connector-specific encoder cache transfer parameters for disaggregated
    /// serving.
    pub ec_transfer_params: Option<serde_json::Value>,
    /// Sampling support sets aligned one-to-one with generated token positions.
    pub sampling_mask: Option<SamplingMask>,
    /// Per-request speculative-decoding metrics from the terminal output.
    pub spec_decode_metrics: Option<RequestSpecDecodeMetrics>,
    pub weight_versions: Option<Vec<WeightVersionSpan>>,
    /// Routed-expert rows for the whole request.
    pub routed_experts: Option<WireNdArray>,
    /// Listing of the request's auxiliary outputs in the object store, from
    /// the terminal output.
    pub aux_objects: Option<Vec<AuxObject>>,
}

/// Prompt-scoped metadata emitted only once on the first [`GenerateOutput`] for
/// one request.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratePromptInfo {
    pub context: PromptContext,
    /// Prompt logprobs returned by engine-core for scored prompt positions,
    /// when requested.
    pub prompt_logprobs: Option<Logprobs>,
    /// Log probabilities of `prompt_logprob_token_ids`, when requested.
    pub prompt_token_id_logprobs: Option<WireNdArray>,
}

/// Prompt positions and the token context available for output decoding.
#[derive(Debug, Clone, PartialEq)]
pub enum PromptContext {
    TokenIds(Arc<[u32]>),
    Embeddings {
        num_tokens: usize,
        decode_suffix: Arc<[u32]>,
    },
}

impl PromptContext {
    pub fn num_tokens(&self) -> usize {
        match self {
            Self::TokenIds(ids) => ids.len(),
            Self::Embeddings { num_tokens, .. } => *num_tokens,
        }
    }

    /// The full prompt IDs, only available for ordinary token prompts.
    pub fn token_ids(&self) -> Option<&Arc<[u32]>> {
        match self {
            Self::TokenIds(ids) => Some(ids),
            Self::Embeddings { .. } => None,
        }
    }

    /// The contiguous run of token lookups at the end of the prompt.
    pub fn decode_ids(&self) -> &[u32] {
        match self {
            Self::TokenIds(ids) => ids,
            Self::Embeddings { decode_suffix, .. } => decode_suffix,
        }
    }
}

/// The reason a request finished.
///
/// This is a higher-level abstraction over engine-core's finish and stop
/// reasons.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, EnumAsInner)]
pub enum FinishReason {
    /// Generation stopped for a stop string, stop token, or EOS.
    ///
    /// The inner stop reason is present for explicit stop strings or stop
    /// tokens, and absent for EOS-driven stops.
    Stop(Option<StopReason>),
    /// `max_tokens` or `max_model_len` was reached.
    Length,
    /// The request was aborted by the client.
    Abort,
    /// A request-level error occurred, with the engine's details
    /// when it sent any (e.g. a retryable rejection by a paused engine).
    Error(Option<Box<RequestError>>),
    /// A repetitive token pattern was detected.
    Repetition(Option<StopReason>),
}

impl FinishReason {
    /// Construct a stop finish reason caused by EOS rather than an explicit
    /// stop string/token.
    pub fn stop_eos() -> Self {
        Self::Stop(None)
    }

    /// Returns a human-readable string for this finish reason, used for metrics
    /// and reporting.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stop(_) => "stop",
            Self::Length => "length",
            Self::Abort => "abort",
            Self::Error(_) => "error",
            Self::Repetition(_) => "repetition",
        }
    }

    /// If this is a stop finish reason, returns the inner stop reason if it
    /// exists.
    pub fn as_stop_reason(&self) -> Option<&StopReason> {
        match self {
            Self::Stop(stop_reason) => stop_reason.as_ref(),
            Self::Repetition(stop_reason) => stop_reason.as_ref(),
            _ => None,
        }
    }

    /// If this is a stop finish reason, returns the inner stop reason if it
    /// exists.
    pub fn into_stop_reason(self) -> Option<StopReason> {
        match self {
            Self::Stop(stop_reason) => stop_reason,
            Self::Repetition(stop_reason) => stop_reason,
            _ => None,
        }
    }
}

pub(crate) fn finish_reason_from_engine(
    finish_reason: Option<EngineCoreFinishReason>,
    stop_reason: Option<StopReason>,
    error: Option<Box<RequestError>>,
) -> Option<FinishReason> {
    finish_reason.map(|reason| match reason {
        EngineCoreFinishReason::Stop => FinishReason::Stop(stop_reason),
        EngineCoreFinishReason::Length => FinishReason::Length,
        EngineCoreFinishReason::Abort => FinishReason::Abort,
        EngineCoreFinishReason::Error => FinishReason::Error(error),
        EngineCoreFinishReason::Repetition => FinishReason::Repetition(stop_reason),
    })
}

/// Per-output verify steps, folded only after the consumer trims stop tokens.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpecDecodeChunks(Vec<(usize, Box<SpecDecodeOutputStats>)>);

impl SpecDecodeChunks {
    pub fn new(num_tokens: usize, stats: Option<Box<SpecDecodeOutputStats>>) -> Self {
        Self(stats.map(|stats| (num_tokens, stats)).into_iter().collect())
    }

    fn append(&mut self, later: Self, num_tokens: usize) {
        if later.0.is_empty() {
            // Untracked tokens after a step must be trimmed before that step.
            if let Some((count, _)) = self.0.last_mut() {
                *count += num_tokens;
            }
        } else {
            self.0.extend(later.0);
        }
    }

    /// A stop within a step keeps the entire step's statistics.
    pub fn drop_trailing(&mut self, mut num_tokens: usize) {
        while num_tokens > 0
            && let Some((count, _)) = self.0.last_mut()
        {
            if num_tokens < *count {
                *count -= num_tokens;
                break;
            }
            num_tokens -= *count;
            self.0.pop();
        }
    }

    /// Validate counts here so an invalid step fails only its own request.
    pub fn fold_into(
        self,
        request_id: &str,
        totals: &mut Option<RequestSpecDecodeMetrics>,
    ) -> Result<()> {
        for (_, stats) in self.0 {
            let width = stats.num_spec_tokens;
            let metrics = totals.get_or_insert_with(|| RequestSpecDecodeMetrics {
                num_spec_tokens: u64::from(width),
                histogram: vec![0; width as usize + 1],
                ..Default::default()
            });
            if metrics.num_spec_tokens != u64::from(width) {
                return Err(crate::Error::SpecDecodeWidthChanged {
                    request_id: request_id.to_owned(),
                });
            }
            for SpecDecodeStep {
                drafted,
                accepted,
                verified,
            } in stats.steps
            {
                let bin = metrics.histogram.get_mut(accepted as usize).ok_or_else(|| {
                    crate::Error::InvalidSpecDecodeCount {
                        request_id: request_id.to_owned(),
                        accepted,
                        width,
                    }
                })?;
                *bin += 1;
                metrics.num_draft_tokens += drafted;
                metrics.num_verified_tokens += verified;
                if stats.detailed {
                    metrics.per_step_drafted.push(drafted);
                    metrics.per_step_accepted.push(u64::from(accepted));
                    metrics.per_step_verified.push(verified);
                }
            }
        }
        Ok(())
    }
}

/// Token and logprob output item returned by [`GenerateOutputStream`].
///
/// Original Python output reference:
/// <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/outputs.py#L85-L143>
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateOutput {
    /// Unique ID of the request that produced this output.
    pub request_id: String,
    /// One-time prompt metadata emitted only on the first output for this
    /// request.
    pub prompt_info: Option<Box<GeneratePromptInfo>>,
    /// Newly produced token IDs for this step.
    pub token_ids: Vec<u32>,
    /// Sample logprobs for the generated positions in this step.
    pub logprobs: Option<Logprobs>,
    /// Terminal finish reason, when this is the final output for the request.
    pub finish_reason: Option<FinishReason>,
    /// Prompt-cache accounting, when reported by prefill stats.
    pub prompt_cache_usage: PromptCacheUsage,
    /// Connector-specific KV transfer parameters for disaggregated serving.
    pub kv_transfer_params: Option<Box<serde_json::Value>>,
    /// Connector-specific encoder cache transfer parameters for disaggregated
    /// serving.
    pub ec_transfer_params: Option<Box<serde_json::Value>>,
    /// Sampling support sets aligned one-to-one with `token_ids`.
    pub sampling_mask: Option<SamplingMask>,
    /// Verify steps aligned with the raw outputs in this delivery.
    pub spec_decode_chunks: SpecDecodeChunks,
    /// Weight-version labels of `token_ids`. Consumers append the labels of
    /// every output they keep and build the spans when the request finishes,
    /// so text decoding can drop the labels of tokens cut off by a stop string.
    pub weight_versions: WeightVersions,
    /// Routed-expert rows the engine sent with this output. Consumers append
    /// the rows of every output they keep and concatenate them when the
    /// request finishes, so text decoding can drop the rows of tokens cut off
    /// by a stop string.
    pub routed_experts: AuxOutputRows,
    /// Listing of the request's auxiliary outputs in the object store, when
    /// the engine writes them there. Set on the terminal output only.
    pub aux_objects: Option<Vec<AuxObject>>,
    /// Prefill tokens the request still has to compute, as reported by the
    /// engine. See [`Self::is_progress_only`].
    pub remaining_prefill_tokens: Option<u64>,
    /// Snapshot of engine lifecycle timestamps after this output.
    ///
    /// Every output carries a snapshot because text decoding may finish the
    /// request locally after matching a stop string, before the engine emits a
    /// terminal output.
    pub timestamps: RequestTimestamps,
}

impl GenerateOutput {
    /// Returns the full prompt IDs on the first output for a token prompt.
    /// Embedding prompts carry [`GeneratePromptInfo`] but never return IDs.
    pub fn prompt_token_ids(&self) -> Option<&Arc<[u32]>> {
        self.prompt_info.as_ref()?.context.token_ids()
    }

    /// Returns the prompt logprobs when this output carries
    /// [`GeneratePromptInfo`].
    ///
    /// Only the first output for a request can return `Some`; all later outputs
    /// return `None`.
    pub fn prompt_logprobs(&self) -> Option<&Logprobs> {
        self.prompt_info.as_ref().and_then(|info| info.prompt_logprobs.as_ref())
    }

    /// Returns whether this output is terminal for the request.
    pub fn finished(&self) -> bool {
        self.finish_reason.is_some()
    }

    /// Returns whether this output only reports prefill progress, i.e. it was
    /// converted from an engine-core output for which
    /// [`EngineCoreOutput::is_progress_only`] holds. Such an output never
    /// carries [`GeneratePromptInfo`], which stays for the first output after
    /// it.
    ///
    /// [`EngineCoreOutput::is_progress_only`]: vllm_engine_core_client::protocol::output::EngineCoreOutput::is_progress_only
    pub fn is_progress_only(&self) -> bool {
        self.remaining_prefill_tokens.is_some()
            && self.token_ids.is_empty()
            && self.finish_reason.is_none()
    }

    /// Append a later output of the same request, as if both were produced in
    /// one step. Per-token data is concatenated; per-output fields take the
    /// later output's value, like Python's `RequestState.make_request_output()`
    /// does for the output that flushes a stream interval.
    fn merge(&mut self, next: GenerateOutput) {
        debug_assert!(
            next.prompt_info.is_none(),
            "only the first output carries prompt info"
        );
        self.spec_decode_chunks.append(next.spec_decode_chunks, next.token_ids.len());
        self.token_ids.extend(next.token_ids);
        if let Some(next_logprobs) = next.logprobs {
            match &mut self.logprobs {
                Some(logprobs) => logprobs.positions.extend(next_logprobs.positions),
                None => self.logprobs = Some(next_logprobs),
            }
        }
        if let Some(next_mask) = next.sampling_mask {
            match &mut self.sampling_mask {
                Some(mask) => mask.rows.extend(next_mask.rows),
                None => self.sampling_mask = Some(next_mask),
            }
        }
        self.prompt_cache_usage.merge(next.prompt_cache_usage);
        self.finish_reason = next.finish_reason;
        self.kv_transfer_params = next.kv_transfer_params;
        self.ec_transfer_params = next.ec_transfer_params;
        self.weight_versions.append(next.weight_versions);
        self.routed_experts.append(next.routed_experts);
        self.aux_objects = next.aux_objects;
        if next.remaining_prefill_tokens.is_some() {
            self.remaining_prefill_tokens = next.remaining_prefill_tokens;
        }
        self.timestamps = next.timestamps;
    }
}

#[cfg(any(test, feature = "test-util"))]
impl GenerateOutput {
    /// Build a [`GenerateOutput`] for tests.
    pub fn for_test(
        prompt_token_ids: Option<Arc<[u32]>>,
        token_ids: Vec<u32>,
        finish_reason: Option<FinishReason>,
    ) -> Self {
        let weight_versions = WeightVersions::new(None, token_ids.len());
        Self {
            request_id: String::new(),
            prompt_info: prompt_token_ids.map(|ids| {
                Box::new(GeneratePromptInfo {
                    context: PromptContext::TokenIds(ids),
                    prompt_logprobs: None,
                    prompt_token_id_logprobs: None,
                })
            }),
            token_ids,
            logprobs: None,
            finish_reason,
            prompt_cache_usage: Default::default(),
            kv_transfer_params: None,
            ec_transfer_params: None,
            sampling_mask: None,
            spec_decode_chunks: Default::default(),
            weight_versions,
            routed_experts: AuxOutputRows::default(),
            aux_objects: None,
            remaining_prefill_tokens: None,
            timestamps: RequestTimestamps::default(),
        }
    }
}

/// Stream of per-request generate outputs for one request.
///
/// - A normal termination of the stream represents a clean completion of the
///   request, including a client-initiated abort, which yields a final output
///   with `finish_reason = Abort` before the stream ends.
/// - For errors or unexpected engine-side closes, the stream terminates with an error.
pub struct GenerateOutputStream {
    pending_prompt_info: Option<Box<GeneratePromptInfo>>,
    remote_prefill_cached_tokens: Option<usize>,
    raw_stream: EngineCoreOutputStream,
    request_metrics: RequestMetricsTracker,
    /// Removes this request's external→internal tracking edge on drop. Held for
    /// its `Drop` side effect only; never read directly.
    _request_guard: RequestGuard,
}

impl GenerateOutputStream {
    /// Create a new generate output stream by adapting one raw engine-core
    /// output stream.
    pub(crate) fn new(
        prompt_context: PromptContext,
        remote_prefill_cached_tokens: Option<usize>,
        raw_stream: EngineCoreOutputStream,
        request_metrics: RequestMetricsTracker,
        request_guard: RequestGuard,
    ) -> Self {
        Self {
            remote_prefill_cached_tokens,
            pending_prompt_info: Some(Box::new(GeneratePromptInfo {
                context: prompt_context,
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            })),
            raw_stream,
            request_metrics,
            _request_guard: request_guard,
        }
    }

    /// Return the internal engine request ID bound to this stream.
    pub fn request_id(&self) -> &str {
        self.raw_stream.request_id()
    }

    /// Merge the outputs of one delivery into one output, like Python
    /// `RequestState.make_request_output()` does for outputs held back by
    /// `stream_interval`. Request metrics still observe every raw output.
    fn merge_delivery(&mut self, delivery: EngineCoreStreamDelivery) -> Result<GenerateOutput> {
        // Match rather than iterate, so the common single output is converted
        // without first being moved into an iterator.
        match delivery {
            EngineCoreStreamDelivery::One(output) => self.convert_output(output),
            EngineCoreStreamDelivery::Many(outputs) => {
                let mut outputs = outputs.into_iter();
                let first = outputs.next().expect("deliveries are never empty");
                let mut merged = self.convert_output(first)?;
                for raw in outputs {
                    merged.merge(self.convert_output(raw)?);
                }
                Ok(merged)
            }
        }
    }

    /// Convert one raw engine-core output.
    fn convert_output(&mut self, raw: EngineCoreStreamOutput) -> Result<GenerateOutput> {
        let received_at = current_unix_timestamp_secs();
        self.request_metrics.observe_output(raw.timestamp, received_at, &raw.output);
        let weight_versions =
            WeightVersions::new(raw.weight_version, raw.output.new_token_ids.len());
        let raw = raw.output;
        let progress_only = raw.is_progress_only();

        // Populate the one-time prompt info on the first output.
        if let Some(info) = &mut self.pending_prompt_info
            && info.prompt_logprobs.is_none()
        {
            info.prompt_logprobs =
                raw.new_prompt_logprobs_tensors.map(|value| value.into_direct().unwrap());
        }
        if let Some(info) = &mut self.pending_prompt_info
            && info.prompt_token_id_logprobs.is_none()
        {
            info.prompt_token_id_logprobs = raw.prompt_token_id_logprobs.map(|logprobs| *logprobs);
        }

        let logprobs = raw.new_logprobs.map(|value| value.into_direct().unwrap());
        let sampling_mask = raw.new_sampling_mask.map(|value| value.into_direct().unwrap());
        if let Some(mask) = sampling_mask.as_ref()
            && mask.rows.len() != raw.new_token_ids.len()
        {
            return Err(crate::Error::SamplingMaskTokenCountMismatch {
                request_id: raw.request_id,
                token_count: raw.new_token_ids.len(),
                row_count: mask.rows.len(),
            });
        }
        let prompt_cache_usage = PromptCacheUsage {
            cached_token_count: self
                .remote_prefill_cached_tokens
                .or_else(|| {
                    raw.prefill_stats.as_ref().map(|stats| stats.num_cached_tokens as usize)
                })
                .unwrap_or(0),
            cache_creation_token_count: raw
                .prefill_stats
                .as_ref()
                .map_or(0, |stats| stats.num_cache_creation_tokens as usize),
        };

        // An engine error means the request was rejected before it ran.
        let rejected = raw.error.is_some();
        let finish_reason =
            finish_reason_from_engine(raw.finish_reason, raw.stop_reason, raw.error);
        if let Some(finish_reason) = finish_reason.as_ref()
            && !rejected
        {
            self.request_metrics.record_finished(received_at, finish_reason.clone());
        }
        Ok(GenerateOutput {
            spec_decode_chunks: SpecDecodeChunks::new(
                raw.new_token_ids.len(),
                raw.spec_decode_stats,
            ),
            request_id: raw.request_id,
            prompt_info: if progress_only {
                None
            } else {
                self.pending_prompt_info.take()
            },
            token_ids: raw.new_token_ids,
            logprobs,
            finish_reason,
            prompt_cache_usage,
            kv_transfer_params: raw.kv_transfer_params,
            ec_transfer_params: raw.ec_transfer_params,
            sampling_mask,
            weight_versions,
            routed_experts: AuxOutputRows::from_engine(raw.routed_experts),
            aux_objects: raw.aux_objects,
            remaining_prefill_tokens: raw.remaining_prefill_tokens,
            timestamps: self.request_metrics.timestamps(),
        })
    }
}

impl Stream for GenerateOutputStream {
    type Item = Result<GenerateOutput>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let delivery = match ready!(Pin::new(&mut self.raw_stream).poll_next(cx)) {
            Some(Ok(delivery)) => delivery,
            Some(Err(error)) => return Poll::Ready(Some(Err(error.into()))),
            None => return Poll::Ready(None),
        };
        Poll::Ready(Some(self.merge_delivery(delivery)))
    }
}

impl FusedStream for GenerateOutputStream {
    fn is_terminated(&self) -> bool {
        self.raw_stream.is_terminated()
    }
}

impl Drop for GenerateOutputStream {
    fn drop(&mut self) {
        if self.raw_stream.is_terminated() {
            // Already terminated cleanly, no need to record abort metrics.
            return;
        }

        // If the user or the upper layer drops a live generate stream,
        // `EngineCoreOutputStream::Drop` will trigger an engine-side abort. Record the
        // matching terminal request metrics here so frontend-driven aborts are still
        // visible as `finished_reason=...` instead of disappearing from observability
        // entirely.
        let finish_reason = match AbortCause::current() {
            AbortCause::DroppedStream => FinishReason::Abort,
            AbortCause::StopStringMatched => FinishReason::Stop(None),
        };

        self.request_metrics
            .record_finished(current_unix_timestamp_secs(), finish_reason);
    }
}

#[allow(clippy::manual_async_fn, reason = "specify `Send` bound")]
#[easy_ext::ext(GenerateOutputStreamExt)]
impl<T: Stream<Item = Result<GenerateOutput>> + Send> T {
    /// Collect the raw generate stream to completion and return the final token
    /// output.
    pub fn collect_output(self) -> impl Future<Output = Result<CollectedGenerateOutput>> + Send {
        async move {
            let stream = self;
            pin_mut!(stream);
            let mut prompt_token_ids = None;
            let mut prompt_token_count = 0;
            let mut prompt_logprobs = None;
            let mut prompt_token_id_logprobs = None;
            let mut prompt_cache_usage = PromptCacheUsage::default();
            let mut collected: Option<CollectedGenerateOutput> = None;
            let mut spec_decode_metrics = None;
            let mut weight_versions = WeightVersions::default();
            let mut routed_experts = AuxOutputRows::default();

            while let Some(output) = stream.next().await.transpose()? {
                prompt_cache_usage.merge(output.prompt_cache_usage);
                output
                    .spec_decode_chunks
                    .fold_into(&output.request_id, &mut spec_decode_metrics)?;
                weight_versions.append(output.weight_versions);
                routed_experts.append(output.routed_experts);
                let sampling_mask = output.sampling_mask;
                if let Some(info) = output.prompt_info {
                    prompt_token_count = info.context.num_tokens();
                    if prompt_token_ids.is_none() {
                        prompt_token_ids = info.context.token_ids().map(|ids| ids.to_vec());
                    }
                    if prompt_logprobs.is_none() {
                        prompt_logprobs = info.prompt_logprobs;
                    }
                    if prompt_token_id_logprobs.is_none() {
                        prompt_token_id_logprobs = info.prompt_token_id_logprobs;
                    }
                }

                if let Some(existing) = collected.as_mut() {
                    existing.token_ids.extend(output.token_ids);
                    if let Some(step_logprobs) = output.logprobs {
                        if let Some(collected_logprobs) = existing.logprobs.as_mut() {
                            collected_logprobs.positions.extend(step_logprobs.positions);
                        } else {
                            existing.logprobs = Some(step_logprobs);
                        }
                    }
                    if let Some(mut mask) = sampling_mask {
                        existing.sampling_mask.get_or_insert_default().rows.append(&mut mask.rows);
                    }
                } else {
                    collected = Some(CollectedGenerateOutput {
                        request_id: output.request_id,
                        prompt_token_ids: prompt_token_ids.take().unwrap_or_default(),
                        prompt_logprobs: prompt_logprobs.take(),
                        prompt_token_id_logprobs: prompt_token_id_logprobs.take(),
                        token_ids: output.token_ids,
                        logprobs: output.logprobs,
                        finish_reason: FinishReason::Error(None),
                        usage: TokenUsage {
                            prompt_token_count,
                            output_token_count: 0,
                            prompt_cache_usage,
                        },
                        kv_transfer_params: None,
                        ec_transfer_params: None,
                        sampling_mask,
                        spec_decode_metrics: None,
                        weight_versions: None,
                        routed_experts: None,
                        aux_objects: None,
                    });
                }

                if let Some(finish_reason) = output.finish_reason {
                    let mut collected = collected.expect("terminal output must exist");
                    collected.finish_reason = finish_reason;
                    collected.usage = TokenUsage {
                        prompt_token_count,
                        output_token_count: collected.token_ids.len(),
                        prompt_cache_usage,
                    };
                    collected.kv_transfer_params = output.kv_transfer_params.map(|value| *value);
                    collected.ec_transfer_params = output.ec_transfer_params.map(|value| *value);
                    collected.spec_decode_metrics = spec_decode_metrics;
                    collected.weight_versions = weight_versions.spans();
                    collected.routed_experts = routed_experts.concat()?;
                    collected.aux_objects = output.aux_objects;
                    if let Some(mask) = collected.sampling_mask.as_ref()
                        && mask.rows.len() != collected.token_ids.len()
                    {
                        return Err(crate::Error::SamplingMaskTokenCountMismatch {
                            request_id: collected.request_id,
                            token_count: collected.token_ids.len(),
                            row_count: mask.rows.len(),
                        });
                    }
                    return Ok(collected);
                }
            }

            unreachable!("generate stream should yield an error instead of closing early")
        }
    }
}
