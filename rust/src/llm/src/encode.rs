// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeMap;

use futures::StreamExt as _;
use futures::stream::FusedStream as _;
use vllm_engine_core_client::EngineCoreOutputStream;
use vllm_engine_core_client::protocol::lora::LoraRequest;
use vllm_engine_core_client::protocol::pooling::EngineCorePoolingParams;
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::task::PoolingTask;
use vllm_engine_core_client::protocol::tensor::WireTensor;

use crate::error::{Error, Result};
use crate::output::{FinishReason, finish_reason_from_engine};
use crate::request::engine_request_id;
use crate::request_metrics::{RequestMetricsTracker, current_unix_timestamp_secs};

/// Parameters for one token-level pooling request.
///
/// Engine-core resolves model-aware defaults and performs model-specific
/// validation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PoolingParams {
    /// Whether to apply activation function to the pooler outputs.
    /// `None` lets engine-core resolve the model's default.
    pub use_activation: Option<bool>,
    /// Reduce the dimensions of embeddings if model support matryoshka
    /// representation.
    /// `None` lets engine-core resolve the model's default.
    pub dimensions: Option<u32>,
    /// If set, only the score corresponding to the `step_tag_id` in the
    /// generated sentence should be returned. Otherwise, the scores for all
    /// tokens are returned.
    pub step_tag_id: Option<u32>,
    /// A list of indices for the vocabulary dimensions to be extracted,
    /// such as the token IDs of `good_token` and `bad_token` in the
    /// `math-shepherd-mistral-7b-prm` model.
    pub returned_token_ids: Option<Vec<u32>>,
}

impl PoolingParams {
    fn into_engine(self, task: PoolingTask) -> EngineCorePoolingParams {
        EngineCorePoolingParams {
            use_activation: self.use_activation,
            dimensions: self.dimensions,
            step_tag_id: self.step_tag_id,
            returned_token_ids: self.returned_token_ids,
            task,
        }
    }
}

/// Tokenized pooling request accepted by [`crate::Llm::encode`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodeRequest {
    /// Unique ID of the request.
    pub request_id: String,
    /// Token IDs of the prompt.
    pub prompt_token_ids: Vec<u32>,
    /// The task used for pooling.
    pub task: PoolingTask,
    /// Pooling parameters forwarded to engine-core.
    pub pooling_params: PoolingParams,
    /// Unix timestamp, in seconds, when this request arrived at the frontend.
    pub arrival_time: Option<f64>,
    /// Optional salt used to partition prefix-cache entries for this request.
    pub cache_salt: Option<String>,
    /// Optional tracing headers to forward to engine-core.
    pub trace_headers: Option<BTreeMap<String, String>>,
    /// Request scheduling priority. Lower values are scheduled earlier.
    pub priority: i32,
    /// Optional data-parallel rank override for routing this request.
    pub data_parallel_rank: Option<u32>,
    /// Stable session identity shared by related requests.
    pub session_id: Option<String>,
    /// Optional LoRA adapter request applied to this request.
    pub lora_request: Option<LoraRequest>,
}

/// One owned pooling tensor returned by engine-core.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolingOutput {
    /// Tensor shape reported by the pooler.
    pub shape: Vec<usize>,
    /// Tensor values normalized to float32.
    pub data: Vec<f32>,
}

impl TryFrom<WireTensor> for PoolingOutput {
    type Error = String;

    fn try_from(tensor: WireTensor) -> std::result::Result<Self, Self::Error> {
        // TODO: Preserve the source dtype and resolved bytes here; perform
        // float32 conversion at the text/API output boundary.
        let data = tensor.to_f32_vec()?;
        Ok(Self {
            shape: tensor.shape,
            data,
        })
    }
}

/// Final output of one token-level pooling request.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodeOutput {
    /// External ID of the request.
    pub request_id: String,
    /// Original prompt token IDs.
    pub prompt_token_ids: Vec<u32>,
    /// Final pooling tensor.
    pub output: PoolingOutput,
    /// Number of prompt tokens served from cache.
    pub cached_token_count: usize,
}

#[derive(Debug)]
pub(crate) struct PreparedEncodeRequest {
    pub engine_request: EngineCoreRequest,
    /// The original prompt token IDs, also moved into the raw engine request.
    pub prompt_token_ids: Vec<u32>,
}

impl EncodeRequest {
    pub(crate) fn prepare(self, randomize_request_id: bool) -> Result<PreparedEncodeRequest> {
        if self.prompt_token_ids.is_empty() {
            return Err(Error::EmptyPromptTokenIds {
                request_id: self.request_id,
            });
        }
        let Self {
            request_id,
            prompt_token_ids,
            task,
            pooling_params,
            arrival_time,
            cache_salt,
            trace_headers,
            priority,
            data_parallel_rank,
            session_id,
            lora_request,
        } = self;
        let engine_request_id = engine_request_id(&request_id, randomize_request_id);

        Ok(PreparedEncodeRequest {
            engine_request: EngineCoreRequest {
                request_id: engine_request_id,
                prompt_token_ids: Some(prompt_token_ids.clone().into()),
                mm_features: None,
                sampling_params: None,
                pooling_params: Some(pooling_params.into_engine(task)),
                arrival_time: arrival_time.unwrap_or_else(current_unix_timestamp_secs),
                lora_request,
                cache_salt,
                data_parallel_rank,
                prompt_embeds: None,
                prompt_is_token_ids: None,
                client_index: 0,
                current_wave: 0,
                priority,
                trace_headers,
                resumable: false,
                session_id,
                kv_hints: None,
                external_req_id: Some(request_id),
                reasoning_ended: None,
                reasoning_parser_kwargs: None,
                abort_immediately: false,
                // Computed by the engine-core client, which knows the engine's
                // prefix hash config.
                block_hashes: None,
            },
            prompt_token_ids,
        })
    }
}

/// One submitted pooling request: its engine-core stream and request metrics.
///
/// Dropping it before the engine finishes the request aborts the request
/// through the stream's own `Drop`, and counts it as aborted, like a dropped
/// `GenerateOutputStream`.
pub(crate) struct EncodeCollector {
    stream: EngineCoreOutputStream,
    /// Taken once the request's terminal metrics are settled: recorded, or
    /// skipped for a request that never ran.
    request_metrics: Option<RequestMetricsTracker>,
}

impl EncodeCollector {
    pub(crate) fn new(
        stream: EngineCoreOutputStream,
        request_metrics: RequestMetricsTracker,
    ) -> Self {
        Self {
            stream,
            request_metrics: Some(request_metrics),
        }
    }

    /// Settle the request's terminal metrics, recording `finish_reason` if
    /// given.
    fn settle_metrics(&mut self, received_at: f64, finish_reason: Option<FinishReason>) {
        if let Some(request_metrics) = self.request_metrics.take()
            && let Some(finish_reason) = finish_reason
        {
            request_metrics.record_finished(received_at, finish_reason);
        }
    }

    /// Collect the request's final pooling output.
    pub(crate) async fn collect(
        mut self,
        request_id: String,
        prompt_token_ids: Vec<u32>,
    ) -> Result<EncodeOutput> {
        let mut pooling_output: Option<Box<WireTensor>> = None;
        let mut cached_token_count = 0;

        loop {
            let delivery = match self.stream.next().await {
                Some(Ok(delivery)) => delivery,
                // Like generate, a failed engine-core stream records nothing.
                Some(Err(error)) => {
                    self.settle_metrics(current_unix_timestamp_secs(), None);
                    return Err(error.into());
                }
                None => {
                    unreachable!("engine-core stream closes only after a final output or an error")
                }
            };
            for raw in delivery {
                let received_at = current_unix_timestamp_secs();
                if let Some(request_metrics) = self.request_metrics.as_mut() {
                    request_metrics.observe_output(raw.timestamp, received_at, &raw.output);
                }
                let output = raw.output;
                cached_token_count = cached_token_count.max(
                    (output.prefill_stats.as_ref())
                        .map_or(0, |stats| stats.num_cached_tokens as usize),
                );

                if let Some(tensor) = output.pooling_output
                    && pooling_output.replace(tensor).is_some()
                {
                    self.settle_metrics(received_at, Some(FinishReason::Error(None)));
                    return Err(Error::InvalidPoolingOutput {
                        request_id,
                        message: "received more than one pooling output".to_string(),
                    });
                }

                // An engine error means the request was rejected before it
                // ran, which leaves no request metrics, as in Python.
                if output.error.is_some() {
                    self.settle_metrics(received_at, None);
                    return Err(Error::EngineRequestFailed {
                        request_id,
                        error: output.error,
                    });
                }
                let Some(finish_reason) =
                    finish_reason_from_engine(output.finish_reason, output.stop_reason, None)
                else {
                    continue;
                };
                // An engine-internal failure, without details.
                if let FinishReason::Error(_) = finish_reason {
                    self.settle_metrics(received_at, Some(finish_reason));
                    return Err(Error::EngineRequestFailed {
                        request_id,
                        error: None,
                    });
                }
                let decoded = match pooling_output.take() {
                    Some(tensor) => PoolingOutput::try_from(*tensor),
                    None => Err("request finished without a pooling output".to_string()),
                };
                let output = match decoded {
                    Ok(output) => output,
                    Err(message) => {
                        self.settle_metrics(received_at, Some(FinishReason::Error(None)));
                        return Err(Error::InvalidPoolingOutput {
                            request_id,
                            message,
                        });
                    }
                };
                self.settle_metrics(received_at, Some(finish_reason));
                return Ok(EncodeOutput {
                    request_id,
                    prompt_token_ids,
                    output,
                    cached_token_count,
                });
            }
        }
    }
}

impl Drop for EncodeCollector {
    fn drop(&mut self) {
        // Dropped while the engine still runs the request: the stream's own
        // `Drop` aborts it there.
        if !self.stream.is_terminated() {
            self.settle_metrics(current_unix_timestamp_secs(), Some(FinishReason::Abort));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    fn sample_request() -> EncodeRequest {
        EncodeRequest {
            request_id: "embed-1".to_string(),
            prompt_token_ids: vec![11, 22],
            task: PoolingTask::Embed,
            pooling_params: PoolingParams {
                use_activation: Some(false),
                dimensions: Some(128),
                step_tag_id: None,
                returned_token_ids: None,
            },
            arrival_time: Some(42.5),
            cache_salt: Some("salt".to_string()),
            trace_headers: Some(BTreeMap::from([(
                "x-trace-id".to_string(),
                "abc".to_string(),
            )])),
            priority: 3,
            data_parallel_rank: Some(2),
            session_id: Some("session-1".to_string()),
            lora_request: None,
        }
    }

    #[test]
    fn prepare_lowers_pooling_request() {
        let prepared = sample_request().prepare(false).unwrap();
        let request = prepared.engine_request;

        assert_eq!(request.request_id, "embed-1");
        assert_eq!(request.external_req_id.as_deref(), Some("embed-1"));
        assert!(request.sampling_params.is_none());
        assert_eq!(
            request.pooling_params,
            Some(EngineCorePoolingParams {
                use_activation: Some(false),
                dimensions: Some(128),
                step_tag_id: None,
                returned_token_ids: None,
                task: PoolingTask::Embed,
            })
        );
        assert_eq!(request.arrival_time, 42.5);
        assert_eq!(request.cache_salt.as_deref(), Some("salt"));
        assert_eq!(request.data_parallel_rank, Some(2));
        assert_eq!(request.session_id.as_deref(), Some("session-1"));
    }

    #[test]
    fn prepare_rejects_empty_prompt_tokens() {
        let mut request = sample_request();
        request.prompt_token_ids.clear();

        assert_matches!(
            request.prepare(true).unwrap_err(),
            Error::EmptyPromptTokenIds { request_id } if request_id == "embed-1"
        );
    }
}
