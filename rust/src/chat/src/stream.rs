// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use futures::Stream;
use trait_set::trait_set;
use vllm_engine_core_client::protocol::output::{AuxObject, RequestSpecDecodeMetrics};
use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_llm::{RequestTimestamps, WeightVersionSpan};
use vllm_text::{DecodedLogprobs, DecodedPromptLogprobs, EffectiveSampling};

use crate::FinishReason;
use crate::error::{Error, Result};
use crate::event::{AssistantContentBlock, AssistantMessage, ChatEvent, ChatTokenUsage};

/// Final structured assistant message plus terminal stream metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectedAssistantMessage {
    pub message: AssistantMessage,
    pub prompt_token_ids: Arc<[u32]>,
    /// See [`ChatEventStream::prompt_text`].
    pub prompt_text: Option<String>,
    pub prompt_logprobs: Option<DecodedPromptLogprobs>,
    /// Flat `prompt_token_id_logprobs` tensor emitted on request start, if any.
    pub prompt_token_id_logprobs: Option<WireNdArray>,
    pub logprobs: Option<DecodedLogprobs>,
    pub token_ids: Vec<u32>,
    /// Accumulated bit-packed allowed-token mask rows across generated steps.
    pub sampling_mask: Option<SamplingMask>,
    pub usage: ChatTokenUsage,
    pub timestamps: RequestTimestamps,
    /// Per-request speculative-decoding statistics emitted by the engine.
    pub spec_decode_metrics: Option<RequestSpecDecodeMetrics>,
    pub finish_reason: FinishReason,
    /// Connector-specific KV transfer parameters for disaggregated serving.
    pub kv_transfer_params: Option<serde_json::Value>,
    /// Connector-specific encoder cache transfer parameters for disaggregated
    /// serving.
    pub ec_transfer_params: Option<serde_json::Value>,
    /// Weight-version spans over all generated token positions.
    pub weight_versions: Option<Vec<WeightVersionSpan>>,
    /// Routed-expert rows for the whole request, when the engine returned any.
    pub routed_experts: Option<WireNdArray>,
    /// Auxiliary object listings written by the engine, if any.
    pub aux_objects: Option<Vec<AuxObject>>,
}

/// Per-request stream of chat events.
pub struct ChatEventStream {
    request_id: String,
    prompt_text: Option<String>,
    sampling: EffectiveSampling,
    inner: Pin<Box<dyn Stream<Item = Result<ChatEvent>> + Send>>,
}

impl ChatEventStream {
    pub(crate) fn new(
        request_id: String,
        sampling: EffectiveSampling,
        inner: impl crate::output::ChatEventStream,
    ) -> Self {
        Self {
            request_id,
            prompt_text: None,
            sampling,
            inner: Box::pin(inner),
        }
    }

    /// Attach the rendered prompt text reported by [`Self::prompt_text`].
    pub(crate) fn with_prompt_text(mut self, prompt_text: Option<String>) -> Self {
        self.prompt_text = prompt_text;
        self
    }

    /// Return the request ID associated with this stream.
    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    /// Return the prompt text rendered from the chat template, when requested
    /// with [`ChatRequest::return_prompt_text`](crate::ChatRequest::return_prompt_text)
    /// and the renderer produced text rather than token IDs. With multimodal
    /// content, placeholders are not expanded yet.
    pub fn prompt_text(&self) -> Option<&str> {
        self.prompt_text.as_deref()
    }

    /// Take the rendered prompt text out of the stream, so a streaming
    /// consumer can move it into its first chunk without a copy.
    pub fn take_prompt_text(&mut self) -> Option<String> {
        self.prompt_text.take()
    }

    /// Return the sampling values the engine uses for this request, after
    /// model defaults are applied.
    pub fn sampling(&self) -> EffectiveSampling {
        self.sampling
    }

    /// Collect the stream to completion and return the final assembled
    /// assistant message.
    pub async fn collect_message(mut self) -> Result<CollectedAssistantMessage> {
        use futures::StreamExt as _;

        let mut message = AssistantMessage::default();
        let mut prompt_logprobs = None;
        let mut prompt_token_id_logprobs = None;
        let mut prompt_token_ids: Arc<[u32]> = Arc::from([]);
        let prompt_text = self.prompt_text.take();
        // Kept when empty: a beam can stop at EOS before returning any token.
        let mut output_logprobs: Option<DecodedLogprobs> = None;
        let mut token_ids: Vec<u32> = Vec::new();
        let mut sampling_mask: Option<SamplingMask> = None;
        while let Some(event) = self.next().await.transpose()? {
            match event {
                ChatEvent::Start {
                    prompt_logprobs: start_prompt_logprobs,
                    prompt_token_ids: start_prompt_token_ids,
                    ..
                } => {
                    prompt_logprobs = start_prompt_logprobs;
                    prompt_token_ids = start_prompt_token_ids;
                }
                ChatEvent::PromptTokenIdLogprobs(arr) => {
                    prompt_token_id_logprobs = Some(*arr);
                }
                ChatEvent::SamplingMask(mask) => match sampling_mask.as_mut() {
                    Some(existing) => existing.rows.extend(mask.rows),
                    None => sampling_mask = Some(mask),
                },
                ChatEvent::BlockEnd { block, .. } => message.push_block(block),
                ChatEvent::LogprobsDelta {
                    logprobs,
                    token_ids: delta_ids,
                } => {
                    if let Some(logprobs) = logprobs {
                        output_logprobs
                            .get_or_insert_with(|| DecodedLogprobs { positions: vec![] })
                            .positions
                            .extend(logprobs.positions);
                    }
                    token_ids.extend(delta_ids);
                }
                ChatEvent::Done {
                    message: done,
                    usage,
                    timestamps,
                    first_content_token_ts: _,
                    spec_decode_metrics,
                    finish_reason,
                    kv_transfer_params,
                    ec_transfer_params,
                    weight_versions,
                    routed_experts,
                    aux_objects,
                } => {
                    return Ok(CollectedAssistantMessage {
                        message: done,
                        prompt_token_ids,
                        prompt_text,
                        prompt_logprobs,
                        prompt_token_id_logprobs,
                        logprobs: output_logprobs,
                        token_ids,
                        sampling_mask,
                        usage,
                        timestamps,
                        spec_decode_metrics: spec_decode_metrics.map(|value| *value),
                        finish_reason,
                        kv_transfer_params: kv_transfer_params.map(|value| *value),
                        ec_transfer_params: ec_transfer_params.map(|value| *value),
                        weight_versions,
                        routed_experts: routed_experts.map(|rows| *rows),
                        aux_objects,
                    });
                }
                ChatEvent::ToolCallEnd { call, .. } => {
                    message.push_block(AssistantContentBlock::ToolCall(call));
                }
                ChatEvent::BlockStart { .. }
                | ChatEvent::BlockDelta { .. }
                | ChatEvent::ToolCallStart { .. }
                | ChatEvent::ToolCallArgumentsDelta { .. } => {}
            }
        }

        // Note: this is actually unreachable, as the underlying stream always emit an
        // error on unexpected close.
        Err(Error::StreamClosedBeforeTerminalOutput {
            request_id: self.request_id,
        })
    }
}

impl Stream for ChatEventStream {
    type Item = Result<ChatEvent>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

trait_set! {
    pub trait ChatEventStreamTrait = Stream<Item = Result<ChatEvent>> + Send + 'static;
}

#[cfg(test)]
mod tests {

    use futures::stream;
    use vllm_engine_core_client::protocol::output::RequestSpecDecodeMetrics;
    use vllm_llm::FinishReason;
    use vllm_text::{
        DecodedLogprobs, DecodedPositionLogprobs, DecodedPromptLogprobs, DecodedTokenLogprob,
    };

    use super::{ChatEventStream, CollectedAssistantMessage, EffectiveSampling};
    use crate::error::Error;
    use crate::event::{ChatEvent, ChatTokenUsage};

    fn test_sampling() -> EffectiveSampling {
        EffectiveSampling {
            temperature: 1.0,
            top_p: 1.0,
            max_tokens: 16,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }

    #[tokio::test]
    async fn collect_message_requires_terminal_done_event() {
        let stream = ChatEventStream::new(
            "chat-missing-done".to_string(),
            test_sampling(),
            stream::iter([Ok(ChatEvent::Start {
                prompt_token_ids: vec![].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
            })]),
        );

        let error = stream.collect_message().await.expect_err("missing done");
        assert!(matches!(
            error,
            Error::StreamClosedBeforeTerminalOutput { request_id }
            if request_id == "chat-missing-done"
        ));
    }

    #[tokio::test]
    async fn collect_message_retains_prompt_and_sample_logprobs() {
        let stream = ChatEventStream::new(
            "chat-logprobs".to_string(),
            test_sampling(),
            stream::iter(vec![
                Ok(ChatEvent::Start {
                    prompt_token_ids: vec![10, 11].into(),
                    prompt_cache_usage: Default::default(),
                    prompt_logprobs: Some(DecodedPromptLogprobs {
                        first_token_id: 0,
                        first_token: "o".to_string(),
                        scored_positions: vec![DecodedPositionLogprobs {
                            entries: vec![DecodedTokenLogprob {
                                token_id: 0,
                                token: "p".to_string(),
                                logprob: -0.1,
                                rank: 1,
                            }],
                        }],
                    }),
                }),
                Ok(ChatEvent::LogprobsDelta {
                    logprobs: Some(DecodedLogprobs {
                        positions: vec![DecodedPositionLogprobs {
                            entries: vec![DecodedTokenLogprob {
                                token_id: 0,
                                token: "a".to_string(),
                                logprob: -0.2,
                                rank: 1,
                            }],
                        }],
                    }),
                    token_ids: vec![],
                }),
                Ok(ChatEvent::Done {
                    message: Default::default(),
                    usage: ChatTokenUsage::from(vllm_llm::TokenUsage {
                        prompt_token_count: 2,
                        output_token_count: 1,
                        prompt_cache_usage: Default::default(),
                    }),
                    timestamps: Default::default(),
                    first_content_token_ts: None,
                    spec_decode_metrics: Some(Box::new(RequestSpecDecodeMetrics {
                        num_spec_tokens: 2,
                        histogram: vec![0, 1, 0],
                        num_draft_tokens: 2,
                        ..Default::default()
                    })),
                    finish_reason: FinishReason::stop_eos(),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                    aux_objects: None,
                }),
            ]),
        );

        let stream = stream.with_prompt_text(Some("user: hi\nassistant:".to_string()));
        let collected = stream.collect_message().await.unwrap();
        assert_eq!(
            collected,
            CollectedAssistantMessage {
                message: Default::default(),
                prompt_token_ids: vec![10, 11].into(),
                prompt_text: Some("user: hi\nassistant:".to_string()),
                prompt_logprobs: Some(DecodedPromptLogprobs {
                    first_token_id: 0,
                    first_token: "o".to_string(),
                    scored_positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob {
                            token_id: 0,
                            token: "p".to_string(),
                            logprob: -0.1,
                            rank: 1,
                        }],
                    }],
                }),
                prompt_token_id_logprobs: None,
                logprobs: Some(DecodedLogprobs {
                    positions: vec![DecodedPositionLogprobs {
                        entries: vec![DecodedTokenLogprob {
                            token_id: 0,
                            token: "a".to_string(),
                            logprob: -0.2,
                            rank: 1,
                        }],
                    }],
                }),
                token_ids: vec![],
                sampling_mask: None,
                usage: ChatTokenUsage::from(vllm_llm::TokenUsage {
                    prompt_token_count: 2,
                    output_token_count: 1,
                    prompt_cache_usage: Default::default(),
                }),
                timestamps: Default::default(),
                spec_decode_metrics: Some(RequestSpecDecodeMetrics {
                    num_spec_tokens: 2,
                    histogram: vec![0, 1, 0],
                    num_draft_tokens: 2,
                    ..Default::default()
                }),
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
                routed_experts: None,
                aux_objects: None,
            }
        );
    }
}
