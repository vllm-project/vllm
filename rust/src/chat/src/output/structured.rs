// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Adapts parsed assistant updates into structured chat events.
//!
//! This module remains the final assembly stage in `vllm-chat`. Token-to-text
//! decoding still lives in `decoded.rs`, while reasoning separation and tool
//! parsing are handled earlier by their own adapters. This stage consumes those
//! parsed deltas and assembles higher-level assistant content blocks.

use asynk_strim_attr::{TryYielder, try_stream};
use futures::{StreamExt as _, pin_mut};
use vllm_text::{DecodedLogprobs, DecodedPositionLogprobs};

use super::{AssistantEvent, AssistantEventStream};
use crate::Result;
use crate::error::Error;
use crate::event::{
    AssistantBlockKind, AssistantContentBlock, AssistantMessage, AssistantToolCall, ChatEvent,
};

/// One currently open assistant text-like block being assembled from streamed
/// deltas.
struct OpenTextBlock {
    /// Stable position of this block in the final assistant message.
    index: usize,
    /// Semantic kind of the block being assembled.
    kind: AssistantBlockKind,
    /// Accumulated text payload for the block.
    text: String,
}

/// One currently open assistant tool call being assembled from streamed deltas.
struct OpenToolCall {
    /// Stable ordinal of this tool call in the assistant tool-call list.
    index: usize,
    /// Stable tool-call ID exposed northbound.
    id: String,
    /// Function name.
    name: String,
    /// Incremental JSON arguments accumulated so far.
    arguments: String,
}

/// Per-stream block assembly state.
///
/// The adapter maintains at most one open text block and one open tool call,
/// and appends deltas to them until the semantic kind changes or the stream
/// terminates.
struct StructuredEventState {
    /// Final assistant message assembled so far.
    message: AssistantMessage,
    /// Currently open text or reasoning block, if any.
    open_text_block: Option<OpenTextBlock>,
    /// Currently open tool call, if any.
    open_tool_call: Option<OpenToolCall>,
    /// Next OpenAI-compatible tool-call ordinal.
    next_tool_call_index: usize,
    /// Maximum number of tool calls surfaced northbound, or `None` for no
    /// limit. Later parsed calls are suppressed.
    max_tool_calls: Option<usize>,
    /// Whether the current tool-call parse is being suppressed.
    suppressing_tool_call: bool,
}

impl StructuredEventState {
    /// Create one fresh assembly state for a new streamed response.
    fn new(max_tool_calls: Option<usize>) -> Self {
        Self {
            message: AssistantMessage::default(),
            open_text_block: None,
            open_tool_call: None,
            next_tool_call_index: 0,
            max_tool_calls,
            suppressing_tool_call: false,
        }
    }

    /// Convert one parsed text delta into zero or more structured chat events.
    fn process_text_delta(
        &mut self,
        kind: AssistantBlockKind,
        delta: String,
        token_count: usize,
        logprobs: Vec<DecodedPositionLogprobs>,
    ) -> Result<Vec<ChatEvent>> {
        let mut events = Vec::new();
        self.close_open_tool_call(&mut events);
        self.push_text_delta(kind, delta, token_count, logprobs, &mut events);
        Ok(events)
    }

    /// Forward per-update sample metadata without attaching it to text blocks.
    fn process_logprobs_delta(
        &mut self,
        logprobs: Option<DecodedLogprobs>,
        token_ids: Vec<u32>,
    ) -> Result<Vec<ChatEvent>> {
        Ok(vec![ChatEvent::LogprobsDelta {
            logprobs,
            token_ids,
        }])
    }

    /// Start one new tool call, closing any incompatible open block first.
    fn start_tool_call(&mut self, id: String, name: String) -> Result<Vec<ChatEvent>> {
        let mut events = Vec::new();
        self.close_open_text_block(&mut events);
        self.close_open_tool_call(&mut events);

        let index = self.next_tool_call_index;
        self.next_tool_call_index += 1;
        if self.max_tool_calls.is_some_and(|max| index >= max) {
            self.suppressing_tool_call = true;
            return Ok(events);
        }

        self.suppressing_tool_call = false;
        self.open_tool_call = Some(OpenToolCall {
            index,
            id: id.clone(),
            name: name.clone(),
            arguments: String::new(),
        });
        events.push(ChatEvent::ToolCallStart { index, id, name });
        Ok(events)
    }

    /// Append one incremental tool-call arguments delta.
    fn push_tool_call_arguments(&mut self, delta: String) -> Result<Vec<ChatEvent>> {
        if self.suppressing_tool_call {
            return Ok(Vec::new());
        }

        let mut events = Vec::new();
        let Some(open_tool_call) = self.open_tool_call.as_mut() else {
            return Err(Error::ToolCallStreamInvariant {
                message: "received tool-call arguments delta without an open tool call".to_string(),
            });
        };
        open_tool_call.arguments.push_str(&delta);
        events.push(ChatEvent::ToolCallArgumentsDelta {
            index: open_tool_call.index,
            delta,
        });
        Ok(events)
    }

    fn finish_tool_call(&mut self, arguments: Option<String>) -> Vec<ChatEvent> {
        if let Some(call) = self.open_tool_call.as_mut()
            && let Some(arguments) = arguments
        {
            call.arguments = arguments;
        }
        let mut events = Vec::new();
        self.close_open_tool_call(&mut events);
        events
    }

    fn abort_tool_call(&mut self, fallback: Option<String>) -> Option<ChatEvent> {
        self.suppressing_tool_call = false;
        let call = self.open_tool_call.take()?;
        if let Some(text) = fallback {
            // Clients have already seen the argument deltas. Restore the source
            // in the final message without sending those bytes again.
            self.message.push_block(AssistantContentBlock::Text { text, phase: None });
        }
        Some(ChatEvent::ToolCallAbort {
            index: call.index,
            call: AssistantToolCall {
                id: call.id,
                name: call.name,
                arguments: call.arguments,
            },
        })
    }

    /// Close any open block before the terminal `Done` event.
    fn close_open_blocks(&mut self) -> Vec<ChatEvent> {
        let mut events = Vec::new();
        self.close_open_text_block(&mut events);
        self.close_open_tool_call(&mut events);
        events
    }

    /// Append one semantic text delta to the current block, or open a new block
    /// when the semantic kind changes.
    fn push_text_delta(
        &mut self,
        kind: AssistantBlockKind,
        delta: String,
        token_count: usize,
        logprobs: Vec<DecodedPositionLogprobs>,
        events: &mut Vec<ChatEvent>,
    ) {
        if delta.is_empty() {
            return;
        }

        match self.open_text_block.as_mut() {
            // If there's a currently open block of the same kind, append to it.
            Some(open_block) if open_block.kind == kind => {
                open_block.text.push_str(&delta);
                events.push(ChatEvent::BlockDelta {
                    index: open_block.index,
                    kind,
                    delta,
                    token_count,
                    logprobs,
                });
            }
            // Otherwise, close the currently open block (if any) and start a
            // new one.
            _ => {
                self.close_open_text_block(events);
                let index = self.message.content.len();
                self.open_text_block = Some(OpenTextBlock {
                    index,
                    kind,
                    text: delta.clone(),
                });
                events.push(ChatEvent::BlockStart { index, kind });
                events.push(ChatEvent::BlockDelta {
                    index,
                    kind,
                    delta,
                    token_count,
                    logprobs,
                });
            }
        }
    }

    /// Finalize the currently open text block, if present.
    fn close_open_text_block(&mut self, events: &mut Vec<ChatEvent>) {
        let Some(open_block) = self.open_text_block.take() else {
            return;
        };

        let block = match open_block.kind {
            AssistantBlockKind::Text { phase } => AssistantContentBlock::Text {
                text: open_block.text,
                phase,
            },
            AssistantBlockKind::Reasoning => AssistantContentBlock::Reasoning {
                text: open_block.text,
            },
            AssistantBlockKind::ToolCall => {
                unreachable!("tool calls must not be assembled as text blocks")
            }
        };
        self.message.push_block(block.clone());
        events.push(ChatEvent::BlockEnd {
            index: open_block.index,
            block,
        });
    }

    /// Finalize the currently open tool call, if present.
    fn close_open_tool_call(&mut self, events: &mut Vec<ChatEvent>) {
        if self.suppressing_tool_call {
            self.suppressing_tool_call = false;
            return;
        }

        let Some(open_tool_call) = self.open_tool_call.take() else {
            return;
        };

        let call = AssistantToolCall {
            id: open_tool_call.id,
            name: open_tool_call.name,
            arguments: open_tool_call.arguments,
        };
        self.message.push_block(AssistantContentBlock::ToolCall(call.clone()));
        events.push(ChatEvent::ToolCallEnd {
            index: open_tool_call.index,
            call,
        });
    }
}

/// Wrap one parsed assistant stream into the public structured chat event
/// stream.
#[try_stream]
pub(crate) async fn structured_chat_event_stream(
    stream: impl AssistantEventStream,
    max_tool_calls: Option<usize>,
    mut y: TryYielder<ChatEvent, Error>,
) -> Result<()> {
    pin_mut!(stream);

    let mut state = StructuredEventState::new(max_tool_calls);

    while let Some(event) = stream.next().await.transpose()? {
        match event {
            AssistantEvent::Start {
                prompt_token_ids,
                prompt_cache_usage,
                prompt_logprobs,
            } => {
                y.yield_ok(ChatEvent::Start {
                    prompt_token_ids,
                    prompt_cache_usage,
                    prompt_logprobs,
                })
                .await;
            }
            AssistantEvent::TextDelta {
                kind,
                delta,
                token_count,
                logprobs,
            } => {
                for next in state.process_text_delta(kind, delta, token_count, logprobs)? {
                    y.yield_ok(next).await;
                }
            }
            AssistantEvent::LogprobsDelta {
                logprobs,
                token_ids,
            } => {
                for next in state.process_logprobs_delta(logprobs, token_ids)? {
                    y.yield_ok(next).await;
                }
            }
            AssistantEvent::ToolCallStart { id, name } => {
                for next in state.start_tool_call(id, name)? {
                    y.yield_ok(next).await;
                }
            }
            AssistantEvent::ToolCallArgumentsDelta { delta } => {
                for next in state.push_tool_call_arguments(delta)? {
                    y.yield_ok(next).await;
                }
            }
            AssistantEvent::ToolCallEnd { arguments } => {
                for next in state.finish_tool_call(arguments) {
                    y.yield_ok(next).await;
                }
            }
            AssistantEvent::ToolCallAbort { fallback } => {
                if let Some(next) = state.abort_tool_call(fallback) {
                    y.yield_ok(next).await;
                }
            }
            AssistantEvent::Done {
                usage,
                timestamps,
                first_content_token_ts,
                spec_decode_metrics,
                finish_reason,
                kv_transfer_params,
                ec_transfer_params,
                weight_versions,
                routed_experts,
            } => {
                for next in state.close_open_blocks() {
                    y.yield_ok(next).await;
                }
                y.yield_ok(ChatEvent::Done {
                    message: std::mem::take(&mut state.message),
                    usage,
                    timestamps,
                    first_content_token_ts,
                    spec_decode_metrics,
                    finish_reason,
                    kv_transfer_params,
                    ec_transfer_params,
                    weight_versions,
                    routed_experts,
                })
                .await;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use futures::{StreamExt as _, stream};

    use super::{StructuredEventState, structured_chat_event_stream};
    use crate::FinishReason;
    use crate::error::Error;
    use crate::event::{AssistantBlockKind, AssistantMessageExt as _, ChatEvent, ChatTokenUsage};
    use crate::output::AssistantEvent;

    #[test]
    fn completed_arguments_replace_streamed_duplicates() {
        let mut state = StructuredEventState::new(None);
        state.start_tool_call("call_1".into(), "weather".into()).unwrap();
        state.push_tool_call_arguments(r#"{"city":"SF","city":"NYC"}"#.into()).unwrap();
        let events = state.finish_tool_call(Some(r#"{"city":"NYC"}"#.into()));
        let ChatEvent::ToolCallEnd { call, .. } = &events[0] else {
            panic!("expected completed call");
        };
        assert_eq!(call.arguments, r#"{"city":"NYC"}"#);
        assert_eq!(state.message.tool_calls().next().unwrap(), call);
    }

    #[test]
    fn aborted_call_preserves_previous_completed_call() {
        let mut state = StructuredEventState::new(None);
        state.start_tool_call("call_1".into(), "first".into()).unwrap();
        state.push_tool_call_arguments("{}".into()).unwrap();
        state.finish_tool_call(None);
        state.start_tool_call("call_2".into(), "second".into()).unwrap();
        state.push_tool_call_arguments(r#"{"city":"Par"#.into()).unwrap();
        let ChatEvent::ToolCallAbort { index, call } = state.abort_tool_call(None).unwrap() else {
            panic!("expected aborted call");
        };
        assert_eq!(index, 1);
        assert_eq!(call.id, "call_2");
        assert_eq!(call.arguments, r#"{"city":"Par"#);
        assert!(state.close_open_blocks().is_empty());
        assert_eq!(
            state
                .message
                .tool_calls()
                .map(|call| (call.id.as_str(), call.arguments.as_str()))
                .collect::<Vec<_>>(),
            vec![("call_1", "{}")]
        );
    }

    #[tokio::test]
    async fn structured_stream_closes_tool_call_on_done() {
        let events = stream::iter(vec![
            Ok(AssistantEvent::ToolCallStart {
                id: "call_1".to_string(),
                name: "get_weather".to_string(),
            }),
            Ok(AssistantEvent::ToolCallArgumentsDelta {
                delta: r#"{"city":"Paris"}"#.to_string(),
            }),
            Ok(AssistantEvent::Done {
                usage: ChatTokenUsage::from(vllm_llm::TokenUsage {
                    prompt_token_count: 1,
                    output_token_count: 1,
                    prompt_cache_usage: Default::default(),
                }),
                timestamps: Default::default(),
                first_content_token_ts: None,
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
                routed_experts: None,
            }),
        ]);

        let events = structured_chat_event_stream(events, None)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<crate::Result<Vec<_>>>()
            .unwrap();

        assert_matches!(events[0], ChatEvent::ToolCallStart { .. });
        assert_matches!(events[1], ChatEvent::ToolCallArgumentsDelta { .. });
        let ChatEvent::ToolCallEnd { call, .. } = &events[2] else {
            panic!("expected tool call end");
        };
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments, r#"{"city":"Paris"}"#);
        let ChatEvent::Done { message, .. } = &events[3] else {
            panic!("expected done");
        };
        let tool_calls = message.tool_calls().collect::<Vec<_>>();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, "call_1");
        assert_eq!(tool_calls[0].arguments, r#"{"city":"Paris"}"#);
    }

    #[tokio::test]
    async fn structured_stream_closes_previous_tool_call_on_next_start() {
        let events = stream::iter(vec![
            Ok(AssistantEvent::ToolCallStart {
                id: "call_1".to_string(),
                name: "first".to_string(),
            }),
            Ok(AssistantEvent::ToolCallArgumentsDelta {
                delta: r#"{"a":1}"#.to_string(),
            }),
            Ok(AssistantEvent::ToolCallStart {
                id: "call_2".to_string(),
                name: "second".to_string(),
            }),
            Ok(AssistantEvent::ToolCallArgumentsDelta {
                delta: r#"{"b":2}"#.to_string(),
            }),
            Ok(AssistantEvent::Done {
                usage: ChatTokenUsage::from(vllm_llm::TokenUsage {
                    prompt_token_count: 1,
                    output_token_count: 1,
                    prompt_cache_usage: Default::default(),
                }),
                timestamps: Default::default(),
                first_content_token_ts: None,
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
                routed_experts: None,
            }),
        ]);

        let events = structured_chat_event_stream(events, None)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<crate::Result<Vec<_>>>()
            .unwrap();

        assert_matches!(events[0], ChatEvent::ToolCallStart { .. });
        assert_matches!(events[1], ChatEvent::ToolCallArgumentsDelta { .. });
        let ChatEvent::ToolCallEnd { call, .. } = &events[2] else {
            panic!("expected first tool call end");
        };
        assert_eq!(call.name, "first");
        assert_matches!(events[3], ChatEvent::ToolCallStart { .. });
        let ChatEvent::Done { message, .. } = &events[6] else {
            panic!("expected done");
        };
        let tool_calls = message.tool_calls().collect::<Vec<_>>();
        assert_eq!(tool_calls.len(), 2);
        assert_eq!(tool_calls[0].name, "first");
        assert_eq!(tool_calls[1].name, "second");
    }

    #[tokio::test]
    async fn structured_stream_numbers_tool_calls_independent_of_text_blocks() {
        let events = stream::iter(vec![
            Ok(AssistantEvent::TextDelta {
                kind: AssistantBlockKind::Text { phase: None },
                delta: "before".to_string(),
                token_count: 0,
                logprobs: Vec::new(),
            }),
            Ok(AssistantEvent::ToolCallStart {
                id: "call_1".to_string(),
                name: "get_weather".to_string(),
            }),
            Ok(AssistantEvent::ToolCallArgumentsDelta {
                delta: r#"{"city":"Paris"}"#.to_string(),
            }),
            Ok(AssistantEvent::Done {
                usage: ChatTokenUsage::from(vllm_llm::TokenUsage {
                    prompt_token_count: 1,
                    output_token_count: 1,
                    prompt_cache_usage: Default::default(),
                }),
                timestamps: Default::default(),
                first_content_token_ts: None,
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
                routed_experts: None,
            }),
        ]);

        let events = structured_chat_event_stream(events, None)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<crate::Result<Vec<_>>>()
            .unwrap();

        assert_matches!(
            events[0],
            ChatEvent::BlockStart {
                index: 0,
                kind: AssistantBlockKind::Text { .. },
            }
        );
        assert_matches!(events[2], ChatEvent::BlockEnd { index: 0, .. });
        assert_matches!(events[3], ChatEvent::ToolCallStart { index: 0, .. });
        assert_matches!(
            events[4],
            ChatEvent::ToolCallArgumentsDelta { index: 0, .. }
        );
        assert_matches!(events[5], ChatEvent::ToolCallEnd { index: 0, .. });
    }

    #[tokio::test]
    async fn structured_stream_closes_tool_call_before_text() {
        let events = stream::iter(vec![
            Ok(AssistantEvent::ToolCallStart {
                id: "call_1".to_string(),
                name: "get_weather".to_string(),
            }),
            Ok(AssistantEvent::ToolCallArgumentsDelta {
                delta: r#"{"city":"Paris"}"#.to_string(),
            }),
            Ok(AssistantEvent::TextDelta {
                kind: AssistantBlockKind::Text { phase: None },
                delta: "done".to_string(),
                token_count: 0,
                logprobs: Vec::new(),
            }),
            Ok(AssistantEvent::Done {
                usage: ChatTokenUsage::from(vllm_llm::TokenUsage {
                    prompt_token_count: 1,
                    output_token_count: 1,
                    prompt_cache_usage: Default::default(),
                }),
                timestamps: Default::default(),
                first_content_token_ts: None,
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
                routed_experts: None,
            }),
        ]);

        let events = structured_chat_event_stream(events, None)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<crate::Result<Vec<_>>>()
            .unwrap();

        assert_matches!(events[2], ChatEvent::ToolCallEnd { .. });
        assert_matches!(
            events[3],
            ChatEvent::BlockStart {
                kind: AssistantBlockKind::Text { .. },
                ..
            }
        );
        let ChatEvent::Done { message, .. } = &events[6] else {
            panic!("expected done");
        };
        assert_eq!(message.text(), "done");
        assert_eq!(message.tool_calls().count(), 1);
    }

    #[tokio::test]
    async fn structured_stream_rejects_arguments_without_open_tool_call() {
        let events = stream::iter(vec![Ok(AssistantEvent::ToolCallArgumentsDelta {
            delta: "{}".to_string(),
        })]);

        let err = structured_chat_event_stream(events, None)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .next()
            .expect("expected one event")
            .expect_err("expected invariant error");

        assert_matches!(err, Error::ToolCallStreamInvariant { .. });
    }

    #[tokio::test]
    async fn structured_stream_suppresses_later_tool_calls_when_parallel_disabled() {
        let events = stream::iter(vec![
            Ok(AssistantEvent::ToolCallStart {
                id: "call_1".to_string(),
                name: "first".to_string(),
            }),
            Ok(AssistantEvent::ToolCallArgumentsDelta {
                delta: r#"{"a":1}"#.to_string(),
            }),
            Ok(AssistantEvent::ToolCallStart {
                id: "call_2".to_string(),
                name: "second".to_string(),
            }),
            Ok(AssistantEvent::ToolCallArgumentsDelta {
                delta: r#"{"b":2}"#.to_string(),
            }),
            Ok(AssistantEvent::Done {
                usage: ChatTokenUsage::from(vllm_llm::TokenUsage {
                    prompt_token_count: 1,
                    output_token_count: 1,
                    prompt_cache_usage: Default::default(),
                }),
                timestamps: Default::default(),
                first_content_token_ts: None,
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
                routed_experts: None,
            }),
        ]);

        let events = structured_chat_event_stream(events, Some(1))
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<crate::Result<Vec<_>>>()
            .unwrap();

        assert_matches!(events[0], ChatEvent::ToolCallStart { index: 0, .. });
        assert_matches!(
            events[1],
            ChatEvent::ToolCallArgumentsDelta { index: 0, .. }
        );
        assert_matches!(events[2], ChatEvent::ToolCallEnd { index: 0, .. });
        let ChatEvent::Done { message, .. } = &events[3] else {
            panic!("expected done");
        };
        let tool_calls = message.tool_calls().collect::<Vec<_>>();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].name, "first");
    }

    #[tokio::test]
    async fn structured_stream_forwards_reasoning_token_count() {
        let events = stream::iter(vec![
            Ok(AssistantEvent::Start {
                prompt_token_ids: vec![].into(),
                prompt_cache_usage: Default::default(),
                prompt_logprobs: None,
            }),
            Ok(AssistantEvent::TextDelta {
                kind: AssistantBlockKind::Reasoning,
                delta: "think".to_string(),
                token_count: 3,
                logprobs: Vec::new(),
            }),
            Ok(AssistantEvent::Done {
                usage: ChatTokenUsage {
                    engine: vllm_llm::TokenUsage {
                        prompt_token_count: 1,
                        output_token_count: 4,
                        prompt_cache_usage: Default::default(),
                    },
                    reasoning_tokens: 3,
                },
                timestamps: Default::default(),
                first_content_token_ts: None,
                spec_decode_metrics: None,
                finish_reason: FinishReason::stop_eos(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
                routed_experts: None,
            }),
        ]);

        let events = structured_chat_event_stream(events, None)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<crate::Result<Vec<_>>>()
            .unwrap();

        assert_matches!(events[0], ChatEvent::Start { .. });
        assert_matches!(
            events[2],
            ChatEvent::BlockDelta {
                kind: AssistantBlockKind::Reasoning,
                token_count: 3,
                ..
            }
        );
        let ChatEvent::Done { usage, .. } = &events[4] else {
            panic!("expected done");
        };
        assert_eq!(usage.reasoning_tokens, 3);
        assert_eq!(usage.output_token_count, 4);
    }
}
