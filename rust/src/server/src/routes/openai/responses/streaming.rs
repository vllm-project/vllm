// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Streaming event state machine for the Responses API.
//!
//! Maps the structured `vllm-chat` event stream (`ChatEvent`) onto the OpenAI
//! Responses SSE event protocol. Event shapes and emission order mirror the
//! simple (non-Harmony) streaming path of the Python frontend in
//! `vllm/entrypoints/openai/responses/streaming_events.py`, with one
//! deliberate improvement: item IDs stay consistent between streamed events
//! and the terminal response payload.

use std::sync::Arc;

use serde::Serialize;
use serde_json::{Map, Value};
use uuid::Uuid;
use vllm_chat::{
    AssistantBlockKind, AssistantContentBlock, AssistantToolCall, ChatEvent, FinishReason, Phase,
};
use vllm_text::{DecodedPositionLogprobs, DecodedTokenLogprob};

use super::tools::{ResponsesToolNames, ToolIdentity};
use super::types::{
    AssistantRole, ResponseItemStatus, ResponseLogprob, ResponseOutputContentPart,
    ResponseOutputItem, ResponseTopLogprob, ResponsesResponse, TextPart, ToolSearchExecution,
};
use crate::routes::openai::utils::logprobs::{clamp_logprob, format_token};

/// One Responses API SSE event payload.
///
/// The wire `type` comes from [`Self::event_type`], which also names the SSE
/// `event:` line, so it is added by [`SequencedEvent`] rather than repeated
/// as a serde tag.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum ResponseStreamEvent {
    Created {
        response: Arc<ResponsesResponse>,
    },
    InProgress {
        response: Arc<ResponsesResponse>,
    },
    Completed {
        response: Arc<ResponsesResponse>,
    },
    Incomplete {
        response: Arc<ResponsesResponse>,
    },
    Failed {
        response: Arc<ResponsesResponse>,
    },
    OutputItemAdded {
        output_index: u32,
        item: ResponseOutputItem,
    },
    OutputItemDone {
        output_index: u32,
        item: ResponseOutputItem,
    },
    ContentPartAdded {
        item_id: String,
        output_index: u32,
        content_index: u32,
        part: ResponseStreamPart,
    },
    ContentPartDone {
        item_id: String,
        output_index: u32,
        content_index: u32,
        part: ResponseStreamPart,
    },
    OutputTextDelta {
        item_id: String,
        output_index: u32,
        content_index: u32,
        delta: String,
        /// The rows of the tokens this delta is the first to show.
        logprobs: Vec<ResponseLogprob>,
    },
    OutputTextDone {
        item_id: String,
        output_index: u32,
        content_index: u32,
        text: String,
        /// All rows of the part.
        logprobs: Vec<ResponseLogprob>,
    },
    ReasoningTextDelta {
        item_id: String,
        output_index: u32,
        content_index: u32,
        delta: String,
    },
    ReasoningTextDone {
        item_id: String,
        output_index: u32,
        content_index: u32,
        text: String,
    },
    FunctionCallArgumentsDelta {
        item_id: String,
        output_index: u32,
        delta: String,
    },
    FunctionCallArgumentsDone {
        item_id: String,
        output_index: u32,
        name: String,
        arguments: String,
    },
}

impl ResponseStreamEvent {
    /// Return the wire event type (used for `type` and the SSE `event:` line).
    pub(crate) fn event_type(&self) -> &'static str {
        match self {
            Self::Created { .. } => "response.created",
            Self::InProgress { .. } => "response.in_progress",
            Self::Completed { .. } => "response.completed",
            Self::Incomplete { .. } => "response.incomplete",
            Self::Failed { .. } => "response.failed",
            Self::OutputItemAdded { .. } => "response.output_item.added",
            Self::OutputItemDone { .. } => "response.output_item.done",
            Self::ContentPartAdded { .. } => "response.content_part.added",
            Self::ContentPartDone { .. } => "response.content_part.done",
            Self::OutputTextDelta { .. } => "response.output_text.delta",
            Self::OutputTextDone { .. } => "response.output_text.done",
            Self::ReasoningTextDelta { .. } => "response.reasoning_text.delta",
            Self::ReasoningTextDone { .. } => "response.reasoning_text.done",
            Self::FunctionCallArgumentsDelta { .. } => "response.function_call_arguments.delta",
            Self::FunctionCallArgumentsDone { .. } => "response.function_call_arguments.done",
        }
    }
}

/// Wire form of one event: `type` and `sequence_number` next to the payload,
/// matching how the Python frontend serializes its typed SDK events.
/// `sequence_number` is assigned centrally by the SSE encoder for all events
/// of one request.
#[derive(Debug, Serialize)]
pub(crate) struct SequencedEvent<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    sequence_number: u64,
    #[serde(flatten)]
    event: &'a ResponseStreamEvent,
}

impl<'a> SequencedEvent<'a> {
    pub(crate) fn new(event: &'a ResponseStreamEvent, sequence_number: u64) -> Self {
        Self {
            event_type: event.event_type(),
            sequence_number,
            event,
        }
    }
}

/// Content part carried by `response.content_part.*` events.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum ResponseStreamPart {
    Output(ResponseOutputContentPart),
    Reasoning(TextPart),
}

/// State machine that maps one `vllm-chat` event stream onto Responses API
/// SSE events.
///
/// Items open lazily on the first non-empty delta so empty blocks never
/// appear in the stream, matching the Python state machine. Completed items
/// are the response's `output` for both streaming and non-streaming
/// requests, so streamed events and the terminal payload agree about items
/// and IDs.
pub(crate) struct OutputItemStreamer {
    /// The currently open output item, if any.
    current: Option<OpenItem>,
    /// Whether reasoning items appear in the stream and final output.
    include_reasoning: bool,
    /// How the answer's `output_text` parts report their rows, when the
    /// request selects their logprobs.
    output_text_logprobs: Option<OutputTextLogprobs>,
    /// Reports calls of flat namespaced tool names with their namespace.
    tool_names: ResponsesToolNames,
    /// Items completed so far, in output order.
    completed_items: Vec<ResponseOutputItem>,
    /// Whether the last completed item still owes its `output_item.done`
    /// event: its status is unknown until another item starts or generation
    /// ends.
    last_item_done_pending: bool,
}

/// How the logprob rows of an `output_text` part are reported.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OutputTextLogprobs {
    /// The ranked candidates per row.
    pub top_logprobs: usize,
    /// Label each token `token_id:{id}` (`--return-tokens-as-token-ids`).
    pub return_tokens_as_token_ids: bool,
}

/// The currently streamed assistant output item.
enum OpenItem {
    Reasoning {
        item_id: String,
        text: String,
    },
    Message {
        item_id: String,
        text: String,
        /// The selected rows of the part so far.
        logprobs: Vec<ResponseLogprob>,
        phase: Option<Phase>,
    },
    FunctionCall {
        item_id: String,
        call_id: String,
        /// The name the model called, flat for a namespaced function.
        called_name: String,
        arguments: String,
    },
    ToolSearchCall {
        item_id: String,
        call_id: String,
        arguments: String,
    },
}

impl OutputItemStreamer {
    pub(crate) fn new(
        include_reasoning: bool,
        output_text_logprobs: Option<OutputTextLogprobs>,
        tool_names: ResponsesToolNames,
    ) -> Self {
        Self {
            current: None,
            include_reasoning,
            output_text_logprobs,
            tool_names,
            completed_items: Vec::new(),
            last_item_done_pending: false,
        }
    }

    /// Process one chat event, returning the SSE events to emit.
    pub(crate) fn on_event(&mut self, event: &ChatEvent) -> Vec<ResponseStreamEvent> {
        let mut events = match event {
            ChatEvent::Start { .. } | ChatEvent::LogprobsDelta { .. } | ChatEvent::Done { .. } => {
                vec![]
            }
            ChatEvent::BlockStart { .. } => vec![],
            ChatEvent::BlockDelta {
                kind,
                delta,
                logprobs,
                ..
            } => {
                if delta.is_empty() {
                    return vec![];
                }
                match kind {
                    AssistantBlockKind::Reasoning => {
                        if !self.include_reasoning {
                            return vec![];
                        }
                        let mut events = self.open_reasoning_if_needed();
                        events.push(self.reasoning_delta(delta.clone()));
                        events
                    }
                    AssistantBlockKind::Text { phase } => {
                        let mut events = self.open_message_if_needed(*phase);
                        events.push(self.text_delta(delta.clone(), logprobs));
                        events
                    }
                    // Tool-calls flow through the dedicated events.
                    AssistantBlockKind::ToolCall => vec![],
                }
            }
            ChatEvent::BlockEnd { block, .. } => match block.kind() {
                AssistantBlockKind::Reasoning if !self.include_reasoning => vec![],
                AssistantBlockKind::Reasoning => self.close_reasoning(block_text(block)),
                AssistantBlockKind::Text { .. } => self.close_message(block_text(block)),
                // Tool-call blocks flow through the dedicated events.
                AssistantBlockKind::ToolCall => vec![],
            },
            ChatEvent::ToolCallStart { id, name, .. } => {
                let mut events = self.close_current(None);
                events.push(if self.tool_names.is_tool_search(name) {
                    self.open_tool_search_call(id)
                } else {
                    self.open_function_call(id, name)
                });
                events
            }
            ChatEvent::ToolCallArgumentsDelta { delta, .. } => {
                if delta.is_empty() {
                    return vec![];
                }
                self.tool_call_delta(delta.clone()).into_iter().collect()
            }
            ChatEvent::ToolCallEnd { call, .. } => self.close_current(Some(call)),
            ChatEvent::ToolCallAbort { call, .. } => {
                let index = self.completed_items.len();
                let events = self.close_current(Some(call));
                if let Some(item) = self.completed_items.get_mut(index) {
                    item.mark_incomplete();
                }
                events
            }
        };
        if let Some(position) = events
            .iter()
            .position(|event| matches!(event, ResponseStreamEvent::OutputItemAdded { .. }))
            && let Some(done) = self.take_last_item_done()
        {
            events.insert(position, done);
        }
        events
    }

    /// Close any still-open item, returning the close events.
    ///
    /// `finish_reason` is `None` when the stream failed before its terminal
    /// event. The item generation stopped in is marked incomplete when it was
    /// cut: by the token limit (the chat layer closes open blocks before the
    /// terminal event, so it is the last item), or by a stream failure (only
    /// an item still open was cut).
    pub(crate) fn on_stream_end(
        &mut self,
        finish_reason: Option<&FinishReason>,
    ) -> Vec<ResponseStreamEvent> {
        let interrupted = self.current.is_some();
        let mut events = self.close_current(None);
        let cut = match finish_reason {
            Some(FinishReason::Length) => true,
            Some(_) => false,
            None => interrupted,
        };
        if cut && let Some(last) = self.completed_items.last_mut() {
            last.mark_incomplete();
        }
        events.extend(self.take_last_item_done());
        events
    }

    /// Take the deferred `output_item.done` event of the last completed item.
    fn take_last_item_done(&mut self) -> Option<ResponseStreamEvent> {
        if !std::mem::take(&mut self.last_item_done_pending) {
            return None;
        }
        let item = self.completed_items.last()?.clone();
        Some(ResponseStreamEvent::OutputItemDone {
            output_index: self.output_index() - 1,
            item,
        })
    }

    /// Return the completed output items, the response's `output`.
    pub(crate) fn into_output_items(self) -> Vec<ResponseOutputItem> {
        self.completed_items
    }

    /// Index of the next output item.
    fn output_index(&self) -> u32 {
        self.completed_items.len() as u32
    }

    fn open_reasoning_if_needed(&mut self) -> Vec<ResponseStreamEvent> {
        if self.current.is_some() {
            return vec![];
        }
        let item_id = format!("rs_{}", Uuid::new_v4().simple());
        let item = ResponseOutputItem::Reasoning {
            id: item_id.clone(),
            summary: vec![],
            content: None,
            status: Some(ResponseItemStatus::InProgress),
        };
        let output_index = self.output_index();
        self.current = Some(OpenItem::Reasoning {
            item_id: item_id.clone(),
            text: String::new(),
        });
        vec![
            ResponseStreamEvent::OutputItemAdded { output_index, item },
            ResponseStreamEvent::ContentPartAdded {
                item_id,
                output_index,
                content_index: 0,
                part: ResponseStreamPart::Reasoning(TextPart::reasoning_text(String::new())),
            },
        ]
    }

    /// Open a message item of `phase`, which its text block names before its
    /// first delta, so `output_item.added` already carries it.
    fn open_message_if_needed(&mut self, phase: Option<Phase>) -> Vec<ResponseStreamEvent> {
        if self.current.is_some() {
            return vec![];
        }
        let item_id = format!("msg_{}", Uuid::new_v4().simple());
        let item = ResponseOutputItem::Message {
            id: item_id.clone(),
            role: AssistantRole,
            status: ResponseItemStatus::InProgress,
            content: vec![],
            phase,
        };
        let output_index = self.output_index();
        self.current = Some(OpenItem::Message {
            item_id: item_id.clone(),
            text: String::new(),
            logprobs: Vec::new(),
            phase,
        });
        vec![
            ResponseStreamEvent::OutputItemAdded { output_index, item },
            ResponseStreamEvent::ContentPartAdded {
                item_id,
                output_index,
                content_index: 0,
                part: ResponseStreamPart::Output(ResponseOutputContentPart::OutputText {
                    text: String::new(),
                    annotations: vec![],
                    logprobs: vec![],
                }),
            },
        ]
    }

    fn open_function_call(&mut self, id: &str, name: &str) -> ResponseStreamEvent {
        let item_id = format!("fc_{}", Uuid::new_v4().simple());
        let call_id = id.to_string();
        let output_index = self.output_index();
        self.current = Some(OpenItem::FunctionCall {
            item_id: item_id.clone(),
            call_id: call_id.clone(),
            called_name: name.to_string(),
            arguments: String::new(),
        });
        let ToolIdentity { namespace, name } = self.tool_names.decode(name);
        let item = ResponseOutputItem::FunctionCall {
            id: item_id,
            call_id,
            name: name.to_string(),
            namespace: namespace.map(str::to_string),
            arguments: String::new(),
            status: Some(ResponseItemStatus::InProgress),
        };
        ResponseStreamEvent::OutputItemAdded { output_index, item }
    }

    /// Open a tool search call item. Its arguments are sent whole when it
    /// closes: the API has no argument delta event for it.
    fn open_tool_search_call(&mut self, id: &str) -> ResponseStreamEvent {
        let item_id = format!("tsc_{}", Uuid::new_v4().simple());
        let output_index = self.output_index();
        self.current = Some(OpenItem::ToolSearchCall {
            item_id: item_id.clone(),
            call_id: id.to_string(),
            arguments: String::new(),
        });
        let item = ResponseOutputItem::ToolSearchCall {
            id: item_id,
            arguments: tool_search_arguments(""),
            call_id: id.to_string(),
            execution: ToolSearchExecution::Client,
            status: ResponseItemStatus::InProgress,
        };
        ResponseStreamEvent::OutputItemAdded { output_index, item }
    }

    fn reasoning_delta(&mut self, delta: String) -> ResponseStreamEvent {
        let Some(OpenItem::Reasoning { item_id, text }) = self.current.as_mut() else {
            unreachable!("reasoning delta requires an open reasoning item");
        };
        text.push_str(&delta);
        ResponseStreamEvent::ReasoningTextDelta {
            item_id: item_id.clone(),
            output_index: self.output_index(),
            content_index: 0,
            delta,
        }
    }

    fn text_delta(
        &mut self,
        delta: String,
        rows: &[DecodedPositionLogprobs],
    ) -> ResponseStreamEvent {
        let rows: Vec<_> = match self.output_text_logprobs {
            Some(options) => rows.iter().map(|row| response_logprob(row, options)).collect(),
            None => Vec::new(),
        };
        let Some(OpenItem::Message {
            item_id,
            text,
            logprobs,
            ..
        }) = self.current.as_mut()
        else {
            unreachable!("text delta requires an open message item");
        };
        text.push_str(&delta);
        logprobs.extend_from_slice(&rows);
        ResponseStreamEvent::OutputTextDelta {
            item_id: item_id.clone(),
            output_index: self.output_index(),
            content_index: 0,
            delta,
            logprobs: rows,
        }
    }

    /// Append a tool call's argument delta, returning the delta event of a
    /// function call.
    fn tool_call_delta(&mut self, delta: String) -> Option<ResponseStreamEvent> {
        match self.current.as_mut() {
            Some(OpenItem::FunctionCall {
                item_id, arguments, ..
            }) => {
                arguments.push_str(&delta);
                Some(ResponseStreamEvent::FunctionCallArgumentsDelta {
                    item_id: item_id.clone(),
                    output_index: self.output_index(),
                    delta,
                })
            }
            Some(OpenItem::ToolSearchCall { arguments, .. }) => {
                arguments.push_str(&delta);
                None
            }
            _ => unreachable!("tool call delta requires an open tool call item"),
        }
    }

    /// Close the current item, emitting the done event sequence.
    ///
    /// `final_call` overrides the streamed tool-call payload with the parser's
    /// final tool-call block when available.
    fn close_current(
        &mut self,
        final_call: Option<&AssistantToolCall>,
    ) -> Vec<ResponseStreamEvent> {
        let Some(open) = self.current.take() else {
            return vec![];
        };
        let output_index = self.output_index();
        let (events, item) = match open {
            OpenItem::Reasoning { item_id, text } => {
                let part = TextPart::reasoning_text(text.clone());
                let item = ResponseOutputItem::Reasoning {
                    id: item_id.clone(),
                    summary: vec![],
                    content: Some(vec![part.clone()]),
                    status: Some(ResponseItemStatus::Completed),
                };
                (
                    vec![
                        ResponseStreamEvent::ReasoningTextDone {
                            item_id: item_id.clone(),
                            output_index,
                            content_index: 0,
                            text,
                        },
                        ResponseStreamEvent::ContentPartDone {
                            item_id,
                            output_index,
                            content_index: 0,
                            part: ResponseStreamPart::Reasoning(part),
                        },
                    ],
                    item,
                )
            }
            OpenItem::Message {
                item_id,
                text,
                logprobs,
                phase,
            } => {
                // The done events carry the rows once, on `output_text.done`,
                // as OpenAI does; the item keeps them.
                let done_part = ResponseOutputContentPart::OutputText {
                    text: text.clone(),
                    annotations: vec![],
                    logprobs: vec![],
                };
                let text_done = ResponseStreamEvent::OutputTextDone {
                    item_id: item_id.clone(),
                    output_index,
                    content_index: 0,
                    text: text.clone(),
                    logprobs: logprobs.clone(),
                };
                let item = ResponseOutputItem::Message {
                    id: item_id.clone(),
                    role: AssistantRole,
                    status: ResponseItemStatus::Completed,
                    content: vec![ResponseOutputContentPart::OutputText {
                        text,
                        annotations: vec![],
                        logprobs,
                    }],
                    phase,
                };
                (
                    vec![
                        text_done,
                        ResponseStreamEvent::ContentPartDone {
                            item_id,
                            output_index,
                            content_index: 0,
                            part: ResponseStreamPart::Output(done_part),
                        },
                    ],
                    item,
                )
            }
            OpenItem::FunctionCall {
                item_id,
                call_id,
                called_name,
                arguments,
            } => {
                let (call_id, called_name, arguments) = match final_call {
                    Some(call) => (call.id.clone(), call.name.clone(), call.arguments.clone()),
                    None => (call_id, called_name, arguments),
                };
                let ToolIdentity { namespace, name } = self.tool_names.decode(&called_name);
                let events = vec![ResponseStreamEvent::FunctionCallArgumentsDone {
                    item_id: item_id.clone(),
                    output_index,
                    name: name.to_string(),
                    arguments: arguments.clone(),
                }];
                let item = ResponseOutputItem::FunctionCall {
                    id: item_id,
                    call_id,
                    name: name.to_string(),
                    namespace: namespace.map(str::to_string),
                    arguments,
                    status: Some(ResponseItemStatus::Completed),
                };
                (events, item)
            }
            OpenItem::ToolSearchCall {
                item_id,
                call_id,
                arguments,
            } => {
                let (call_id, arguments) = match final_call {
                    Some(call) => (call.id.clone(), call.arguments.as_str()),
                    None => (call_id, arguments.as_str()),
                };
                let item = ResponseOutputItem::ToolSearchCall {
                    id: item_id,
                    arguments: tool_search_arguments(arguments),
                    call_id,
                    execution: ToolSearchExecution::Client,
                    status: ResponseItemStatus::Completed,
                };
                (vec![], item)
            }
        };
        self.completed_items.push(item);
        self.last_item_done_pending = true;
        events
    }

    /// Close the reasoning item if it is currently open. The block text
    /// assembled by the parser is authoritative over accumulated deltas.
    fn close_reasoning(&mut self, final_text: Option<&str>) -> Vec<ResponseStreamEvent> {
        if let Some(OpenItem::Reasoning { text, .. }) = self.current.as_mut()
            && let Some(final_text) = final_text
        {
            *text = final_text.to_string();
        }
        if !matches!(self.current, Some(OpenItem::Reasoning { .. })) {
            // Empty reasoning blocks never opened; nothing to close.
            return vec![];
        }
        self.close_current(None)
    }

    /// Close the message item if it is currently open. The block text
    /// assembled by the parser is authoritative over accumulated deltas.
    fn close_message(&mut self, final_text: Option<&str>) -> Vec<ResponseStreamEvent> {
        if let Some(OpenItem::Message { text, .. }) = self.current.as_mut()
            && let Some(final_text) = final_text
        {
            *text = final_text.to_string();
        }
        if !matches!(self.current, Some(OpenItem::Message { .. })) {
            // Empty text blocks never opened; nothing to close.
            return vec![];
        }
        self.close_current(None)
    }
}

/// The arguments of a tool search call item: the call's JSON, or its text
/// when it is not JSON, and an empty object when there are none, as Python
/// reports them.
fn tool_search_arguments(arguments: &str) -> Value {
    if arguments.is_empty() {
        return Value::Object(Map::new());
    }
    serde_json::from_str(arguments).unwrap_or_else(|_| Value::String(arguments.to_string()))
}

/// Format one sampled row as an `output_text` logprob with up to
/// `top_logprobs` ranked candidates, labeled as `options` asks.
///
/// The row holds the sampled token, then the engine's candidates in rank
/// order, so the sampled token is listed as a candidate only if it ranks.
fn response_logprob(row: &DecodedPositionLogprobs, options: OutputTextLogprobs) -> ResponseLogprob {
    let (sampled, candidates) =
        row.entries.split_first().expect("a logprob row holds its sampled token first");
    let token =
        |entry: &DecodedTokenLogprob| format_token(entry, options.return_tokens_as_token_ids);
    ResponseLogprob {
        token: token(sampled),
        bytes: sampled.bytes.clone(),
        logprob: clamp_logprob(sampled.logprob),
        top_logprobs: candidates
            .iter()
            .take(options.top_logprobs)
            .map(|candidate| ResponseTopLogprob {
                token: token(candidate),
                bytes: candidate.bytes.clone(),
                logprob: clamp_logprob(candidate.logprob),
            })
            .collect(),
    }
}

/// Extract the text of one text/reasoning block.
fn block_text(block: &AssistantContentBlock) -> Option<&str> {
    match block {
        AssistantContentBlock::Reasoning { text } | AssistantContentBlock::Text { text, .. } => {
            Some(text)
        }
        AssistantContentBlock::ToolCall(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use serde_json::Value;

    use super::*;
    use crate::routes::openai::responses::types::ResponsesTool;

    #[test]
    fn empty_function_call_emits_arguments_done() {
        let mut streamer = OutputItemStreamer::new(true, None, ResponsesToolNames::default());
        streamer.on_event(&ChatEvent::ToolCallStart {
            index: 0,
            id: "call_1".to_string(),
            name: "empty".to_string(),
        });

        let mut events = streamer.on_event(&ChatEvent::ToolCallEnd {
            index: 0,
            call: AssistantToolCall {
                id: "call_1".to_string(),
                name: "empty".to_string(),
                arguments: String::new(),
            },
        });
        events.extend(streamer.on_stream_end(Some(&FinishReason::Stop(None))));
        let payloads: Vec<Value> = events
            .iter()
            .map(|event| serde_json::to_value(SequencedEvent::new(event, 0)).unwrap())
            .collect();

        assert_eq!(payloads[0]["type"], "response.function_call_arguments.done");
        assert_eq!(payloads[0]["arguments"], "");
        assert_eq!(payloads[1]["type"], "response.output_item.done");
    }

    /// Only the item cut short by a parser abort, a token limit or a stream
    /// failure should be incomplete.
    #[test]
    fn only_interrupted_items_are_incomplete() {
        let text_delta = |index, kind, delta: &str| ChatEvent::BlockDelta {
            index,
            kind,
            delta: delta.to_string(),
            token_count: 0,
            logprobs: Vec::new(),
        };
        let reasoning_then_open_text = vec![
            text_delta(0, AssistantBlockKind::Reasoning, "think"),
            ChatEvent::BlockEnd {
                index: 0,
                block: AssistantContentBlock::Reasoning {
                    text: "think".to_string(),
                },
            },
            text_delta(1, AssistantBlockKind::Text { phase: None }, "hel"),
        ];
        // The chat layer closes open blocks before its terminal event.
        let mut reasoning_then_closed_text = reasoning_then_open_text.clone();
        reasoning_then_closed_text.push(ChatEvent::BlockEnd {
            index: 1,
            block: AssistantContentBlock::Text {
                text: "hel".to_string(),
                phase: None,
            },
        });
        let call = AssistantToolCall {
            id: "call_1".into(),
            name: "weather".into(),
            arguments: r#"{"city":"Par"#.into(),
        };
        let aborted_call_then_text = vec![
            ChatEvent::ToolCallStart {
                index: 0,
                id: call.id.clone(),
                name: call.name.clone(),
            },
            ChatEvent::ToolCallArgumentsDelta {
                index: 0,
                delta: call.arguments.clone(),
            },
            ChatEvent::ToolCallAbort { index: 0, call },
            text_delta(1, AssistantBlockKind::Text { phase: None }, "tail"),
        ];
        let cases = [
            (
                "aborted call followed by text",
                &aborted_call_then_text,
                Some(FinishReason::stop_eos()),
            ),
            ("stream failure, item open", &reasoning_then_open_text, None),
            (
                "stream failure, items closed",
                &reasoning_then_closed_text,
                None,
            ),
            (
                "length",
                &reasoning_then_closed_text,
                Some(FinishReason::Length),
            ),
            (
                "stop",
                &reasoning_then_closed_text,
                Some(FinishReason::stop_eos()),
            ),
        ];

        let mut lines = Vec::new();
        for (name, events, finish_reason) in cases {
            let mut streamer = OutputItemStreamer::new(true, None, ResponsesToolNames::default());
            let mut stream_events = Vec::new();
            for event in events {
                stream_events.extend(streamer.on_event(event));
            }
            stream_events.extend(streamer.on_stream_end(finish_reason.as_ref()));
            let status = |item: &ResponseOutputItem| {
                serde_json::to_value(item).unwrap()["status"].as_str().unwrap().to_string()
            };
            let done: Vec<String> = stream_events
                .iter()
                .filter_map(|event| match event {
                    ResponseStreamEvent::OutputItemDone { item, .. } => Some(status(item)),
                    _ => None,
                })
                .collect();
            let output: Vec<String> = streamer.into_output_items().iter().map(status).collect();
            lines.push(format!("{name}: done {done:?}, output {output:?}"));
        }
        expect_test::expect![[r#"
            aborted call followed by text: done ["incomplete", "completed"], output ["incomplete", "completed"]
            stream failure, item open: done ["completed", "incomplete"], output ["completed", "incomplete"]
            stream failure, items closed: done ["completed", "completed"], output ["completed", "completed"]
            length: done ["completed", "incomplete"], output ["completed", "incomplete"]
            stop: done ["completed", "completed"], output ["completed", "completed"]"#]].assert_eq(&lines.join("\n"));
    }

    #[test]
    fn empty_reasoning_block_is_not_an_output_item() {
        let mut streamer = OutputItemStreamer::new(true, None, ResponsesToolNames::default());
        for event in [
            ChatEvent::BlockStart {
                index: 0,
                kind: AssistantBlockKind::Reasoning,
            },
            ChatEvent::BlockEnd {
                index: 0,
                block: AssistantContentBlock::Reasoning {
                    text: String::new(),
                },
            },
            ChatEvent::BlockStart {
                index: 1,
                kind: AssistantBlockKind::Text { phase: None },
            },
            ChatEvent::BlockDelta {
                index: 1,
                kind: AssistantBlockKind::Text { phase: None },
                delta: "hi".to_string(),
                token_count: 0,
                logprobs: Vec::new(),
            },
            ChatEvent::BlockEnd {
                index: 1,
                block: AssistantContentBlock::Text {
                    text: "hi".to_string(),
                    phase: None,
                },
            },
        ] {
            streamer.on_event(&event);
        }

        let items = streamer.into_output_items();
        assert_matches!(
            &items[..],
            [ResponseOutputItem::Message { .. }],
            "{items:?}"
        );
    }

    /// Stream the tool calls `(name, argument chunks)` with tool search, a
    /// namespace with a `tool_search` function, and `finish_reason`, returning
    /// the events as JSON.
    fn tool_call_events(calls: &[(&str, &[&str])], finish_reason: FinishReason) -> Vec<Value> {
        let tools = serde_json::from_value::<Vec<ResponsesTool>>(serde_json::json!([
            {"type": "tool_search", "execution": "client"},
            {
                "type": "namespace",
                "name": "catalog",
                "description": "Catalog",
                "tools": [{"type": "function", "name": "tool_search"}]
            }
        ]))
        .unwrap();
        let (_, tool_names) = ResponsesToolNames::convert(&tools);
        let mut streamer = OutputItemStreamer::new(true, None, tool_names);
        let mut events = Vec::new();
        for (index, (name, chunks)) in calls.iter().enumerate() {
            let id = format!("call_{index}");
            events.extend(streamer.on_event(&ChatEvent::ToolCallStart {
                index,
                id: id.clone(),
                name: name.to_string(),
            }));
            for chunk in *chunks {
                events.extend(streamer.on_event(&ChatEvent::ToolCallArgumentsDelta {
                    index,
                    delta: chunk.to_string(),
                }));
            }
            events.extend(streamer.on_event(&ChatEvent::ToolCallEnd {
                index,
                call: AssistantToolCall {
                    id,
                    name: name.to_string(),
                    arguments: chunks.concat(),
                },
            }));
        }
        events.extend(streamer.on_stream_end(Some(&finish_reason)));
        events
            .iter()
            .map(|event| serde_json::to_value(SequencedEvent::new(event, 0)).unwrap())
            .collect()
    }

    /// A call of the `tool_search` function is a `tool_search_call` item,
    /// added and done with no argument events, which the API does not define
    /// for it; a call cut by the token limit is incomplete.
    #[test]
    fn tool_search_calls_stream_as_added_and_done_items() {
        let mut events = tool_call_events(
            &[("tool_search", &["{\"qu", "ery\": \"jira\"}"])],
            FinishReason::stop_eos(),
        );
        let id = events[0]["item"]["id"].as_str().unwrap().to_string();
        assert!(id.starts_with("tsc_"), "{id}");
        for event in &mut events {
            event["item"]["id"] = Value::from("<id>");
        }
        expect_test::expect![[r#"
            [
              {
                "type": "response.output_item.added",
                "sequence_number": 0,
                "output_index": 0,
                "item": {
                  "type": "tool_search_call",
                  "id": "<id>",
                  "arguments": {},
                  "call_id": "call_0",
                  "execution": "client",
                  "status": "in_progress"
                }
              },
              {
                "type": "response.output_item.done",
                "sequence_number": 0,
                "output_index": 0,
                "item": {
                  "type": "tool_search_call",
                  "id": "<id>",
                  "arguments": {
                    "query": "jira"
                  },
                  "call_id": "call_0",
                  "execution": "client",
                  "status": "completed"
                }
              }
            ]"#]]
        .assert_eq(&serde_json::to_string_pretty(&events).unwrap());

        let events = tool_call_events(&[("tool_search", &["not json"])], FinishReason::Length);
        assert_eq!(events[1]["item"]["status"], "incomplete");
        assert_eq!(events[1]["item"]["arguments"], "not json");
    }

    /// A namespace function named `tool_search` stays a function call.
    #[test]
    fn namespace_function_named_tool_search_stays_a_function_call() {
        let events = tool_call_events(
            &[("catalog__tool_search", &["{}"]), ("tool_search", &["{}"])],
            FinishReason::stop_eos(),
        );
        let done = events
            .iter()
            .filter(|event| event["type"] == "response.output_item.done")
            .map(|event| {
                let item = &event["item"];
                format!("{} {} {}", item["type"], item["namespace"], item["name"])
            })
            .collect::<Vec<_>>();
        assert_eq!(
            done,
            [
                r#""function_call" "catalog" "tool_search""#,
                r#""tool_search_call" null null"#,
            ]
        );
    }
}
