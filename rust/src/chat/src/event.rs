// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::ops::Deref;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use vllm_engine_core_client::protocol::output::RequestSpecDecodeMetrics;
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_llm::{PromptCacheUsage, RequestTimestamps, TokenUsage, WeightVersionSpan};
pub use vllm_parser::unified::Phase;
use vllm_text::{DecodedLogprobs, DecodedPositionLogprobs, DecodedPromptLogprobs};

use crate::FinishReason;

/// One finalized assistant tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssistantToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Semantic kind of one assistant output block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssistantBlockKind {
    /// Visible text, with the phase of its message when the model's format
    /// names it.
    Text { phase: Option<Phase> },
    /// Extracted reasoning content.
    Reasoning,
    /// One finalized tool call.
    ToolCall,
}

/// One structured assistant output block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssistantContentBlock {
    /// Visible text, with the phase of its message when the model's format
    /// names it.
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        phase: Option<Phase>,
    },
    /// Extracted reasoning content.
    Reasoning { text: String },
    /// One finalized tool call.
    ToolCall(AssistantToolCall),
}

impl AssistantContentBlock {
    /// Return the semantic kind of this block.
    pub fn kind(&self) -> AssistantBlockKind {
        match self {
            Self::Text { phase, .. } => AssistantBlockKind::Text { phase: *phase },
            Self::Reasoning { .. } => AssistantBlockKind::Reasoning,
            Self::ToolCall(..) => AssistantBlockKind::ToolCall,
        }
    }

    /// Return this block as one finalized tool call, if applicable.
    pub fn as_tool_call(&self) -> Option<&AssistantToolCall> {
        match self {
            Self::ToolCall(call) => Some(call),
            _ => None,
        }
    }

    /// Return a copy of this block with leading and trailing whitespace trimmed from all text
    /// fields and tool call arguments, or `None` if the resulting text would be empty.
    pub fn trim(mut self) -> Option<Self> {
        match &mut self {
            Self::Text { text, .. } | Self::Reasoning { text } => {
                let trimmed_text = text.trim();
                if trimmed_text.is_empty() {
                    return None;
                } else {
                    *text = trimmed_text.to_string();
                }
            }
            Self::ToolCall(call) => {
                call.arguments = call.arguments.trim().to_string();
            }
        }
        Some(self)
    }
}

#[easy_ext::ext(AssistantMessageExt)]
impl [AssistantContentBlock] {
    /// Concatenate all visible text blocks.
    pub fn text(&self) -> String {
        self.iter()
            .filter_map(|block| match block {
                AssistantContentBlock::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect()
    }

    /// Concatenate all extracted reasoning blocks, if any.
    pub fn reasoning(&self) -> Option<String> {
        Some(
            self.iter()
                .filter_map(|block| match block {
                    AssistantContentBlock::Reasoning { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect(),
        )
        .filter(|s: &String| !s.is_empty())
    }

    /// Return whether this assistant message contains any non-empty reasoning
    /// text blocks.
    pub fn has_reasoning(&self) -> bool {
        self.iter().any(|block| match block {
            AssistantContentBlock::Reasoning { text } => !text.is_empty(),
            _ => false,
        })
    }

    /// Return finalized assistant tool calls in encounter order.
    pub fn tool_calls(&self) -> impl Iterator<Item = &AssistantToolCall> {
        self.iter().filter_map(AssistantContentBlock::as_tool_call)
    }

    /// Return whether this assistant message contains any tool-call blocks.
    pub fn has_tool_calls(&self) -> bool {
        self.iter().any(|block| matches!(block, AssistantContentBlock::ToolCall(_)))
    }
}

/// Chat-level token usage for one completed request.
///
/// Extends the engine-level [`TokenUsage`] with reasoning attribution measured
/// by the chat output pipeline. [`TokenUsage`] itself stays engine-level and
/// is not touched by parsing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChatTokenUsage {
    /// Engine-level token usage.
    pub engine: TokenUsage,
    /// Number of generated tokens attributed to reasoning; 0 when the
    /// configured parser has no reasoning channel.
    pub reasoning_tokens: usize,
}

impl From<TokenUsage> for ChatTokenUsage {
    fn from(engine: TokenUsage) -> Self {
        Self {
            engine,
            reasoning_tokens: 0,
        }
    }
}

impl Deref for ChatTokenUsage {
    type Target = TokenUsage;

    fn deref(&self) -> &Self::Target {
        &self.engine
    }
}

/// Final structured assistant message assembled from the event stream.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssistantMessage {
    pub content: Vec<AssistantContentBlock>,
}

impl Deref for AssistantMessage {
    type Target = [AssistantContentBlock];

    fn deref(&self) -> &Self::Target {
        &self.content
    }
}

impl AssistantMessage {
    /// Push one new block to the end of the message content.
    pub(crate) fn push_block(&mut self, block: AssistantContentBlock) {
        self.content.push(block);
    }

    /// Return a copy of this message with leading and trailing whitespace trimmed from all text
    /// fields and tool call arguments, and with any blocks that are empty after trimming removed.
    pub fn trim(mut self) -> Self {
        self.content = self.content.into_iter().filter_map(|block| block.trim()).collect();
        self
    }
}

/// Streamed chat event emitted by [`crate::ChatEventStream`].
#[derive(Debug, Clone, PartialEq)]
pub enum ChatEvent {
    /// The request was accepted, streaming has started, and prompt metadata is
    /// ready.
    Start {
        /// The actual prompt token IDs for this request.
        prompt_token_ids: Arc<[u32]>,
        /// Cache accounting from the first engine output.
        prompt_cache_usage: PromptCacheUsage,
        /// Once-only prompt logprobs metadata, when requested.
        prompt_logprobs: Option<DecodedPromptLogprobs>,
    },
    /// A new assistant output block has started.
    BlockStart {
        index: usize,
        kind: AssistantBlockKind,
    },
    /// A newly observed delta for one open assistant output block.
    BlockDelta {
        index: usize,
        kind: AssistantBlockKind,
        delta: String,
        /// Number of generated tokens attributed to this delta. Text without
        /// attributions counts 0, such as a separator a parser inserts or
        /// replayed text.
        token_count: usize,
        /// Sampled logprobs of the tokens whose text this delta first shows,
        /// in generation order, when the request sets
        /// [`ChatRequest::attach_logprobs_to_blocks`](crate::ChatRequest::attach_logprobs_to_blocks).
        logprobs: Vec<DecodedPositionLogprobs>,
    },
    /// Per-decoded-update sample metadata: logprobs and/or output token IDs.
    /// Follows the content and tool-call deltas of its update, including
    /// output a parser releases when the last update finishes the stream.
    LogprobsDelta {
        logprobs: Option<DecodedLogprobs>,
        token_ids: Vec<u32>,
    },
    /// One assistant output block has ended.
    BlockEnd {
        index: usize,
        block: AssistantContentBlock,
    },
    /// One tool call has started.
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    /// One incremental tool-call arguments delta for the currently open tool
    /// call.
    ToolCallArgumentsDelta { index: usize, delta: String },
    /// One tool call has ended.
    ToolCallEnd {
        index: usize,
        call: AssistantToolCall,
    },
    /// An incomplete call. Its earlier deltas remain in the stream, but the
    /// call is absent from the final assistant message.
    ToolCallAbort {
        index: usize,
        call: AssistantToolCall,
    },
    /// Terminal event carrying the final assembled assistant message and finish
    /// metadata.
    Done {
        message: AssistantMessage,
        usage: ChatTokenUsage,
        /// Engine lifecycle times used by frontend response metrics.
        timestamps: RequestTimestamps,
        /// First engine output batch that produced non-empty parsed text.
        first_content_token_ts: Option<f64>,
        /// Per-request speculative-decoding statistics emitted by the engine.
        spec_decode_metrics: Option<Box<RequestSpecDecodeMetrics>>,
        finish_reason: FinishReason,
        /// Connector-specific KV transfer parameters for disaggregated serving.
        kv_transfer_params: Option<Box<serde_json::Value>>,
        /// Connector-specific encoder cache transfer parameters for
        /// disaggregated serving.
        ec_transfer_params: Option<Box<serde_json::Value>>,
        /// Weight-version spans over all generated token positions.
        weight_versions: Option<Vec<WeightVersionSpan>>,
        /// Routed-expert rows for the whole request, when the engine returned
        /// any.
        routed_experts: Option<Box<WireNdArray>>,
    },
}
