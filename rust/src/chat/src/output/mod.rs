// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::pin::Pin;
use std::sync::Arc;

use futures::Stream;
use trait_set::trait_set;
use uuid::Uuid;
use vllm_engine_core_client::protocol::output::RequestSpecDecodeMetrics;
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_llm::{PromptCacheUsage, RequestTimestamps, WeightVersionSpan};
use vllm_parser::output_grammar::BuiltOutputGrammar;
use vllm_text::output::{
    DecodedLogprobs, DecodedPositionLogprobs, DecodedPromptLogprobs, DecodedTextEvent,
};

use crate::FinishReason;
use crate::error::Result;
use crate::event::{AssistantBlockKind, ChatEvent, ChatTokenUsage};

mod default;
mod pending_logprobs;
mod structural_tag;
mod structured;

pub(crate) use default::parsed_chat_event_stream;
pub use default::{DefaultChatOutputProcessor, ResolvedParsers, UnifiedParserState};
pub(crate) use structural_tag::apply_output_grammar;

/// Internal assistant event before final assembly.
///
/// Unified parsing produces these events, and structured assembly consumes
/// them to build public chat events.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AssistantEvent {
    Start {
        prompt_token_ids: Arc<[u32]>,
        prompt_cache_usage: PromptCacheUsage,
        prompt_logprobs: Option<DecodedPromptLogprobs>,
    },
    TextDelta {
        kind: AssistantBlockKind,
        delta: String,
        /// Number of generated tokens attributed to this delta. Text without
        /// attributions counts 0, such as a separator a parser inserts or
        /// replayed text.
        token_count: usize,
        /// Sampled logprobs of the tokens whose text this delta first shows,
        /// in generation order, when the request attaches them to blocks.
        logprobs: Vec<DecodedPositionLogprobs>,
    },
    /// Per-decoded-update sample metadata: logprobs and/or output token IDs.
    /// Follows the content and tool-call deltas of its update, including
    /// output a parser releases when the last update finishes the stream.
    LogprobsDelta {
        logprobs: Option<DecodedLogprobs>,
        token_ids: Vec<u32>,
    },
    /// The start of a new tool call, with its declared name and generated ID.
    ToolCallStart { id: String, name: String },
    /// A delta for the arguments of the currently open tool call. Must follow a
    /// `ToolCallStart`.
    ToolCallArgumentsDelta { delta: String },
    Done {
        usage: ChatTokenUsage,
        timestamps: RequestTimestamps,
        first_content_token_ts: Option<f64>,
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

impl AssistantEvent {
    /// Record the first batch that produces text, excluding reasoning and tools.
    fn record_first_content_token(&self, timestamp: f64, first: &mut Option<f64>) {
        if first.is_none()
            && timestamp > 0.0
            && matches!(self, Self::TextDelta { kind: AssistantBlockKind::Text { .. }, delta, .. } if !delta.is_empty())
        {
            *first = Some(timestamp);
        }
    }
}

/// Boxed stream of decoded text events coming from [`vllm_text`].
pub type DynDecodedTextEventStream = Pin<Box<dyn Stream<Item = Result<DecodedTextEvent>> + Send>>;
/// Boxed stream of structured chat events exposed by [`crate::ChatLlm`].
pub type DynChatEventStream = Pin<Box<dyn Stream<Item = Result<ChatEvent>> + Send>>;

/// Request-scoped output processor from decoded text events into structured
/// chat events.
///
/// A processor is created before the prompt is rendered, so that parser
/// resolution can adjust the request, and then goes through two more phases
/// once the final prompt token IDs are known: [`Self::initialize`] and
/// [`Self::build_output_grammar`], in that order, both before
/// [`Self::into_stage`] or [`Self::process`].
pub trait ChatOutputProcessor: Send {
    /// Initialize request-scoped parser state from the final prompt token IDs.
    fn initialize(&mut self, _prompt_token_ids: &[u32]) -> Result<()> {
        Ok(())
    }

    /// Build the structured output grammar implied by the initialized parser
    /// state, or `None` when this request needs no parser-owned grammar.
    fn build_output_grammar(&self) -> Result<Option<BuiltOutputGrammar>> {
        Ok(None)
    }

    /// Whether the stage of [`Self::into_stage`] matches the request's stop
    /// strings, so that text decoding must not.
    fn matches_stop_strings(&self) -> bool;

    /// Return the stage that parses the output while it is decoded, and the
    /// maximum number of tool calls to surface.
    fn into_stage(self: Box<Self>) -> (UnifiedParserState, Option<usize>);

    /// Consume decoded text stream and return the structured chat-event stream.
    /// The text is final, so no stop strings are matched.
    fn process(self: Box<Self>, decoded: DynDecodedTextEventStream) -> Result<DynChatEventStream>;
}

/// Trait-object form of [`ChatOutputProcessor`].
pub type DynChatOutputProcessor = Box<dyn ChatOutputProcessor>;

trait_set! {
    /// Boxed-stream constraint for decoded text updates.
    pub(crate) trait DecodedTextEventStream = Stream<Item = Result<DecodedTextEvent>> + Send + 'static;
    /// Boxed-stream constraint for internal assistant events.
    pub(crate) trait AssistantEventStream = Stream<Item = Result<AssistantEvent>> + Send + 'static;
    /// Boxed-stream constraint for public chat events.
    pub(crate) trait ChatEventStream = Stream<Item = Result<ChatEvent>> + Send + 'static;
}

/// Generate the northbound tool-call ID using the OpenAI-style `call_<id>`
/// format.
pub(crate) fn generate_tool_call_id() -> String {
    format!("call_{}", &Uuid::new_v4().simple().to_string()[..24])
}
