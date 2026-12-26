// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Streaming reasoning parsers for chat completions.
//!
//! The key design choice here is that parser initialization prefers the
//! *actual rendered prompt state* over model-family conventions. When a stream
//! starts, each parser receives the prompt token IDs and inspects the last
//! reasoning boundary that is already present in the prompt. In practice this
//! is a more faithful signal than hardcoding assumptions such as "this model
//! always starts in reasoning" or "this model always emits `<think>` itself".
//!
//! That prompt-first initialization lets multiple model families share the
//! same incremental parser implementation even when older Python parsers split
//! them apart. If two families use the same textual delimiters and differ
//! mostly in how their chat templates prefill `<think>` / `</think>`, they can
//! usually reuse one parser here because the prompt token IDs already tell us
//! which state the stream is entering with.

mod cohere_cmd;
mod deepseek_r1;
mod deepseek_v3;
mod deepseek_v4;
mod delimited;
mod glm45;
mod glm47;
mod hy;
mod kimi;
mod kimi_k2;
mod minimax_m2;
mod minimax_m3;
mod mistral;
mod qwen3;
mod seed_oss;
mod step3p5;

use auto_impl::auto_impl;
use thiserror::Error;
use vllm_tokenizer::{DecodedText, DynTokenizer};
use xgrammar_structural_tag::format::Format;

use crate::output_grammar::{self, OutputGrammarContext};

pub use self::cohere_cmd::CohereCmdReasoningParser;
pub use self::deepseek_r1::DeepSeekR1ReasoningParser;
pub use self::deepseek_v3::DeepSeekV3ReasoningParser;
pub use self::deepseek_v4::DeepSeekV4ReasoningParser;
pub(crate) use self::delimited::{
    DelimitedReasoningParser, DelimitedReasoningParserBuilder, last_reasoning_boundary,
};
pub use self::glm45::Glm45ReasoningParser;
pub use self::glm47::Glm47ReasoningParser;
pub(crate) use self::hy::HyReasoningParser;
pub use self::kimi::KimiReasoningParser;
pub use self::kimi_k2::KimiK2ReasoningParser;
pub use self::minimax_m2::MiniMaxM2ReasoningParser;
pub use self::minimax_m3::MiniMaxM3ReasoningParser;
pub use self::mistral::MistralReasoningParser;
pub use self::qwen3::Qwen3ReasoningParser;
pub use self::seed_oss::SeedOssReasoningParser;
pub use self::step3p5::Step3p5ReasoningParser;

/// Nemotron V3 and Step3p5 frame all three reasoning boundaries with one newline.
pub type NemotronV3ReasoningParser = Step3p5ReasoningParser;
/// Step3 and DeepSeek R1 prefill a newline after the reasoning opener.
pub type Step3ReasoningParser = DeepSeekR1ReasoningParser;

/// DeepSeek V4.1 uses bare `<think>...</think>` delimiters.
pub type DeepSeekV41ReasoningParser = DeepSeekV3ReasoningParser;
/// MiMo V2 uses bare `<think>...</think>` delimiters.
pub type MiMoReasoningParser = DeepSeekV3ReasoningParser;

/// Token-level reasoning boundaries exposed for stop-string gating.
///
/// Parsers built on token-id delimiters can report these after
/// [`ReasoningParser::initialize`] so the text decoder can keep client stop
/// strings dormant while the model is still reasoning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReasoningTokenBoundaries {
    pub start_token_id: u32,
    pub end_token_id: u32,
    pub in_reasoning: bool,
}

/// Result alias for reasoning parser operations.
pub type Result<T> = std::result::Result<T, ReasoningError>;

/// One parsed streaming delta split into reasoning and visible content.
///
/// Each portion carries the attributions of the generated tokens that produced
/// it, so downstream consumers can count reasoning tokens exactly. Marker
/// spans are dropped by the parsers, keeping marker tokens out of any count.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReasoningDelta {
    pub reasoning: Option<DecodedText>,
    pub content: Option<DecodedText>,
}

impl ReasoningDelta {
    /// Return true when this delta carries neither reasoning nor content text.
    pub fn is_empty(&self) -> bool {
        self.reasoning.is_none() && self.content.is_none()
    }

    /// Append text to the reasoning portion, creating it on first use.
    ///
    /// A piece with empty text but non-empty attributions (zero-width tokens
    /// only) is still kept: the tokens are attributed to the current state.
    pub(crate) fn push_reasoning(&mut self, piece: DecodedText) {
        if piece.is_fully_empty() {
            return;
        }
        match &mut self.reasoning {
            Some(existing) => existing.append(piece),
            None => self.reasoning = Some(piece),
        }
    }

    /// Append text to the visible content portion, creating it on first use.
    ///
    /// A piece with empty text but non-empty attributions (zero-width tokens
    /// only) is still kept: the tokens are attributed to the current state.
    pub(crate) fn push_content(&mut self, piece: DecodedText) {
        if piece.is_fully_empty() {
            return;
        }
        match &mut self.content {
            Some(existing) => existing.append(piece),
            None => self.content = Some(piece),
        }
    }
}

/// Inputs for building one request's reasoning parser.
///
/// A registry builds each registered parser from this, once per request
/// stream, with the `create` function it was registered with: by
/// convention the parser type's inherent
/// `create(ctx) -> Result<Box<dyn ReasoningParser>>`.
/// [`ReasoningParser`] has only the per-stream methods, so internal
/// components need not be constructible from a context.
pub struct ReasoningParserContext {
    /// The model's tokenizer.
    pub tokenizer: DynTokenizer,
}

/// Incremental parser that splits decoded text deltas into reasoning and
/// content.
#[auto_impl(Box)]
pub trait ReasoningParser: Send {
    /// Initialize parser state from prompt token IDs before output deltas
    /// arrive.
    fn initialize(&mut self, _prompt_token_ids: &[u32]) -> Result<()> {
        Ok(())
    }

    /// Return whether decoded output must preserve tokenizer special tokens.
    ///
    /// Some model families emit reasoning sentinels as special tokens. Those
    /// parsers need `skip_special_tokens = false` while parsing is enabled.
    fn preserve_special_tokens(&self) -> bool {
        false
    }

    /// Return token-level reasoning boundaries when this parser supports
    /// token-id based reasoning tracking, for example to scope client stop
    /// strings to visible content.
    fn reasoning_token_boundaries(&self) -> Option<ReasoningTokenBoundaries> {
        None
    }

    /// Prepend the reasoning phase implied by the initialized parser state.
    fn wrap_visible_format(
        &self,
        _ctx: &OutputGrammarContext<'_>,
        _visible: &Format,
    ) -> output_grammar::Result<Option<Format>> {
        Ok(None)
    }

    /// Feed one decoded text delta into the parser.
    fn push(&mut self, delta: DecodedText) -> Result<ReasoningDelta>;

    /// Flush any buffered partial delimiter state at end of stream.
    fn finish(&mut self) -> Result<ReasoningDelta> {
        Ok(ReasoningDelta::default())
    }
}

/// Errors produced while creating or running reasoning parsers.
#[derive(Debug, Error)]
pub enum ReasoningError {
    #[error(transparent)]
    Tokenizer(#[from] vllm_tokenizer::TokenizerError),
    #[error("tokenizer is missing reasoning delimiter token `{token}`")]
    MissingToken { token: String },
}

#[cfg(test)]
mod tests;
