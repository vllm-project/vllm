// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Streaming parsers for chat completions: the parser traits, the building
//! blocks model-family parsers are made of, and the parsers that carry no
//! model knowledge. The family parsers themselves live in `vllm-models`.
//!
//! - Traits and their outputs: [`reasoning::ReasoningParser`],
//!   [`tool::ToolParser`], and [`unified::UnifiedParser`], each with its
//!   `Create*` constructor trait and error constructors.
//! - Building blocks: marker scanners and buffered parsing in [`utils`], the
//!   delimited reasoning parser ([`reasoning::DelimitedReasoningParser`]), the
//!   JSON tool-call scaffolding in [`tool::json`], tool-call argument and
//!   parameter helpers ([`tool::ArgumentsWriter`], [`tool::OpenToolCall`],
//!   [`tool::parameters`], [`schema`]).
//! - Output grammars: [`output_grammar`], the context parsers build their
//!   structural tags from.
//! - Generic parsers: [`unified::HfUnifiedParser`], driven by a checkpoint's
//!   `response_template`, and [`unified::CombinedParser`], which composes a
//!   reasoning and a tool parser.

pub mod output_grammar;
pub mod reasoning;
pub mod schema;
pub mod tool;
pub mod unified;
pub mod utils;
