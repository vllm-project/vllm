// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Output parsers resolved once per model from the server's parser selections.

use std::sync::Arc;

use tracing::info;
use vllm_parser::unified::{CombinedParser, UnifiedParser};
use vllm_text::tokenizer::DynTokenizer;

use crate::parser::reasoning::{self, ReasoningParserCreator};
use crate::parser::tool::{self, ToolParser, ToolParserCreator};
use crate::parser::unified::{self, HfTemplateError, ResponseTemplate, UnifiedParserCreator};
use crate::parser::{ParserSelection, registered};
use crate::registry::{ModelRegistry, Registry};
use crate::request::{ChatRequest, ResolvedToolContext};
use crate::{Error, Result};

/// The output parsers of one model, resolved from the server's tool-call and
/// reasoning parser selections.
///
/// The selections are fixed for the server, so they are resolved and each
/// parser is built once when the model is loaded: a selection the model cannot
/// use fails there instead of in every request. Requests then only build the
/// resolved parsers with their own tools, from the creators kept here, so the
/// registry is never consulted on the request path.
#[derive(Clone)]
pub struct ResolvedParsers {
    model_id: String,
    tokenizer: DynTokenizer,
    /// `response_template` from `tokenizer_config.json` for the parsers driven
    /// by it, or why it is unavailable.
    response_template: std::result::Result<Arc<ResponseTemplate>, HfTemplateError>,
    parsers: Parsers,
}

#[derive(Clone)]
enum Parsers {
    /// One parser handles both reasoning and tool calls.
    Unified(Resolved<UnifiedParserCreator>),
    /// Separate, optional reasoning and tool-call parsers.
    Split {
        tool: ToolParsing,
        /// No request requires reasoning parsing, so a missing parser needs no
        /// reason, unlike tool parsing.
        reasoning: Option<Resolved<ReasoningParserCreator>>,
    },
}

/// A selected parser: its name and the creator registered for it.
#[derive(Clone)]
struct Resolved<C> {
    name: String,
    creator: C,
}

impl<C: Clone> Resolved<C> {
    /// Look up `name` and build the parser once with `build`, so a selection
    /// the model cannot use fails at load.
    fn build<T>(
        parsers: &Registry<C>,
        kind: &'static str,
        name: &str,
        build: impl FnOnce(&C) -> Result<T>,
    ) -> Result<Self> {
        let creator = registered(parsers, kind, name)?;
        build(creator)?;
        Ok(Self {
            name: name.to_owned(),
            creator: creator.clone(),
        })
    }
}

/// When `auto` chose the failed parser, explain the failure with the flags
/// that turn it off (`off_flags`, `None` for an explicit selection).
fn explain_auto<T>(
    result: Result<T>,
    off_flags: Option<&'static str>,
    kind: &'static str,
    name: &str,
    model_id: &str,
) -> Result<T> {
    result.map_err(|error| match off_flags {
        Some(off_flags) => Error::unusable_auto_parser(error, kind, name, model_id, off_flags),
        None => error,
    })
}

/// The tool parser of [`Parsers::Split`], or why there is none: a request with
/// tools reports which.
#[derive(Clone)]
enum ToolParsing {
    Parser(Resolved<ToolParserCreator>),
    /// Tool parsing is turned off (`none`).
    Disabled,
    /// `auto` matched no tool parser for the model.
    Unavailable,
}

impl ResolvedParsers {
    /// Resolve and build the selected parsers for `model_id`.
    pub fn new(
        model_id: &str,
        tokenizer: DynTokenizer,
        tool_call_parser: &ParserSelection,
        reasoning_parser: &ParserSelection,
        registry: &ModelRegistry,
    ) -> Result<Self> {
        Self::with_response_template(
            model_id,
            tokenizer,
            &Err(HfTemplateError::Missing),
            tool_call_parser,
            reasoning_parser,
            registry,
        )
    }

    /// Like [`Self::new`], additionally providing the model's `response_template`
    /// for the `hf` parser, or why it is unavailable.
    pub fn with_response_template(
        model_id: &str,
        tokenizer: DynTokenizer,
        response_template: &std::result::Result<Arc<ResponseTemplate>, HfTemplateError>,
        tool_call_parser: &ParserSelection,
        reasoning_parser: &ParserSelection,
        registry: &ModelRegistry,
    ) -> Result<Self> {
        let tool_auto = matches!(tool_call_parser, ParserSelection::Auto);
        let reasoning_auto = matches!(reasoning_parser, ParserSelection::Auto);
        let tool_name = registry.resolve_tool_parser(tool_call_parser, model_id);
        let reasoning_name = registry.resolve_reasoning_parser(reasoning_parser, model_id);
        // `hf` is opt-in: `Auto` never selects it, but a usable template is worth a hint.
        if (tool_auto || reasoning_auto)
            && tool_name.is_none()
            && reasoning_name.is_none()
            && response_template.is_ok()
        {
            info!(
                "the model ships a response_template; pass `--tool-call-parser hf \
                 --reasoning-parser hf` to parse with it"
            );
        }

        let unified_parsers = &registry.unified_parsers;
        let parsers = if let Some(unified_name) = tool_name
            .into_iter()
            .chain(reasoning_name)
            .find(|name| unified_parsers.contains(name))
        {
            let unified_name = unified_parsers.canonical_name(unified_name);
            // Another name of a parser is the same parser.
            let tool_canonical = tool_name.map(|name| unified_parsers.canonical_name(name));
            let reasoning_canonical =
                reasoning_name.map(|name| unified_parsers.canonical_name(name));
            let unified = if tool_canonical == reasoning_canonical {
                Resolved::build(unified_parsers, "unified", unified_name, |creator| {
                    unified::create(
                        unified_name,
                        creator,
                        &[],
                        tokenizer.clone(),
                        response_template,
                    )
                })
            } else {
                Err(Error::IncompatibleParserSelections {
                    tool: tool_name.unwrap_or("none").to_owned(),
                    reasoning: reasoning_name.unwrap_or("none").to_owned(),
                })
            };
            let unified = explain_auto(
                unified,
                (tool_auto && reasoning_auto)
                    .then_some("--tool-call-parser none --reasoning-parser none"),
                "unified",
                unified_name,
                model_id,
            )?;
            info!(parser_name = unified.name, "using unified parser");
            Parsers::Unified(unified)
        } else {
            let tool = match tool_name {
                Some(name) => {
                    let parser = Resolved::build(&registry.tool_parsers, "tool", name, |creator| {
                        tool::create(name, creator, &[], tokenizer.clone())
                    });
                    let parser = explain_auto(
                        parser,
                        tool_auto.then_some("--tool-call-parser none"),
                        "tool",
                        name,
                        model_id,
                    )?;
                    info!(parser_name = name, "using tool parser");
                    ToolParsing::Parser(parser)
                }
                None if matches!(tool_call_parser, ParserSelection::None) => ToolParsing::Disabled,
                None => ToolParsing::Unavailable,
            };
            let reasoning = match reasoning_name {
                Some(name) => {
                    let parser = Resolved::build(
                        &registry.reasoning_parsers,
                        "reasoning",
                        name,
                        |creator| reasoning::create(name, creator, tokenizer.clone()),
                    );
                    let parser = explain_auto(
                        parser,
                        reasoning_auto.then_some("--reasoning-parser none"),
                        "reasoning",
                        name,
                        model_id,
                    )?;
                    info!(parser_name = name, "using reasoning parser");
                    Some(parser)
                }
                None => {
                    info!("reasoning parsing disabled");
                    None
                }
            };
            Parsers::Split { tool, reasoning }
        };

        Ok(Self {
            model_id: model_id.to_owned(),
            tokenizer,
            response_template: response_template.clone(),
            parsers,
        })
    }

    /// Effective tool-call parser name, if tool calls are parsed.
    pub fn tool_call_parser_name(&self) -> Option<&str> {
        match &self.parsers {
            Parsers::Unified(parser) => Some(&parser.name),
            Parsers::Split {
                tool: ToolParsing::Parser(parser),
                ..
            } => Some(&parser.name),
            Parsers::Split { .. } => None,
        }
    }

    /// Effective reasoning parser name, if reasoning is parsed.
    pub fn reasoning_parser_name(&self) -> Option<&str> {
        match &self.parsers {
            Parsers::Unified(parser) => Some(&parser.name),
            Parsers::Split { reasoning, .. } => reasoning.as_ref().map(|parser| &*parser.name),
        }
    }

    /// Whether the parser of this request tells content apart from the rest of
    /// the output, rather than passing everything through as content.
    pub(super) fn separates_content(&self, request: &ChatRequest) -> bool {
        match &self.parsers {
            Parsers::Unified(_) => true,
            Parsers::Split { tool, reasoning } => {
                reasoning.is_some()
                    || matches!(tool, ToolParsing::Parser(_))
                        && !request.callable_tools().is_empty()
            }
        }
    }

    /// Build the parser for one request, given its tools.
    pub(super) fn create(&self, request: &ChatRequest) -> Result<Box<dyn UnifiedParser>> {
        match &self.parsers {
            Parsers::Unified(parser) => unified::create(
                &parser.name,
                &parser.creator,
                request.callable_tools(),
                self.tokenizer.clone(),
                &self.response_template,
            ),
            Parsers::Split { tool, reasoning } => {
                let tool_parser = self.create_tool_parser(tool, &request.tool_context)?;
                let reasoning_parser = reasoning
                    .as_ref()
                    .map(|parser| {
                        reasoning::create(&parser.name, &parser.creator, self.tokenizer.clone())
                    })
                    .transpose()?;
                Ok(Box::new(CombinedParser::new(reasoning_parser, tool_parser)))
            }
        }
    }

    /// Build the configured tool parser for a request with tools.
    ///
    /// With tool parsing off (`tool_choice=none`), a configured parser still
    /// parses the calls so that `max_tool_calls` drops them instead of leaking
    /// their markup into content. This holds for every parser, as for Python's
    /// parser engines; Python's other parsers (legacy tool parsers, the HF
    /// response-template parser, the Llama JSON parser) keep the raw call as
    /// content instead. A missing parser is an error only when tool parsing is
    /// on.
    fn create_tool_parser(
        &self,
        tool_parsing: &ToolParsing,
        tool_context: &ResolvedToolContext,
    ) -> Result<Option<Box<dyn ToolParser>>> {
        let tools = tool_context.callable_tools();
        if tools.is_empty() {
            return Ok(None);
        }
        let parser = match tool_parsing {
            ToolParsing::Parser(parser) => parser,
            _ if !tool_context.parsing_enabled() => return Ok(None),
            ToolParsing::Disabled => return Err(Error::ParserDisabled { kind: "tool" }),
            ToolParsing::Unavailable => {
                return Err(Error::ParserUnavailableForModel {
                    kind: "tool",
                    model_id: self.model_id.clone(),
                });
            }
        };
        tool::create(&parser.name, &parser.creator, tools, self.tokenizer.clone()).map(Some)
    }
}
