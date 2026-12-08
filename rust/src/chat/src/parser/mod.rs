// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

pub mod reasoning;
pub mod tool;
pub mod unified;

use std::convert::Infallible;
use std::fmt;
use std::str::FromStr;

use serde_with::{DeserializeFromStr, SerializeDisplay};

pub use vllm_parser::output_grammar::ToolStrictLevel;

use crate::registry::{ModelRegistry, Registry};

/// Specify which reasoning or tool-call parser implementation to use.
#[derive(Debug, Clone, PartialEq, Eq, Default, DeserializeFromStr, SerializeDisplay)]
pub enum ParserSelection {
    /// Use model-based auto-detection.
    #[default]
    Auto,
    /// Disable the parser entirely.
    None,
    /// Force one specific parser implementation by name.
    Explicit(String),
}

impl ParserSelection {
    pub const AUTO_LITERAL: &str = "auto";
    pub const NONE_LITERAL: &str = "none";
}

impl ModelRegistry {
    /// Resolve a reasoning parser selection to a name, preferring a matching
    /// unified parser.
    pub fn resolve_reasoning_parser<'a>(
        &'a self,
        selection: &'a ParserSelection,
        model_id: &str,
    ) -> Option<&'a str> {
        self.resolve_parser(selection, model_id, &self.reasoning_parsers)
    }

    /// Resolve a tool parser selection to a name, preferring a matching unified
    /// parser.
    pub fn resolve_tool_parser<'a>(
        &'a self,
        selection: &'a ParserSelection,
        model_id: &str,
    ) -> Option<&'a str> {
        self.resolve_parser(selection, model_id, &self.tool_parsers)
    }

    /// Parsers resolve `auto` by model ID only: `vllm-cmd` resolves the managed
    /// engine's reasoning parser before the model config is read.
    fn resolve_parser<'a, C>(
        &'a self,
        selection: &'a ParserSelection,
        model_id: &str,
        parsers: &'a Registry<C>,
    ) -> Option<&'a str> {
        match selection {
            ParserSelection::Auto => self
                .unified_parsers
                .resolve_auto(None, model_id)
                .or_else(|| parsers.resolve_auto(None, model_id)),
            ParserSelection::None => None,
            ParserSelection::Explicit(name) => Some(name),
        }
    }

    /// Validate explicit parser override names without starting request
    /// processing.
    pub fn validate_parser_overrides(
        &self,
        tool_call_parser: &ParserSelection,
        reasoning_parser: &ParserSelection,
    ) -> crate::Result<()> {
        validate_selection(
            tool_call_parser,
            "tool",
            &self.tool_parsers,
            &self.unified_parsers,
        )?;
        validate_selection(
            reasoning_parser,
            "reasoning",
            &self.reasoning_parsers,
            &self.unified_parsers,
        )
    }
}

fn validate_selection<C, U>(
    selection: &ParserSelection,
    kind: &'static str,
    parsers: &Registry<C>,
    unified: &Registry<U>,
) -> crate::Result<()> {
    if let ParserSelection::Explicit(name) = selection
        && !parsers.contains(name)
        && !unified.contains(name)
    {
        let mut available_names = parsers.list();
        available_names.extend(unified.list());
        available_names.sort_unstable();
        available_names.dedup();
        return Err(crate::Error::ParserUnavailableByName {
            kind,
            name: name.clone(),
            available_names,
        });
    }
    Ok(())
}

impl FromStr for ParserSelection {
    type Err = Infallible;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Ok(if value.eq_ignore_ascii_case(Self::AUTO_LITERAL) {
            Self::Auto
        } else if value.eq_ignore_ascii_case(Self::NONE_LITERAL) {
            Self::None
        } else {
            Self::Explicit(value.to_owned())
        })
    }
}

impl fmt::Display for ParserSelection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str(Self::AUTO_LITERAL),
            Self::None => f.write_str(Self::NONE_LITERAL),
            Self::Explicit(name) => f.write_str(name),
        }
    }
}

/// The creator registered as `name` in a parser registry of `kind`.
pub(crate) fn registered<'a, C>(
    registry: &'a Registry<C>,
    kind: &'static str,
    name: &str,
) -> crate::Result<&'a C> {
    registry.get(name).ok_or_else(|| crate::Error::ParserUnavailableByName {
        kind,
        name: name.to_string(),
        available_names: registry.list(),
    })
}
