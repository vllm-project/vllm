// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Tests across families: `auto` resolution and parser selection against the
//! full built-in registry, and frontend behavior exercised with built-in
//! parsers and renderers.

mod backend;
mod output;
mod parser_overrides;
mod reasoning_parser;
mod renderer;
mod tool_parser;
mod unified_parser;
