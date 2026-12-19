// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Native Nemotron4 output parsing, composed from the shared delimited reasoning and Qwen Coder
//! tool parsers. A tool call at the end of an unclosed reasoning block is an actual call; a call
//! followed by more reasoning is a draft and stays reasoning. Dedicated marker IDs distinguish
//! either case from quoted markup. Request/CLI selection and input rendering are separate work.

mod tokens;

use super::{Result, UnifiedParser, UnifiedParserError, UnifiedParserOutput};
use crate::output_grammar::{self, BuiltOutputGrammar, OutputGrammarContext};
use crate::reasoning::{DelimitedReasoningParser, DelimitedReasoningParserBuilder, ReasoningDelta};
use crate::tool::{Qwen3CoderToolParser, QwenCoderConfig, Tool, ToolParser, ToolParserOutput};
use crate::utils::{Marker, MarkerToken, Scan, attributed_with_markers, scan_markers};
use serde_json::Value;
use std::collections::HashMap;
use tokens::ControlTokens;
use vllm_tokenizer::{DecodedText, DynTokenizer};

/// Reference plugin revision used for the Nemotron-specific protocol rules.
pub const NEMOTRON4_VERSION: &str = "1.4.0rc0";

/// Whether generated calls are interpreted as tool calls.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Nemotron4ToolChoice {
    #[default]
    Auto,
    None,
}

/// Resolved request facts supplied before prompt initialization.
#[derive(Debug, Clone)]
pub struct Nemotron4Options {
    pub tool_choice: Nemotron4ToolChoice,
    /// Used only when the rendered prompt contains no reasoning boundary.
    pub thinking_enabled: bool,
    /// Recover an unfinished reasoning turn as content if no final answer arrived.
    pub force_nonempty_content: bool,
    /// The effective checkpoint, server, or request template.
    pub chat_template: Option<String>,
    /// Namespace including its trailing colon, when a template cannot select one.
    pub control_token_prefix: Option<String>,
    /// Canonical marker spelling to checkpoint-specific spelling.
    pub control_tokens: HashMap<String, String>,
}
impl Default for Nemotron4Options {
    fn default() -> Self {
        Self {
            tool_choice: Nemotron4ToolChoice::Auto,
            thinking_enabled: true,
            force_nonempty_content: false,
            chat_template: None,
            control_token_prefix: None,
            control_tokens: HashMap::new(),
        }
    }
}

const CALL_CONFIG: QwenCoderConfig = QwenCoderConfig {
    parser_name: "Nemotron4",
    tool_call_start: "<tool_call>",
    tool_call_end: "</tool_call>",
    first_tool_call_framing: "",
    next_tool_call_framing: "",
    trim_parameter_newlines: true,
    structural_tag_builder: Some(&xgrammar_structural_tag::Model::Qwen3Coder),
};

struct Draft {
    raw: DecodedText,
    parser: Qwen3CoderToolParser,
    output: ToolParserOutput,
}

struct State {
    reasoning: DelimitedReasoningParser,
    tool: Qwen3CoderToolParser,
    call: Marker,
    end: Marker,
    controls: ControlTokens,
    buffer: DecodedText,
    draft: Option<Draft>,
    held_reasoning: Vec<DecodedText>,
    held_whitespace: Vec<DecodedText>,
    saw_content: bool,
}

/// Nemotron4-specific composition of the existing reasoning and XML-call parsers.
pub struct Nemotron4UnifiedParser {
    tokenizer: DynTokenizer,
    tools: Vec<Tool>,
    options: Nemotron4Options,
    state: Option<State>,
}

impl Nemotron4UnifiedParser {
    pub fn new(tools: &[Tool], tokenizer: DynTokenizer) -> Result<Self> {
        let parser = Self {
            tokenizer,
            tools: tools.to_vec(),
            options: Default::default(),
            state: None,
        };
        parser.controls(true)?;
        Ok(parser)
    }

    /// Set the effective template before resolving ambiguous namespaced markers.
    pub fn set_options(&mut self, options: Nemotron4Options) -> Result<()> {
        let old = std::mem::replace(&mut self.options, options);
        if let Err(error) = self.controls(false) {
            self.options = old;
            return Err(error);
        }
        self.state = None;
        Ok(())
    }

    fn controls(&self, allow_ambiguous: bool) -> Result<ControlTokens> {
        let c = tokens::resolve(
            self.tokenizer.as_ref(),
            self.options.chat_template.as_deref(),
            self.options.control_token_prefix.as_deref(),
            &self.options.control_tokens,
        )
        .map_err(|message| UnifiedParserError::ParsingFailed { message })?;
        for name in [
            tokens::THINK,
            tokens::THINK_END,
            tokens::TOOL_CALL,
            tokens::TOOL_CALL_END,
        ] {
            if c.get(name).is_none() && !(allow_ambiguous && c.is_ambiguous(name)) {
                return Err(UnifiedParserError::MissingToken { token: name.into() });
            }
        }
        Ok(c)
    }

    fn call_parser(&self, c: &ControlTokens) -> Qwen3CoderToolParser {
        let marker = |name| {
            let t = c.get(name).expect("validated controls");
            MarkerToken {
                text: t.spelling.clone(),
                id: t.id,
            }
        };
        Qwen3CoderToolParser::with_control_tokens(
            &self.tools,
            CALL_CONFIG,
            self.tokenizer.as_ref(),
            marker(tokens::TOOL_CALL),
            marker(tokens::TOOL_CALL_END),
        )
    }

    fn start(&mut self, prompt: &[u32]) -> Result<()> {
        let controls = self.controls(false)?;
        let think = controls.get(tokens::THINK).expect("validated controls");
        let end = controls.get(tokens::THINK_END).expect("validated controls");
        let mut reasoning = DelimitedReasoningParserBuilder::new(
            self.tokenizer.clone(),
            think.spelling.clone(),
            end.spelling.clone(),
        )
        .with_after_start("\n")
        .build()?;
        reasoning.initialize(prompt)?;
        if crate::reasoning::last_reasoning_boundary(
            prompt,
            think.id,
            end.id,
            self.tokenizer.as_ref(),
        )
        .is_none()
            && self.options.thinking_enabled
        {
            reasoning.initialize(&[think.id])?;
        }
        let call = controls.get(tokens::TOOL_CALL).expect("validated controls");
        self.state = Some(State {
            reasoning,
            tool: self.call_parser(&controls),
            call: Marker::token(&MarkerToken {
                text: call.spelling.clone(),
                id: call.id,
            }),
            end: Marker::token(&MarkerToken {
                text: end.spelling.clone(),
                id: end.id,
            }),
            controls,
            buffer: DecodedText::default(),
            draft: None,
            held_reasoning: Vec::new(),
            held_whitespace: Vec::new(),
            saw_content: false,
        });
        Ok(())
    }

    fn tools_enabled(&self) -> bool {
        !self.tools.is_empty() && self.options.tool_choice != Nemotron4ToolChoice::None
    }

    fn content(&self, s: &mut State, dt: DecodedText, out: &mut UnifiedParserOutput) -> Result<()> {
        if self.tools_enabled() {
            let mut output = ToolParserOutput::default();
            let result = s.tool.parse_into(dt, &mut output);
            out.append_tool_output(output);
            result?;
        } else {
            out.push_text(dt.text);
        }
        Ok(())
    }

    fn emit_split(
        &self,
        s: &mut State,
        split: ReasoningDelta,
        out: &mut UnifiedParserOutput,
    ) -> Result<()> {
        if let Some(dt) = split.reasoning {
            if self.options.force_nonempty_content && !s.saw_content {
                s.held_reasoning.push(dt);
            } else {
                out.push_reasoning(dt);
            }
        }
        if let Some(dt) = split.content {
            if self.options.force_nonempty_content && !s.saw_content && dt.text.trim().is_empty() {
                s.held_whitespace.push(dt);
            } else if !dt.is_empty() {
                s.saw_content = true;
                for r in s.held_reasoning.drain(..) {
                    out.push_reasoning(r);
                }
                for text in std::mem::take(&mut s.held_whitespace) {
                    self.content(s, text, out)?;
                }
                self.content(s, dt, out)?;
            }
        }
        Ok(())
    }

    fn piece(
        &self,
        s: &mut State,
        dt: DecodedText,
        is_call: bool,
        is_end: bool,
        out: &mut UnifiedParserOutput,
    ) -> Result<()> {
        if s.draft.is_none() && s.reasoning.in_reasoning() && is_call && self.tools_enabled() {
            s.draft = Some(Draft {
                raw: DecodedText::default(),
                parser: self.call_parser(&s.controls),
                output: ToolParserOutput::default(),
            });
        }
        if let Some(draft) = s.draft.as_mut() {
            draft.raw.append(dt.clone());
            let parsed = draft.parser.parse_into(dt, &mut draft.output);
            if is_end || parsed.is_err() || !draft.output.normal_text().trim().is_empty() {
                let draft = s.draft.take().expect("present");
                let split = s.reasoning.push(draft.raw);
                self.emit_split(s, split, out)?;
            }
            return Ok(());
        }
        let split = s.reasoning.push(dt);
        self.emit_split(s, split, out)
    }

    fn drain(&self, s: &mut State, last: bool, out: &mut UnifiedParserOutput) -> Result<()> {
        while !s.buffer.is_empty() {
            let markers = [&s.call, &s.end];
            let input = attributed_with_markers(&s.buffer, &markers);
            let scan = scan_markers(&input, &markers, 0).map_err(|_| {
                UnifiedParserError::ParsingFailed {
                    message: "invalid marker input".into(),
                }
            })?;
            match scan {
                Scan::Found { at, index } => {
                    if at > 0 {
                        let dt = s.buffer.drain_prefix(at);
                        self.piece(s, dt, false, false, out)?;
                    }
                    let len = if index == 0 {
                        s.call.as_str().len()
                    } else {
                        s.end.as_str().len()
                    };
                    let dt = s.buffer.drain_prefix(len);
                    self.piece(s, dt, index == 0, index == 1, out)?;
                }
                Scan::Pending(at) if !last => {
                    if at > 0 {
                        let dt = s.buffer.drain_prefix(at);
                        self.piece(s, dt, false, false, out)?;
                    }
                    break;
                }
                Scan::Pending(_) | Scan::Clear(_) => {
                    let dt = std::mem::take(&mut s.buffer);
                    self.piece(s, dt, false, false, out)?;
                }
            }
        }
        Ok(())
    }
}

impl UnifiedParser for Nemotron4UnifiedParser {
    fn initialize(&mut self, prompt: &[u32]) -> Result<()> {
        self.start(prompt)
    }
    fn preserve_special_tokens(&self) -> bool {
        true
    }
    fn parse_into(&mut self, delta: DecodedText, out: &mut UnifiedParserOutput) -> Result<()> {
        if self.state.is_none() {
            self.start(&[])?;
        }
        let mut state = self.state.take().expect("started");
        state.buffer.append(delta);
        let result = self.drain(&mut state, false, out);
        self.state = Some(state);
        result
    }
    fn finish(&mut self) -> Result<UnifiedParserOutput> {
        if self.state.is_none() {
            self.start(&[])?;
        }
        let mut s = self.state.take().expect("started");
        let mut out = UnifiedParserOutput::default();
        self.drain(&mut s, true, &mut out)?;
        if let Some(mut draft) = s.draft.take() {
            match draft.parser.finish() {
                Ok(tail) => {
                    draft.output.append(tail);
                    if !draft.output.calls().is_empty()
                        && draft.output.normal_text().trim().is_empty()
                    {
                        if self.options.force_nonempty_content && !s.saw_content {
                            for dt in s.held_reasoning.drain(..) {
                                out.push_text(dt.text);
                            }
                        } else {
                            for dt in s.held_reasoning.drain(..) {
                                out.push_reasoning(dt);
                            }
                        }
                        out.append_tool_output(draft.output);
                        return Ok(out);
                    }
                }
                Err(crate::tool::ToolParserError::IncompleteToolCall { .. }) => {}
                Err(error) => return Err(error.into()),
            }
            let split = s.reasoning.push(draft.raw);
            self.emit_split(&mut s, split, &mut out)?;
        }
        let split = s.reasoning.finish();
        self.emit_split(&mut s, split, &mut out)?;
        if self.options.force_nonempty_content && !s.saw_content {
            for dt in s.held_reasoning.drain(..) {
                out.push_text(dt.text);
            }
        }
        if self.tools_enabled() {
            out.append_tool_output(s.tool.finish()?);
        }
        Ok(out)
    }
    fn build_output_grammar(
        &self,
        ctx: &OutputGrammarContext<'_>,
    ) -> output_grammar::Result<Option<BuiltOutputGrammar>> {
        let Some(s) = &self.state else {
            return Err(output_grammar::OutputGrammarError::UnsupportedRequest(
                "initialize the Nemotron4 parser before building its grammar",
            ));
        };
        let visible = s.tool.build_visible_format(ctx)?.or_else(|| ctx.answer.cloned());
        Ok(visible.map(|format| {
            let rename = [
                (tokens::TOOL_CALL, s.controls.spelling(tokens::TOOL_CALL)),
                (
                    tokens::TOOL_CALL_END,
                    s.controls.spelling(tokens::TOOL_CALL_END),
                ),
            ];
            let value = serde_json::to_value(format).expect("grammar serializes");
            fn respell(v: Value, rename: &[(&str, &str)]) -> Value {
                match v {
                    Value::String(mut s) => {
                        for (from, to) in rename {
                            s = s.replace(from, to);
                        }
                        Value::String(s)
                    }
                    Value::Array(a) => {
                        Value::Array(a.into_iter().map(|v| respell(v, rename)).collect())
                    }
                    Value::Object(o) => Value::Object(
                        o.into_iter()
                            .map(|(k, v)| {
                                let v = if k == "json_schema" {
                                    v
                                } else {
                                    respell(v, rename)
                                };
                                (k, v)
                            })
                            .collect(),
                    ),
                    other => other,
                }
            }
            let format = serde_json::from_value(respell(value, &rename))
                .expect("renamed marker strings preserve grammar shape");
            BuiltOutputGrammar::from_token_zero(s.reasoning.wrap_visible_format(&format))
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unified::UnifiedParserEvent;
    use std::sync::Arc;
    use vllm_tokenizer::test_utils::TestTokenizer;
    fn tokenizer() -> DynTokenizer {
        Arc::new(
            TestTokenizer::new()
                .with_regular_token("<think>", 300)
                .with_regular_token("</think>", 301)
                .with_regular_token("<tool_call>", 302)
                .with_regular_token("</tool_call>", 303)
                .with_special_token("<|im_start|>", 304)
                .with_special_token("<|im_end|>", 305),
        )
    }
    fn multi_namespace_tokenizer() -> DynTokenizer {
        Arc::new(
            TestTokenizer::new()
                .with_special_token("<nemo:think>", 400)
                .with_special_token("</nemo:think>", 401)
                .with_special_token("<nemo:tool_call>", 402)
                .with_special_token("</nemo:tool_call>", 403)
                .with_special_token("<other:think>", 410)
                .with_special_token("</other:think>", 411)
                .with_special_token("<other:tool_call>", 412)
                .with_special_token("</other:tool_call>", 413)
                .with_special_token("<|im_start|>", 420)
                .with_special_token("<|im_end|>", 421),
        )
    }

    #[test]
    fn multi_namespace_tokenizer_defers_disambiguation_to_options() {
        let tok = multi_namespace_tokenizer();
        // Construction succeeds when two namespaces exist without bare tokens, deferring
        // disambiguation until set_options() supplies the effective chat template.
        let mut parser = Nemotron4UnifiedParser::new(&[], tok.clone()).unwrap();
        // Calling initialize / parse_into / finish without disambiguating fails cleanly.
        assert!(matches!(
            parser.initialize(&[]),
            Err(UnifiedParserError::MissingToken { .. })
        ));
        assert!(matches!(
            parser.finish(),
            Err(UnifiedParserError::MissingToken { .. })
        ));
        assert!(matches!(
            parser.set_options(Nemotron4Options::default()),
            Err(UnifiedParserError::MissingToken { .. })
        ));
        // A template mentioning both namespaces still fails to disambiguate.
        assert!(matches!(
            parser.set_options(Nemotron4Options {
                chat_template: Some("<nemo:think><other:think>".to_string()),
                ..Nemotron4Options::default()
            }),
            Err(UnifiedParserError::MissingToken { .. })
        ));
        // A template selecting `nemo` resolves cleanly and parses reasoning vs final answer.
        parser
            .set_options(Nemotron4Options {
                chat_template: Some(
                    "<nemo:think></nemo:think><nemo:tool_call></nemo:tool_call>".to_string(),
                ),
                ..Nemotron4Options::default()
            })
            .unwrap();
        parser.initialize(&[420, 400]).unwrap();
        let mut decoder = tok.create_decode_stream(&[420, 400], false, 0);
        let mut ids = tok.encode("Plan.", false).unwrap();
        ids.push(401);
        ids.extend(tok.encode("Final answer.", false).unwrap());
        let mut out = UnifiedParserOutput::default();
        for id in ids {
            decoder.push_token(id).unwrap();
        }
        if let Some(dt) = decoder.next_chunk() {
            parser.parse_into(dt, &mut out).unwrap();
        }
        if let (Some(dt), _) = decoder.flush(None).unwrap() {
            parser.parse_into(dt, &mut out).unwrap();
        }
        out.append(parser.finish().unwrap());
        let reasoning: String = out
            .events
            .iter()
            .filter_map(|e| match e {
                UnifiedParserEvent::Reasoning(r) => Some(r.text.as_str()),
                _ => None,
            })
            .collect();
        let content: String = out
            .events
            .iter()
            .filter_map(|e| match e {
                UnifiedParserEvent::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "Plan.");
        assert_eq!(content, "Final answer.");

        // Truly absent required tokens still fail immediately at construction.
        let missing: DynTokenizer = Arc::new(TestTokenizer::new());
        assert!(matches!(
            Nemotron4UnifiedParser::new(&[], missing),
            Err(UnifiedParserError::MissingToken { .. })
        ));
    }

    fn call_tools() -> Vec<Tool> {
        vec![Tool {
            name: "f".into(),
            description: None,
            parameters: serde_json::json!({"type":"object","properties":{"cmd":{"type":"string"},"a":{"type":"integer"}}}),
            strict: None,
            defer_loading: None,
        }]
    }

    /// Bracketed spans name dedicated tokens; the remaining text uses ordinary token IDs.
    fn marked_ids(tok: &DynTokenizer, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for (i, part) in text.split(['⟦', '⟧']).enumerate() {
            if i % 2 == 0 {
                ids.extend(tok.encode_ordinary(part).unwrap());
            } else {
                ids.push(tok.token_to_id(part).expect("configured token"));
            }
        }
        ids
    }

    fn parsed_turn(
        text: &str,
        chunk: usize,
        force_content: bool,
    ) -> (String, String, Vec<(String, String)>) {
        let tok = tokenizer();
        let mut parser = Nemotron4UnifiedParser::new(&call_tools(), tok.clone()).unwrap();
        parser
            .set_options(Nemotron4Options {
                force_nonempty_content: force_content,
                ..Default::default()
            })
            .unwrap();
        let prompt = [304, 300];
        parser.initialize(&prompt).unwrap();
        let mut decoder = tok.create_decode_stream(&prompt, false, 0);
        let mut out = UnifiedParserOutput::default();
        for ids in marked_ids(&tok, text).chunks(chunk) {
            for id in ids {
                decoder.push_token(*id).unwrap();
            }
            if let Some(dt) = decoder.next_chunk() {
                parser.parse_into(dt, &mut out).unwrap();
            }
        }
        if let (Some(dt), _) = decoder.flush(None).unwrap() {
            parser.parse_into(dt, &mut out).unwrap();
        }
        out.append(parser.finish().unwrap());
        let (mut reasoning, mut content, mut calls) =
            (String::new(), String::new(), Vec::<(String, String)>::new());
        for event in out.events {
            match event {
                UnifiedParserEvent::Reasoning(dt) => reasoning.push_str(&dt.text),
                UnifiedParserEvent::Text(text) => content.push_str(&text),
                UnifiedParserEvent::ToolCall(call) => {
                    while calls.len() <= call.tool_index {
                        calls.push((String::new(), String::new()));
                    }
                    if let Some(name) = call.name {
                        calls[call.tool_index].0.push_str(&name);
                    }
                    calls[call.tool_index].1.push_str(&call.arguments);
                }
            }
        }
        (reasoning, content, calls)
    }

    const CALL: &str = "⟦<tool_call>⟧\n<function=f>\n<parameter=cmd>\necho \"ok\"\\path\n</parameter>\n<parameter=a>\n3\n</parameter>\n</function>\n⟦</tool_call>⟧";

    #[test]
    fn trailing_call_closes_reasoning_without_an_end_marker() {
        let text = format!("Plan.{CALL}");
        for chunk in [1, 3, 10000] {
            let (reasoning, content, calls) = parsed_turn(&text, chunk, false);
            assert_eq!(reasoning, "Plan.");
            assert!(content.is_empty());
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, "f");
            assert_eq!(
                serde_json::from_str::<Value>(&calls[0].1).unwrap(),
                serde_json::json!({"cmd":"echo \"ok\"\\path","a":3})
            );
        }
    }

    #[test]
    fn a_call_followed_by_more_reasoning_is_only_a_draft() {
        let text = format!("Plan.{CALL} That was a draft.⟦</think>⟧Final.");
        for chunk in [1, 3, 10000] {
            let (reasoning, content, calls) = parsed_turn(&text, chunk, false);
            assert!(reasoning.contains("<tool_call>"));
            assert!(reasoning.ends_with(" That was a draft."));
            assert_eq!(content, "Final.");
            assert!(calls.is_empty());
        }
    }

    #[test]
    fn ordinary_tool_markup_stays_text_after_reasoning() {
        let quoted = CALL.replace("⟦", "").replace("⟧", "");
        let text = format!("Plan.⟦</think>⟧{quoted}");
        for chunk in [1, 3, 10000] {
            let (reasoning, content, calls) = parsed_turn(&text, chunk, false);
            assert_eq!(reasoning, "Plan.");
            assert_eq!(content, quoted);
            assert!(calls.is_empty());
        }
    }

    #[test]
    fn force_nonempty_content_recovers_a_truncated_reasoning_turn() {
        for chunk in [1, 3, 10000] {
            assert_eq!(
                parsed_turn("Unfinished reasoning", chunk, true),
                (String::new(), "Unfinished reasoning".into(), Vec::new())
            );
        }
    }
    #[test]
    fn grammar_covers_reasoning_and_uses_namespaced_token_markers() {
        let tools = call_tools();
        let mut parser = Nemotron4UnifiedParser::new(&tools, multi_namespace_tokenizer()).unwrap();
        parser
            .set_options(Nemotron4Options {
                chat_template: Some(
                    "<nemo:think></nemo:think><nemo:tool_call></nemo:tool_call>".into(),
                ),
                ..Default::default()
            })
            .unwrap();
        parser.initialize(&[420, 400]).unwrap();
        let choice = xgrammar_structural_tag::ToolChoice::Value(
            xgrammar_structural_tag::tool::ToolChoiceValue::Required,
        );
        let grammar = parser
            .build_output_grammar(&OutputGrammarContext {
                tools: &tools,
                tool_choice: &choice,
                tool_strict_level: crate::output_grammar::ToolStrictLevel::Auto,
                parallel_tool_calls: true,
                answer: None,
            })
            .unwrap()
            .unwrap();
        assert_eq!(
            grammar.coverage,
            crate::output_grammar::GrammarCoverage::FromTokenZero
        );
        let text = serde_json::to_string(&grammar.format).unwrap();
        assert!(text.contains("</nemo:think>"), "{text}");
        assert!(text.contains("<nemo:tool_call>"), "{text}");
        assert!(!text.contains("\"<tool_call>\""), "{text}");
    }
}
