// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Adapts decoded text updates into parsed assistant deltas.
//!
//! This stage sits between low-level token decoding and final block assembly.
//! It drives one unified parser that may emit normal text, reasoning text, or
//! tool-call deltas, then normalizes those parser events into internal
//! assistant events.

use asynk_strim_attr::{TryYielder, try_stream};
use futures::{StreamExt as _, pin_mut};
use thiserror_ext::AsReport;
use tracing::warn;
use vllm_parser::unified::{Phase, UnifiedParser, UnifiedParserEvent, UnifiedParserOutput};
use vllm_text::output::{DecodedLogprobs, DecodedText, DecodedTextEvent, SampledDelta};

use crate::Result;
use crate::error::Error;
use crate::event::{AssistantBlockKind, ChatTokenUsage};
use crate::output::pending_logprobs::PendingLogprobs;
use crate::output::{AssistantEvent, DecodedTextEventStream, generate_tool_call_id};

/// Per-stream unified parsing state.
struct UnifiedParserState {
    /// Parser for the current request stream.
    parser: Box<dyn UnifiedParser>,
    /// Whether unified parsing has already failed for this stream.
    parser_failed: bool,
    /// The parser-local index of the currently open tool call, if any.
    ///
    /// Supported parsers currently emit at most one active tool call at a time.
    /// Change this to an indexed map if a model needs interleaved calls later.
    open_call_index: Option<usize>,
    /// Running count of tokens attributed to reasoning. Kept solely to
    /// produce the final count on `Done`; per-delta counts are carried by
    /// each `TextDelta` event itself.
    reasoning_tokens: usize,
    /// Rows waiting for the text of their tokens, when the request attaches
    /// logprobs to blocks.
    pending_logprobs: Option<PendingLogprobs>,
    /// Whether visible text keeps its phase, in blocks of its own, rather
    /// than joined into one text.
    label_commentary: bool,
    /// Whether visible text was emitted, which later text of another run is
    /// joined to with `\n` when visible text is joined.
    text_emitted: bool,
    /// The phase of the parser event before, if it was visible text.
    text_phase: Option<Phase>,
}

impl UnifiedParserState {
    /// Create one fresh unified parsing state for a new streamed response.
    fn new(parser: Box<dyn UnifiedParser>, attach_logprobs: bool, label_commentary: bool) -> Self {
        Self {
            parser,
            parser_failed: false,
            open_call_index: None,
            reasoning_tokens: 0,
            pending_logprobs: attach_logprobs.then(PendingLogprobs::default),
            label_commentary,
            text_emitted: false,
            text_phase: None,
        }
    }

    /// Process one decoded update: queue its rows, parse its text, flush the
    /// parser when the update ends the stream, then drop the rows no later
    /// text can take.
    fn process_update(
        &mut self,
        decoded: DecodedText,
        logprobs: Option<&DecodedLogprobs>,
        finished: bool,
    ) -> Result<Vec<AssistantEvent>> {
        // Rows go in before the update's text, which may show their tokens.
        if let (Some(pending), Some(logprobs)) = (&mut self.pending_logprobs, logprobs) {
            pending.push(logprobs);
        }
        let mut events = self.process_delta(decoded)?;
        if finished {
            events.extend(self.finish()?);
        }
        if let Some(pending) = &mut self.pending_logprobs {
            pending.trim();
        }
        Ok(events)
    }

    /// Convert one decoded text delta into zero or more parsed assistant events.
    fn process_delta(&mut self, delta: DecodedText) -> Result<Vec<AssistantEvent>> {
        if self.parser_failed {
            self.open_call_index = None;
            let mut events = Vec::new();
            self.push_piece_delta(&mut events, AssistantBlockKind::Text { phase: None }, delta);
            return Ok(events);
        }

        // The parser consumes the delta; keep it for the fallback path that
        // re-emits it as plain text, with its tokens only when they take rows.
        let fallback = match self.pending_logprobs {
            Some(_) => delta.clone(),
            None => DecodedText::unattributed(delta.text.clone()),
        };
        let mut output = UnifiedParserOutput::default();
        match self.parser.parse_into(delta, &mut output) {
            Ok(()) => {
                let mut events = Vec::new();
                self.process_parser_output(output, &mut events)?;
                Ok(events)
            }
            Err(error) => {
                warn!(
                    error = %error.as_report(),
                    "unified parser failed; falling back to plain text deltas"
                );
                self.parser_failed = true;

                let mut events = Vec::new();
                self.process_parser_output(output, &mut events)?;
                self.open_call_index = None;

                let recovered = self.parser.reset();
                if recovered.text.is_empty() && events.is_empty() {
                    self.push_piece_delta(
                        &mut events,
                        AssistantBlockKind::Text { phase: None },
                        fallback,
                    );
                } else {
                    self.push_piece_delta(
                        &mut events,
                        AssistantBlockKind::Text { phase: None },
                        recovered,
                    );
                }
                Ok(events)
            }
        }
    }

    /// Flush parser state at end-of-stream and close any remaining open calls.
    fn finish(&mut self) -> Result<Vec<AssistantEvent>> {
        let mut events = Vec::new();

        if self.parser_failed {
            return Ok(events);
        }

        match self.parser.finish() {
            Ok(output) => self.process_parser_output(output, &mut events)?,
            // The output stopped inside a tool call (`max_tokens`, a stop
            // string): drop the unfinished markup like Python's parser engine
            // instead of returning it as text. Earlier events stand.
            Err(error) if error.is_incomplete_tool_call() => {
                self.open_call_index = None;
                let _ = self.parser.reset();
            }
            Err(error) => {
                warn!(
                    error = %error.as_report(),
                    "unified parser finish failed; closing open parser state"
                );
                self.parser_failed = true;
                self.open_call_index = None;
                let recovered = self.parser.reset();
                self.push_piece_delta(
                    &mut events,
                    AssistantBlockKind::Text { phase: None },
                    recovered,
                );
            }
        }

        Ok(events)
    }

    /// Apply one parsed unified output to the current stream state.
    fn process_parser_output(
        &mut self,
        output: UnifiedParserOutput,
        events: &mut Vec<AssistantEvent>,
    ) -> Result<()> {
        for event in output.events {
            match event {
                UnifiedParserEvent::Text { text, phase } => {
                    self.open_call_index = None;
                    self.push_text(events, text, phase);
                }
                UnifiedParserEvent::Reasoning(piece) => {
                    self.open_call_index = None;
                    self.text_phase = None;
                    // By construction this counts exactly the tokens emitted to
                    // the client as reasoning, so the parser-failure fallback
                    // needs no special handling.
                    self.reasoning_tokens += piece.attributions.len();
                    self.push_piece_delta(events, AssistantBlockKind::Reasoning, piece);
                }
                UnifiedParserEvent::ToolCall(item) => {
                    self.text_phase = None;
                    self.process_tool_item(item, events)?;
                }
            }
        }

        Ok(())
    }

    /// Push visible text. When the route labels commentary, the text keeps
    /// its phase. Otherwise visible text is joined into one text without a
    /// phase, as Chat Completions and Messages present it: text of a phase
    /// that does not continue the parser event before follows earlier text
    /// after `\n`, as consecutive messages of one phase do in the parser.
    fn push_text(
        &mut self,
        events: &mut Vec<AssistantEvent>,
        text: DecodedText,
        phase: Option<Phase>,
    ) {
        let continues = std::mem::replace(&mut self.text_phase, phase) == phase;
        let (text, phase) = if self.label_commentary {
            (text, phase)
        } else if phase.is_some() && !continues && self.text_emitted {
            let mut joined = DecodedText::unattributed("\n");
            joined.append(text);
            (joined, None)
        } else {
            (text, None)
        };
        self.text_emitted |= !text.text.is_empty();
        self.push_piece_delta(events, AssistantBlockKind::Text { phase }, text);
    }

    /// Push one delta of `kind` for `piece`, with the rows of the tokens whose
    /// first byte it holds, if its text is non-empty. The delta counts the
    /// piece's attributed tokens.
    fn push_piece_delta(
        &mut self,
        events: &mut Vec<AssistantEvent>,
        kind: AssistantBlockKind,
        piece: DecodedText,
    ) {
        let logprobs = match &mut self.pending_logprobs {
            Some(pending) => pending.take(&piece),
            None => Vec::new(),
        };
        if piece.text.is_empty() {
            return;
        }
        events.push(AssistantEvent::TextDelta {
            kind,
            token_count: piece.attributions.len(),
            delta: piece.text,
            logprobs,
        });
    }

    /// Apply one parsed tool-call delta emitted by the parser.
    fn process_tool_item(
        &mut self,
        item: vllm_parser::tool::ToolCallDelta,
        events: &mut Vec<AssistantEvent>,
    ) -> Result<()> {
        if let Some(name) = item.name {
            let is_new_tool = match self.open_call_index {
                Some(open_call_index) => open_call_index != item.tool_index,
                None => true,
            };
            if is_new_tool {
                let id = self
                    .parser
                    .tool_call_id(item.tool_index)
                    .map(str::to_string)
                    .unwrap_or_else(generate_tool_call_id);
                self.open_call_index = Some(item.tool_index);
                events.push(AssistantEvent::ToolCallStart { id, name });
            }
        }

        if item.arguments.is_empty() {
            return Ok(());
        }
        let Some(open_call_index) = self.open_call_index else {
            return Err(Error::ToolCallStreamInvariant {
                message: format!(
                    "received arguments for tool index {} before any tool-call start",
                    item.tool_index
                ),
            });
        };
        if open_call_index != item.tool_index {
            return Err(Error::ToolCallStreamInvariant {
                message: format!(
                    "received arguments for tool index {} while tool index {} is open",
                    item.tool_index, open_call_index
                ),
            });
        }

        events.push(AssistantEvent::ToolCallArgumentsDelta {
            delta: item.arguments,
        });
        Ok(())
    }
}

/// Wrap one decoded-text stream into the internal unified assistant stream.
#[try_stream]
pub(crate) async fn unified_event_stream(
    decoded_stream: impl DecodedTextEventStream,
    parser: Box<dyn UnifiedParser>,
    attach_logprobs: bool,
    label_commentary: bool,
    mut y: TryYielder<AssistantEvent, Error>,
) -> Result<()> {
    pin_mut!(decoded_stream);

    let mut state = UnifiedParserState::new(parser, attach_logprobs, label_commentary);
    let mut first_content_token_ts = None;

    while let Some(event) = decoded_stream.next().await.transpose()? {
        match event {
            DecodedTextEvent::Start {
                prompt_token_ids,
                prompt_cache_usage,
                prompt_logprobs,
                ..
            } => {
                y.yield_ok(AssistantEvent::Start {
                    prompt_token_ids,
                    prompt_cache_usage,
                    prompt_logprobs,
                })
                .await;
            }
            DecodedTextEvent::PrefillProgress(_) => {}
            DecodedTextEvent::TextDelta {
                decoded,
                sampled:
                    SampledDelta {
                        timestamp,
                        token_ids,
                        logprobs,
                        ..
                    },
                finished,
            } => {
                // The blocks take copies of the rows; the per-update event
                // keeps the originals.
                let events =
                    state.process_update(decoded, logprobs.as_ref(), finished.is_some())?;
                for next in events {
                    next.record_first_content_token(timestamp, &mut first_content_token_ts);
                    y.yield_ok(next).await;
                }
                if logprobs.is_some() || !token_ids.is_empty() {
                    y.yield_ok(AssistantEvent::LogprobsDelta {
                        logprobs,
                        token_ids,
                    })
                    .await;
                }
                if let Some(finished) = finished {
                    y.yield_ok(AssistantEvent::Done {
                        usage: ChatTokenUsage {
                            engine: finished.usage,
                            reasoning_tokens: state.reasoning_tokens,
                        },
                        timestamps: finished.timestamps,
                        first_content_token_ts,
                        spec_decode_metrics: finished.spec_decode_metrics.map(Box::new),
                        finish_reason: finished.finish_reason,
                        kv_transfer_params: finished.kv_transfer_params,
                        ec_transfer_params: finished.ec_transfer_params,
                        weight_versions: finished.weight_versions,
                        routed_experts: finished.routed_experts,
                    })
                    .await;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Arc;

    use expect_test::expect;
    use futures::{StreamExt as _, stream};
    use vllm_parser::reasoning::ReasoningError;
    use vllm_parser::tool::{Tool, ToolCallDelta};
    use vllm_parser::unified::{
        Gemma4UnifiedParser, Phase, UnifiedParserError, UnifiedParserOutput,
    };
    use vllm_text::{DecodedText, DecodedTextEvent};
    use vllm_tokenizer::test_utils::TestTokenizer;
    use vllm_tokenizer::{TokenAnchor, TokenAttribution};

    use super::unified_event_stream;
    use crate::event::{AssistantBlockKind, ChatTokenUsage};
    use crate::output::AssistantEvent;

    enum ScriptedStep {
        Output(UnifiedParserOutput),
        Error {
            committed: UnifiedParserOutput,
            reset_text: String,
        },
    }

    struct ScriptedParser {
        steps: VecDeque<ScriptedStep>,
        reset_text: String,
        tool_call_id: Option<String>,
        finish_output: Option<UnifiedParserOutput>,
        finish_error_reset_text: Option<String>,
    }

    impl ScriptedParser {
        fn new(steps: impl IntoIterator<Item = ScriptedStep>) -> Self {
            Self {
                steps: steps.into_iter().collect(),
                reset_text: String::new(),
                tool_call_id: Some("call_test".to_string()),
                finish_output: None,
                finish_error_reset_text: None,
            }
        }

        fn with_finish_output(mut self, output: UnifiedParserOutput) -> Self {
            self.finish_output = Some(output);
            self
        }

        fn with_finish_error(mut self, reset_text: &str) -> Self {
            self.finish_error_reset_text = Some(reset_text.to_string());
            self
        }
    }

    impl vllm_parser::unified::UnifiedParser for ScriptedParser {
        fn parse_into(
            &mut self,
            _delta: DecodedText,
            output: &mut UnifiedParserOutput,
        ) -> vllm_parser::unified::Result<()> {
            match self.steps.pop_front().expect("unexpected parser call") {
                ScriptedStep::Output(next) => {
                    output.append(next);
                    Ok(())
                }
                ScriptedStep::Error {
                    committed,
                    reset_text,
                } => {
                    output.append(committed);
                    self.reset_text = reset_text;
                    Err(UnifiedParserError::Reasoning(
                        ReasoningError::MissingToken {
                            token: "<think>".to_string(),
                        },
                    ))
                }
            }
        }

        fn tool_call_id(&self, _tool_index: usize) -> Option<&str> {
            self.tool_call_id.as_deref()
        }

        fn finish(&mut self) -> vllm_parser::unified::Result<UnifiedParserOutput> {
            if let Some(reset_text) = self.finish_error_reset_text.take() {
                self.reset_text = reset_text;
                return Err(UnifiedParserError::Reasoning(
                    ReasoningError::MissingToken {
                        token: "</tool_call>".to_string(),
                    },
                ));
            }
            Ok(self.finish_output.take().unwrap_or_default())
        }

        fn reset(&mut self) -> DecodedText {
            DecodedText::unattributed(std::mem::take(&mut self.reset_text))
        }
    }

    fn decoded_delta(delta: &str) -> vllm_text::output::DecodedTextEvent {
        vllm_text::output::DecodedTextEvent::TextDelta {
            decoded: DecodedText::unattributed(delta),
            sampled: vllm_text::SampledDelta::default(),
            finished: None,
        }
    }

    fn finished_delta(delta: &str) -> vllm_text::output::DecodedTextEvent {
        vllm_text::output::DecodedTextEvent::TextDelta {
            decoded: DecodedText::unattributed(delta),
            sampled: vllm_text::SampledDelta::default(),
            finished: Some(Box::new(vllm_text::output::Finished {
                usage: vllm_llm::TokenUsage::default(),
                finish_reason: crate::FinishReason::Stop(None),
                kv_transfer_params: None,
                ec_transfer_params: None,
                spec_decode_metrics: None,
                weight_versions: None,
                routed_experts: None,
                aux_objects: None,
                timestamps: Default::default(),
            })),
        }
    }

    async fn collect(
        parser: ScriptedParser,
        events: Vec<vllm_text::output::DecodedTextEvent>,
    ) -> Vec<AssistantEvent> {
        let stream = stream::iter(events.into_iter().map(Ok));
        unified_event_stream(stream, Box::new(parser), false, false)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<crate::Result<Vec<_>>>()
            .unwrap()
    }

    fn text(delta: &str) -> UnifiedParserOutput {
        let mut output = UnifiedParserOutput::default();
        output.push_text(DecodedText::unattributed(delta));
        output
    }

    fn reasoning(delta: &str) -> UnifiedParserOutput {
        let mut output = UnifiedParserOutput::default();
        output.push_reasoning(DecodedText::unattributed(delta));
        output
    }

    /// One reasoning piece carrying `tokens` synthetic token attributions.
    fn attributed_reasoning(delta: &str, tokens: u32) -> UnifiedParserOutput {
        let attributions = (0..tokens)
            .map(|token_id| TokenAttribution {
                token_id,
                position: 0,
                anchor: TokenAnchor::Visible { byte_offset: 0 },
            })
            .collect();
        let mut output = UnifiedParserOutput::default();
        output.push_reasoning(DecodedText {
            text: delta.to_string(),
            attributions,
        });
        output
    }

    fn tool_call_at(tool_index: usize, name: &str, arguments: &str) -> UnifiedParserOutput {
        UnifiedParserOutput {
            events: vec![vllm_parser::unified::UnifiedParserEvent::ToolCall(
                ToolCallDelta {
                    tool_index,
                    name: Some(name.to_string()),
                    arguments: arguments.to_string(),
                },
            )],
        }
    }

    fn tool_call(name: &str, arguments: &str) -> UnifiedParserOutput {
        tool_call_at(0, name, arguments)
    }

    fn tool_call_arguments(arguments: &str) -> UnifiedParserOutput {
        UnifiedParserOutput {
            events: vec![vllm_parser::unified::UnifiedParserEvent::ToolCall(
                ToolCallDelta {
                    tool_index: 0,
                    name: None,
                    arguments: arguments.to_string(),
                },
            )],
        }
    }

    fn combined(first: UnifiedParserOutput, second: UnifiedParserOutput) -> UnifiedParserOutput {
        let mut output = first;
        output.append(second);
        output
    }

    /// Terminal usage with a default engine-level usage and the given final
    /// reasoning token count.
    fn done_usage(reasoning_tokens: usize) -> ChatTokenUsage {
        ChatTokenUsage {
            engine: vllm_llm::TokenUsage::default(),
            reasoning_tokens,
        }
    }

    fn hermes_parser() -> vllm_parser::unified::CombinedParser {
        use vllm_parser::tool::{HermesToolParser, ToolParserContext};

        let hermes = HermesToolParser::create(ToolParserContext {
            tools: &[],
            tokenizer: Arc::new(TestTokenizer::new()),
        })
        .unwrap();
        vllm_parser::unified::CombinedParser::new(None, Some(Box::new(hermes)))
    }

    /// Visible text of a message whose header names `phase`.
    fn phased_text(delta: &str, phase: Phase) -> UnifiedParserOutput {
        let mut output = UnifiedParserOutput::default();
        output.push_phased_text(DecodedText::unattributed(delta), phase);
        output
    }

    #[tokio::test]
    async fn visible_text_keeps_its_phase_only_when_the_route_labels_commentary() {
        use crate::event::ChatEvent;
        use crate::output::structured::structured_chat_event_stream;

        // Two commentary messages the parser joined, cut across updates;
        // reasoning, then a third; then the answer.
        let steps = || {
            [
                phased_text("One.", Phase::Commentary),
                phased_text("\nTw", Phase::Commentary),
                phased_text("o.", Phase::Commentary),
                combined(
                    reasoning("Think."),
                    phased_text("Three.", Phase::Commentary),
                ),
                phased_text("Done.", Phase::FinalAnswer),
            ]
            .map(ScriptedStep::Output)
        };
        let updates = || {
            vec![
                decoded_delta("a"),
                decoded_delta("b"),
                decoded_delta("c"),
                decoded_delta("d"),
                finished_delta("e"),
            ]
        };
        for (label_commentary, expected) in [
            (
                true,
                expect![[r#"
                [
                    Text {
                        text: "One.\nTwo.",
                        phase: Some(
                            Commentary,
                        ),
                    },
                    Reasoning {
                        text: "Think.",
                    },
                    Text {
                        text: "Three.",
                        phase: Some(
                            Commentary,
                        ),
                    },
                    Text {
                        text: "Done.",
                        phase: Some(
                            FinalAnswer,
                        ),
                    },
                ]
            "#]],
            ),
            (
                false,
                expect![[r#"
                [
                    Text {
                        text: "One.\nTwo.",
                        phase: None,
                    },
                    Reasoning {
                        text: "Think.",
                    },
                    Text {
                        text: "\nThree.\nDone.",
                        phase: None,
                    },
                ]
            "#]],
            ),
        ] {
            let stream = stream::iter(updates().into_iter().map(Ok));
            let parser = ScriptedParser::new(steps());
            let parsed = unified_event_stream(stream, Box::new(parser), false, label_commentary);
            let events = structured_chat_event_stream(parsed, None)
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<crate::Result<Vec<_>>>()
                .unwrap();
            let Some(ChatEvent::Done { message, .. }) = events.last() else {
                panic!("missing final message: {events:?}");
            };
            expected.assert_debug_eq(&message.content);
        }
    }

    #[tokio::test]
    async fn streamed_name_survives_a_missing_or_invalid_arguments_header() {
        use crate::event::{AssistantMessageExt as _, ChatEvent};
        use crate::output::structured::structured_chat_event_stream;

        let prefix = r#"<tool_call>{"name":"weather""#;
        for suffix in ["", r#","wrong":{}}"#] {
            for chunks in [
                vec![decoded_delta(prefix), finished_delta(suffix)],
                vec![finished_delta(&format!("{prefix}{suffix}"))],
            ] {
                let stream = stream::iter(chunks.into_iter().map(Ok));
                let parsed = unified_event_stream(stream, Box::new(hermes_parser()), false, false);
                let events = structured_chat_event_stream(parsed, None)
                    .collect::<Vec<_>>()
                    .await
                    .into_iter()
                    .collect::<crate::Result<Vec<_>>>()
                    .unwrap();
                let Some(ChatEvent::ToolCallStart { id, name, .. }) = events.first() else {
                    panic!("missing tool name: {events:?}");
                };
                assert_eq!(name, "weather");
                let Some(ChatEvent::Done {
                    message,
                    finish_reason,
                    ..
                }) = events.last()
                else {
                    panic!("missing final message: {events:?}");
                };
                assert_eq!(finish_reason, &crate::FinishReason::Stop(None));
                let mut calls = message.tool_calls();
                let call = calls.next().unwrap();
                assert_eq!(&call.id, id);
                assert_eq!(&call.name, name);
                assert!(call.arguments.is_empty());
                assert!(calls.next().is_none());
                assert_eq!(message.text(), suffix);
            }
        }
    }

    #[tokio::test]
    async fn unified_stream_parses_formatted_tool_call_without_latch() {
        let parser = hermes_parser();

        // Regression guard: a formatted call (space before the outer `}`) must not
        // trip the parse-error latch that turns it and every later call into text.
        let d1 = decoded_delta(
            r#"<tool_call>{"name":"get_weather","arguments":{"location":"Paris"} }</tool_call>"#,
        );
        let d2 = finished_delta(
            r#"<tool_call>{"name":"get_time","arguments":{"tz":"UTC"}}</tool_call>"#,
        );

        let stream = stream::iter(vec![d1, d2].into_iter().map(Ok));
        let events = unified_event_stream(stream, Box::new(parser), false, false)
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<crate::Result<Vec<_>>>()
            .unwrap();

        let names: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                AssistantEvent::ToolCallStart { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(names, ["get_weather", "get_time"]);

        let text_leaks = events
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    AssistantEvent::TextDelta {
                        kind: AssistantBlockKind::Text { .. },
                        ..
                    }
                )
            })
            .count();
        assert_eq!(
            text_leaks, 0,
            "formatted tool call leaked into text: {events:#?}"
        );
    }

    #[tokio::test]
    async fn process_tool_item_emits_two_starts_when_tool_index_changes() {
        // Consecutive ToolCall deltas in one parser output: process_tool_item
        // starts a new call when tool_index changes.
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(combined(
                tool_call_at(0, "get_weather", r#"{"location":"Shanghai"}"#),
                tool_call_at(1, "add", r#"{"x":1,"y":2}"#),
            ))]),
            vec![decoded_delta("raw")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::ToolCallStart {
                    id: "call_test".to_string(),
                    name: "get_weather".to_string(),
                },
                AssistantEvent::ToolCallArgumentsDelta {
                    delta: r#"{"location":"Shanghai"}"#.to_string(),
                },
                AssistantEvent::ToolCallStart {
                    id: "call_test".to_string(),
                    name: "add".to_string(),
                },
                AssistantEvent::ToolCallArgumentsDelta {
                    delta: r#"{"x":1,"y":2}"#.to_string(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_two_kimi_k2_calls_when_model_repeats_indices() {
        use crate::event::{AssistantMessageExt as _, ChatEvent};
        use crate::output::structured::structured_chat_event_stream;
        use vllm_parser::tool::test_utils::split_by_chars;
        use vllm_parser::tool::{KimiK2ToolParser, ToolParserContext};

        // Duplicate model suffixes (`:0`, `:0`) are not the chat tool index.
        // process_tool_item must emit two ToolCallStart events, including when
        // the payload arrives in serving-sized chunks.
        let parser = KimiK2ToolParser::create(ToolParserContext {
            tools: &[],
            tokenizer: Arc::new(TestTokenizer::new()),
        })
        .unwrap();
        let parser = vllm_parser::unified::CombinedParser::new(None, Some(Box::new(parser)));
        let input = concat!(
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>",
            r#"{"location":"Shanghai"}"#,
            "<|tool_call_end|>",
            "<|tool_call_begin|>functions.add:0<|tool_call_argument_begin|>",
            r#"{"x":1,"y":2}"#,
            "<|tool_call_end|>",
            "<|tool_calls_section_end|>",
        );
        let chunks = split_by_chars(input, 7);
        let (last, rest) = chunks.split_last().unwrap();
        let decoded: Vec<_> = rest
            .iter()
            .copied()
            .map(decoded_delta)
            .chain(std::iter::once(finished_delta(last)))
            .map(Ok)
            .collect();
        let assistant_events =
            unified_event_stream(stream::iter(decoded), Box::new(parser), false, false)
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<crate::Result<Vec<_>>>()
                .unwrap();

        let starts: Vec<_> = assistant_events
            .iter()
            .filter_map(|event| match event {
                AssistantEvent::ToolCallStart { id, name } => Some((id.as_str(), name.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(
            starts,
            [
                ("functions.get_weather:0", "get_weather"),
                ("functions.add:0", "add"),
            ]
        );

        let mut arguments = Vec::<String>::new();
        for event in &assistant_events {
            match event {
                AssistantEvent::ToolCallStart { .. } => arguments.push(String::new()),
                AssistantEvent::ToolCallArgumentsDelta { delta } => {
                    arguments
                        .last_mut()
                        .expect("arguments delta before ToolCallStart")
                        .push_str(delta);
                }
                _ => {}
            }
        }
        assert_eq!(
            arguments,
            [
                r#"{"location":"Shanghai"}"#.to_string(),
                r#"{"x":1,"y":2}"#.to_string()
            ]
        );

        let events =
            structured_chat_event_stream(stream::iter(assistant_events.into_iter().map(Ok)), None)
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<crate::Result<Vec<_>>>()
                .unwrap();

        let starts: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                ChatEvent::ToolCallStart { index, id, name } => {
                    Some((*index, id.as_str(), name.as_str()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            starts,
            [
                (0, "functions.get_weather:0", "get_weather"),
                (1, "functions.add:0", "add"),
            ]
        );

        let Some(ChatEvent::Done { message, .. }) = events.last() else {
            panic!("missing final message: {events:?}");
        };
        let calls: Vec<_> = message.tool_calls().collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "functions.get_weather:0");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, r#"{"location":"Shanghai"}"#);
        assert_eq!(calls[1].id, "functions.add:0");
        assert_eq!(calls[1].name, "add");
        assert_eq!(calls[1].arguments, r#"{"x":1,"y":2}"#);
    }

    #[tokio::test]
    async fn unified_stream_emits_reasoning_only_deltas() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(reasoning("thinking"))]),
            vec![decoded_delta("raw")],
        )
        .await;

        assert_eq!(
            events,
            vec![AssistantEvent::TextDelta {
                kind: AssistantBlockKind::Reasoning,
                delta: "thinking".to_string(),
                token_count: 0,
                logprobs: Vec::new(),
            }]
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_tool_only_deltas() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(tool_call(
                "get_weather",
                r#"{"location":"Paris"}"#,
            ))]),
            vec![decoded_delta("raw")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::ToolCallStart {
                    id: "call_test".to_string(),
                    name: "get_weather".to_string(),
                },
                AssistantEvent::ToolCallArgumentsDelta {
                    delta: r#"{"location":"Paris"}"#.to_string(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_reasoning_followed_by_tool_call() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(combined(
                reasoning("thinking"),
                tool_call("get_weather", r#"{"location":"Paris"}"#),
            ))]),
            vec![decoded_delta("raw")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "thinking".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
                AssistantEvent::ToolCallStart {
                    id: "call_test".to_string(),
                    name: "get_weather".to_string(),
                },
                AssistantEvent::ToolCallArgumentsDelta {
                    delta: r#"{"location":"Paris"}"#.to_string(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_visible_text_followed_by_tool_call() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(combined(
                text("visible "),
                tool_call("get_weather", r#"{"location":"Paris"}"#),
            ))]),
            vec![decoded_delta("raw")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: "visible ".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
                AssistantEvent::ToolCallStart {
                    id: "call_test".to_string(),
                    name: "get_weather".to_string(),
                },
                AssistantEvent::ToolCallArgumentsDelta {
                    delta: r#"{"location":"Paris"}"#.to_string(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_tool_arguments_before_trailing_text() {
        let events = collect(
            ScriptedParser::new([
                ScriptedStep::Output(tool_call("get_weather", "")),
                ScriptedStep::Output(combined(
                    tool_call_arguments(r#"{"location":"Paris"}"#),
                    text(" done"),
                )),
            ]),
            vec![decoded_delta("start"), decoded_delta("finish")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::ToolCallStart {
                    id: "call_test".to_string(),
                    name: "get_weather".to_string(),
                },
                AssistantEvent::ToolCallArgumentsDelta {
                    delta: r#"{"location":"Paris"}"#.to_string(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: " done".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_fallback_keeps_committed_output_and_disables_later_parsing() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Error {
                committed: text("committed"),
                reset_text: "buffered".to_string(),
            }]),
            vec![decoded_delta("bad"), decoded_delta("later")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: "committed".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: "buffered".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: "later".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_finish_error_recovers_buffered_text() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(UnifiedParserOutput::default())])
                .with_finish_error("buffered"),
            vec![finished_delta("")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: "buffered".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
                AssistantEvent::Done {
                    usage: done_usage(0),
                    timestamps: Default::default(),
                    first_content_token_ts: None,
                    spec_decode_metrics: None,
                    finish_reason: crate::FinishReason::Stop(None),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_counts_reasoning_tokens_across_deltas() {
        let mut deltas = vec![decoded_delta("a"), finished_delta("b")];
        for (event, timestamp) in deltas.iter_mut().zip([1.0, 2.5]) {
            if let DecodedTextEvent::TextDelta { sampled, .. } = event {
                sampled.timestamp = timestamp;
            }
        }
        let events = collect(
            ScriptedParser::new([
                ScriptedStep::Output(attributed_reasoning("think", 2)),
                ScriptedStep::Output(combined(text("visible"), attributed_reasoning("more", 3))),
            ]),
            deltas,
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "think".to_string(),
                    token_count: 2,
                    logprobs: Vec::new(),
                },
                // Scripted text carries no attributions, so it counts 0.
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: "visible".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "more".to_string(),
                    token_count: 3,
                    logprobs: Vec::new(),
                },
                AssistantEvent::Done {
                    usage: done_usage(5),
                    timestamps: Default::default(),
                    first_content_token_ts: Some(2.5),
                    spec_decode_metrics: None,
                    finish_reason: crate::FinishReason::Stop(None),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_counts_reasoning_emitted_at_finish() {
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(text("visible"))])
                .with_finish_output(attributed_reasoning("tail", 2)),
            vec![finished_delta("raw")],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: "visible".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "tail".to_string(),
                    token_count: 2,
                    logprobs: Vec::new(),
                },
                AssistantEvent::Done {
                    usage: done_usage(2),
                    timestamps: Default::default(),
                    first_content_token_ts: None,
                    spec_decode_metrics: None,
                    finish_reason: crate::FinishReason::Stop(None),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_emits_finish_output_before_the_last_logprobs_delta() {
        let mut last = finished_delta("raw");
        let vllm_text::output::DecodedTextEvent::TextDelta { sampled, .. } = &mut last else {
            unreachable!()
        };
        sampled.token_ids = vec![7];
        let events = collect(
            ScriptedParser::new([ScriptedStep::Output(text("visible"))])
                .with_finish_output(text("tail")),
            vec![last],
        )
        .await;

        // The released tail belongs to the last update, so its token IDs follow it.
        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: "visible".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: "tail".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
                AssistantEvent::LogprobsDelta {
                    logprobs: None,
                    token_ids: vec![7],
                },
                AssistantEvent::Done {
                    usage: done_usage(0),
                    timestamps: Default::default(),
                    first_content_token_ts: None,
                    spec_decode_metrics: None,
                    finish_reason: crate::FinishReason::Stop(None),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                },
            ]
        );
    }

    #[tokio::test]
    async fn unified_stream_fallback_keeps_emitted_reasoning_count() {
        let events = collect(
            ScriptedParser::new([
                ScriptedStep::Output(attributed_reasoning("think", 2)),
                ScriptedStep::Error {
                    committed: attributed_reasoning("more", 3),
                    reset_text: "buffered".to_string(),
                },
            ]),
            vec![
                decoded_delta("a"),
                decoded_delta("bad"),
                finished_delta("later"),
            ],
        )
        .await;

        assert_eq!(
            events,
            vec![
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "think".to_string(),
                    token_count: 2,
                    logprobs: Vec::new(),
                },
                // Committed reasoning still counts before the failure fallback.
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Reasoning,
                    delta: "more".to_string(),
                    token_count: 3,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: "buffered".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
                AssistantEvent::TextDelta {
                    kind: AssistantBlockKind::Text { phase: None },
                    delta: "later".to_string(),
                    token_count: 0,
                    logprobs: Vec::new(),
                },
                AssistantEvent::Done {
                    usage: done_usage(5),
                    timestamps: Default::default(),
                    first_content_token_ts: None,
                    spec_decode_metrics: None,
                    finish_reason: crate::FinishReason::Stop(None),
                    kv_transfer_params: None,
                    ec_transfer_params: None,
                    weight_versions: None,
                    routed_experts: None,
                },
            ]
        );
    }

    /// The output stopped inside a tool call (`max_tokens`, a stop string): the
    /// unfinished markup is dropped and earlier text, if any, is kept.
    #[tokio::test]
    async fn unified_stream_drops_incomplete_gemma4_tool_call_at_eos() {
        let tools = vec![Tool {
            name: "write_file".to_string(),
            description: None,
            parameters: serde_json::json!({ "type": "object" }),
            strict: None,
            defer_loading: None,
        }];
        for prefix in ["", "Writing it. "] {
            let tokenizer = TestTokenizer::new()
                .with_special_token("<|channel>", 256)
                .with_special_token("<channel|>", 257);
            let parser = Gemma4UnifiedParser::new(&tools, Arc::new(tokenizer)).unwrap();
            let events = vec![
                decoded_delta(prefix),
                decoded_delta("<|tool_call>"),
                decoded_delta("call:write_file{"),
                decoded_delta("content:<|\"|>hello "),
                finished_delta("world<|\"|>"),
            ];
            let stream = stream::iter(events.into_iter().map(Ok));
            let events = unified_event_stream(stream, Box::new(parser), false, false)
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<crate::Result<Vec<_>>>()
                .unwrap();

            let text = (!prefix.is_empty()).then(|| AssistantEvent::TextDelta {
                kind: AssistantBlockKind::Text { phase: None },
                delta: prefix.to_string(),
                token_count: 0,
                logprobs: Vec::new(),
            });
            let done = AssistantEvent::Done {
                usage: done_usage(0),
                timestamps: Default::default(),
                first_content_token_ts: None,
                spec_decode_metrics: None,
                finish_reason: crate::FinishReason::Stop(None),
                kv_transfer_params: None,
                ec_transfer_params: None,
                weight_versions: None,
                routed_experts: None,
            };
            assert_eq!(
                events,
                text.into_iter().chain([done]).collect::<Vec<_>>(),
                "{prefix:?}"
            );
        }
    }

    /// The same through a tool parser: an opener cut short drops whether the
    /// output arrives in pieces or in one delta, and only the preceding text
    /// remains.
    #[tokio::test]
    async fn unified_stream_drops_incomplete_tool_parser_call_at_eos() {
        use vllm_parser::tool::{Qwen3CoderToolParser, ToolParserContext};

        let chunks = ["Checking the weather. ", "<tool_call>", "\n", "<function"];
        let whole = chunks.concat();
        for deltas in [chunks.to_vec(), vec![whole.as_str()]] {
            let qwen = Qwen3CoderToolParser::create(ToolParserContext {
                tools: &[],
                tokenizer: Arc::new(TestTokenizer::new()),
            })
            .unwrap();
            let parser = vllm_parser::unified::CombinedParser::new(None, Some(Box::new(qwen)));
            let (last, rest) = deltas.split_last().unwrap();
            let events: Vec<_> = rest
                .iter()
                .map(|delta| Ok(decoded_delta(delta)))
                .chain([Ok(finished_delta(last))])
                .collect();
            let events = unified_event_stream(stream::iter(events), Box::new(parser), false, false)
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .collect::<crate::Result<Vec<_>>>()
                .unwrap();

            let text: String = events
                .iter()
                .filter_map(|event| match event {
                    AssistantEvent::TextDelta { delta, .. } => Some(delta.as_str()),
                    AssistantEvent::ToolCallStart { .. }
                    | AssistantEvent::ToolCallArgumentsDelta { .. } => {
                        panic!("unexpected tool call event: {event:?}")
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(text, "Checking the weather. ", "deltas: {deltas:?}");
        }
    }

    mod block_logprobs;
}
