// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Rows reach the deltas that hold their tokens' first bytes, through the
//! real text layer and parsers.

use std::sync::Arc;

use futures::{TryStreamExt as _, stream};
use vllm_llm::{FinishReason, GenerateOutput, Logprobs, PositionLogprobs, TokenLogprob};
use vllm_parser::reasoning::{Qwen3ReasoningParser, ReasoningParserContext};
use vllm_parser::tool::test_utils::test_tools;
use vllm_parser::tool::{Qwen3JsonToolParser, ToolParserContext};
use vllm_parser::unified::{
    CombinedParser, HarmonyUnifiedParser, KimiK3UnifiedParser, UnifiedParser, UnifiedParserOutput,
};
use vllm_text::DecodedLogprobs;
use vllm_text::output::{DecodedText, TextDecodeOptions, decoded_text_event_stream};
use vllm_tokenizer::DynTokenizer;
use vllm_tokenizer::test_utils::TestTokenizer;

use super::unified_event_stream;
use crate::event::{AssistantBlockKind, ChatEvent};
use crate::output::structured::structured_chat_event_stream;

const THINK_ID: u32 = 300;
const THINK_END_ID: u32 = 301;
const YES_ID: u32 = 302;
const EOS_ID: u32 = 303;
const HELLO_ID: u32 = 304;

fn tokenizer() -> DynTokenizer {
    Arc::new(
        TestTokenizer::new()
            .with_regular_token("<think>", THINK_ID)
            .with_regular_token("</think>", THINK_END_ID)
            .with_regular_token("Yes", YES_ID)
            .with_regular_token(" Hello", HELLO_ID)
            .with_special_token("<eos>", EOS_ID),
    )
}

fn encode(text: &str) -> Vec<u32> {
    tokenizer().encode(text, false).unwrap()
}

/// The Qwen3 reasoning and JSON tool parsers, inside the prompt's `<think>`.
fn qwen3_parser(tokenizer: &DynTokenizer) -> Box<dyn UnifiedParser> {
    let reasoning = Qwen3ReasoningParser::create(ReasoningParserContext {
        tokenizer: tokenizer.clone(),
    })
    .unwrap();
    let tool = Qwen3JsonToolParser::create(ToolParserContext {
        tools: &test_tools(),
        tokenizer: tokenizer.clone(),
    })
    .unwrap();
    let mut parser = CombinedParser::new(Some(reasoning), Some(tool));
    parser.initialize(&[THINK_ID]).unwrap();
    Box::new(parser)
}

/// How one request is run.
#[derive(Clone)]
struct Run {
    /// Tokens per engine update.
    updates: Vec<usize>,
    /// Release text only at the end, as a non-streaming request does.
    buffered: bool,
    attach: bool,
    stop_strings: Option<Vec<String>>,
}

impl Run {
    fn all_at_once(len: usize) -> Self {
        Self {
            updates: vec![len],
            buffered: false,
            attach: true,
            stop_strings: None,
        }
    }
}

/// What the chat events report: per kind, the deltas' text and the positions
/// of the rows each carries, and the per-update rows.
#[derive(Debug, Default, PartialEq)]
struct Reported {
    reasoning: Vec<(String, Vec<usize>)>,
    answer: Vec<(String, Vec<usize>)>,
    tool_arguments: String,
    update_rows: Vec<Option<DecodedLogprobs>>,
}

impl Reported {
    fn answer_text(&self) -> String {
        self.answer.iter().map(|(text, _)| text.as_str()).collect()
    }

    fn answer_rows(&self) -> Vec<usize> {
        self.answer.iter().flat_map(|(_, rows)| rows.iter().copied()).collect()
    }

    fn reasoning_rows(&self) -> Vec<usize> {
        self.reasoning.iter().flat_map(|(_, rows)| rows.iter().copied()).collect()
    }
}

/// Run `token_ids` through the text layer, `parser` and block assembly.
/// Position `i` samples logprob `-i`, so a row names its position.
async fn report(
    tokenizer: DynTokenizer,
    token_ids: &[u32],
    run: Run,
    parser: impl FnOnce(&DynTokenizer) -> Box<dyn UnifiedParser>,
) -> Reported {
    assert_eq!(run.updates.iter().sum::<usize>(), token_ids.len());
    let mut outputs = Vec::new();
    let mut start = 0;
    for (index, &len) in run.updates.iter().enumerate() {
        let tokens = token_ids[start..start + len].to_vec();
        let last = index + 1 == run.updates.len();
        let mut output = GenerateOutput::for_test(
            (index == 0).then(|| Arc::from([THINK_ID])),
            tokens.clone(),
            last.then_some(FinishReason::Stop(None)),
        );
        output.logprobs = Some(Logprobs {
            positions: (start..start + len)
                .zip(tokens)
                .map(|(position, token_id)| PositionLogprobs {
                    entries: vec![TokenLogprob {
                        token_id,
                        logprob: -(position as f32),
                        rank: 1,
                    }],
                })
                .collect(),
        });
        outputs.push(Ok(output));
        start += len;
    }
    let decoded = decoded_text_event_stream(
        "test".to_string(),
        tokenizer.clone(),
        stream::iter(outputs),
        // Parsers that match marker tokens see their text, as chat requests
        // them; the terminal stop token is suppressed either way.
        TextDecodeOptions {
            skip_special_tokens: Some(false),
            stop_strings: run.stop_strings,
            ..Default::default()
        },
        !run.buffered,
    )
    .map_err(crate::Error::from);
    let parsed = unified_event_stream(decoded, parser(&tokenizer), run.attach, false);
    let events: Vec<ChatEvent> =
        structured_chat_event_stream(parsed, None).try_collect().await.unwrap();

    let mut reported = Reported::default();
    for event in events {
        match event {
            ChatEvent::BlockDelta {
                kind,
                delta,
                logprobs,
                ..
            } => {
                let deltas = match kind {
                    AssistantBlockKind::Reasoning => &mut reported.reasoning,
                    AssistantBlockKind::Text { .. } => &mut reported.answer,
                    AssistantBlockKind::ToolCall => unreachable!(),
                };
                let rows = logprobs.iter().map(|row| -row.entries[0].logprob as usize).collect();
                deltas.push((delta, rows));
            }
            ChatEvent::ToolCallArgumentsDelta { delta, .. } => {
                reported.tool_arguments.push_str(&delta);
            }
            ChatEvent::LogprobsDelta { logprobs, .. } => reported.update_rows.push(logprobs),
            _ => {}
        }
    }
    reported
}

/// Report `token_ids` with the Qwen3 parsers in every chunking, checking that
/// the rows of each kind do not depend on it, and return the all-at-once run.
async fn report_qwen3(token_ids: &[u32], splits: &[usize]) -> Reported {
    let len = token_ids.len();
    let mut straddling = Vec::new();
    let mut start = 0;
    for &end in splits.iter().chain([&len]) {
        straddling.push(end - start);
        start = end;
    }
    let all = report(tokenizer(), token_ids, Run::all_at_once(len), qwen3_parser).await;
    for run in [
        Run {
            updates: vec![1; len],
            ..Run::all_at_once(len)
        },
        Run {
            updates: straddling,
            ..Run::all_at_once(len)
        },
        Run {
            buffered: true,
            ..Run::all_at_once(len)
        },
    ] {
        let other = report(tokenizer(), token_ids, run.clone(), qwen3_parser).await;
        let updates = &run.updates;
        assert_eq!(other.answer_text(), all.answer_text(), "{updates:?}");
        assert_eq!(other.answer_rows(), all.answer_rows(), "{updates:?}");
        assert_eq!(other.reasoning_rows(), all.reasoning_rows(), "{updates:?}");
    }
    all
}

/// The two `Yes` tokens share an ID but are different predictions: each kind
/// reports the occurrence it shows. The per-update rows stay complete and the
/// text stays the same with the flag off, where no delta carries rows.
#[tokio::test]
async fn rows_follow_the_occurrence_each_kind_shows() {
    let token_ids = [YES_ID, THINK_END_ID, YES_ID, b'.' as u32, EOS_ID];

    let reported = report_qwen3(&token_ids, &[2]).await;

    assert_eq!(reported.reasoning, [("Yes".to_string(), vec![0])]);
    assert_eq!(reported.answer, [("Yes.".to_string(), vec![2, 3])]);
    let off = report(
        tokenizer(),
        &token_ids,
        Run {
            attach: false,
            ..Run::all_at_once(token_ids.len())
        },
        qwen3_parser,
    )
    .await;
    assert_eq!(off.update_rows, reported.update_rows);
    assert_eq!(off.update_rows[0].as_ref().unwrap().positions.len(), 5);
    assert_eq!(off.answer, [("Yes.".to_string(), vec![])]);
    assert_eq!(off.reasoning, [("Yes".to_string(), vec![])]);
}

/// A character decoded jointly from several tokens shows with the last of
/// them. Its delta reports the rows of all of them, also those sampled in
/// earlier updates, and the same character in reasoning keeps its own.
#[tokio::test]
async fn a_jointly_decoded_character_reports_the_rows_of_all_its_tokens() {
    // `你` is three byte tokens: 0 to 2 in reasoning, 4 to 6 in the answer.
    let mut token_ids = encode("你");
    token_ids.push(THINK_END_ID);
    token_ids.extend(encode("你"));
    token_ids.push(EOS_ID);

    // The straddling updates split both characters.
    let reported = report_qwen3(&token_ids, &[1, 5]).await;

    assert_eq!(reported.reasoning, [("你".to_string(), vec![0, 1, 2])]);
    assert_eq!(reported.answer, [("你".to_string(), vec![4, 5, 6])]);
}

/// A newline the tool parser holds as a possible call opener keeps its row
/// when ordinary text or the end of the output releases it, and loses it with
/// the framing when a call follows; text on both sides of the call keeps its
/// rows.
#[tokio::test]
async fn a_held_marker_prefix_keeps_its_row_until_resolved() {
    for (answer, expected) in [("A\nB", vec![1, 2, 3]), ("A\n", vec![1, 2])] {
        let mut token_ids = vec![THINK_END_ID];
        token_ids.extend(encode(answer));
        token_ids.push(EOS_ID);
        let reported = report_qwen3(&token_ids, &[2]).await;
        assert_eq!(reported.answer_text(), answer);
        assert_eq!(reported.answer_rows(), expected, "{answer:?}");
    }

    let call = r#"{"name": "get_weather", "arguments": {}}"#;
    let mut token_ids = vec![THINK_END_ID];
    token_ids.extend(encode(&format!("A\n<tool_call>\n{call}\n</tool_call>\nC")));
    token_ids.push(EOS_ID);
    let reported = report_qwen3(&token_ids, &[3]).await;
    assert_eq!(reported.tool_arguments, "{}");
    let c = token_ids.len() - 2;
    assert_eq!(reported.answer_text(), "A\nC");
    assert_eq!(reported.answer_rows(), [1, c - 1, c]);
}

/// After a malformed call, the text the parser had not committed comes back
/// with the rows of its tokens, each reported once.
#[tokio::test]
async fn recovered_text_keeps_its_rows() {
    let mut token_ids = vec![b'r' as u32, THINK_END_ID];
    token_ids.extend(encode("A\n<tool_call>\n{bad} z"));
    token_ids.push(EOS_ID);

    let reported = report_qwen3(&token_ids, &[3]).await;

    assert_eq!(reported.reasoning_rows(), [0]);
    assert_eq!(reported.answer_text(), "A{bad} z");
    let shown: String = reported
        .answer_rows()
        .iter()
        .map(|&position| tokenizer().decode(&[token_ids[position]], false).unwrap())
        .collect();
    assert_eq!(shown, reported.answer_text());
}

/// A parser that drops the first `drop` bytes of the output and passes the
/// rest through as text, as the HF parser strips whitespace before an answer.
struct DropPrefix {
    drop: usize,
}

impl UnifiedParser for DropPrefix {
    fn parse_into(
        &mut self,
        mut delta: DecodedText,
        output: &mut UnifiedParserOutput,
    ) -> vllm_parser::unified::Result<()> {
        let dropped = self.drop.min(delta.text.len());
        delta.discard_prefix(dropped);
        self.drop -= dropped;
        output.push_text(delta);
        Ok(())
    }

    fn finish(&mut self) -> vllm_parser::unified::Result<UnifiedParserOutput> {
        Ok(UnifiedParserOutput::default())
    }

    fn reset(&mut self) -> DecodedText {
        DecodedText::default()
    }
}

/// A token split at the answer boundary reports its row with its first byte:
/// on the first fragment when both are kept, and nowhere once the first byte
/// is dropped, whether the stop-string holdback or the parser split it.
#[tokio::test]
async fn a_split_token_reports_its_row_with_its_first_byte() {
    let token_ids = [HELLO_ID, b'!' as u32, EOS_ID];
    for (drop, expected) in [
        // Keep both fragments.
        (0, vec![0, 1]),
        // Drop the leading space, the token's first byte.
        (1, vec![1]),
        // Drop the whole token.
        (" Hello".len(), vec![1]),
    ] {
        let mut reports = Vec::new();
        // Without a stop string the token is released whole. With these, `lo` is
        // held back until `!` rules out `lox`, and `!` is held back in turn, so
        // the token reaches the parser in two fragments.
        for stop_strings in [None, Some(vec!["lox".to_string(), "!x".to_string()])] {
            let run = Run {
                updates: vec![1, 1, 1],
                stop_strings,
                ..Run::all_at_once(token_ids.len())
            };
            reports.push(
                report(tokenizer(), &token_ids, run, |_| {
                    Box::new(DropPrefix { drop })
                })
                .await,
            );
        }
        let [whole, split] = &reports[..] else {
            unreachable!()
        };
        assert_eq!(whole.answer_rows(), expected, "drop {drop}");
        assert_eq!(split.answer_rows(), expected, "drop {drop}");
        assert_eq!(split.answer_text(), whole.answer_text());
        if drop == 0 {
            // The first fragment carries the row; the next one carries none.
            assert_eq!(split.answer[0], (" Hel".to_string(), vec![0]));
            assert_eq!(split.answer[1], ("lo".to_string(), vec![]));
        }
    }
}

/// Kimi K3 replays a skipped response channel's reasoning as content. The
/// replay carries no rows: its tokens were reported with the reasoning.
#[tokio::test]
async fn replayed_kimi_k3_text_carries_no_rows() {
    let tokenizer: DynTokenizer = Arc::new(
        TestTokenizer::new()
            .with_special_token("<|open|>", 256)
            .with_special_token("<|close|>", 257)
            .with_special_token("<|sep|>", 258)
            .with_special_token("<|end_of_msg|>", 259)
            .with_special_token("<eos>", EOS_ID),
    );
    let prompt = tokenizer
        .encode(
            "<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>",
            false,
        )
        .unwrap();
    let mut token_ids = tokenizer.encode("Hi.<|close|>response<|sep|>", false).unwrap();
    token_ids.push(EOS_ID);
    let parser = |tokenizer: &DynTokenizer| {
        let mut parser = KimiK3UnifiedParser::new(&[], tokenizer.clone()).unwrap();
        parser.initialize(&prompt).unwrap();
        Box::new(parser) as Box<dyn UnifiedParser>
    };

    let reported = report(
        tokenizer.clone(),
        &token_ids,
        Run::all_at_once(token_ids.len()),
        parser,
    )
    .await;

    assert_eq!(reported.reasoning, [("Hi.".to_string(), vec![0, 1, 2])]);
    assert_eq!(reported.answer, [("Hi.".to_string(), vec![])]);
}

/// Harmony joins the messages of a channel with a newline no token spelled.
/// The newline carries no row, and the text on each side keeps the rows of
/// its own tokens across the framing dropped between them.
#[tokio::test]
async fn an_inserted_separator_carries_no_row() {
    let tokenizer: DynTokenizer = Arc::new(
        TestTokenizer::new()
            .with_special_token("<|return|>", 256)
            .with_special_token("<|channel|>", 257)
            .with_special_token("<|start|>", 258)
            .with_special_token("<|end|>", 259)
            .with_special_token("<|message|>", 260)
            .with_special_token("<|call|>", 261)
            .with_special_token("<eos>", EOS_ID),
    );
    let mut token_ids = tokenizer
        .encode(
            "<|channel|>analysis<|message|>R<|end|>\
             <|start|>assistant<|channel|>final<|message|>A<|end|>\
             <|start|>assistant<|channel|>final<|message|>B<|return|>",
            false,
        )
        .unwrap();
    token_ids.push(EOS_ID);
    // The headers are lowercase, so each capital is a single position.
    let position = |byte: u8| token_ids.iter().position(|&id| id == u32::from(byte)).unwrap();
    let parser = |tokenizer: &DynTokenizer| {
        let mut parser = HarmonyUnifiedParser::new(&[], tokenizer.clone()).unwrap();
        parser.initialize(&[]).unwrap();
        Box::new(parser) as Box<dyn UnifiedParser>
    };

    let len = token_ids.len();
    for updates in [vec![len], vec![1; len]] {
        let run = Run {
            updates,
            ..Run::all_at_once(len)
        };
        let reported = report(tokenizer.clone(), &token_ids, run.clone(), parser).await;
        let updates = &run.updates;
        assert_eq!(reported.reasoning_rows(), [position(b'R')], "{updates:?}");
        assert_eq!(reported.answer_text(), "A\nB", "{updates:?}");
        assert_eq!(
            reported.answer_rows(),
            [position(b'A'), position(b'B')],
            "{updates:?}"
        );
    }
}

/// Queued rows after each one-token update of `text` through the decoder
/// and the Qwen3 parsers.
fn queued_rows_per_update(text: &str) -> Vec<usize> {
    let tokenizer = tokenizer();
    let mut decoder = tokenizer.clone().create_decode_stream(&[THINK_ID], false);
    let mut state = super::super::UnifiedParserState::new(qwen3_parser(&tokenizer), true, false);
    let mut queued = Vec::new();
    for (position, token_id) in encode(text).into_iter().enumerate() {
        decoder.push_token(token_id).unwrap();
        let mut decoded = DecodedText::default();
        while let Some(chunk) = decoder.next_chunk() {
            decoded.append(chunk);
        }
        let logprobs = DecodedLogprobs {
            positions: vec![vllm_text::DecodedPositionLogprobs {
                entries: vec![vllm_text::DecodedTokenLogprob::from_text(
                    token_id,
                    "",
                    -(position as f32),
                    1,
                )],
            }],
        };
        state.process_update(decoded, Some(&logprobs), false).unwrap();
        queued.push(state.pending_logprobs.as_ref().unwrap().len());
    }
    queued
}

/// A long reasoning trace releases its rows as its text is emitted. A tool
/// call's rows wait for text to resume, since argument deltas take none.
#[test]
fn queued_rows_stay_bounded_by_the_text_still_to_come() {
    let reasoning = "r".repeat(2000);
    let arguments = format!(r#"{{"city": "{}"}}"#, "x".repeat(2000));
    let call = format!(
        "<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {arguments}}}\n</tool_call>"
    );
    let text = format!("{reasoning}</think>A\n{call}\nB.");
    let queued = queued_rows_per_update(&text);

    // Token counts of the leading parts of `text`.
    let reasoning_end = encode(&reasoning).len();
    let call_start = encode(&format!("{reasoning}</think>A\n")).len();
    let call_end = encode(&format!("{reasoning}</think>A\n{call}")).len();
    let max = |range: std::ops::Range<usize>| queued[range].iter().copied().max().unwrap();
    // Only the reasoning closer the parser may be holding is queued.
    assert!(
        max(0..reasoning_end) <= "</think>".len(),
        "{}",
        max(0..reasoning_end)
    );
    // The call's rows wait until the answer resumes.
    assert!(max(call_start..call_end) >= call.len() - 1);
    assert!(*queued.last().unwrap() <= 2, "{queued:?}");
}
