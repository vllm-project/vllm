// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use asynk_strim_attr::{TryYielder, try_stream};
use futures::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use tracing::{Level, debug, trace};
use vllm_engine_core_client::AbortCause;
use vllm_engine_core_client::protocol::output::{AuxObject, RequestSpecDecodeMetrics, StopReason};
use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_llm::{
    AuxOutputRows, FinishReason, GenerateOutput, PromptCacheUsage, RequestTimestamps, TokenUsage,
    WeightVersionSpan, WeightVersions,
};
use vllm_tokenizer::{DecodedText, DynTokenizer, IncrementalDecoder};

use super::logprobs::{
    DecodedLogprobs, DecodedPromptLogprobs, decode_position_logprobs, decode_prompt_logprobs,
};
use crate::error::Error;

/// Request-neutral options for incremental text decoding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextDecodeOptions {
    /// `None` takes the model's generation-config default when the request is
    /// lowered, and `true` without one.
    pub skip_special_tokens: Option<bool>,
    pub include_stop_str_in_output: bool,
    pub stop_strings: Option<Vec<String>>,
    /// Minimum number of tokens to generate before stop-string checking kicks
    /// in. Stop strings found within the first `min_tokens` tokens are
    /// ignored.
    pub min_tokens: u32,
    /// Whether to detokenize the output. When false, the output is never
    /// decoded: text and logprob token strings stay empty.
    /// [`TextDecodeOptions::validate`] rejects stop strings in that case.
    pub detokenize: bool,
}

impl Default for TextDecodeOptions {
    fn default() -> Self {
        Self {
            skip_special_tokens: None,
            include_stop_str_in_output: false,
            stop_strings: None,
            min_tokens: 0,
            detokenize: true,
        }
    }
}

/// Token-level reasoning scope used to keep stop strings out of reasoning.
///
/// Built by the chat parser after prompt initialization; when present, client
/// stop strings are only matched in visible content after the reasoning end
/// token has been generated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StopStringScope {
    pub reasoning_start_token_id: u32,
    pub reasoning_end_token_id: u32,
    pub starts_in_reasoning: bool,
}

struct StopStringGate {
    scope: StopStringScope,
    in_reasoning: bool,
    content_start: Option<usize>,
}

impl StopStringGate {
    fn new(scope: StopStringScope) -> Self {
        Self {
            scope,
            in_reasoning: scope.starts_in_reasoning,
            content_start: (!scope.starts_in_reasoning).then_some(0),
        }
    }

    /// Update the reasoning state for one generated token and return whether
    /// stop strings may match on this token's newly decoded text.
    fn observe_token(&mut self, token_id: u32, output_len: usize) -> bool {
        if self.in_reasoning {
            if token_id == self.scope.reasoning_end_token_id {
                self.in_reasoning = false;
                // The end marker is not content; content begins after it.
                self.content_start = Some(output_len);
            }
            return false;
        }

        if token_id == self.scope.reasoning_start_token_id {
            self.in_reasoning = true;
            self.content_start = None;
            return false;
        }

        true
    }

    fn min_match_start(&self) -> usize {
        self.content_start.unwrap_or(usize::MAX)
    }
}

const MAX_STOP_STRINGS_ENV: &str = "VLLM_MAX_STOP_STRINGS";
const DEFAULT_MAX_STOP_STRINGS: usize = 4;

fn max_stop_strings() -> usize {
    std::env::var(MAX_STOP_STRINGS_ENV)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_MAX_STOP_STRINGS)
}

impl TextDecodeOptions {
    /// Validate stop-string and detokenize invariants.
    pub fn validate(&self, request_id: &str) -> crate::Result<()> {
        if let Some(stops) = self.stop_strings.as_ref() {
            if stops.iter().any(String::is_empty) {
                return Err(Error::EmptyStopString {
                    request_id: request_id.to_owned(),
                });
            }
            let max = max_stop_strings();
            if stops.len() > max {
                return Err(Error::TooManyStopStrings {
                    count: stops.len(),
                    max,
                });
            }
            if !self.detokenize && !stops.is_empty() {
                return Err(Error::StopStringsRequireDetokenize {
                    request_id: request_id.to_owned(),
                });
            }
        }
        Ok(())
    }

    /// If we are excluding stop strings from output, we need to buffer
    /// the output so that we don't return the beginning of a stop string
    /// when streaming the outputs.
    fn min_bytes_to_buffer(&self) -> usize {
        match self.include_stop_str_in_output {
            true => 0,
            false => self
                .stop_strings
                .as_ref()
                .and_then(|stops| stops.iter().map(|ss| ss.len()).max())
                .unwrap_or(1)
                .saturating_sub(1),
        }
    }
}

/// Terminal metadata carried on the final [`DecodedTextEvent`].
#[derive(Debug, Clone, PartialEq)]
pub struct Finished {
    pub usage: TokenUsage,
    pub finish_reason: FinishReason,
    /// Connector-specific KV transfer parameters for disaggregated serving.
    /// Kept boxed as received from `vllm-llm`, so the chat events built from
    /// this stay small without boxing again.
    pub kv_transfer_params: Option<Box<serde_json::Value>>,
    /// Connector-specific encoder cache transfer parameters for disaggregated
    /// serving.
    pub ec_transfer_params: Option<Box<serde_json::Value>>,
    /// Per-request speculative-decoding statistics emitted by the engine.
    pub spec_decode_metrics: Option<RequestSpecDecodeMetrics>,
    /// Weight-version spans over all generated token positions.
    pub weight_versions: Option<Vec<WeightVersionSpan>>,
    /// Routed-expert rows for the whole request, without the rows of tokens
    /// cut off by a stop string. Boxed like `kv_transfer_params`.
    pub routed_experts: Option<Box<WireNdArray>>,
    /// Listing of the request's auxiliary outputs in the object store, when
    /// the engine writes them there. Absent when a stop string finished the
    /// request before its terminal engine output.
    pub aux_objects: Option<Vec<AuxObject>>,
    pub timestamps: RequestTimestamps,
}

/// Sample metadata emitted by one engine output update.
///
/// Token IDs, logprobs and sampling-mask rows share the engine-update clock and
/// align by generated token position. They may arrive before the corresponding
/// decoded text is visible or alongside decoded text attributed to earlier
/// updates.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SampledDelta {
    /// Engine output-batch timestamp, on the same clock as `RequestTimestamps`.
    pub timestamp: f64,
    /// Token IDs produced by this engine update, after stop-string truncation.
    pub token_ids: Vec<u32>,
    /// Per-position logprobs aligned with `token_ids`, when requested.
    pub logprobs: Option<DecodedLogprobs>,
    /// Sampling support sets aligned with `token_ids`, when requested.
    pub sampling_mask: Option<SamplingMask>,
}

/// Internal decoded-text event emitted before higher-level assistant
/// adaptation.
#[derive(Debug, Clone, PartialEq)]
pub enum DecodedTextEvent {
    /// The request has reached the point where prompt-scoped decoding metadata
    /// is ready.
    Start {
        /// The actual prompt token IDs for this request.
        prompt_token_ids: Arc<[u32]>,
        /// Cache accounting from the first engine output.
        prompt_cache_usage: PromptCacheUsage,
        /// Once-only prompt logprobs metadata, when requested.
        ///
        /// The first prompt token is carried separately because it has no left
        /// context to score against; `scored_positions` covers the
        /// remaining prompt positions.
        prompt_logprobs: Option<DecodedPromptLogprobs>,
        /// Log probabilities of the request's `prompt_logprob_token_ids`, when
        /// requested.
        prompt_token_id_logprobs: Option<WireNdArray>,
    },
    PrefillProgress(u64),
    /// Decoded text and sampled metadata observed during one output update.
    ///
    /// `decoded` follows the decoder clock. It may be empty while tokens remain
    /// undecodable, and may later contain token attributions from earlier
    /// engine updates. Tokens suppressed before decoding are absent.
    ///
    /// `sampled` follows the engine-update clock. Its token IDs and logprobs
    /// align with each other. `decoded.attributions` has an independent decoder
    /// clock and positional sequence.
    ///
    /// Upper-level may further parse `decoded.text` as reasoning or tool calls.
    ///
    /// When `finished` is `Some`, this is the terminal event for the request.
    TextDelta {
        decoded: DecodedText,
        sampled: SampledDelta,
        /// Heap-backed because terminal metadata is large and appears once per
        /// request, while every streaming event carries this enum variant.
        finished: Option<Box<Finished>>,
    },
}

/// Decoder for requests with detokenization disabled. Like Python's base
/// `IncrementalDetokenizer`, it never calls the tokenizer.
pub(super) struct TokenOnlyDecoder;

impl IncrementalDecoder for TokenOnlyDecoder {
    fn push_token(&mut self, _token_id: u32) -> vllm_tokenizer::Result<usize> {
        Ok(0)
    }

    fn preview_token(&mut self, _token_id: u32) -> vllm_tokenizer::Result<String> {
        Ok(String::new())
    }

    fn next_chunk(&mut self) -> Option<DecodedText> {
        None
    }

    fn flush(
        &mut self,
        _truncate_output_to: Option<usize>,
    ) -> vllm_tokenizer::Result<(Option<DecodedText>, DecodedText)> {
        Ok((None, DecodedText::default()))
    }

    fn output(&self) -> &str {
        ""
    }
}

/// Convert the output token stream from the `vllm_llm` layer into incrementally
/// decoded text.
#[try_stream]
pub async fn decoded_text_event_stream(
    request_id: String,
    tokenizer: DynTokenizer,
    mut raw_stream: impl Stream<Item = vllm_llm::Result<GenerateOutput>> + Unpin,
    mut decode_options: TextDecodeOptions,
    intermediate: bool,
    stop_scope: Option<StopStringScope>,
    mut y: TryYielder<DecodedTextEvent, Error>,
) -> crate::Result<()> {
    let mut decoder: Option<Box<dyn IncrementalDecoder>> = None;
    let mut prompt_token_count = 0_usize;
    let mut prompt_cache_usage = PromptCacheUsage::default();
    let mut sampled_token_ids = Vec::new();
    let mut output_token_count: usize = 0;
    let mut sampled_logprobs: Option<DecodedLogprobs> = None;
    let mut spec_decode_metrics = None;
    let mut weight_versions = WeightVersions::default();
    let mut sampled_sampling_mask: Option<SamplingMask> = None;
    // Rows received so far, checked against the token count at the end.
    let mut sampling_mask_row_count: Option<usize> = None;
    let mut routed_experts = AuxOutputRows::default();
    let text_tokenizer = decode_options.detokenize.then_some(tokenizer.as_ref());
    let mut stop_gate = stop_scope.map(StopStringGate::new);

    while let Some(next) = raw_stream.next().await {
        let mut output = next?;
        prompt_cache_usage.merge(output.prompt_cache_usage);

        let progress_only = output.is_progress_only();
        if let Some(remaining) = output.remaining_prefill_tokens.take() {
            y.yield_ok(DecodedTextEvent::PrefillProgress(remaining)).await;
            if progress_only {
                continue;
            }
        }

        // If it's the first output, init states and yield `Start` event.
        if decoder.is_none() {
            let prompt_token_id_logprobs = output
                .prompt_info
                .as_mut()
                .and_then(|info| info.prompt_token_id_logprobs.take());
            let prompt_token_ids =
                output.prompt_token_ids().expect("first llm output must carry prompt token ids");
            prompt_token_count = prompt_token_ids.len();

            let dec = match text_tokenizer {
                Some(tokenizer) => tokenizer.create_decode_stream(
                    prompt_token_ids,
                    decode_options.skip_special_tokens.unwrap_or(true),
                    decode_options.min_bytes_to_buffer(),
                ),
                None => Box::new(TokenOnlyDecoder),
            };
            decoder = Some(dec);

            y.yield_ok(DecodedTextEvent::Start {
                prompt_token_ids: prompt_token_ids.clone(),
                prompt_cache_usage,
                prompt_logprobs: output
                    .prompt_logprobs()
                    .map(|logprobs| {
                        decode_prompt_logprobs(text_tokenizer, prompt_token_ids, logprobs)
                    })
                    .transpose()?,
                prompt_token_id_logprobs,
            })
            .await;
        };
        let decoder = decoder.as_mut().unwrap();

        let kv_transfer_params = output.kv_transfer_params;
        let ec_transfer_params = output.ec_transfer_params;
        let aux_objects = output.aux_objects;
        let mut finish_reason = output.finish_reason;
        let mut stop_str_matched = false;
        // A backend that matched a stop string itself, such as a remote server
        // given the stop strings, ends on the token that completes the string,
        // which stays decodable so that the match below finds it too.
        let suppress_terminal_stop_token = matches!(
            finish_reason,
            Some(FinishReason::Stop(None | Some(StopReason::TokenId(_))))
        ) && !decode_options.include_stop_str_in_output;
        let decodable_token_ids = if suppress_terminal_stop_token {
            // Match Python V1 token-stop detokenization by keeping the stop token
            // in metadata while excluding it from user-visible text.
            output.token_ids.split_last().map(|(_, rest)| rest).unwrap_or(&[])
        } else {
            &output.token_ids
        };

        let mut decoded = DecodedText::default();
        let mut truncate_output_to = None;
        let mut truncate_tokens_to = None;
        let raw_positions = output.logprobs.as_ref().map(|logprobs| &logprobs.positions[..]);
        let mut positions = Vec::new();
        for (tok_idx, &token_id) in decodable_token_ids.iter().enumerate() {
            // Candidates are previewed on the history before this token.
            if let Some(position) = raw_positions.and_then(|positions| positions.get(tok_idx)) {
                positions.push(decode_position_logprobs(
                    text_tokenizer,
                    &mut **decoder,
                    position,
                )?);
            }
            let new_bytes = decoder.push_token(token_id)?;
            let allow_stop = match stop_gate.as_mut() {
                Some(gate) => gate.observe_token(token_id, decoder.output().len()),
                None => true,
            };
            if allow_stop
                && output_token_count + tok_idx + 1 > decode_options.min_tokens as usize
                && let Some(stops) = decode_options.stop_strings.as_mut()
                && let Some((idx, off)) = matches_stop_string_from(
                    stops,
                    decoder.output(),
                    new_bytes,
                    stop_gate.as_ref().map_or(0, StopStringGate::min_match_start),
                )
            {
                let stop_str = stops.swap_remove(idx);
                truncate_output_to = match decode_options.include_stop_str_in_output {
                    true => Some(off + stop_str.len()),
                    false => Some(off),
                };
                finish_reason = Some(FinishReason::Stop(Some(StopReason::Text(stop_str))));
                truncate_tokens_to = Some(tok_idx + 1);
                stop_str_matched = true;

                break;
            }
        }
        // A suppressed terminal stop token adds no text: its candidates are
        // previewed on the final history.
        if !stop_str_matched && let Some(raw_positions) = raw_positions {
            for position in &raw_positions[positions.len()..] {
                positions.push(decode_position_logprobs(
                    text_tokenizer,
                    &mut **decoder,
                    position,
                )?);
            }
        }

        // Coalesce output per nonterminal engine update; terminal updates flush below.
        if intermediate
            && finish_reason.is_none()
            && let Some(chunk) = decoder.next_chunk()
        {
            decoded.append(chunk);
        }

        let mut new_token_ids = output.token_ids;
        // At a stop-string match, `positions` already ends at the matching token.
        let mut decoded_logprobs =
            output.logprobs.is_some().then_some(DecodedLogprobs { positions });
        let mut new_sampling_mask = output.sampling_mask;
        let mut chunks = output.spec_decode_chunks;
        let mut new_weight_versions = output.weight_versions;
        let mut new_routed_experts = output.routed_experts;

        // Trim tokens and logprobs if we matched stop string.
        if let Some(num_tokens) = truncate_tokens_to {
            // Like Python's `_trim_surplus_tokens`, drop the routed-expert
            // rows of the cut tokens from the end of this output's rows.
            new_routed_experts.drop_trailing(new_token_ids.len() - num_tokens)?;
            chunks.drop_trailing(new_token_ids.len() - num_tokens);
            new_weight_versions.drop_trailing(new_token_ids.len() - num_tokens);
            new_token_ids.truncate(num_tokens);
            if let Some(mask) = &mut new_sampling_mask {
                mask.rows.truncate(num_tokens);
            }
        }

        output_token_count += new_token_ids.len();
        chunks.fold_into(&request_id, &mut spec_decode_metrics)?;
        weight_versions.append(new_weight_versions);
        routed_experts.append(new_routed_experts);
        if let Some(mask) = &new_sampling_mask {
            *sampling_mask_row_count.get_or_insert_default() += mask.rows.len();
        }

        if !intermediate {
            sampled_token_ids.extend(&new_token_ids);
            if let Some(dlp) = decoded_logprobs.take() {
                sampled_logprobs
                    .get_or_insert_with(|| DecodedLogprobs { positions: vec![] })
                    .positions
                    .extend(dlp.positions);
            }
            if let Some(mut mask) = new_sampling_mask.take() {
                sampled_sampling_mask.get_or_insert_default().rows.append(&mut mask.rows);
            }
        }

        if let Some(reason) = finish_reason {
            if let Some(row_count) = sampling_mask_row_count
                && row_count != output_token_count
            {
                return Err(vllm_llm::Error::SamplingMaskTokenCountMismatch {
                    request_id,
                    token_count: output_token_count,
                    row_count,
                }
                .into());
            }
            let weight_versions = std::mem::take(&mut weight_versions).spans();
            let routed_experts = std::mem::take(&mut routed_experts).concat()?;
            // Flush any remaining buffered text.
            let (last_chunk, full_decoded) = decoder.flush(truncate_output_to)?;
            let text_len = full_decoded.text.len();
            let full_text = tracing::enabled!(Level::TRACE).then(|| full_decoded.text.clone());
            let decoded = if intermediate {
                if let Some(chunk) = last_chunk {
                    decoded.append(chunk);
                }
                sampled_token_ids = new_token_ids;
                sampled_logprobs = decoded_logprobs;
                sampled_sampling_mask = new_sampling_mask;
                decoded
            } else {
                full_decoded
            };

            debug!(
                finish_reason = ?reason,
                text_length_bytes = text_len,
                output_token_count = output_token_count,
                "request finished with terminal output"
            );
            if let Some(full_text) = full_text {
                trace!(full_text, "request finished with terminal decoded text");
            }

            // Intentionally drop the stream with explicit cause, so that the engine core
            // can distinguish between such normal completion vs an unexpected
            // early drop.
            if stop_str_matched {
                AbortCause::StopStringMatched.drop_as(raw_stream);
            }

            y.yield_ok(DecodedTextEvent::TextDelta {
                decoded,
                sampled: SampledDelta {
                    timestamp: output.timestamps.last_token_ts,
                    token_ids: sampled_token_ids,
                    logprobs: sampled_logprobs,
                    sampling_mask: sampled_sampling_mask,
                },
                finished: Some(Box::new(Finished {
                    usage: TokenUsage {
                        prompt_token_count,
                        output_token_count,
                        prompt_cache_usage,
                    },
                    finish_reason: reason,
                    kv_transfer_params,
                    ec_transfer_params,
                    spec_decode_metrics,
                    weight_versions,
                    routed_experts: routed_experts.map(Box::new),
                    aux_objects,
                    timestamps: output.timestamps,
                })),
            })
            .await;
            return Ok(());
        }

        if intermediate {
            y.yield_ok(DecodedTextEvent::TextDelta {
                decoded,
                sampled: SampledDelta {
                    timestamp: output.timestamps.last_token_ts,
                    token_ids: new_token_ids,
                    logprobs: decoded_logprobs,
                    sampling_mask: new_sampling_mask,
                },
                finished: None,
            })
            .await;
        }
    }

    Err(Error::StreamClosedBeforeTerminalOutput { request_id })
}

/// If stop string matches, returns tuple
/// (index into stop string vec, byte index of first byte of stop string in
/// output)
///
/// When several stop strings match within the newly generated text (for example
/// when a step appends multiple tokens, or one token decodes to several
/// characters), the stop string that completes earliest in the text is selected,
/// so the result matches appending one character at a time. Ties are broken by
/// stop-list order.
#[cfg(test)]
fn matches_stop_string(stops: &[String], output: &str, new_bytes: usize) -> Option<(usize, usize)> {
    matches_stop_string_from(stops, output, new_bytes, 0)
}

fn matches_stop_string_from(
    stops: &[String],
    output: &str,
    new_bytes: usize,
    min_match_start: usize,
) -> Option<(usize, usize)> {
    // We compare byte subslices to avoid utf8 boundary problem
    let output = output.as_bytes();
    if min_match_start > output.len() {
        return None;
    }
    let next_off = (output.len() + 1) - new_bytes;
    stops
        .iter()
        .map(|ss| {
            let start_off = next_off.saturating_sub(ss.len()).max(min_match_start);
            (ss.as_bytes(), ss.len(), start_off)
        })
        .enumerate()
        .filter_map(|(ss_idx, (ss, len, start_off))| {
            if len == 0 {
                return None;
            }
            output[start_off..]
                .windows(len)
                .position(|w| w == ss)
                .map(|pos| (ss_idx, start_off + pos, start_off + pos + len))
        })
        // `min_by_key` keeps the first minimum, so ties fall back to stop-list order.
        .min_by_key(|&(_, _, end)| end)
        .map(|(ss_idx, start, _)| (ss_idx, start))
}

#[cfg(test)]
mod tests {
    use std::assert_matches;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll};

    use futures::{Stream, stream};
    use vllm_engine_core_client::AbortCause;
    use vllm_engine_core_client::protocol::logprobs::{Logprobs, PositionLogprobs, TokenLogprob};
    use vllm_engine_core_client::protocol::output::{SpecDecodeOutputStats, SpecDecodeStep};
    use vllm_llm::{GenerateOutput, SpecDecodeChunks};
    use vllm_tokenizer::test_utils::{PanickingTokenizer, TestTokenizer};
    use vllm_tokenizer::{TokenAnchor, TokenAttribution};

    use super::*;
    use crate::backend::hf::{HfTextBackend, ResolvedModelFiles};
    use crate::backend::{GenerationConfigMode, TextBackend as _};
    use crate::output::TextOutputStreamExt as _;

    fn verify_step(tokens: usize, accepted: u32) -> SpecDecodeChunks {
        SpecDecodeChunks::new(
            tokens,
            Some(Box::new(SpecDecodeOutputStats {
                num_spec_tokens: 2,
                detailed: false,
                steps: vec![SpecDecodeStep {
                    drafted: 2,
                    accepted,
                    verified: 0,
                }],
            })),
        )
    }

    /// Helper: run `decoded_text_event_stream` to completion and return the
    /// collected output.
    async fn run_to_completion(
        token_ids: Vec<u32>,
        decode_options: TextDecodeOptions,
    ) -> crate::output::CollectedTextOutput {
        let prompt: Arc<[u32]> = Arc::from([]);
        let raw_stream = stream::iter(vec![Ok(GenerateOutput::for_test(
            Some(prompt),
            token_ids,
            Some(FinishReason::Length),
        ))]);
        let tokenizer: DynTokenizer = Arc::new(TestTokenizer::new());
        decoded_text_event_stream(
            "test".into(),
            tokenizer,
            raw_stream,
            decode_options,
            false,
            None,
        )
        .collect_output()
        .await
        .unwrap()
    }

    /// With the real Qwen3 tokenizer, text streams as soon as each character
    /// is complete: one character per token through tokens that finish one
    /// character and start the next, and at once for a token that is U+FFFD
    /// itself. Each delta lists the tokens anchored in it.
    #[tokio::test]
    async fn streams_real_qwen3_characters_as_they_complete() {
        use crate::backend::hf::{HfTextBackend, ResolvedModelFiles};
        use crate::backend::{GenerationConfigMode, TextBackend as _};

        let model_id = "Qwen/Qwen3-0.6B";
        let files =
            ResolvedModelFiles::new(model_id, None).await.expect("resolve qwen model files");
        let backend = HfTextBackend::from_resolved_model_files(
            files,
            model_id.to_string(),
            GenerationConfigMode::Auto,
            &Default::default(),
        )
        .expect("load qwen tokenizer");
        let tokenizer = backend.tokenizer();
        let prompt: Arc<[u32]> = tokenizer.encode("Say:", false).unwrap().into();

        let mut results = Vec::new();
        for text in ["있다!", "ធធធធធ", "\u{FFFD}Hi"] {
            let token_ids = tokenizer.encode(text, false).unwrap();
            let outputs = token_ids.iter().enumerate().map(|(i, &token_id)| {
                let finish = (i + 1 == token_ids.len()).then_some(FinishReason::Length);
                Ok(GenerateOutput::for_test(
                    (i == 0).then(|| Arc::clone(&prompt)),
                    vec![token_id],
                    finish,
                ))
            });
            let events = decoded_text_event_stream(
                "test".into(),
                Arc::clone(&tokenizer),
                stream::iter(outputs.collect::<Vec<_>>()),
                TextDecodeOptions::default(),
                true,
                None,
            )
            .collect::<Vec<_>>()
            .await;
            let deltas = events.into_iter().filter_map(|event| match event.unwrap() {
                DecodedTextEvent::TextDelta { decoded, .. } => Some(format!(
                    "{:?}{:?}",
                    decoded.text,
                    decoded.attributions.iter().map(|a| a.token_id).collect::<Vec<_>>()
                )),
                _ => None,
            });
            results.push(format!(
                "{token_ids:?} {}",
                deltas.collect::<Vec<_>>().join(" ")
            ));
        }
        expect_test::expect![[r#"
            [13165, 19946, 0] ""[] "있다"[13165, 19946] "!"[0]
            [20879, 72496, 72496, 72496, 72496, 240] ""[] "ធ"[20879, 72496] "ធ"[72496] "ធ"[72496] "ធ"[72496] "ធ"[240]
            [5691, 13048] "�"[5691] "Hi"[13048]
        "#]].assert_eq(&(results.join("\n") + "\n"));
    }

    #[tokio::test]
    async fn empty_ordinary_output_remains_a_stream_event() {
        let first = GenerateOutput::for_test(Some(Arc::from([1, 2])), vec![], None);
        let terminal =
            GenerateOutput::for_test(None, ascii_tokens("a"), Some(FinishReason::Length));
        let events = decoded_text_event_stream(
            "request".into(),
            Arc::new(TestTokenizer::new()),
            stream::iter([Ok(first), Ok(terminal)]),
            TextDecodeOptions::default(),
            true,
            None,
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
        let kinds: Vec<bool> = events
            .iter()
            .map(|event| matches!(event, DecodedTextEvent::TextDelta { .. }))
            .collect();
        assert_eq!(kinds, vec![false, true, true]);
    }

    /// Convert ASCII string to token IDs (one byte per token).
    fn ascii_tokens(s: &str) -> Vec<u32> {
        s.bytes().map(u32::from).collect()
    }

    #[tokio::test]
    async fn sampling_masks_survive_text_decode_and_collection() {
        let prompt: Arc<[u32]> = Arc::from([]);
        let mut first = GenerateOutput::for_test(Some(prompt), vec![b'a' as u32], None);
        first.sampling_mask = Some(SamplingMask {
            rows: vec![vec![1, b'a' as u32]],
        });
        let mut terminal =
            GenerateOutput::for_test(None, vec![b'b' as u32], Some(FinishReason::Length));
        terminal.sampling_mask = Some(SamplingMask {
            rows: vec![vec![2, b'b' as u32]],
        });
        let tokenizer: DynTokenizer = Arc::new(TestTokenizer::new());

        let collected = decoded_text_event_stream(
            "test-mask".into(),
            tokenizer,
            stream::iter([Ok(first), Ok(terminal)]),
            TextDecodeOptions::default(),
            false,
            None,
        )
        .collect_output()
        .await
        .unwrap();

        assert_eq!(
            collected.sampling_mask,
            Some(SamplingMask {
                rows: vec![vec![1, b'a' as u32], vec![2, b'b' as u32]],
            })
        );
    }

    #[tokio::test]
    async fn sampling_mask_mismatch_reuses_llm_error() {
        let prompt: Arc<[u32]> = Arc::from([]);
        let mut terminal = GenerateOutput::for_test(
            Some(prompt),
            vec![b'a' as u32, b'b' as u32],
            Some(FinishReason::Length),
        );
        terminal.sampling_mask = Some(SamplingMask {
            rows: vec![vec![1, b'a' as u32]],
        });
        let tokenizer: DynTokenizer = Arc::new(TestTokenizer::new());

        let error = decoded_text_event_stream(
            "test-mask-mismatch".into(),
            tokenizer,
            stream::iter([Ok(terminal)]),
            TextDecodeOptions::default(),
            false,
            None,
        )
        .collect_output()
        .await
        .unwrap_err();

        assert_matches!(
            error,
            crate::Error::Llm(vllm_llm::Error::SamplingMaskTokenCountMismatch {
                token_count: 2,
                row_count: 1,
                ..
            })
        );
    }

    fn opts(stop: &[&str], min_tokens: u32) -> TextDecodeOptions {
        TextDecodeOptions {
            stop_strings: Some(stop.iter().map(|s| s.to_string()).collect()),
            min_tokens,
            ..Default::default()
        }
    }

    fn visible(token_id: u32, position: u32, byte_offset: u32) -> TokenAttribution {
        TokenAttribution {
            token_id,
            position,
            anchor: TokenAnchor::Visible { byte_offset },
        }
    }

    fn text_delta(
        text: impl Into<String>,
        attributions: impl IntoIterator<Item = TokenAttribution>,
        sampled_token_ids: Vec<u32>,
        finished: Option<Finished>,
    ) -> DecodedTextEvent {
        DecodedTextEvent::TextDelta {
            decoded: DecodedText {
                text: text.into(),
                attributions: attributions.into_iter().collect(),
            },
            sampled: SampledDelta {
                timestamp: finished.as_ref().map_or(0.0, |value| value.timestamps.last_token_ts),
                token_ids: sampled_token_ids,
                logprobs: None,
                sampling_mask: None,
            },
            finished: finished.map(Box::new),
        }
    }

    async fn run_intermediate(
        outputs: Vec<GenerateOutput>,
        decode_options: TextDecodeOptions,
    ) -> Vec<DecodedTextEvent> {
        let tokenizer: DynTokenizer = Arc::new(TestTokenizer::new());
        decoded_text_event_stream(
            "test".into(),
            tokenizer,
            stream::iter(outputs.into_iter().map(Ok)),
            decode_options,
            true,
            None,
        )
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<crate::Result<Vec<_>>>()
        .unwrap()
    }

    #[tokio::test]
    async fn decoded_and_sampled_clocks_are_independent() {
        struct Case {
            name: &'static str,
            outputs: Vec<GenerateOutput>,
            expected: Vec<DecodedTextEvent>,
        }

        let prompt: Arc<[u32]> = Arc::from([]);
        let cases = [
            Case {
                name: "utf8 byte fallback resolves across engine updates",
                outputs: vec![
                    GenerateOutput::for_test(Some(Arc::clone(&prompt)), vec![0xe4], None),
                    GenerateOutput {
                        spec_decode_chunks: verify_step(2, 1),
                        timestamps: RequestTimestamps {
                            queued_ts: 8.0,
                            scheduled_ts: 9.0,
                            first_token_ts: 10.0,
                            last_token_ts: 11.5,
                        },
                        ..GenerateOutput::for_test(
                            None,
                            vec![0xbd, 0xa0],
                            Some(FinishReason::Length),
                        )
                    },
                ],
                expected: vec![
                    DecodedTextEvent::Start {
                        prompt_token_ids: Arc::clone(&prompt),
                        prompt_cache_usage: Default::default(),
                        prompt_logprobs: None,
                        prompt_token_id_logprobs: None,
                    },
                    text_delta("", [], vec![0xe4], None),
                    text_delta(
                        "你",
                        [
                            visible(0xe4, 0, 0),
                            visible(0xbd, 1, 0),
                            visible(0xa0, 2, 0),
                        ],
                        vec![0xbd, 0xa0],
                        Some(Finished {
                            usage: TokenUsage {
                                prompt_token_count: 0,
                                output_token_count: 3,
                                prompt_cache_usage: Default::default(),
                            },
                            finish_reason: FinishReason::Length,
                            kv_transfer_params: None,
                            ec_transfer_params: None,
                            spec_decode_metrics: Some(RequestSpecDecodeMetrics {
                                num_spec_tokens: 2,
                                histogram: vec![0, 1, 0],
                                num_draft_tokens: 2,
                                ..Default::default()
                            }),
                            timestamps: RequestTimestamps {
                                queued_ts: 8.0,
                                scheduled_ts: 9.0,
                                first_token_ts: 10.0,
                                last_token_ts: 11.5,
                            },
                            weight_versions: None,
                            routed_experts: None,
                            aux_objects: None,
                        }),
                    ),
                ],
            },
            Case {
                name: "terminal stop token remains sampled and bypasses decoder",
                outputs: vec![GenerateOutput::for_test(
                    Some(Arc::clone(&prompt)),
                    ascii_tokens("a!"),
                    Some(FinishReason::Stop(Some(StopReason::TokenId(b'!' as u32)))),
                )],
                expected: vec![
                    DecodedTextEvent::Start {
                        prompt_token_ids: Arc::clone(&prompt),
                        prompt_cache_usage: Default::default(),
                        prompt_logprobs: None,
                        prompt_token_id_logprobs: None,
                    },
                    text_delta(
                        "a",
                        [visible(b'a' as u32, 0, 0)],
                        ascii_tokens("a!"),
                        Some(Finished {
                            usage: TokenUsage {
                                prompt_token_count: 0,
                                output_token_count: 2,
                                prompt_cache_usage: Default::default(),
                            },
                            finish_reason: FinishReason::Stop(Some(StopReason::TokenId(
                                b'!' as u32,
                            ))),
                            kv_transfer_params: None,
                            ec_transfer_params: None,
                            spec_decode_metrics: None,
                            weight_versions: None,
                            routed_experts: None,
                            aux_objects: None,
                            timestamps: Default::default(),
                        }),
                    ),
                ],
            },
        ];

        for case in cases {
            let actual = run_intermediate(case.outputs, TextDecodeOptions::default()).await;
            assert_eq!(actual, case.expected, "{}", case.name);
        }
    }

    fn logprobs(token_ids: &[u32]) -> Logprobs {
        Logprobs {
            positions: token_ids
                .iter()
                .map(|&token_id| PositionLogprobs {
                    entries: vec![TokenLogprob {
                        token_id,
                        logprob: -0.5,
                        rank: 1,
                    }],
                })
                .collect(),
        }
    }

    /// Without detokenization, a request gets token IDs, logprob values, usage
    /// and finish info without any tokenizer call.
    #[tokio::test]
    async fn detokenize_false_keeps_sampled_metadata_without_tokenizer() {
        let prompt = ascii_tokens("hi");
        let mut output = GenerateOutput::for_test(
            Some(Arc::from(prompt.clone())),
            ascii_tokens("a!"),
            Some(FinishReason::Stop(Some(StopReason::TokenId(b'!' as u32)))),
        );
        output.prompt_info.as_mut().unwrap().prompt_logprobs = Some(logprobs(&prompt[1..]));
        output.logprobs = Some(logprobs(&ascii_tokens("a!")));

        let collected = decoded_text_event_stream(
            "test".into(),
            Arc::new(PanickingTokenizer),
            stream::iter([Ok(output)]),
            TextDecodeOptions {
                detokenize: false,
                ..Default::default()
            },
            false,
            None,
        )
        .collect_output()
        .await
        .unwrap();

        let logprob_tokens: Vec<_> = collected
            .prompt_logprobs
            .iter()
            .flat_map(|prompt| &prompt.scored_positions)
            .chain(collected.logprobs.iter().flat_map(|logprobs| &logprobs.positions))
            .flat_map(|position| &position.entries)
            .map(|entry| (entry.token_id, entry.token.as_str()))
            .collect();
        expect_test::expect![[r#"
            (
                "",
                [
                    97,
                    33,
                ],
                Stop(
                    Some(
                        TokenId(
                            33,
                        ),
                    ),
                ),
                [
                    (
                        105,
                        "",
                    ),
                    (
                        97,
                        "",
                    ),
                    (
                        33,
                        "",
                    ),
                ],
            )
        "#]]
        .assert_debug_eq(&(
            &collected.text,
            &collected.token_ids,
            &collected.finish_reason,
            logprob_tokens,
        ));
    }

    /// Run `token_ids` after `prompt` with logprobs whose positions also hold
    /// `candidate`, returning the output text and each position's token
    /// strings, sampled token first.
    async fn logprob_tokens_with_candidate(
        tokenizer: DynTokenizer,
        prompt: &[u32],
        token_ids: Vec<u32>,
        candidate: u32,
    ) -> (String, Vec<Vec<String>>) {
        let mut output = GenerateOutput::for_test(
            Some(Arc::from(prompt)),
            token_ids.clone(),
            Some(FinishReason::Length),
        );
        output.logprobs = Some(Logprobs {
            positions: token_ids
                .iter()
                .map(|&token_id| PositionLogprobs {
                    entries: [token_id, candidate]
                        .map(|token_id| TokenLogprob {
                            token_id,
                            logprob: -0.5,
                            rank: 1,
                        })
                        .into(),
                })
                .collect(),
        });
        let collected = decoded_text_event_stream(
            "test".into(),
            tokenizer,
            stream::iter([Ok(output)]),
            TextDecodeOptions::default(),
            false,
            None,
        )
        .collect_output()
        .await
        .unwrap();
        let tokens = collected
            .logprobs
            .unwrap()
            .positions
            .iter()
            .map(|position| position.entries.iter().map(|entry| entry.token.clone()).collect())
            .collect();
        (collected.text, tokens)
    }

    /// A character split across tokens belongs to the token that completes
    /// it, so the sampled tokens' strings concatenate to the output text, and
    /// every candidate is previewed on the history before its position.
    #[tokio::test]
    async fn logprob_tokens_carry_the_text_they_release() {
        // 你 = E4 BD A0, one byte per token.
        let (text, tokens) = logprob_tokens_with_candidate(
            Arc::new(TestTokenizer::new()),
            &ascii_tokens("hi"),
            vec![0xe4, 0xbd, 0xa0, b'!' as u32],
            b'?' as u32,
        )
        .await;
        assert_eq!(
            tokens.iter().map(|position| position[0].as_str()).collect::<String>(),
            text
        );
        expect_test::expect![[r#"[["", "?"], ["", "�?"], ["你", "�?"], ["!", "?"]]"#]]
            .assert_eq(&format!("{tokens:?}"));
    }

    /// Qwen3 splits Korean and Khmer characters across byte-level tokens; one
    /// token may complete a character and start the next.
    #[tokio::test]
    async fn logprob_tokens_follow_real_qwen3_character_splits() {
        let model_id = "Qwen/Qwen3-0.6B";
        let files =
            ResolvedModelFiles::new(model_id, None).await.expect("resolve qwen model files");
        let backend = HfTextBackend::from_resolved_model_files(
            files,
            model_id.to_string(),
            GenerationConfigMode::Auto,
            &Default::default(),
        )
        .expect("load qwen tokenizer");
        let tokenizer = backend.tokenizer();
        let prompt = tokenizer.encode("Say:", false).unwrap();
        let exclamation = tokenizer.encode("!", false).unwrap()[0];

        let mut results = Vec::new();
        for text in ["있다!", "ធធធធធ"] {
            let token_ids = tokenizer.encode(text, false).unwrap();
            let (output, tokens) = logprob_tokens_with_candidate(
                Arc::clone(&tokenizer),
                &prompt,
                token_ids.clone(),
                exclamation,
            )
            .await;
            assert_eq!(output, text);
            results.push(format!("{token_ids:?} {tokens:?}"));
        }
        expect_test::expect![[r#"
            [13165, 19946, 0] [["", "!"], ["있다", "�!"], ["!", "!"]]
            [20879, 72496, 72496, 72496, 72496, 240] [["", "!"], ["ធ", "�!"], ["ធ", "�!"], ["ធ", "�!"], ["ធ", "�!"], ["ធ", "�!"]]
        "#]]
        .assert_eq(&(results.join("\n") + "\n"));

        // The unscored first token contains the space and the first two bytes
        // of 🐱. Scoring the next token must not release the space again.
        let prompt = tokenizer.encode(" 🐱!", false).unwrap();
        let decoded =
            decode_prompt_logprobs(Some(tokenizer.as_ref()), &prompt, &logprobs(&prompt[1..]))
                .unwrap();
        let tokens = std::iter::once(decoded.first_token.as_str())
            .chain(decoded.scored_positions.iter().map(|row| row.entries[0].token.as_str()))
            .collect::<Vec<_>>();
        assert_eq!(tokens, [" ", "", "🐱", "!"]);
    }

    /// `skip_special_tokens` applies to the output text: logprob tokens of
    /// skipped special tokens keep their spelling, like Python's
    /// `convert_ids_list_to_tokens`, while shown ones also carry the text they
    /// release, such as a character they cut short.
    #[tokio::test]
    async fn logprob_tokens_keep_special_token_spelling() {
        const BOS: u32 = 300;
        const SEP: u32 = 301;
        const EOS: u32 = 302;
        let entries = |token_ids: &[u32]| PositionLogprobs {
            entries: token_ids
                .iter()
                .map(|&token_id| TokenLogprob {
                    token_id,
                    logprob: -0.5,
                    rank: 1,
                })
                .collect(),
        };

        let mut results = Vec::new();
        for skip_special_tokens in [true, false] {
            let tokenizer: DynTokenizer = Arc::new(
                TestTokenizer::new()
                    .with_special_token("<s>", BOS)
                    .with_special_token("<sep>", SEP)
                    .with_special_token("</s>", EOS),
            );
            let mut output = GenerateOutput::for_test(
                Some(Arc::from([BOS, b'h' as u32])),
                vec![b'a' as u32, 0xe4, SEP, b'b' as u32, EOS],
                Some(FinishReason::Stop(Some(StopReason::TokenId(EOS)))),
            );
            output.prompt_info.as_mut().unwrap().prompt_logprobs = Some(Logprobs {
                positions: vec![entries(&[b'h' as u32, BOS])],
            });
            output.logprobs = Some(Logprobs {
                positions: vec![
                    entries(&[b'a' as u32, EOS]),
                    entries(&[0xe4]),
                    entries(&[SEP]),
                    entries(&[b'b' as u32]),
                    entries(&[EOS]),
                ],
            });

            let collected = decoded_text_event_stream(
                "test".into(),
                tokenizer,
                stream::iter([Ok(output)]),
                TextDecodeOptions {
                    skip_special_tokens: Some(skip_special_tokens),
                    ..Default::default()
                },
                false,
                None,
            )
            .collect_output()
            .await
            .unwrap();

            let prompt = collected.prompt_logprobs.as_ref().unwrap();
            let logprob_tokens: Vec<_> = std::iter::once(prompt.first_token.clone())
                .chain(
                    prompt
                        .scored_positions
                        .iter()
                        .chain(collected.logprobs.iter().flat_map(|logprobs| &logprobs.positions))
                        .flat_map(|position| &position.entries)
                        .map(|entry| entry.token.clone()),
                )
                .collect();
            results.push((
                skip_special_tokens,
                collected.text,
                logprob_tokens.join(" "),
            ));
        }
        expect_test::expect![[r#"
            [
                (
                    true,
                    "a�b",
                    "<s> h <s> a </s>  <sep> �b </s>",
                ),
                (
                    false,
                    "a�<sep>b",
                    "<s> h <s> a </s>  �<sep> b </s>",
                ),
            ]
        "#]]
        .assert_debug_eq(&results);
    }

    struct DropRecordingStream {
        next: Option<vllm_llm::Result<GenerateOutput>>,
        dropped_cause: Arc<Mutex<Option<AbortCause>>>,
    }

    impl Stream for DropRecordingStream {
        type Item = vllm_llm::Result<GenerateOutput>;

        fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Poll::Ready(self.next.take())
        }
    }

    impl Drop for DropRecordingStream {
        fn drop(&mut self) {
            *self.dropped_cause.lock().unwrap() = Some(AbortCause::current());
        }
    }

    // --- stop string stream tests ---

    #[tokio::test]
    async fn stream_stop_string_sets_task_local_abort_cause_on_raw_stream_drop() {
        let prompt: Arc<[u32]> = Arc::from([]);
        let dropped_cause = Arc::new(Mutex::new(None));
        let timestamps = RequestTimestamps {
            queued_ts: 1.0,
            scheduled_ts: 2.0,
            first_token_ts: 3.0,
            last_token_ts: 4.0,
        };
        let raw_stream = DropRecordingStream {
            // The engine output is not terminal. The frontend terminates the
            // request after decoding the configured stop string.
            next: Some(Ok(GenerateOutput {
                timestamps,
                ..GenerateOutput::for_test(Some(prompt), ascii_tokens("hello"), None)
            })),
            dropped_cause: Arc::clone(&dropped_cause),
        };
        let tokenizer: DynTokenizer = Arc::new(TestTokenizer::new());

        let output = decoded_text_event_stream(
            "test".into(),
            tokenizer,
            raw_stream,
            opts(&["ll"], 0),
            false,
            None,
        )
        .collect_output()
        .await
        .unwrap();

        assert_eq!(output.text, "he");
        assert!(output.finish_reason.is_stop());
        assert_eq!(output.timestamps, timestamps);
        assert_eq!(
            *dropped_cause.lock().unwrap(),
            Some(AbortCause::StopStringMatched)
        );
    }

    #[tokio::test]
    async fn stream_stop_string_truncates_at_match() {
        let output = run_to_completion(ascii_tokens("hello"), opts(&["e"], 0)).await;
        assert_eq!(output.text, "h");
        assert!(output.finish_reason.is_stop());
    }

    #[tokio::test]
    async fn stream_stop_string_mid_chunk_keeps_token_logprob_mask_alignment() {
        let token_ids = ascii_tokens("abcxyz");
        let mut raw = GenerateOutput::for_test(
            Some(Arc::from([])),
            token_ids.clone(),
            Some(FinishReason::Length),
        );
        raw.logprobs = Some(Logprobs {
            positions: token_ids
                .iter()
                .map(|&token_id| PositionLogprobs {
                    entries: vec![TokenLogprob {
                        token_id,
                        logprob: -0.25,
                        rank: 1,
                    }],
                })
                .collect(),
        });
        raw.sampling_mask = Some(SamplingMask {
            rows: token_ids.iter().map(|&token_id| vec![token_id, token_id + 100]).collect(),
        });
        let tokenizer: DynTokenizer = Arc::new(TestTokenizer::new());

        let output = decoded_text_event_stream(
            "test-mid-chunk-stop".into(),
            tokenizer,
            stream::iter([Ok(raw)]),
            opts(&["cx"], 0),
            false,
            None,
        )
        .collect_output()
        .await
        .unwrap();

        assert_eq!(output.text, "ab");
        assert!(output.finish_reason.is_stop());
        assert_eq!(output.token_ids, ascii_tokens("abcx"));
        assert_eq!(output.logprobs.as_ref().unwrap().positions.len(), 4);
        assert_eq!(
            output.sampling_mask,
            Some(SamplingMask {
                rows: vec![
                    vec![b'a' as u32, b'a' as u32 + 100],
                    vec![b'b' as u32, b'b' as u32 + 100],
                    vec![b'c' as u32, b'c' as u32 + 100],
                    vec![b'x' as u32, b'x' as u32 + 100],
                ],
            })
        );
        assert_eq!(output.usage.output_token_count, 4);
    }

    #[tokio::test]
    async fn invalid_spec_decode_count_is_request_local() {
        let decode = |id: &str, accepted| {
            let mut output = GenerateOutput::for_test(
                Some(Arc::from([])),
                ascii_tokens("abc"),
                Some(FinishReason::Length),
            );
            output.spec_decode_chunks = verify_step(3, accepted);
            decoded_text_event_stream(
                id.to_owned(),
                Arc::new(TestTokenizer::new()),
                stream::iter([Ok(output)]),
                opts(&[], 0),
                false,
            )
            .collect_output()
        };
        let (bad, healthy) = futures::join!(decode("bad", 3), decode("healthy", 2));
        assert!(
            matches!(bad, Err(crate::Error::Llm(vllm_llm::Error::InvalidSpecDecodeCount {
            request_id, accepted: 3, width: 2,
        })) if request_id == "bad")
        );
        assert_eq!(
            healthy.unwrap().spec_decode_metrics.unwrap().histogram,
            [0, 0, 1]
        );
    }

    #[tokio::test]
    async fn stream_stop_string_keeps_spec_decode_step_of_matched_output() {
        let mut first = GenerateOutput::for_test(Some(Arc::from([])), ascii_tokens("ab"), None);
        let mut second = GenerateOutput::for_test(None, ascii_tokens("cxyz"), None);
        let metrics = RequestSpecDecodeMetrics {
            num_spec_tokens: 2,
            histogram: vec![0, 1, 1],
            num_draft_tokens: 4,
            ..Default::default()
        };
        first.spec_decode_chunks = verify_step(2, 1);
        second.spec_decode_chunks = verify_step(4, 2);
        let output = decoded_text_event_stream(
            "spec-stop".into(),
            Arc::new(TestTokenizer::new()),
            stream::iter([Ok(first), Ok(second)]),
            opts(&["cx"], 0),
            false,
        )
        .collect_output()
        .await
        .unwrap();
        assert!(output.finish_reason.is_stop());
        assert_eq!(output.spec_decode_metrics, Some(metrics));
    }

    #[tokio::test]
    async fn stream_stop_string_cuts_weight_version_spans_at_truncated_count() {
        let span = |version: &str, start, end| WeightVersionSpan {
            version: version.into(),
            start,
            end,
        };
        let mut first = GenerateOutput::for_test(Some(Arc::from([])), ascii_tokens("ab"), None);
        first.weight_versions = WeightVersions::new(Some("v1".into()), 2);
        // One merged output whose tokens span two more weight versions; the
        // stop string ends inside the `v2` span.
        let mut second = GenerateOutput::for_test(None, ascii_tokens("cxyz"), None);
        second.weight_versions = WeightVersions::new(Some("v2".into()), 3);
        second.weight_versions.append(WeightVersions::new(Some("v3".into()), 1));
        let tokenizer: DynTokenizer = Arc::new(TestTokenizer::new());

        let output = decoded_text_event_stream(
            "test-weight-versions-stop".into(),
            tokenizer,
            stream::iter([Ok(first), Ok(second)]),
            opts(&["cx"], 0),
            false,
            None,
        )
        .collect_output()
        .await
        .unwrap();

        assert_eq!(output.token_ids, ascii_tokens("abcx"));
        assert_eq!(
            output.weight_versions,
            Some(vec![span("v1", 0, 2), span("v2", 2, 4)])
        );
    }

    #[tokio::test]
    async fn stream_stop_string_in_unlabelled_tokens_reports_no_spans() {
        let first = GenerateOutput::for_test(Some(Arc::from([])), ascii_tokens("ab"), None);
        // The label arrives after the stop string, so no kept token has one.
        let mut second = GenerateOutput::for_test(None, ascii_tokens("cxyz"), None);
        second.weight_versions = WeightVersions::new(None, 1);
        second.weight_versions.append(WeightVersions::new(Some("v1".into()), 3));
        let tokenizer: DynTokenizer = Arc::new(TestTokenizer::new());

        let output = decoded_text_event_stream(
            "test-weight-versions-unlabelled-stop".into(),
            tokenizer,
            stream::iter([Ok(first), Ok(second)]),
            opts(&["bc"], 0),
            false,
            None,
        )
        .collect_output()
        .await
        .unwrap();

        assert_eq!(output.token_ids, ascii_tokens("abc"));
        assert_eq!(output.weight_versions, None);
    }

    #[tokio::test]
    async fn stream_stop_string_at_end() {
        let output = run_to_completion(ascii_tokens("abcxyz"), opts(&["xyz"], 0)).await;
        assert_eq!(output.text, "abc");
        assert!(output.finish_reason.is_stop());
    }

    #[tokio::test]
    async fn stream_stop_string_first_token() {
        let output = run_to_completion(ascii_tokens("xhello"), opts(&["x"], 0)).await;
        assert_eq!(output.text, "");
        assert!(output.finish_reason.is_stop());
    }

    #[tokio::test]
    async fn stream_stop_string_no_match_runs_to_completion() {
        let output = run_to_completion(ascii_tokens("hello"), opts(&["z"], 0)).await;
        assert_eq!(output.text, "hello");
        assert_eq!(output.finish_reason, FinishReason::Length);
    }

    #[tokio::test]
    async fn stream_empty_stop_string_does_not_underflow_buffer() {
        let output = run_to_completion(ascii_tokens("hello"), opts(&[""], 0)).await;
        assert_eq!(output.text, "hello");
        assert_eq!(output.finish_reason, FinishReason::Length);
    }

    #[tokio::test]
    async fn stream_stop_string_multi_char() {
        let output = run_to_completion(ascii_tokens("say hello world"), opts(&["lo"], 0)).await;
        assert_eq!(output.text, "say hel");
        assert!(output.finish_reason.is_stop());
    }

    #[tokio::test]
    async fn stream_stop_string_first_of_multiple_wins() {
        // Both "ll" and "lo" are present; "ll" appears first in the output.
        let output = run_to_completion(ascii_tokens("hello"), opts(&["ll", "lo"], 0)).await;
        assert_eq!(output.text, "he");
        assert!(output.finish_reason.is_stop());
    }

    #[tokio::test]
    async fn stream_stop_string_include_in_output() {
        let output = run_to_completion(
            ascii_tokens("hello"),
            TextDecodeOptions {
                stop_strings: Some(vec!["ll".to_string()]),
                include_stop_str_in_output: true,
                ..Default::default()
            },
        )
        .await;
        assert_eq!(output.text, "hell");
        assert!(output.finish_reason.is_stop());
    }

    /// A backend that matched a stop string itself, like a remote server given
    /// the stop strings, ends on the token that completes the string. The text
    /// keeps that token, so it is cut where the backend stopped.
    #[tokio::test]
    async fn stream_stop_string_matched_by_the_backend() {
        let prompt: Arc<[u32]> = Arc::from([]);
        let stop = FinishReason::Stop(Some(StopReason::Text("ll".to_string())));
        let raw_stream = stream::iter(vec![Ok(GenerateOutput::for_test(
            Some(prompt),
            ascii_tokens("hell"),
            Some(stop.clone()),
        ))]);
        let tokenizer: DynTokenizer = Arc::new(TestTokenizer::new());

        let output = decoded_text_event_stream(
            "test".into(),
            tokenizer,
            raw_stream,
            opts(&["ll"], 0),
            false,
            None,
        )
        .collect_output()
        .await
        .unwrap();

        assert_eq!(output.text, "he");
        assert_eq!(output.finish_reason, stop);
    }

    // --- min_tokens + stop string interaction ---

    #[tokio::test]
    async fn min_tokens_suppresses_early_stop_string() {
        // stop="e", min_tokens=3: the 'e' at token 2 is within the first 3 tokens,
        // so it should be skipped. No later 'e' exists, so output runs to completion.
        let output = run_to_completion(ascii_tokens("hello"), opts(&["e"], 3)).await;
        assert_eq!(output.text, "hello");
        assert_eq!(output.finish_reason, FinishReason::Length);
    }

    #[tokio::test]
    async fn min_tokens_allows_stop_string_after_threshold() {
        // stop="e", min_tokens=2: the first 'e' at token 3 is past the threshold.
        let output = run_to_completion(ascii_tokens("greet"), opts(&["e"], 2)).await;
        assert_eq!(output.text, "gr");
        assert!(output.finish_reason.is_stop());
    }

    #[tokio::test]
    async fn min_tokens_zero_behaves_like_absent() {
        let output = run_to_completion(ascii_tokens("hello"), opts(&["e"], 0)).await;
        assert_eq!(output.text, "h");
        assert!(output.finish_reason.is_stop());
    }

    #[test]
    fn stop_string_matches_at_end() {
        let stops = vec!["wor".to_string()];
        // Output: "say wor", last byte 'r' was just added (new_bytes=1)
        let result = matches_stop_string(&stops, "say wor", 1);
        assert_eq!(result, Some((0, 4)));
    }

    #[test]
    fn stop_string_no_match() {
        let stops = vec!["xyz".to_string()];
        let result = matches_stop_string(&stops, "say wor", 1);
        assert_eq!(result, None);
    }

    #[test]
    fn stop_string_matches_first_of_multiple() {
        let stops = vec!["wor".to_string(), "say".to_string()];
        // Only "wor" can complete in the 1-new-byte window; the "say" at index 0
        // is behind the window start and is not a candidate.
        let result = matches_stop_string(&stops, "say wor", 1);
        assert_eq!(result, Some((0, 4)));
    }

    /// Several stop strings can land in the same window when a step appends
    /// multiple tokens (speculative decoding) or when one token decodes to
    /// several characters. The earliest-completing one must win over stop-list
    /// order, so that a batched step agrees with character-at-a-time appending.
    #[test]
    fn stop_string_earliest_completing_wins_regardless_of_list_order() {
        // " The user is a": " is a" (5 bytes) was appended in one step. Both
        // "is" (index 10, completes at 12) and " a" (index 12, completes at 14)
        // land in the window. "is" completes earlier, so it wins either order.
        for stops in [vec!["a", "is"], vec!["is", "a"]] {
            let owned: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
            let is_idx = stops.iter().position(|s| *s == "is").unwrap();
            let result = matches_stop_string(&owned, " The user is a", " is a".len());
            assert_eq!(result, Some((is_idx, 10)), "stop list order {stops:?}");
        }
    }

    /// Both stops complete at the same offset, so stop-list order decides. This
    /// pins `min_by_key`'s first-minimum behavior, which is what implements the
    /// tie-break.
    #[test]
    fn stop_string_ties_broken_by_list_order() {
        for (stops, expected) in [(vec!["ab", "b"], (0, 0)), (vec!["b", "ab"], (0, 1))] {
            let owned: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
            let result = matches_stop_string(&owned, "ab", "ab".len());
            assert_eq!(result, Some(expected), "stop list order {stops:?}");
        }
    }

    #[test]
    fn stop_string_completion_position_not_start_position() {
        // "b" starts later than "abc" but completes earlier, so it must win.
        let stops = vec!["abc".to_string(), "b".to_string()];
        let result = matches_stop_string(&stops, "abc", 3);
        assert_eq!(result, Some((1, 1)));
    }

    #[test]
    fn stop_string_matches_second_of_multiple() {
        let stops = vec!["xyz".to_string(), "wor".to_string()];
        let result = matches_stop_string(&stops, "say wor", 1);
        assert_eq!(result, Some((1, 4)));
    }

    #[test]
    fn stop_string_matches_with_multiple_new_bytes() {
        let stops = vec!["wor".to_string()];
        // "say wor" where last 3 bytes "wor" were added at once
        let result = matches_stop_string(&stops, "say wor", 3);
        assert_eq!(result, Some((0, 4)));
    }

    #[test]
    fn stop_string_matches_leftmost_with_multiple_new_bytes() {
        let stops = vec!["\n".to_string()];
        let result = matches_stop_string(&stops, "Answer\n\n", 2);
        assert_eq!(result, Some((0, 6)));
    }

    #[test]
    fn stop_string_matches_at_beginning() {
        let stops = vec!["say".to_string()];
        let result = matches_stop_string(&stops, "say wor", 7);
        assert_eq!(result, Some((0, 0)));
    }

    #[test]
    fn stop_string_exact_output() {
        let stops = vec!["abc".to_string()];
        let result = matches_stop_string(&stops, "abc", 3);
        assert_eq!(result, Some((0, 0)));
    }

    #[test]
    fn stop_string_single_char() {
        let stops = vec!["!".to_string()];
        let result = matches_stop_string(&stops, "hello!", 1);
        assert_eq!(result, Some((0, 5)));
    }

    #[test]
    fn stop_string_not_in_new_bytes_region() {
        let stops = vec!["say".to_string()];
        // "say" is in the output but before the new byte region.
        // new_bytes=1 means only 'r' was added; "say" ended at byte 3,
        // but the search window starts at next_off - stop_len = 7+1-1 - 3 = 4.
        let result = matches_stop_string(&stops, "say wor", 1);
        assert_eq!(result, None);
    }

    #[test]
    fn stop_string_empty_list() {
        let stops: Vec<String> = vec![];
        let result = matches_stop_string(&stops, "hello", 1);
        assert_eq!(result, None);
    }

    #[test]
    fn empty_stop_string_is_ignored_by_matcher() {
        let stops = vec!["".to_string(), "world".to_string()];
        let result = matches_stop_string(&stops, "hello", 1);
        assert_eq!(result, None);
    }

    #[test]
    fn stop_string_multibyte_utf8() {
        let stops = vec!["世界".to_string()];
        // "你好世界" is 12 bytes: 你(3) + 好(3) + 世(3) + 界(3)
        // "世界" starts at byte 6
        let result = matches_stop_string(&stops, "你好世界", 3);
        assert_eq!(result, Some((0, 6)));
    }

    const TEST_THINK_START: u32 = 300;
    const TEST_THINK_END: u32 = 301;

    fn scoped_tokenizer(special_end: bool) -> DynTokenizer {
        let tokenizer = TestTokenizer::new().with_regular_token("<think>", TEST_THINK_START);
        let tokenizer = if special_end {
            tokenizer.with_special_token("</think>", TEST_THINK_END)
        } else {
            tokenizer.with_regular_token("</think>", TEST_THINK_END)
        };
        Arc::new(tokenizer)
    }

    fn reasoning_stop_scope(starts_in_reasoning: bool) -> StopStringScope {
        StopStringScope {
            reasoning_start_token_id: TEST_THINK_START,
            reasoning_end_token_id: TEST_THINK_END,
            starts_in_reasoning,
        }
    }

    async fn run_to_completion_with_scope(
        tokenizer: DynTokenizer,
        token_ids: Vec<u32>,
        decode_options: TextDecodeOptions,
        stop_scope: Option<StopStringScope>,
    ) -> crate::output::CollectedTextOutput {
        let prompt: Arc<[u32]> = Arc::from([]);
        let raw_stream = stream::iter(vec![Ok(GenerateOutput::for_test(
            Some(prompt),
            token_ids,
            Some(FinishReason::Length),
        ))]);
        decoded_text_event_stream(
            "test-scope".into(),
            tokenizer,
            raw_stream,
            decode_options,
            false,
            stop_scope,
        )
        .collect_output()
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn stop_string_in_reasoning_is_ignored_until_reasoning_ends() {
        let mut token_ids = ascii_tokens("abcTESTdef");
        token_ids.push(TEST_THINK_END);
        token_ids.extend(ascii_tokens("123TEST45"));

        let output = run_to_completion_with_scope(
            scoped_tokenizer(false),
            token_ids,
            opts(&["TEST"], 0),
            Some(reasoning_stop_scope(true)),
        )
        .await;

        assert_eq!(output.text, "abcTESTdef</think>123");
        assert!(output.finish_reason.is_stop());
    }

    #[tokio::test]
    async fn stop_string_only_in_reasoning_does_not_stop_request() {
        let mut token_ids = ascii_tokens("abcZQ7def");
        token_ids.push(TEST_THINK_END);
        token_ids.extend(ascii_tokens("123</FINAL>"));

        let output = run_to_completion_with_scope(
            scoped_tokenizer(false),
            token_ids,
            opts(&["ZQ7"], 0),
            Some(reasoning_stop_scope(true)),
        )
        .await;

        assert_eq!(output.text, "abcZQ7def</think>123</FINAL>");
        assert_eq!(output.finish_reason, FinishReason::Length);
    }

    #[tokio::test]
    async fn stop_string_cannot_span_reasoning_end_marker() {
        let mut token_ids = ascii_tokens("abc");
        token_ids.push(TEST_THINK_END);
        token_ids.extend(ascii_tokens("dxcd"));

        let output = run_to_completion_with_scope(
            scoped_tokenizer(true),
            token_ids,
            opts(&["cd"], 0),
            Some(reasoning_stop_scope(true)),
        )
        .await;

        assert_eq!(output.text, "abcdx");
        assert!(output.finish_reason.is_stop());
    }

    #[tokio::test]
    async fn stop_scope_without_reasoning_start_keeps_existing_behavior() {
        let output = run_to_completion_with_scope(
            scoped_tokenizer(false),
            ascii_tokens("hello"),
            opts(&["ll"], 0),
            Some(reasoning_stop_scope(false)),
        )
        .await;

        assert_eq!(output.text, "he");
        assert!(output.finish_reason.is_stop());
    }

    #[test]
    fn stop_string_from_respects_minimum_match_start() {
        let stops = vec!["cd".to_string()];
        assert_eq!(
            matches_stop_string_from(&stops, "abcdxcd", 1, 3),
            Some((0, 5))
        );
        assert_eq!(matches_stop_string_from(&stops, "abcd", 1, 3), None);
    }
}
