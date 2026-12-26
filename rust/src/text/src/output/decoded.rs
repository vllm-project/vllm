// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::VecDeque;
use std::mem::take;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, ready};

use futures::{Stream, StreamExt as _};
use serde::{Deserialize, Serialize};
use tracing::{debug, trace};
use vllm_engine_core_client::AbortCause;
use vllm_engine_core_client::protocol::output::{AuxObject, RequestSpecDecodeMetrics, StopReason};
use vllm_engine_core_client::protocol::sampling_mask::SamplingMask;
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_llm::{
    AuxOutputRows, BoxGenerateOutputStream, FinishReason, GenerateOutput, PromptCacheUsage,
    RequestTimestamps, TokenUsage, WeightVersionSpan, WeightVersions,
};
use vllm_tokenizer::{DecodedText, DynTokenizer, IncrementalDecoder};

use super::logprobs::{
    DecodedLogprobs, DecodedPromptLogprobs, decode_position_logprobs, decode_prompt_logprobs,
};
use super::stop_string::StopStringMatcher;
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

impl Finished {
    /// End the request at its `output_token_count`-th token, which completed
    /// `stop_str`, dropping what describes the tokens after it.
    pub fn cut_at_stop_string(
        &mut self,
        output_token_count: usize,
        stop_str: String,
    ) -> crate::Result<()> {
        let num_cut = self.usage.output_token_count - output_token_count;
        self.usage.output_token_count = output_token_count;
        self.finish_reason = FinishReason::Stop(Some(StopReason::Text(stop_str)));
        if let Some(spans) = &mut self.weight_versions {
            spans.retain(|span| span.start < output_token_count);
            if let Some(last) = spans.last_mut() {
                last.end = last.end.min(output_token_count);
            } else {
                // No token left has a label.
                self.weight_versions = None;
            }
        }
        if let Some(rows) = &mut self.routed_experts {
            // Like Python's `_trim_surplus_tokens`, drop the routed-expert
            // rows of the cut tokens from the end.
            let row_count = rows.shape.first().copied().unwrap_or(0);
            rows.truncate_rows(row_count.saturating_sub(num_cut))
                .map_err(vllm_llm::Error::from)?;
        }
        Ok(())
    }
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

impl SampledDelta {
    /// Append the samples of a later engine output.
    fn append(&mut self, later: Self) {
        if self.token_ids.is_empty() {
            *self = later;
            return;
        }
        self.timestamp = later.timestamp;
        self.token_ids.extend(later.token_ids);
        if let Some(later) = later.logprobs {
            self.logprobs
                .get_or_insert_with(|| DecodedLogprobs { positions: vec![] })
                .positions
                .extend(later.positions);
        }
        if let Some(later) = later.sampling_mask {
            self.sampling_mask.get_or_insert_default().rows.extend(later.rows);
        }
    }

    /// Keep the first `num_tokens` samples.
    pub fn truncate(&mut self, num_tokens: usize) {
        self.token_ids.truncate(num_tokens);
        if let Some(logprobs) = &mut self.logprobs {
            logprobs.positions.truncate(num_tokens);
        }
        if let Some(mask) = &mut self.sampling_mask {
            mask.rows.truncate(num_tokens);
        }
    }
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
    fn push_token(&mut self, _token_id: u32) -> vllm_tokenizer::Result<()> {
        Ok(())
    }

    fn preview_token(&mut self, _token_id: u32) -> vllm_tokenizer::Result<String> {
        Ok(String::new())
    }

    fn next_chunk(&mut self) -> Option<DecodedText> {
        None
    }

    fn flush(&mut self) -> vllm_tokenizer::Result<(Option<DecodedText>, DecodedText)> {
        Ok((None, DecodedText::default()))
    }
}

/// Decoded text of one request, as a stream of [`DecodedTextEvent`].
///
/// A consumer that finds the end of the output itself can [`finish`] it.
///
/// [`finish`]: Self::finish
pub struct DecodedTextStream {
    /// The engine's outputs, `None` once the request has ended.
    raw_stream: Option<BoxGenerateOutputStream>,
    request_id: String,
    tokenizer: DynTokenizer,
    decode_options: TextDecodeOptions,
    /// Whether to return one update per engine output rather than a single
    /// final one.
    intermediate: bool,
    /// Created at the first output, which carries the prompt.
    decoder: Option<Box<dyn IncrementalDecoder>>,
    stop_matcher: Option<StopStringMatcher>,
    /// What the last engine output gave and is not returned yet.
    events: VecDeque<crate::Result<DecodedTextEvent>>,
    /// Text and samples not in an event yet.
    decoded: DecodedText,
    sampled: SampledDelta,
    /// Length of all released text.
    output_text_len: usize,
    totals: OutputTotals,
}

/// Convert the output token stream from the `vllm_llm` layer into incrementally
/// decoded text.
pub fn decoded_text_event_stream(
    request_id: String,
    tokenizer: DynTokenizer,
    raw_stream: impl Stream<Item = vllm_llm::Result<GenerateOutput>> + Send + 'static,
    mut decode_options: TextDecodeOptions,
    intermediate: bool,
) -> DecodedTextStream {
    let stop_matcher = decode_options
        .stop_strings
        .take()
        .filter(|stops| !stops.is_empty())
        .map(|stops| StopStringMatcher::new(stops, decode_options.include_stop_str_in_output));
    DecodedTextStream {
        raw_stream: Some(raw_stream.boxed()),
        request_id,
        tokenizer,
        decode_options,
        intermediate,
        decoder: None,
        stop_matcher,
        events: VecDeque::new(),
        decoded: DecodedText::default(),
        sampled: SampledDelta::default(),
        output_text_len: 0,
        totals: OutputTotals::default(),
    }
}

impl Stream for DecodedTextStream {
    type Item = crate::Result<DecodedTextEvent>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some(event) = this.events.pop_front() {
                return Poll::Ready(Some(event));
            }
            let Some(raw_stream) = &mut this.raw_stream else {
                return Poll::Ready(None);
            };
            let result = match ready!(raw_stream.poll_next_unpin(cx)) {
                Some(Ok(output)) => this.decode(output),
                Some(Err(error)) => Err(error.into()),
                None => Err(Error::StreamClosedBeforeTerminalOutput {
                    request_id: this.request_id.clone(),
                }),
            };
            if let Err(error) = result {
                this.raw_stream = None;
                this.events.push_back(Err(error));
            }
        }
    }
}

impl DecodedTextStream {
    /// A stream of hand-built events for tests, with no request behind it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn for_test(events: impl IntoIterator<Item = DecodedTextEvent>) -> Self {
        Self {
            raw_stream: None,
            events: events.into_iter().map(Ok).collect(),
            ..decoded_text_event_stream(
                "test".to_string(),
                Arc::new(vllm_tokenizer::UnavailableTokenizer::new(0)),
                futures::stream::empty(),
                TextDecodeOptions::default(),
                true,
            )
        }
    }

    /// End the request after the updates returned so far, as a normal finish,
    /// and return its terminal metadata.
    ///
    /// For a request with intermediate updates whose final update has not been
    /// returned. To end inside the last returned update, cut the result, or the
    /// metadata the final update already carries, with
    /// [`Finished::cut_at_stop_string`].
    pub fn finish(&mut self) -> crate::Result<Box<Finished>> {
        self.stop_engine();
        self.finished(FinishReason::Stop(None))
    }

    /// Intentionally drop the stream with explicit cause, so that the engine core
    /// can distinguish between such normal completion vs an unexpected
    /// early drop.
    fn stop_engine(&mut self) {
        AbortCause::CallerFinished.drop_as(self.raw_stream.take());
    }

    fn finished(&mut self, finish_reason: FinishReason) -> crate::Result<Box<Finished>> {
        take(&mut self.totals).finished(&self.request_id, finish_reason)
    }

    /// Decode one engine output into the events it gives.
    fn decode(&mut self, mut output: GenerateOutput) -> crate::Result<()> {
        self.totals.usage.prompt_cache_usage.merge(output.prompt_cache_usage);

        let progress_only = output.is_progress_only();
        if let Some(remaining) = output.remaining_prefill_tokens.take() {
            self.events.push_back(Ok(DecodedTextEvent::PrefillProgress(remaining)));
            if progress_only {
                return Ok(());
            }
        }

        let text_tokenizer = self.decode_options.detokenize.then_some(&self.tokenizer);
        // If it's the first output, init states and yield `Start` event.
        if self.decoder.is_none() {
            let prompt_token_id_logprobs = output
                .prompt_info
                .as_mut()
                .and_then(|info| info.prompt_token_id_logprobs.take());
            let prompt_token_ids =
                output.prompt_token_ids().expect("first llm output must carry prompt token ids");
            self.totals.usage.prompt_token_count = prompt_token_ids.len();

            self.decoder = Some(match text_tokenizer {
                Some(tokenizer) => tokenizer.clone().create_decode_stream(
                    prompt_token_ids,
                    self.decode_options.skip_special_tokens.unwrap_or(true),
                ),
                None => Box::new(TokenOnlyDecoder),
            });

            self.events.push_back(Ok(DecodedTextEvent::Start {
                prompt_token_ids: prompt_token_ids.clone(),
                prompt_cache_usage: self.totals.usage.prompt_cache_usage,
                prompt_logprobs: output
                    .prompt_logprobs()
                    .map(|logprobs| {
                        decode_prompt_logprobs(text_tokenizer, prompt_token_ids, logprobs)
                    })
                    .transpose()?,
                prompt_token_id_logprobs,
            }));
        }
        let decoder = &mut **self.decoder.as_mut().unwrap();

        // A backend that matched a stop string itself, such as a remote server
        // given the stop strings, ends on the token that completes the string,
        // which stays decodable so that the match below finds it too.
        let suppress_terminal_stop_token = matches!(
            output.finish_reason,
            Some(FinishReason::Stop(None | Some(StopReason::TokenId(_))))
        ) && !self.decode_options.include_stop_str_in_output;
        let decodable_token_ids = if suppress_terminal_stop_token {
            // Match Python V1 token-stop detokenization by keeping the stop token
            // in metadata while excluding it from user-visible text.
            output.token_ids.split_last().map(|(_, rest)| rest).unwrap_or(&[])
        } else {
            &output.token_ids
        };

        let previous_token_count = self.totals.usage.output_token_count;
        let mut stop = None;
        let raw_positions = output.logprobs.as_ref().map(|logprobs| &logprobs.positions[..]);
        let mut positions = Vec::new();
        for (tok_idx, &token_id) in decodable_token_ids.iter().enumerate() {
            // Candidates are previewed on the history before this token.
            if let Some(position) = raw_positions.and_then(|positions| positions.get(tok_idx)) {
                positions.push(decode_position_logprobs(text_tokenizer, decoder, position)?);
            }
            decoder.push_token(token_id)?;
            if let Some(matcher) = &mut self.stop_matcher
                && let Some(chunk) = decoder.next_chunk()
            {
                let can_match =
                    previous_token_count + tok_idx + 1 > self.decode_options.min_tokens as usize;
                let (released, matched) = matcher.push(chunk, can_match);
                self.decoded.append(released);
                if let Some(stop_str) = matched {
                    stop = Some((tok_idx + 1, stop_str));

                    break;
                }
            }
        }
        // A suppressed terminal stop token adds no text: its candidates are
        // previewed on the final history.
        if stop.is_none()
            && let Some(raw_positions) = raw_positions
        {
            for position in &raw_positions[positions.len()..] {
                positions.push(decode_position_logprobs(text_tokenizer, decoder, position)?);
            }
        }

        let ended = stop.is_some() || output.finished();
        if ended {
            // Flush any remaining buffered text.
            let (last_chunk, full_decoded) = decoder.flush()?;
            if let Some(matcher) = &mut self.stop_matcher {
                self.decoded.append(matcher.flush());
            }
            if let Some(mut chunk) = last_chunk {
                // Past the cut, only the token records are kept.
                if stop.is_some() {
                    chunk.truncate(0);
                }
                self.decoded.append(chunk);
            }
            let text_len = self.output_text_len + self.decoded.text.len();
            trace!(
                full_text = &full_decoded.text[..text_len],
                "request finished with terminal decoded text"
            );
        } else if self.intermediate
            && let Some(chunk) = decoder.next_chunk()
        {
            // Coalesce output per nonterminal engine update; terminal updates flush above.
            self.decoded.append(chunk);
        }

        let mut sampled = SampledDelta {
            timestamp: output.timestamps.last_token_ts,
            token_ids: take(&mut output.token_ids),
            // At a stop-string match, `positions` already ends at the matching token.
            logprobs: output.logprobs.is_some().then_some(DecodedLogprobs { positions }),
            sampling_mask: output.sampling_mask.take(),
        };
        let finish_reason = output.finish_reason.take();
        self.totals.append(output, &sampled);
        let finished = match stop {
            Some((num_tokens, stop_str)) => {
                self.stop_engine();
                sampled.truncate(num_tokens);
                let mut finished = self.finished(FinishReason::Stop(None))?;
                finished.cut_at_stop_string(previous_token_count + num_tokens, stop_str)?;
                Some(finished)
            }
            None => finish_reason.map(|reason| self.finished(reason)).transpose()?,
        };
        self.sampled.append(sampled);

        if self.intermediate || ended {
            self.output_text_len += self.decoded.text.len();
            if let Some(finished) = &finished {
                debug!(
                    finish_reason = ?finished.finish_reason,
                    text_length_bytes = self.output_text_len,
                    output_token_count = finished.usage.output_token_count,
                    "request finished with terminal output"
                );
                self.raw_stream = None;
            }
            self.events.push_back(Ok(DecodedTextEvent::TextDelta {
                decoded: take(&mut self.decoded),
                sampled: take(&mut self.sampled),
                finished,
            }));
        }
        Ok(())
    }
}

/// What the engine outputs of a request report about it, for its [`Finished`].
#[derive(Default)]
struct OutputTotals {
    usage: TokenUsage,
    weight_versions: WeightVersions,
    routed_experts: AuxOutputRows,
    /// Rows received so far, checked against the token count at the end.
    sampling_mask_row_count: Option<usize>,
    // From the last output alone.
    kv_transfer_params: Option<Box<serde_json::Value>>,
    ec_transfer_params: Option<Box<serde_json::Value>>,
    spec_decode_metrics: Option<Box<RequestSpecDecodeMetrics>>,
    aux_objects: Option<Vec<AuxObject>>,
    timestamps: RequestTimestamps,
}

impl OutputTotals {
    /// Add one output, whose samples are already taken into `sampled`.
    fn append(&mut self, output: GenerateOutput, sampled: &SampledDelta) {
        self.usage.output_token_count += sampled.token_ids.len();
        self.weight_versions.append(output.weight_versions);
        self.routed_experts.append(output.routed_experts);
        if let Some(mask) = &sampled.sampling_mask {
            *self.sampling_mask_row_count.get_or_insert_default() += mask.rows.len();
        }
        self.kv_transfer_params = output.kv_transfer_params;
        self.ec_transfer_params = output.ec_transfer_params;
        self.spec_decode_metrics = output.spec_decode_metrics;
        self.aux_objects = output.aux_objects;
        self.timestamps = output.timestamps;
    }

    fn finished(
        self,
        request_id: &str,
        finish_reason: FinishReason,
    ) -> crate::Result<Box<Finished>> {
        if let Some(row_count) = self.sampling_mask_row_count
            && row_count != self.usage.output_token_count
        {
            return Err(vllm_llm::Error::SamplingMaskTokenCountMismatch {
                request_id: request_id.to_owned(),
                token_count: self.usage.output_token_count,
                row_count,
            }
            .into());
        }
        Ok(Box::new(Finished {
            usage: self.usage,
            finish_reason,
            kv_transfer_params: self.kv_transfer_params,
            ec_transfer_params: self.ec_transfer_params,
            spec_decode_metrics: self.spec_decode_metrics.map(|metrics| *metrics),
            weight_versions: self.weight_versions.spans(),
            routed_experts: self.routed_experts.concat()?.map(Box::new),
            aux_objects: self.aux_objects,
            timestamps: self.timestamps,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll};

    use futures::{Stream, StreamExt as _, stream};
    use vllm_engine_core_client::AbortCause;
    use vllm_engine_core_client::protocol::logprobs::{Logprobs, PositionLogprobs, TokenLogprob};
    use vllm_llm::GenerateOutput;
    use vllm_tokenizer::test_utils::{PanickingTokenizer, TestTokenizer};
    use vllm_tokenizer::{TokenAnchor, TokenAttribution};

    use super::*;
    use crate::backend::hf::{HfTextBackend, ResolvedModelFiles};
    use crate::backend::{GenerationConfigMode, TextBackend as _};
    use crate::output::TextOutputStreamExt as _;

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
        decoded_text_event_stream("test".into(), tokenizer, raw_stream, decode_options, false)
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
        )
        .collect_output()
        .await
        .unwrap_err();

        assert!(matches!(
            error,
            crate::Error::Llm(vllm_llm::Error::SamplingMaskTokenCountMismatch {
                token_count: 2,
                row_count: 1,
                ..
            })
        ));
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
                        spec_decode_metrics: Some(Box::new(RequestSpecDecodeMetrics {
                            num_spec_tokens: 2,
                            histogram: vec![0, 1, 0],
                            num_draft_tokens: 2,
                            ..Default::default()
                        })),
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
            decode_prompt_logprobs(Some(&tokenizer), &prompt, &logprobs(&prompt[1..])).unwrap();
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
        )
        .collect_output()
        .await
        .unwrap();

        assert_eq!(output.text, "he");
        assert!(output.finish_reason.is_stop());
        assert_eq!(output.timestamps, timestamps);
        assert_eq!(
            *dropped_cause.lock().unwrap(),
            Some(AbortCause::CallerFinished)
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

    /// Text is held only while it may begin a stop string.
    #[tokio::test]
    async fn stream_stop_string_holds_only_a_possible_beginning() {
        // Output decoded one byte per update, and the text each update releases.
        for (stops, include, output, deltas, stopped) in [
            (&["</block>"][..], false, "no</block>", "n|o||||||||", true),
            // A false start is released once it cannot continue.
            (&["</block>"], false, "a<b>", "a||<b|>|", false),
            // Multibyte characters are held whole, only when they match.
            (&["끝"], false, "AB끝", "A|B|||", true),
            (&["끝!"], false, "A끝?", "A||||끝?|", false),
            // A longer false start gives way to a shorter one inside it.
            (&["aab"], false, "aaab", "||a|", true),
            (&["abcd", "bcxy"], false, "abcx!", "|||a|bcx!|", false),
            (&["abcd", "bce"], false, "abce", "|||a", true),
            // The rest of the held text is released at the end.
            (&["</block>"], false, "a</b", "a||||</b", false),
            (&["ab"], true, "xab", "x|a|b", true),
        ] {
            let mut outputs = vec![GenerateOutput::for_test(Some(Arc::from([])), vec![], None)];
            outputs.extend(
                ascii_tokens(output)
                    .into_iter()
                    .map(|id| GenerateOutput::for_test(None, vec![id], None)),
            );
            outputs.push(GenerateOutput::for_test(
                None,
                vec![],
                Some(FinishReason::Length),
            ));
            let options = TextDecodeOptions {
                include_stop_str_in_output: include,
                ..opts(stops, 0)
            };

            let mut actual = Vec::new();
            let mut finish_reason = None;
            for event in run_intermediate(outputs, options).await {
                if let DecodedTextEvent::TextDelta {
                    decoded, finished, ..
                } = event
                {
                    actual.push(decoded.text);
                    finish_reason = finished.map(|finished| finished.finish_reason);
                }
            }
            assert_eq!(actual[1..].join("|"), deltas, "{stops:?} {output:?}");
            assert_eq!(finish_reason.unwrap().is_stop(), stopped, "{stops:?}");
        }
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
}
