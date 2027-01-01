// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Beam search over per-step generate requests, with the same request surface
//! and results as Python's `BeamSearchOnlineMixin.beam_search`:
//! <https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/generate/beam_search/online.py>
//!
//! Each step scores one token per live beam using the top `2 * beam_width`
//! logprobs, or exact scores for the allowed IDs. Prefix caching reuses the prompt.
//! The hypotheses share one append-only tree of generated tokens, so extending
//! a beam costs one node rather than a copy of its history.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use futures::future::{self, Either, try_join_all};
use futures::stream;
use parking_lot::Mutex;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use vllm_engine_core_client::protocol::output::StopReason;
use vllm_llm::{
    CollectedGenerateOutput, FinishReason, GenerateOutput, GenerateOutputStreamExt as _,
    GeneratePromptInfo, GenerateRequest, Logprobs, PositionLogprobs, TokenLogprob,
};
use vllm_metrics::{METRICS, RenderRequestType};

use crate::error::{Error, Result};
use crate::lower::{EffectiveSampling, PreparedTextRequest, resolve_max_tokens};
use crate::output::{TextDecodeOptions, decoded_text_event_stream};
use crate::request::{SamplingParams, TextRequest};
use crate::{TextLlm, TextOutputStream};

/// Parameters that only beam search reads; the rest come from the request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeamSearchParams {
    /// Number of beams kept at each step, and of sequences returned.
    pub beam_width: NonZeroU32,
    /// Exponent on the number of generated tokens (including a final EOS) that
    /// normalizes a beam's cumulative log-probability when ranking finished
    /// beams, as in Transformers. Values above 0 favor longer beams, below 0
    /// shorter ones.
    pub length_penalty: f64,
}

/// Python's `get_beam_search_score`: the cumulative logprob normalized by the
/// generated length, which counts a terminating EOS. An aborted beam may have
/// no tokens. A power that underflows to 0 ranks a negative sum last.
fn beam_score(num_generated_tokens: u32, cum_logprob: f64, length_penalty: f64) -> f64 {
    let denominator = f64::from(num_generated_tokens.max(1)).powf(length_penalty);
    if denominator == 0.0 {
        return if cum_logprob < 0.0 {
            f64::NEG_INFINITY
        } else {
            0.0
        };
    }
    cum_logprob / denominator
}

/// Sort key that ranks NaN last, as NumPy's `argsort` does, and ties -0.0
/// with 0.0, as Python's comparisons do.
fn rank_key(value: f64) -> f64 {
    if value.is_nan() {
        f64::NEG_INFINITY
    } else {
        // `total_cmp` orders -0.0 before 0.0; adding 0.0 turns -0.0 into 0.0.
        value + 0.0
    }
}

fn compare_token_scores(a: &TokenLogprob, b: &TokenLogprob) -> std::cmp::Ordering {
    rank_key(f64::from(b.logprob))
        .total_cmp(&rank_key(f64::from(a.logprob)))
        .then(a.token_id.cmp(&b.token_id))
}

/// Entry indices of a step's top `limit` tokens, best first. Entry 0 is the
/// step's sampled token, not a candidate, and entries past the top `limit`
/// only carry requested logprobs. The engine's top-k leaves the order of equal
/// logprobs unspecified, so ties go to the lower token ID, as greedy sampling's
/// argmax does: a width-1 search decodes greedily unless more tokens tie for
/// the top than the top-k holds.
fn ranked_candidates(position: &PositionLogprobs, limit: usize) -> Vec<usize> {
    let mut ranked = (1..position.entries.len()).take(limit).collect::<Vec<_>>();
    ranked.sort_by(|&a, &b| compare_token_scores(&position.entries[a], &position.entries[b]));
    ranked
}

/// Exact-ID rows contain the sampled token, the requested IDs in request
/// order, and possibly padding from other requests in the batch. Beam search
/// and its output logprobs both need the allowed alternatives in score order.
fn rank_allowed_logprobs(position: &mut PositionLogprobs, ids: &[u32]) -> Result<()> {
    let entries = &mut position.entries;
    if !entries
        .get(1..=ids.len())
        .is_some_and(|row| row.iter().map(|e| e.token_id).eq(ids.iter().copied()))
    {
        return Err(Error::MissingBeamAllowlistScores);
    }
    entries.truncate(1 + ids.len());
    // Entry zero is reserved for the sampled token throughout PositionLogprobs.
    entries.extract_if(1.., |entry| !entry.logprob.is_finite()).for_each(drop);
    entries[1..].sort_unstable_by(compare_token_scores);
    // Exact-ID columns carry scores, but no vocabulary ranks.
    for entry in &mut entries[1..] {
        entry.rank = 0;
    }
    Ok(())
}

/// Index of a [`Node`] in [`BeamSearch::nodes`].
type NodeId = u32;

/// One generated token. A hypothesis is the path from its leaf to the root.
#[derive(Debug)]
struct Node {
    parent: Option<NodeId>,
    token_id: u32,
    /// This token, then the step's top-k, cut to what the response returns:
    /// ranking needs no more than the cumulative logprob.
    logprobs: Option<PositionLogprobs>,
}

/// A search hypothesis: a path in the token tree and its running score inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Hypothesis {
    /// Last generated token, `None` before the first step.
    leaf: Option<NodeId>,
    /// Generated tokens, including a terminating EOS.
    len: u32,
    cum_logprob: f64,
    /// The EOS token that finished the hypothesis.
    eos: Option<u32>,
}

impl Hypothesis {
    const ROOT: Self = Self {
        leaf: None,
        len: 0,
        cum_logprob: 0.0,
        eos: None,
    };
}

/// A returned beam, best first.
#[derive(Debug, PartialEq)]
struct FinishedBeam {
    token_ids: Vec<u32>,
    /// One position per returned token, when the request asked for logprobs.
    logprobs: Option<Logprobs>,
    finish_reason: FinishReason,
}

/// The searches in progress, by external request ID. A search spans many step
/// requests, so an abort by that ID can arrive between two steps, when no step
/// request is in flight; it then cancels the search itself.
#[derive(Default)]
pub(crate) struct BeamSearches {
    next_key: AtomicU64,
    searches: Mutex<HashMap<u64, (String, CancellationToken)>>,
}

impl BeamSearches {
    /// Cancel the searches with these external IDs, or every search if none
    /// are given.
    pub(crate) fn abort(&self, external_ids: &[String]) {
        for (external_id, cancel) in self.searches.lock().values() {
            if external_ids.is_empty() || external_ids.contains(external_id) {
                cancel.cancel();
            }
        }
    }

    /// Register a search until the returned guard drops.
    fn register(&self, external_id: String) -> RegisteredBeamSearch<'_> {
        let key = self.next_key.fetch_add(1, Ordering::Relaxed);
        let cancel = CancellationToken::new();
        self.searches.lock().insert(key, (external_id, cancel.clone()));
        RegisteredBeamSearch {
            searches: self,
            key,
            cancel,
        }
    }
}

struct RegisteredBeamSearch<'a> {
    searches: &'a BeamSearches,
    key: u64,
    cancel: CancellationToken,
}

impl Drop for RegisteredBeamSearch<'_> {
    fn drop(&mut self) {
        self.searches.searches.lock().remove(&self.key);
    }
}

/// The state of one search: live beams, the best finished hypotheses, and the
/// token tree they share.
#[derive(Debug)]
struct BeamSearch {
    beam_width: usize,
    length_penalty: f64,
    eos_token_ids: Vec<u32>,
    ignore_eos: bool,
    include_stop_str_in_output: bool,
    /// Logprob entries kept per generated token (the token and the requested
    /// top-k), or `None` when the request asked for no logprobs.
    kept_logprobs: Option<usize>,
    nodes: Vec<Node>,
    live: Vec<Hypothesis>,
    /// At most `beam_width`, best first, ties in finishing order. A finished
    /// hypothesis never changes score, so one ranked below `beam_width` others
    /// can never be returned and is dropped at once.
    finished: Vec<Hypothesis>,
    aborted: bool,
}

/// A live beam extended by one top-k entry of its step.
struct Candidate {
    cum_logprob: f64,
    beam: usize,
    entry: usize,
}

impl BeamSearch {
    fn new(
        beam_width: usize,
        length_penalty: f64,
        eos_token_ids: Vec<u32>,
        ignore_eos: bool,
        include_stop_str_in_output: bool,
        kept_logprobs: Option<usize>,
    ) -> Self {
        Self {
            beam_width,
            length_penalty,
            eos_token_ids,
            ignore_eos,
            include_stop_str_in_output,
            kept_logprobs,
            nodes: Vec::new(),
            live: vec![Hypothesis::ROOT],
            finished: Vec::new(),
            aborted: false,
        }
    }

    /// The nodes of `leaf`'s path, leaf first.
    fn path(&self, leaf: Option<NodeId>) -> impl Iterator<Item = &Node> {
        std::iter::successors(leaf, |&id| self.nodes[id as usize].parent)
            .map(|id| &self.nodes[id as usize])
    }

    /// The generated tokens of `leaf`'s path, root first, appended to `out`.
    fn extend_with_path(&self, leaf: Option<NodeId>, out: &mut Vec<u32>) {
        let start = out.len();
        out.extend(self.path(leaf).map(|node| node.token_id));
        out[start..].reverse();
    }

    fn push_node(
        &mut self,
        parent: Option<NodeId>,
        position: &PositionLogprobs,
        entry: usize,
    ) -> NodeId {
        let chosen = &position.entries[entry];
        let logprobs = self.kept_logprobs.map(|kept| PositionLogprobs {
            // The chosen token replaces the step's sampled token.
            entries: (std::iter::once(chosen).chain(&position.entries[1..]))
                .take(kept)
                .cloned()
                .collect(),
        });
        let id = NodeId::try_from(self.nodes.len()).expect("beam search tree overflow");
        self.nodes.push(Node {
            parent,
            token_id: chosen.token_id,
            logprobs,
        });
        id
    }

    fn score(&self, hypothesis: &Hypothesis) -> f64 {
        rank_key(beam_score(
            hypothesis.len,
            hypothesis.cum_logprob,
            self.length_penalty,
        ))
    }

    /// Record a hypothesis that ended with an EOS token, if it ranks among the
    /// best `beam_width` finished ones.
    fn finish(&mut self, beam: Hypothesis, position: &PositionLogprobs, entry: usize) {
        let token_id = position.entries[entry].token_id;
        let mut hypothesis = Hypothesis {
            leaf: None,
            len: beam.len + 1,
            cum_logprob: beam.cum_logprob + f64::from(position.entries[entry].logprob),
            eos: Some(token_id),
        };
        let score = self.score(&hypothesis);
        // After every equal or better one, so ties keep finishing order.
        let index = self.finished.partition_point(|other| self.score(other) >= score);
        if index >= self.beam_width {
            return;
        }
        hypothesis.leaf = Some(self.push_node(beam.leaf, position, entry));
        self.finished.insert(index, hypothesis);
        self.finished.truncate(self.beam_width);
    }

    fn step(&mut self, positions: &[PositionLogprobs]) {
        let limit = 2 * self.beam_width;
        self.advance(positions, |position| ranked_candidates(position, limit));
    }

    /// Advance each live beam using the ranked candidate indices for its row.
    /// EOS finishes a hypothesis; the best remaining hypotheses stay live.
    fn advance<I: IntoIterator<Item = usize>>(
        &mut self,
        positions: &[PositionLogprobs],
        ranked: impl Fn(&PositionLogprobs) -> I,
    ) {
        let live = std::mem::take(&mut self.live);
        let mut candidates = Vec::new();
        for (beam_index, (beam, position)) in live.iter().zip(positions).enumerate() {
            for entry in ranked(position) {
                let token_logprob = &position.entries[entry];
                if !self.ignore_eos && self.eos_token_ids.contains(&token_logprob.token_id) {
                    self.finish(*beam, position, entry);
                } else {
                    candidates.push(Candidate {
                        cum_logprob: beam.cum_logprob + f64::from(token_logprob.logprob),
                        beam: beam_index,
                        entry,
                    });
                }
            }
        }

        // Stable, so ties keep beam order, then candidate order.
        candidates.sort_by(|a, b| rank_key(b.cum_logprob).total_cmp(&rank_key(a.cum_logprob)));
        candidates.truncate(self.beam_width);
        self.live = candidates
            .into_iter()
            .map(|candidate| {
                let parent = &live[candidate.beam];
                let position = &positions[candidate.beam];
                Hypothesis {
                    leaf: Some(self.push_node(parent.leaf, position, candidate.entry)),
                    len: parent.len + 1,
                    cum_logprob: candidate.cum_logprob,
                    eos: None,
                }
            })
            .collect();
    }

    /// The best `beam_width` of the finished and live hypotheses, finished
    /// first on ties, as Python sorts them.
    fn into_beams(self) -> Vec<FinishedBeam> {
        let mut ranked = self.finished.iter().chain(&self.live).collect::<Vec<_>>();
        ranked.sort_by(|a, b| self.score(b).total_cmp(&self.score(a)));
        ranked.truncate(self.beam_width);
        ranked.into_iter().map(|hypothesis| self.beam(hypothesis)).collect()
    }

    fn beam(&self, hypothesis: &Hypothesis) -> FinishedBeam {
        let mut nodes = self.path(hypothesis.leaf).collect::<Vec<_>>();
        nodes.reverse();
        let finish_reason = match hypothesis.eos {
            Some(token_id) => {
                if !self.include_stop_str_in_output {
                    nodes.pop();
                }
                FinishReason::Stop(Some(StopReason::TokenId(token_id)))
            }
            None if self.aborted => FinishReason::Abort,
            None => FinishReason::Length,
        };
        FinishedBeam {
            token_ids: nodes.iter().map(|node| node.token_id).collect(),
            logprobs: self.kept_logprobs.is_some().then(|| Logprobs {
                positions: (nodes.iter())
                    .map(|node| node.logprobs.clone().expect("kept logprobs"))
                    .collect(),
            }),
            finish_reason,
        }
    }
}

/// Reject request values beam search cannot honor. A caller that renders the
/// request itself, like chat, checks before rendering, so a rejected request
/// fetches and processes no media.
pub fn validate_beam_search_request(
    sampling_params: &SamplingParams,
    decode_options: &TextDecodeOptions,
) -> Result<()> {
    let SamplingParams {
        // Read by beam search.
        temperature: _,
        max_tokens: _,
        logprobs,
        ignore_eos: _,
        // Like Python, the per-step requests never apply the watermark.
        watermarking: _,
        // Only affects streaming, which beam search does not do.
        stream_interval: _,
        // Forwarded to every per-step request.
        skip_reading_prefix_cache: _,
        top_p,
        top_k,
        seed,
        min_tokens,
        thinking_token_budget,
        prompt_logprobs,
        prompt_logprob_token_ids,
        prompt_logprob_start,
        min_p,
        frequency_penalty,
        presence_penalty,
        repetition_penalty,
        repetition_detection,
        stop_token_ids,
        logit_bias,
        allowed_token_ids,
        bad_words,
        bad_words_token_ids,
        logprob_token_ids,
        structured_outputs,
        routed_experts_prompt_start,
        vllm_xargs,
    } = sampling_params;

    if let Some(ids) = allowed_token_ids {
        if ids.is_empty() {
            return Err(crate::error::TokenIdsError::EmptyAllowedTokenIds.into());
        }
        crate::lower::logprobs::validate_logprob_token_ids(None, Some(ids))?;
        if let Some(count) = logprobs {
            crate::lower::logprobs::validate_logprobs_count_sign(*count, "logprobs")?;
        }
    }
    let unsupported = [
        ("top_p", top_p.is_some_and(|value| value != 1.0)),
        ("top_k", top_k.is_some_and(|value| value != 0)),
        ("seed", seed.is_some()),
        ("min_tokens", min_tokens.is_some_and(|value| value != 0)),
        (
            "thinking_token_budget",
            thinking_token_budget.is_some_and(|value| value != -1),
        ),
        ("prompt_logprobs", prompt_logprobs.is_some()),
        (
            "prompt_logprob_token_ids",
            prompt_logprob_token_ids.is_some(),
        ),
        ("prompt_logprob_start", prompt_logprob_start.is_some()),
        ("min_p", min_p.is_some_and(|value| value != 0.0)),
        (
            "frequency_penalty",
            frequency_penalty.is_some_and(|value| value != 0.0),
        ),
        (
            "presence_penalty",
            presence_penalty.is_some_and(|value| value != 0.0),
        ),
        (
            "repetition_penalty",
            repetition_penalty.is_some_and(|value| value != 1.0),
        ),
        (
            "repetition_detection",
            repetition_detection.as_ref().is_some_and(|params| !params.is_disabled()),
        ),
        (
            "stop_token_ids",
            stop_token_ids.as_ref().is_some_and(|ids| !ids.is_empty()),
        ),
        (
            "logit_bias",
            logit_bias.as_ref().is_some_and(|bias| !bias.is_empty()),
        ),
        (
            "bad_words",
            bad_words.as_ref().is_some_and(|words| !words.is_empty()),
        ),
        (
            "bad_words_token_ids",
            bad_words_token_ids.as_ref().is_some_and(|ids| !ids.is_empty()),
        ),
        ("logprob_token_ids", logprob_token_ids.is_some()),
        ("structured_outputs", structured_outputs.is_some()),
        (
            "routed_experts_prompt_start",
            routed_experts_prompt_start.is_some(),
        ),
        (
            "vllm_xargs",
            vllm_xargs.as_ref().is_some_and(|args| !args.is_empty()),
        ),
        (
            "stop",
            (decode_options.stop_strings.as_ref()).is_some_and(|stops| !stops.is_empty()),
        ),
    ];
    match unsupported.into_iter().find(|(_, set)| *set) {
        Some((param, _)) => Err(Error::UnsupportedWithBeamSearch { param }),
        None => Ok(()),
    }
}

/// Sampling parameters of every per-step request. The neutral values are
/// explicit so generation config defaults do not apply, as in Python.
///
/// Without an allowlist, each step asks for the top `2 * beam_width`
/// logprobs, or the requested number if larger. Python asks for the former only, so it
/// returns fewer logprobs than requested when `logprobs > 2 * beam_width`.
///
/// The top-k search only considers the returned alternatives, excluding the
/// sampled entry, so the search is deterministic. The temperature is still
/// passed on: it changes the ranking only when the engine returns processed
/// logprobs.
fn step_sampling_params(request: &SamplingParams, beam_width: NonZeroU32) -> SamplingParams {
    let candidates = beam_width.get().saturating_mul(2).try_into().unwrap_or(i32::MAX);
    let logprobs = match request.logprobs {
        // `-1` (the whole vocabulary) is validated like any other request.
        Some(requested) if requested < 0 => requested,
        Some(requested) => requested.max(candidates),
        None => candidates,
    };
    SamplingParams {
        temperature: request.temperature,
        watermarking: Some(false),
        max_tokens: Some(1),
        // With an allowlist the requested count only truncates the response.
        // The engine scores the explicit IDs, independently of its top-k limit.
        logprobs: request.allowed_token_ids.is_none().then_some(logprobs),
        allowed_token_ids: request.allowed_token_ids.clone(),
        skip_reading_prefix_cache: request.skip_reading_prefix_cache,
        ..SamplingParams::neutral()
    }
}

/// A beam search ready to run: validated, lowered with the per-step sampling
/// parameters, and with its token budget resolved.
#[derive(Debug)]
pub struct PreparedBeamSearch {
    text_request: TextRequest,
    /// Every step request copies this one, with the beam's tokens appended to
    /// the prompt.
    step_template: GenerateRequest,
    sampling: EffectiveSampling,
    search: BeamSearch,
}

impl PreparedBeamSearch {
    /// The search's sampling values: the step requests' values, with the
    /// search's own token budget.
    pub fn effective_sampling(&self) -> EffectiveSampling {
        self.sampling
    }
}

/// Beam outputs and the prompt metadata needed to report unfilled choices.
pub struct BeamSearchOutput<S, P> {
    /// Finished streams in score order, or a stream reporting an engine error.
    pub beams: Vec<S>,
    /// Set when fewer hypotheses survived than the requested beam width.
    pub unfilled_prompt: Option<P>,
}

impl TextLlm {
    /// Run beam search on a completions request, recording its render
    /// (tokenization) like [`Self::generate_n`].
    ///
    /// Return one finished stream per beam, best first, or one error stream if
    /// a step fails. Dropping the future aborts the in-flight step requests.
    pub async fn beam_search(
        &self,
        request: TextRequest,
        params: BeamSearchParams,
    ) -> Result<BeamSearchOutput<impl TextOutputStream + use<>, Arc<[u32]>>> {
        let render_start = Instant::now();
        let prepared = self.prepare_beam_search(request, params)?;
        METRICS.renderer.observe_request_render_duration(
            &self.served_model_name,
            RenderRequestType::Completion,
            render_start.elapsed(),
        );
        self.beam_search_prepared(prepared).await
    }

    /// Validate the request against the connected engine before rendering its prompt.
    pub fn validate_beam_search_request(
        &self,
        sampling_params: &SamplingParams,
        decode_options: &TextDecodeOptions,
    ) -> Result<()> {
        validate_beam_search_request(sampling_params, decode_options)?;
        if sampling_params.allowed_token_ids.is_some() && !self.llm.info().supports_beam_allowlist {
            return Err(Error::UnsupportedWithBeamSearch {
                param: "allowed_token_ids",
            });
        }
        Ok(())
    }

    /// Check a request with [`Self::validate_beam_search_request`], lower it with
    /// the per-step sampling parameters, and resolve its token budget.
    pub fn prepare_beam_search(
        &self,
        mut request: TextRequest,
        params: BeamSearchParams,
    ) -> Result<PreparedBeamSearch> {
        self.validate_beam_search_request(&request.sampling_params, &request.decode_options)?;
        let BeamSearchParams {
            beam_width,
            length_penalty,
        } = params;

        let sampling_hints = self.processor.backend.sampling_hints()?;
        let mut eos_token_ids = (sampling_hints.primary_eos_token_id.into_iter())
            .chain(sampling_hints.extra_eos_token_ids.iter().copied())
            .collect::<Vec<_>>();
        eos_token_ids.sort_unstable();
        eos_token_ids.dedup();
        let user_max_tokens = request.sampling_params.max_tokens;
        let requested_logprobs = request.sampling_params.logprobs;
        let ignore_eos = request.sampling_params.ignore_eos;
        request.sampling_params = step_sampling_params(&request.sampling_params, beam_width);

        let prepared = self.processor.prepare(request)?;
        let step_sampling = prepared.effective_sampling();
        let PreparedTextRequest {
            text_request,
            generate_request: mut step_template,
        } = prepared;
        let max_tokens = resolve_max_tokens(
            user_max_tokens,
            sampling_hints.default_max_tokens,
            self.processor.max_model_len(),
            step_template.prompt_token_ids.len() as u32,
        )?;
        let search = BeamSearch::new(
            beam_width.get() as usize,
            length_penalty,
            eos_token_ids,
            ignore_eos,
            text_request.decode_options.include_stop_str_in_output,
            // Keep the chosen token plus the requested alternatives. For an
            // allowlist, completions returns the best n + 1 allowed tokens
            // independently of which token this beam chose.
            requested_logprobs.map(|n| {
                usize::try_from(n).map_or(usize::MAX, |n| {
                    n + 1 + usize::from(step_template.sampling_params.allowed_token_ids.is_some())
                })
            }),
        );
        let step_params = &mut step_template.sampling_params;
        if let Some(mut ids) = step_params.allowed_token_ids.take() {
            ids.sort_unstable();
            ids.dedup();
            // Read scores from the original distribution; masking the logits
            // would change the relative scores of hypotheses across steps.
            step_params.logprob_token_ids = Some(ids);
        }
        Ok(PreparedBeamSearch {
            text_request,
            step_template,
            sampling: EffectiveSampling {
                max_tokens,
                ..step_sampling
            },
            search,
        })
    }

    /// Run a prepared beam search and return one finished stream per beam,
    /// best first, or one error stream if a step fails. Dropping the future
    /// aborts the in-flight step requests.
    pub async fn beam_search_prepared(
        &self,
        PreparedBeamSearch {
            text_request,
            step_template,
            sampling,
            mut search,
        }: PreparedBeamSearch,
    ) -> Result<BeamSearchOutput<impl TextOutputStream + use<>, Arc<[u32]>>> {
        let prompt_token_ids: Arc<[u32]> = step_template.prompt_token_ids.as_slice().into();
        let registered = self.beam_searches.register(step_template.request_id.clone());
        for _ in 0..sampling.max_tokens {
            // Cancellation wins a tie, so no step is submitted after it, and
            // drops the step requests in flight, which aborts them.
            let step = self.run_step(&step_template, &search);
            let Either::Right((step_outputs, _)) =
                future::select(pin!(registered.cancel.cancelled()), pin!(step)).await
            else {
                search.aborted = true;
                break;
            };
            let step_outputs = step_outputs?;

            if let Some(error) = (step_outputs.iter())
                .find(|output| output.finish_reason.is_error())
                .map(|output| output.finish_reason.clone())
            {
                let error_beam = FinishedBeam {
                    token_ids: Vec::new(),
                    logprobs: None,
                    finish_reason: error,
                };
                return Ok(BeamSearchOutput {
                    beams: vec![self.beam_output_stream(
                        &text_request,
                        error_beam,
                        &prompt_token_ids,
                    )],
                    unfilled_prompt: None,
                });
            }
            if step_outputs.iter().any(|output| output.finish_reason.is_abort()) {
                search.aborted = true;
                break;
            }

            let mut positions = step_outputs
                .into_iter()
                .map(|output| {
                    (output.logprobs.and_then(|logprobs| logprobs.positions.into_iter().next()))
                        .ok_or(Error::BeamStepWithoutLogprobs)
                })
                .collect::<Result<Vec<_>>>()?;
            if let Some(ids) = &step_template.sampling_params.logprob_token_ids {
                for position in &mut positions {
                    rank_allowed_logprobs(position, ids)?;
                }
                search.advance(&positions, |position| 1..position.entries.len());
            } else {
                search.step(&positions);
            }
            if search.live.is_empty() {
                break;
            }
        }

        let width = search.beam_width;
        let beams: Vec<_> = search
            .into_beams()
            .into_iter()
            .map(|beam| self.beam_output_stream(&text_request, beam, &prompt_token_ids))
            .collect();
        Ok(BeamSearchOutput {
            unfilled_prompt: (beams.len() < width).then_some(prompt_token_ids),
            beams,
        })
    }

    async fn run_step(
        &self,
        template: &GenerateRequest,
        search: &BeamSearch,
    ) -> Result<Vec<CollectedGenerateOutput>> {
        // Like Python, each step request has its own ID; an abort by the
        // request's ID reaches the search through `BeamSearches` instead.
        let step_id = format!("{}-{}", template.request_id, Uuid::new_v4().simple());
        try_join_all(search.live.iter().enumerate().map(|(index, beam)| {
            let mut prompt_token_ids =
                Vec::with_capacity(template.prompt_token_ids.len() + beam.len as usize);
            prompt_token_ids.extend_from_slice(&template.prompt_token_ids);
            search.extend_with_path(beam.leaf, &mut prompt_token_ids);
            let request = GenerateRequest {
                request_id: format!("{step_id}-beam-{index}"),
                prompt_token_ids,
                // Stamped at submission, like Python.
                arrival_time: None,
                // Like Python, steps keep the request's `data_parallel_rank`, so
                // a routed request stays on its rank and reuses its prefix cache.
                ..template.clone()
            };
            async move { Ok(self.llm.generate(request).await?.collect_output().await?) }
        }))
        .await
    }

    fn beam_output_stream(
        &self,
        text_request: &TextRequest,
        beam: FinishedBeam,
        prompt_token_ids: &Arc<[u32]>,
    ) -> impl TextOutputStream + use<> {
        let FinishedBeam {
            token_ids,
            logprobs,
            finish_reason,
        } = beam;
        let output = GenerateOutput {
            request_id: text_request.request_id.clone(),
            prompt_info: Some(Box::new(GeneratePromptInfo {
                prompt_token_ids: prompt_token_ids.clone(),
                prompt_logprobs: None,
                prompt_token_id_logprobs: None,
            })),
            token_ids,
            logprobs,
            finish_reason: Some(finish_reason),
            prompt_cache_usage: Default::default(),
            kv_transfer_params: None,
            ec_transfer_params: None,
            sampling_mask: None,
            spec_decode_chunks: Default::default(),
            weight_versions: Default::default(),
            routed_experts: Default::default(),
            aux_objects: None,
            remaining_prefill_tokens: None,
            timestamps: Default::default(),
        };
        let decode_options = TextDecodeOptions {
            // Python's text never includes a terminating EOS. The decoder drops
            // a stopped output's last token only when this is off, so invert it.
            include_stop_str_in_output: !text_request.decode_options.include_stop_str_in_output,
            ..text_request.decode_options.clone()
        };
        decoded_text_event_stream(
            text_request.request_id.clone(),
            self.processor.tokenizer(),
            stream::iter([Ok(output)]),
            decode_options,
            false,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use expect_test::expect;

    use super::*;

    /// A step's logprobs: the sampled token first, then the top-k by rank.
    fn position(entries: &[(u32, f32)]) -> PositionLogprobs {
        PositionLogprobs {
            entries: entries
                .iter()
                .enumerate()
                .map(|(rank, &(token_id, logprob))| TokenLogprob {
                    token_id,
                    logprob,
                    rank: rank.max(1) as u32,
                })
                .collect(),
        }
    }

    #[test]
    fn exact_scores_exclude_padding_and_nonfinite_alternatives() {
        let mut row = position(&[
            (9, -0.1),
            (2, f32::NEG_INFINITY),
            (3, -4.0),
            (5, -2.0),
            (8, f32::NAN),
            (0, f32::NEG_INFINITY),
        ]);
        assert!(matches!(
            rank_allowed_logprobs(&mut row, &[2, 3, 4, 8]),
            Err(Error::MissingBeamAllowlistScores)
        ));
        rank_allowed_logprobs(&mut row, &[2, 3, 5, 8]).unwrap();
        assert_eq!(
            row.entries[1..]
                .iter()
                .map(|entry| (entry.token_id, entry.rank))
                .collect::<Vec<_>>(),
            [(5, 0), (3, 0)]
        );
    }

    /// A search with EOS token 0 that keeps logprobs.
    fn search(beam_width: usize) -> BeamSearch {
        BeamSearch::new(beam_width, 1.0, vec![0], false, false, Some(usize::MAX))
    }

    fn tokens(search: &BeamSearch, hypothesis: &Hypothesis) -> Vec<u32> {
        let mut out = Vec::new();
        search.extend_with_path(hypothesis.leaf, &mut out);
        out
    }

    /// Path tokens and rounded cumulative logprob of each hypothesis.
    fn summary(search: &BeamSearch, hypotheses: &[Hypothesis]) -> Vec<(Vec<u32>, String)> {
        hypotheses
            .iter()
            .map(|hypothesis| {
                (
                    tokens(search, hypothesis),
                    format!("{:.2}", hypothesis.cum_logprob),
                )
            })
            .collect()
    }

    /// A score whose power overflows is -0.0, which ties with 0.0 as in
    /// Python, so the stable sorts keep the earlier hypothesis first.
    #[test]
    fn negative_zero_score_ties_with_zero() {
        let overflowed = beam_score(4, -2.0, 2000.0);
        assert!(overflowed == 0.0 && overflowed.is_sign_negative());
        assert_eq!(
            rank_key(overflowed).total_cmp(&rank_key(0.0)),
            std::cmp::Ordering::Equal
        );
    }

    #[test]
    fn beam_score_normalizes_by_generated_length() {
        let scores = [
            beam_score(4, -2.0, 0.0),
            beam_score(4, -2.0, 1.0),
            beam_score(4, -2.0, 2.0),
            beam_score(0, -2.0, 2.0),
            // The power underflows to 0.
            beam_score(4, -2.0, -2000.0),
            beam_score(4, 0.0, -2000.0),
        ];
        expect![[r#"
            [
                -2.0,
                -0.5,
                -0.125,
                -2.0,
                -inf,
                0.0,
            ]
        "#]]
        .assert_debug_eq(&scores);
    }

    /// A beam that is worse after the first step wins after the second, which
    /// greedy decoding would miss.
    #[test]
    fn search_keeps_a_worse_first_step_that_wins_later() {
        let mut search = search(2);
        // Step 1: token 1 (-0.4) beats token 2 (-0.6).
        search.step(&[position(&[(1, -0.4), (1, -0.4), (2, -0.6), (3, -3.0)])]);
        // Step 2: after token 1 every continuation is unlikely, after token 2
        // one is almost certain.
        search.step(&[
            position(&[(4, -1.5), (4, -1.5), (5, -1.6)]),
            position(&[(6, -0.1), (6, -0.1), (7, -2.5)]),
        ]);
        assert_eq!(
            summary(&search, &search.live),
            [
                (vec![2, 6], "-0.70".to_string()),
                (vec![1, 4], "-1.90".to_string())
            ]
        );
        assert!(search.finished.is_empty());
    }

    #[test]
    fn eos_candidates_finish_their_beam_instead_of_expanding() {
        let mut search = search(2);
        search.step(&[position(&[(0, -0.1), (0, -0.1), (1, -1.0), (2, -2.0)])]);
        assert_eq!(
            summary(&search, &search.live),
            [
                (vec![1], "-1.00".to_string()),
                (vec![2], "-2.00".to_string())
            ]
        );

        // The EOS token is left out of the text, but it counts toward the
        // length that normalizes the score.
        let beams = search.into_beams();
        expect![[r#"
            (
                [],
                0,
                Stop(
                    Some(
                        TokenId(
                            0,
                        ),
                    ),
                ),
            )
        "#]]
        .assert_debug_eq(&(
            &beams[0].token_ids,
            beams[0].logprobs.as_ref().unwrap().positions.len(),
            &beams[0].finish_reason,
        ));
    }

    #[test]
    fn include_stop_str_in_output_keeps_the_eos_token() {
        let mut search = BeamSearch {
            include_stop_str_in_output: true,
            ..search(1)
        };
        search.step(&[position(&[(0, -0.1), (0, -0.1), (1, -1.0)])]);
        assert_eq!(search.into_beams()[0].token_ids, [0]);
    }

    #[test]
    fn ignore_eos_expands_eos_like_any_token() {
        let mut search = BeamSearch {
            ignore_eos: true,
            ..search(1)
        };
        search.step(&[position(&[(0, -0.1), (0, -0.1), (1, -1.0)])]);
        assert_eq!(
            summary(&search, &search.live),
            [(vec![0], "-0.10".to_string())]
        );
        assert!(search.finished.is_empty());
    }

    /// Logprobs requested beyond the top `2 * beam_width` do not become
    /// candidates, even when EOS candidates leave fewer than `beam_width`.
    #[test]
    fn only_the_top_2n_entries_are_candidates() {
        let mut search = BeamSearch {
            eos_token_ids: vec![0, 5, 6],
            ..search(2)
        };
        search.step(&[position(&[
            (0, -0.1),
            (0, -0.1),
            (5, -0.2),
            (6, -0.3),
            (1, -1.0),
            // Requested by the user only.
            (2, -2.0),
        ])]);
        assert_eq!(
            summary(&search, &search.live),
            [(vec![1], "-1.00".to_string())]
        );
        // The beam still reports every returned entry.
        let leaf = search.live[0].leaf.unwrap() as usize;
        assert_eq!(
            search.nodes[leaf].logprobs.as_ref().unwrap().entries.len(),
            6
        );
    }

    /// The step's sampled token is not a candidate, so a temperature above 0
    /// cannot add a random continuation.
    #[test]
    fn the_sampled_token_is_not_a_candidate() {
        let mut search = search(1);
        // Token 3 was sampled, though it is outside the top-k.
        search.step(&[position(&[(3, -0.05), (1, -0.5), (2, -1.0)])]);
        assert_eq!(
            summary(&search, &search.live),
            [(vec![1], "-0.50".to_string())]
        );
    }

    #[test]
    fn chosen_token_leads_its_logprobs_position() {
        let mut search = search(2);
        search.step(&[position(&[(3, -2.0), (1, -0.5), (2, -1.0)])]);
        let ids = search
            .into_beams()
            .into_iter()
            .map(|beam| {
                (beam.logprobs.unwrap().positions[0].entries.iter())
                    .map(|entry| entry.token_id)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(ids, [vec![1, 1, 2], vec![2, 1, 2]]);
    }

    #[test]
    fn nodes_keep_only_the_returned_logprobs() {
        for (kept, entries) in [(None, None), (Some(2), Some(2))] {
            let mut search = BeamSearch {
                kept_logprobs: kept,
                ..search(2)
            };
            search.step(&[position(&[(1, -0.5), (1, -0.5), (2, -1.0)])]);
            search.step(&[
                position(&[(3, -0.5), (3, -0.5), (0, -1.0)]),
                position(&[(4, -0.5), (4, -0.5), (0, -1.0)]),
            ]);
            for node in &search.nodes {
                assert_eq!(node.logprobs.as_ref().map(|lp| lp.entries.len()), entries);
            }
            let beams = search.into_beams();
            assert!(beams.iter().all(|beam| beam.logprobs.is_some() == kept.is_some()));
        }
    }

    #[test]
    fn ties_keep_beam_order_then_lower_token_id() {
        let mut search = search(3);
        search.step(&[position(&[(10, 0.0), (20, 0.0), (10, 0.0)])]);
        search.step(&[
            position(&[(2, -1.0), (2, -1.0), (1, -1.0)]),
            position(&[(3, -1.0), (4, f32::NAN), (3, -1.0)]),
        ]);
        let live = search.live.iter().map(|beam| tokens(&search, beam)).collect::<Vec<_>>();
        assert_eq!(live, [vec![10, 1], vec![10, 2], vec![20, 3]]);
    }

    /// The engine's top-k may list equal logprobs in any order; a width-1
    /// search still takes greedy decoding's token.
    #[test]
    fn width_one_breaks_ties_like_greedy_decoding() {
        let mut search = search(1);
        search.step(&[position(&[(323, -1.06), (11401, -1.06), (323, -1.06)])]);
        assert_eq!(tokens(&search, &search.live[0]), [323]);
    }

    /// A finished hypothesis that `beam_width` better ones outrank is dropped
    /// when it finishes, and an equal one keeps finishing order.
    #[test]
    fn finished_keeps_only_the_best_beam_width() {
        let mut search = BeamSearch {
            eos_token_ids: vec![0, 5, 6],
            ..search(2)
        };
        search.step(&[position(&[
            (6, -0.1),
            (6, -0.1),
            (0, -0.3),
            (5, -0.3),
            (1, -1.0),
        ])]);
        let finished = (search.finished.iter())
            .map(|hypothesis| (hypothesis.eos, format!("{:.2}", hypothesis.cum_logprob)))
            .collect::<Vec<_>>();
        assert_eq!(
            finished,
            [
                (Some(6), "-0.10".to_string()),
                (Some(0), "-0.30".to_string())
            ]
        );
        // EOS 5 ties with EOS 0, which finished first, and took no tree node.
        assert_eq!(search.nodes.len(), 3);
    }

    #[test]
    fn into_beams_ranks_by_length_penalized_score() {
        let hypothesis = |len: u32, cum_logprob: f64, eos: Option<u32>| Hypothesis {
            leaf: None,
            len,
            cum_logprob,
            eos,
        };
        let finished = vec![hypothesis(1, -1.0, Some(0)), hypothesis(4, -2.0, Some(0))];
        let live = vec![hypothesis(2, -1.6, None)];
        let ranked = |length_penalty: f64| {
            let search = BeamSearch {
                length_penalty,
                finished: finished.clone(),
                live: live.clone(),
                ..search(2)
            };
            let mut scored = (search.finished.iter().chain(&search.live))
                .map(|hypothesis| (search.score(hypothesis), hypothesis.cum_logprob))
                .collect::<Vec<_>>();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            let beams = search.into_beams();
            assert_eq!(beams.len(), 2);
            scored.into_iter().take(2).map(|(_, cum)| cum).collect::<Vec<_>>()
        };

        // Scores with length_penalty = 1: -1.0, -0.5, -0.8.
        assert_eq!(ranked(1.0), [-2.0, -1.6]);
        // With length_penalty = 0 the raw cumulative logprob decides.
        assert_eq!(ranked(0.0), [-1.0, -1.6]);
    }

    #[test]
    fn aborted_live_beams_report_abort() {
        let mut search = search(1);
        search.step(&[position(&[(1, -0.5), (1, -0.5), (2, -1.0)])]);
        search.aborted = true;
        assert_eq!(search.into_beams()[0].finish_reason, FinishReason::Abort);
    }

    #[test]
    fn validates_allowlist_length_before_deduplication() {
        let limit = crate::backend::SamplingLimits::MAX_LOGPROB_TOKEN_IDS;
        let mut params = SamplingParams {
            allowed_token_ids: Some(vec![7; limit]),
            ..SamplingParams::default()
        };
        let decode = TextDecodeOptions::default();
        validate_beam_search_request(&params, &decode).unwrap();

        params.allowed_token_ids.as_mut().unwrap().push(7);
        assert!(matches!(
            validate_beam_search_request(&params, &decode),
            Err(Error::Logprobs(crate::error::LogprobsError::TooManyTokenIds { requested, max_allowed }))
                if requested == limit + 1 && max_allowed == limit
        ));
    }

    #[test]
    fn rejects_non_default_ignored_params() {
        let mut request = TextRequest::for_test();
        request.sampling_params = SamplingParams {
            top_p: Some(1.0),
            repetition_penalty: Some(1.0),
            stop_token_ids: Some(vec![]),
            ..SamplingParams::default()
        };
        validate_beam_search_request(&request.sampling_params, &request.decode_options)
            .expect("neutral values are accepted");

        request.sampling_params.top_p = Some(0.9);
        let error = validate_beam_search_request(&request.sampling_params, &request.decode_options)
            .unwrap_err();
        expect!["`top_p` is not supported with beam search."].assert_eq(&error.to_string());

        let mut request = TextRequest::for_test();
        request.decode_options.stop_strings = Some(vec!["x".to_string()]);
        assert_matches!(
            validate_beam_search_request(&request.sampling_params, &request.decode_options),
            Err(Error::UnsupportedWithBeamSearch { param: "stop" })
        );
    }
}
