// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Shared text-generation support used by chat and future raw completions.
//!
//! This crate intentionally stays below chat semantics:
//! prompt text handling, tokenizer/model loading, incremental detokenization,
//! and the thin generate-facing backend interface live here.

use std::mem::take;
use std::num::NonZeroU32;
use std::time::Instant;

pub use backend::{
    DefaultMaxTokens, DynTextBackend, GenerationConfigMode, SamplingHints, SamplingLimits,
    TextBackend,
};
pub use beam_search::{BeamSearchParams, PreparedBeamSearch, validate_beam_search_request};
pub use error::{Error, ErrorKind, LogprobsError, Result, SamplingParamsError, TokenIdsError};
use futures::Stream;
pub use lower::{
    EffectiveSampling, PreparedTextRequest, lower_sampling_params, lower_text_request,
    resolve_max_tokens,
};
pub use output::{
    CollectedTextOutput, DecodedLogprobs, DecodedPositionLogprobs, DecodedPromptLogprobs,
    DecodedText, DecodedTextEvent, DecodedTokenLogprob, Finished, SampledDelta, TextDecodeOptions,
    TextOutputStreamExt, TokenAnchor, TokenAttribution,
};
pub use request::{Prompt, SamplingParams, TextRequest, normalize_top_k, validate_cache_salt};
use trait_set::trait_set;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
pub use vllm_llm::FinishReason;
use vllm_llm::{BoxGenerateOutputStream, GenerateRequest, Llm};
use vllm_metrics::{METRICS, RenderRequestType};
use vllm_tokenizer::DynTokenizer;

pub mod backend;
mod beam_search;
mod error;
mod lower;
pub mod output;
mod request;
mod truncation;
pub use truncation::{PromptTruncation, PromptTruncationLimit, TruncationSide};
pub use vllm_tokenizer as tokenizer;

trait_set! {
    /// Shared streamed text output type used by raw completions and other text-only northbound paths.
    pub trait TextOutputStream = Stream<Item = Result<DecodedTextEvent>> + Send + 'static;
}

/// The visible prompt text and any tokenizer-added positions omitted from it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PromptEcho {
    pub text: String,
    pub special_tokens_mask: Vec<bool>,
    /// Truncated echoes omit added tokens. Original prompts keep their
    /// logprob entries at zero width.
    pub truncated: bool,
}

impl From<&str> for PromptEcho {
    fn from(text: &str) -> Self {
        Self {
            text: text.to_owned(),
            ..Self::default()
        }
    }
}

/// Text request preparation shared by inference and render-only frontends.
pub struct TextRequestProcessor {
    /// Tokenizer/model metadata backend responsible for prompt encode/decode
    /// and sampling hints.
    backend: DynTextBackend,
    /// Runtime context window size reported by the engine startup handshake.
    /// Render-only frontends supply the downstream engine's effective value.
    max_model_len: u32,
    /// Maximum number of top log probabilities accepted by this text facade.
    max_logprobs: i32,
    /// Backend that compiles every structured-output constraint.
    structured_outputs_backend: StructuredOutputBackend,
}

impl TextRequestProcessor {
    /// Create a processor with the effective model context length.
    pub fn new(backend: DynTextBackend, max_model_len: u32) -> Self {
        Self {
            backend,
            max_model_len,
            max_logprobs: SamplingLimits::DEFAULT_MAX_LOGPROBS,
            structured_outputs_backend: StructuredOutputBackend::default(),
        }
    }

    /// Override the maximum accepted logprobs count.
    pub fn with_max_logprobs(mut self, max_logprobs: Option<i32>) -> Self {
        if let Some(max_logprobs) = max_logprobs {
            self.max_logprobs = max_logprobs;
        }
        self
    }

    /// Override the structured-output backend, xgrammar by default.
    pub fn with_structured_outputs_backend(mut self, backend: StructuredOutputBackend) -> Self {
        self.structured_outputs_backend = backend;
        self
    }

    /// Return the backend that compiles every structured-output constraint.
    pub fn structured_outputs_backend(&self) -> StructuredOutputBackend {
        self.structured_outputs_backend
    }

    /// Return the tokenizer used by this processor.
    pub fn tokenizer(&self) -> DynTokenizer {
        self.backend.tokenizer()
    }

    /// Return whether a real tokenizer is loaded; see
    /// [`TextBackend::has_tokenizer`].
    pub fn has_tokenizer(&self) -> bool {
        self.backend.has_tokenizer()
    }

    /// Return the effective model context length.
    pub fn max_model_len(&self) -> u32 {
        self.max_model_len
    }

    fn prepare_prompt_tokens(
        &self,
        prompt: Prompt,
        add_special_tokens: bool,
        prompt_truncation: Option<PromptTruncation>,
    ) -> Result<Vec<u32>> {
        match (prompt, prompt_truncation) {
            (Prompt::Text(text), Some(truncation)) => {
                let (ids, ..) =
                    self.tokenize_text_with_mask(&text, add_special_tokens, Some(truncation))?;
                Ok(ids)
            }
            (Prompt::Text(text), None) => Ok(self.tokenizer().encode(&text, add_special_tokens)?),
            // Pre-tokenized prompts are the main completions-side escape hatch that lets benchmark
            // and infra workloads bypass chat rendering and tokenizer overhead entirely.
            (Prompt::TokenIds(mut ids), truncation) => {
                if let Some(truncation) = truncation {
                    truncation.apply(&mut ids, None, self.max_model_len)?;
                }
                Ok(ids)
            }
        }
    }

    /// Keep the mask aligned with the retained IDs even when the prompt fits.
    fn tokenize_text_with_mask(
        &self,
        text: &str,
        add_special_tokens: bool,
        truncation: Option<PromptTruncation>,
    ) -> Result<(Vec<u32>, Vec<bool>, bool)> {
        let tokenizer = self.tokenizer();
        let (mut ids, mut mask) = if add_special_tokens {
            let encoding = tokenizer.encode_with_special_tokens_mask(text)?;
            (encoding.token_ids, Some(encoding.special_tokens_mask))
        } else {
            (tokenizer.encode(text, false)?, None)
        };
        let original_len = ids.len();
        if let Some(truncation) = truncation {
            truncation.apply(&mut ids, mask.as_mut(), self.max_model_len)?;
        }
        let truncated = ids.len() < original_len;
        Ok((ids, mask.unwrap_or_default(), truncated))
    }

    /// Echo the original spelling if it fits, otherwise decode just the retained text.
    pub fn tokenize_for_echo(
        &self,
        text: &str,
        add_special_tokens: bool,
        truncation: Option<PromptTruncation>,
    ) -> Result<(Vec<u32>, PromptEcho)> {
        let (ids, mask, truncated) =
            self.tokenize_text_with_mask(text, add_special_tokens, truncation)?;
        let special_tokens_mask = if mask.contains(&true) {
            mask
        } else {
            Vec::new()
        };
        let text = if !truncated {
            text.to_owned()
        } else if special_tokens_mask.is_empty() {
            self.tokenizer().decode(&ids, false)?
        } else {
            let visible: Vec<_> = ids
                .iter()
                .zip(&special_tokens_mask)
                .filter_map(|(&id, &added)| (!added).then_some(id))
                .collect();
            self.tokenizer().decode(&visible, false)?
        };
        let echo = PromptEcho {
            text,
            special_tokens_mask,
            truncated,
        };
        Ok((ids, echo))
    }

    /// Tokenize and truncate the prompt in place, so that later preparation
    /// reuses the final token IDs instead of tokenizing again.
    ///
    /// Frontends that need the final prompt tokens before submission (for
    /// example, to initialize a prompt-aware output parser) call this first
    /// and then hand the same request to [`TextLlm::generate`].
    pub fn tokenize_in_place<'r>(&self, request: &'r mut TextRequest) -> Result<&'r [u32]> {
        request.validate()?;
        let prompt_token_ids = self.prepare_prompt_tokens(
            take(&mut request.prompt),
            request.add_special_tokens,
            request.prompt_truncation.take(),
        )?;
        request.prompt = Prompt::TokenIds(prompt_token_ids);
        match &request.prompt {
            Prompt::TokenIds(prompt_token_ids) => Ok(prompt_token_ids),
            Prompt::Text(_) => unreachable!("prompt was just replaced with token IDs"),
        }
    }

    /// Prepare one request's prompt tokens without generation-specific lowering.
    pub fn tokenize(&self, request: TextRequest) -> Result<Vec<u32>> {
        request.validate()?;
        self.prepare_prompt_tokens(
            request.prompt,
            request.add_special_tokens,
            request.prompt_truncation,
        )
    }

    /// Tokenize and lower one request without submitting it to an engine.
    pub fn prepare(&self, mut request: TextRequest) -> Result<PreparedTextRequest> {
        // Without a tokenizer the output stays token IDs only, which also
        // rejects stop strings in `validate`.
        if !self.has_tokenizer() {
            request.decode_options.detokenize = false;
        }
        request.validate()?;

        if request.arrival_time.is_none() {
            request.arrival_time = Some(vllm_llm::current_unix_timestamp_secs());
        }

        let prompt_token_ids = self.prepare_prompt_tokens(
            take(&mut request.prompt),
            request.add_special_tokens,
            request.prompt_truncation,
        )?;
        let tokenizer = self.backend.tokenizer();
        let sampling_hints = self.backend.sampling_hints()?;
        let sampling_limits = SamplingLimits {
            max_model_len: self.max_model_len,
            max_logprobs: self.max_logprobs,
            model_vocab_size: self.backend.model_vocab_size(),
            tokenizer_vocab_size: self.backend.tokenizer_vocab_size(),
        };

        lower_text_request(
            request,
            prompt_token_ids,
            sampling_hints,
            sampling_limits,
            self.structured_outputs_backend,
            tokenizer.as_ref(),
        )
    }
}

/// Raw text facade above an [`Llm`].
///
/// This layer stays below chat semantics: prompt text or prompt token IDs flow
/// in, decoded text deltas and terminal metadata flow out.
pub struct TextLlm {
    /// Generate-only client owned by this text facade.
    llm: Box<dyn Llm>,
    /// Shared engine-free request preparation.
    processor: TextRequestProcessor,
    /// The `model_name` label of the render metric: the frontend's primary
    /// served name, as for every other frontend metric.
    served_model_name: String,
    beam_searches: beam_search::BeamSearches,
}

impl TextLlm {
    /// Create a new text-generation facade from an [`Llm`], such as a
    /// [`vllm_llm::EngineCoreLlm`], plus a text backend.
    pub fn new(llm: impl Llm, backend: DynTextBackend) -> Self {
        Self::from_boxed(Box::new(llm), backend)
    }

    /// Create a new text-generation facade from an already boxed [`Llm`].
    pub fn from_boxed(llm: Box<dyn Llm>, backend: DynTextBackend) -> Self {
        // The engine-reported value reflects the post-profiling, auto-fitted
        // KV cache limit used at runtime.
        let max_model_len = llm.info().max_model_len;
        let served_model_name = backend.model_id().to_owned();

        Self {
            llm,
            processor: TextRequestProcessor::new(backend, max_model_len),
            served_model_name,
            beam_searches: Default::default(),
        }
    }

    /// Set the served model name that labels frontend metrics, the backend
    /// model ID by default.
    pub fn with_served_model_name(mut self, served_model_name: impl Into<String>) -> Self {
        self.served_model_name = served_model_name.into();
        self
    }

    /// Return the served model name that labels frontend metrics.
    pub fn served_model_name(&self) -> &str {
        &self.served_model_name
    }

    /// Override the maximum accepted logprobs count.
    pub fn with_max_logprobs(mut self, max_logprobs: Option<i32>) -> Self {
        self.processor = self.processor.with_max_logprobs(max_logprobs);
        self
    }

    /// Override the structured-output backend, xgrammar by default.
    pub fn with_structured_outputs_backend(mut self, backend: StructuredOutputBackend) -> Self {
        self.processor = self.processor.with_structured_outputs_backend(backend);
        self
    }

    /// Return the backend model ID.
    pub fn model_id(&self) -> &str {
        self.processor.backend.model_id()
    }

    /// Expose the underlying [`Llm`].
    pub fn llm(&self) -> &dyn Llm {
        self.llm.as_ref()
    }

    /// Return the text request processor.
    pub fn request_processor(&self) -> &TextRequestProcessor {
        &self.processor
    }

    /// Return the tokenizer used by this text backend.
    pub fn tokenizer(&self) -> DynTokenizer {
        self.processor.tokenizer()
    }

    /// Return whether a real tokenizer is loaded; see
    /// [`TextBackend::has_tokenizer`].
    pub fn has_tokenizer(&self) -> bool {
        self.processor.has_tokenizer()
    }

    /// Tokenizer vocabulary size (the number of tokens the tokenizer knows),
    /// like the Python frontend `len(tokenizer)`.
    pub fn tokenizer_vocab_size(&self) -> usize {
        self.processor.backend.tokenizer_vocab_size()
    }

    /// Model vocabulary size from the model config, used to bound generated
    /// token IDs and logits-domain sampling controls.
    pub fn model_vocab_size(&self) -> usize {
        self.processor.backend.model_vocab_size()
    }

    /// Tokenize if needed, lower to a generate request, and stream
    /// incrementally decoded text.
    pub async fn generate(&self, request: TextRequest) -> Result<impl TextOutputStream> {
        let mut streams = self.generate_n(request, NonZeroU32::MIN).await?;
        Ok(streams.pop().expect("one output stream per sample"))
    }

    /// Tokenize and lower one request once, submit it as `n` parallel samples,
    /// and stream each sample's incrementally decoded text, in index order.
    pub async fn generate_n(
        &self,
        request: TextRequest,
        n: NonZeroU32,
    ) -> Result<Vec<impl TextOutputStream + use<>>> {
        // Like Python's `render_completion`, record successful renders
        // (tokenization).
        let render_start = Instant::now();
        let prepared = self.processor.prepare(request)?;
        METRICS.renderer.observe_request_render_duration(
            &self.served_model_name,
            RenderRequestType::Completion,
            render_start.elapsed(),
        );
        self.generate_prepared_n(prepared, n).await
    }

    /// Submit one already prepared request as `n` parallel samples and stream
    /// each sample's incrementally decoded text, in index order.
    pub async fn generate_prepared_n(
        &self,
        PreparedTextRequest {
            text_request,
            generate_request,
        }: PreparedTextRequest,
        n: NonZeroU32,
    ) -> Result<Vec<impl TextOutputStream + use<>>> {
        // Like Python's `SamplingParams`, checked against the resolved
        // temperature, after model generation-config defaults. Python raises a
        // positive temperature below 0.01 to 0.01 first, so only zero is greedy.
        if n > NonZeroU32::MIN && generate_request.sampling_params.temperature == 0.0 {
            return Err(Error::GreedyParallelSampling { n: n.get() });
        }

        let raw_streams = self.submit(generate_request, n).await?;
        let tokenizer = self.processor.tokenizer();
        Ok(raw_streams
            .into_iter()
            .map(|raw_stream| {
                output::decoded_text_event_stream(
                    text_request.request_id.clone(),
                    tokenizer.clone(),
                    raw_stream,
                    text_request.decode_options.clone(),
                    text_request.intermediate,
                )
            })
            .collect())
    }

    /// Submit one lowered request to the engine as `n` parallel samples.
    async fn submit(
        &self,
        generate_request: GenerateRequest,
        n: NonZeroU32,
    ) -> Result<Vec<BoxGenerateOutputStream>> {
        // The engine compiles grammars with its own tokenizer, which it skips
        // along with this frontend under `--skip-tokenizer-init`. A render-only
        // frontend forwards the constraint to an engine it does not configure.
        if !self.has_tokenizer() && generate_request.sampling_params.structured_outputs.is_some() {
            return Err(Error::TokenizerUnavailable);
        }

        Ok(self.llm.generate_n(generate_request, n).await?)
    }

    /// Abort in-flight requests by their external (user-supplied) request ids.
    /// Returns the number of engine requests aborted.
    pub async fn abort(&self, external_ids: &[String]) -> Result<usize> {
        self.beam_searches.abort(external_ids);
        Ok(self.llm.abort(external_ids).await?)
    }

    /// Shut down the underlying LLM client and its background tasks.
    pub async fn shutdown(self) -> Result<()> {
        self.llm.shutdown().await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use thiserror_ext::AsReport as _;
    use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputsParams;
    use vllm_tokenizer::UnavailableTokenizer;
    use vllm_tokenizer::test_utils::TestTokenizer;

    use super::*;

    #[derive(Debug)]
    struct TestTextBackend;

    impl TextBackend for TestTextBackend {
        fn tokenizer(&self) -> DynTokenizer {
            Arc::new(TestTokenizer::new())
        }

        fn model_id(&self) -> &str {
            "test-model"
        }
    }

    /// A `--skip-tokenizer-init` backend: token IDs only, bounded by the model
    /// vocabulary.
    struct TokenizerlessTextBackend;

    impl TextBackend for TokenizerlessTextBackend {
        fn tokenizer(&self) -> DynTokenizer {
            Arc::new(UnavailableTokenizer::new(self.model_vocab_size()))
        }

        fn has_tokenizer(&self) -> bool {
            false
        }

        fn model_vocab_size(&self) -> usize {
            100
        }

        fn model_id(&self) -> &str {
            "test-model"
        }
    }

    #[test]
    fn tokenizerless_backend_prepares_token_id_prompts_only() {
        let processor = TextRequestProcessor::new(Arc::new(TokenizerlessTextBackend), 64);
        let token_ids = || TextRequest {
            prompt: Prompt::TokenIds(vec![1, 2, 99]),
            ..TextRequest::for_test()
        };

        let prepared = processor.prepare(token_ids()).unwrap();
        assert_eq!(prepared.generate_request.prompt_token_ids, vec![1, 2, 99]);
        // The output is never detokenized.
        assert!(!prepared.text_request.decode_options.detokenize);

        // Preparing keeps structured outputs: a render-only frontend forwards
        // them to an engine it does not configure.
        let structured = processor
            .prepare(TextRequest {
                sampling_params: SamplingParams {
                    structured_outputs: Some(StructuredOutputsParams::json(
                        serde_json::json!({"type": "object"}),
                    )),
                    ..SamplingParams::default()
                },
                ..token_ids()
            })
            .unwrap();
        assert!(structured.generate_request.sampling_params.structured_outputs.is_some());

        let errors = [
            processor.prepare(TextRequest::for_test()),
            processor.prepare(TextRequest {
                decode_options: TextDecodeOptions {
                    stop_strings: Some(vec!["stop".to_string()]),
                    ..Default::default()
                },
                ..token_ids()
            }),
            processor.prepare(TextRequest {
                sampling_params: SamplingParams {
                    bad_words: Some(vec!["bad".to_string()]),
                    ..SamplingParams::default()
                },
                ..token_ids()
            }),
            // The model vocabulary bounds token IDs without a tokenizer.
            processor.prepare(TextRequest {
                prompt: Prompt::TokenIds(vec![100]),
                ..TextRequest::for_test()
            }),
        ]
        .map(|result| {
            let error = result.unwrap_err();
            (error.kind().is_invalid_request(), error.to_report_string())
        });
        expect_test::expect![[r#"
            [
                (
                    true,
                    "this request needs a tokenizer, which is not loaded when `--skip-tokenizer-init` is set",
                ),
                (
                    true,
                    "text request `test-request` stop strings require detokenization; enable it or use stop token IDs",
                ),
                (
                    true,
                    "this request needs a tokenizer, which is not loaded when `--skip-tokenizer-init` is set",
                ),
                (
                    true,
                    "token_id(s) [100] in prompt are out of vocabulary. Vocabulary size: 100",
                ),
            ]
        "#]].assert_debug_eq(&errors);
    }

    #[test]
    fn tokenize_and_prepare_apply_the_same_prompt_truncation() {
        let processor = TextRequestProcessor::new(Arc::new(TestTextBackend), 10);
        let request = TextRequest {
            prompt: Prompt::TokenIds(vec![1, 2, 3, 4, 5]),
            prompt_truncation: Some(PromptTruncation {
                limit: PromptTruncationLimit::Fixed(3),
                side: TruncationSide::Left,
            }),
            ..TextRequest::for_test()
        };

        assert_eq!(processor.tokenize(request.clone()).unwrap(), vec![3, 4, 5]);
        assert_eq!(
            processor.prepare(request).unwrap().generate_request.prompt_token_ids,
            vec![3, 4, 5]
        );
    }

    /// Truncating a text prompt from either side keeps the BOS the tokenizer
    /// adds; a token-ID prompt is sliced as is.
    #[test]
    fn truncation_keeps_the_bos_the_tokenizer_adds_to_text() {
        struct BosTextBackend;

        impl TextBackend for BosTextBackend {
            fn tokenizer(&self) -> DynTokenizer {
                Arc::new(TestTokenizer::new().with_bos_token("<s>", 300))
            }

            fn model_id(&self) -> &str {
                "test-model"
            }
        }

        let processor = TextRequestProcessor::new(Arc::new(BosTextBackend), 10);
        let tokenize = |prompt: Prompt, side| {
            let request = TextRequest {
                prompt,
                add_special_tokens: true,
                prompt_truncation: Some(PromptTruncation {
                    limit: PromptTruncationLimit::Fixed(3),
                    side,
                }),
                ..TextRequest::for_test()
            };
            processor.tokenize(request).unwrap()
        };
        let text = || Prompt::Text("abcd".to_owned());
        let (a, b, c, d) = (97, 98, 99, 100);

        assert_eq!(tokenize(text(), TruncationSide::Left), vec![300, c, d]);
        assert_eq!(tokenize(text(), TruncationSide::Right), vec![300, a, b]);
        assert_eq!(
            tokenize(
                Prompt::TokenIds(vec![300, a, b, c, d]),
                TruncationSide::Left
            ),
            vec![b, c, d]
        );
    }

    /// `truncate_prompt_tokens=-1` keeps `max_model_len - 1` prompt tokens
    /// whether or not `max_tokens` is set, and generation gets the one token
    /// left. Without `max_tokens`, truncating to the full context used to fail
    /// the request as too long.
    #[test]
    fn auto_truncation_leaves_one_output_token() {
        let processor = TextRequestProcessor::new(Arc::new(TestTextBackend), 10);
        for max_tokens in [None, Some(5)] {
            let request = TextRequest {
                prompt: Prompt::TokenIds((0..15).collect()),
                prompt_truncation: Some(PromptTruncation {
                    limit: PromptTruncationLimit::InputBudget,
                    side: TruncationSide::Left,
                }),
                sampling_params: SamplingParams {
                    max_tokens,
                    ..SamplingParams::default()
                },
                ..TextRequest::for_test()
            };

            let generate_request = processor.prepare(request).unwrap().generate_request;
            assert_eq!(
                generate_request.prompt_token_ids,
                (6..15).collect::<Vec<_>>()
            );
            assert_eq!(generate_request.sampling_params.max_tokens, 1);
        }
    }
}
