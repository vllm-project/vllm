// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Minimal chat facade above [`vllm_text`].
//!
//! This crate keeps the northbound boundary intentionally small:
//! `messages -> rendered prompt -> tokenized prompt -> engine request ->
//! streamed structured assistant events`. The request side remains text-first,
//! while the response side can emit structured reasoning and final-answer
//! blocks. It is closer to vLLM's internal chat-rendering flow than to a full
//! OpenAI-compatible surface.

use std::sync::{Arc, Once};

pub use backend::hf::HfChatBackend;
pub use backend::{
    ChatBackend, ChatTextBackend, DynChatBackend, DynChatTextBackend, LoadModelBackendsOptions,
    LoadedModelBackends, NewChatOutputProcessorOptions, load_model_backends,
};
pub use error::{Error, ErrorKind, Result};
pub use event::{
    AssistantBlockKind, AssistantContentBlock, AssistantMessage, AssistantMessageExt,
    AssistantToolCall, ChatEvent, ChatTokenUsage,
};
use futures::{Stream, StreamExt, TryStreamExt as _};
pub use llm_multimodal::MediaContentPart;
pub use multimodal::{InputAudioFormat, mm_request_span, mm_timing_layer};
use output::apply_output_grammar;
pub use output::{
    ChatOutputProcessor, DefaultChatOutputProcessor, DynChatOutputProcessor, ResolvedParsers,
};
pub use parser::reasoning::{
    ReasoningDelta, ReasoningError, ReasoningParser, ReasoningParserFactory,
};
pub use parser::tool::{ToolParser, ToolParserError, ToolParserFactory};
pub use parser::{ParserSelection, ToolStrictLevel, validate_parser_overrides};
pub use reasoning::EffortValue;
pub use renderer::hf::ChatTemplateContentFormatOption;
pub use renderer::{
    ChatRenderer, DeepSeekV4ChatRenderer, DeepSeekV32ChatRenderer, DeepSeekV41ChatRenderer,
    DynChatRenderer, HarmonyChatRenderer, InklingChatRenderer, KimiK3ChatRenderer, KimiK3Variant,
    MediaPartSource, RenderedPrompt, RendererSelection,
};
pub use request::{
    AllowedToolsMode, ChatContent, ChatContentPart, ChatDocument, ChatMessage, ChatOptions,
    ChatRequest, ChatRole, ChatTool, ChatToolChoice, GenerationPromptMode, ResolvedToolContext,
    SamplingParams,
};
pub use stream::{ChatEventStream, ChatEventStreamTrait, CollectedAssistantMessage};
pub use vllm_engine_core_client::protocol::multimodal::MmFeatures;
pub use vllm_llm::FinishReason;
pub use vllm_text::GenerationConfigMode;

mod backend;
mod error;
mod event;
pub mod multimodal;
mod output;
mod parser;
mod reasoning;
mod renderer;
mod request;
mod stream;

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::time::Instant;

use tracing::warn;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::request::ReasoningParserKwargs;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
use vllm_llm::{GenerateOutput, GeneratePromptInfo, Llm, Logprobs, PromptCacheUsage};
use vllm_metrics::{METRICS, RenderRequestType};
use vllm_text::{EffectiveSampling, Prompt, TextLlm, TextRequest, TextRequestProcessor};

/// Chat request preparation shared by inference and render-only frontends.
pub struct ChatRequestProcessor {
    backend: DynChatBackend,
    /// Effective model dtype that media tensors are encoded in; multimodal
    /// requests are rejected without one.
    model_dtype: Option<ModelDtype>,
    /// Effective runtime context length. Absent for render-only frontends
    /// without a configured `--max-model-len`.
    max_model_len: Option<usize>,
    /// Server-side floor for tool-call structural tags, or `None` for the
    /// tool parser's default level.
    tool_strict_level: Option<ToolStrictLevel>,
    /// Server-side rewrites of the request's typed reasoning effort.
    reasoning_effort_map: HashMap<String, String>,
    /// Whether request-level tools are left out of the prompt when
    /// `tool_choice` is `none`.
    exclude_tools_when_tool_choice_none: bool,
    /// Shm multimodal processor cache shared with the engine's workers, from
    /// `--mm-processor-cache-type shm`. Only requests submitted to that
    /// engine use it, since only its workers consume the shm handles.
    mm_processor_cache: Option<Arc<multimodal::MmProcessorCache>>,
}

static OUTPUT_GRAMMAR_SKIPPED_ONCE: Once = Once::new();

/// One chunk of output generated elsewhere, for
/// [`ChatRequestProcessor::detokenize_stream`].
#[derive(Debug, Clone, Default)]
pub struct DetokenizeChunk {
    pub token_ids: Vec<u32>,
    /// Logprobs aligned with `token_ids`, when generated.
    pub logprobs: Option<Logprobs>,
    /// Set on the final chunk only.
    pub finish_reason: Option<FinishReason>,
    /// Prompt tokens served from cache; set on the final chunk only.
    pub num_cached_tokens: usize,
    /// Set on the final chunk only.
    pub kv_transfer_params: Option<Box<serde_json::Value>>,
    /// Set on the final chunk only.
    pub ec_transfer_params: Option<Box<serde_json::Value>>,
}

impl ChatRequestProcessor {
    /// Create a processor using the engine's effective model dtype and context
    /// length, from the engine handshake or, without an engine, from
    /// configuration. Multimodal inputs need the model dtype.
    pub fn new(
        backend: DynChatBackend,
        model_dtype: Option<ModelDtype>,
        max_model_len: Option<u32>,
    ) -> Self {
        Self {
            backend,
            model_dtype,
            max_model_len: max_model_len.map(|len| len as usize),
            tool_strict_level: None,
            reasoning_effort_map: HashMap::new(),
            exclude_tools_when_tool_choice_none: false,
            mm_processor_cache: None,
        }
    }

    /// Configure the server-side floor for tool-call structural tags, or
    /// `None` for the tool parser's default level.
    pub fn with_tool_strict_level(mut self, tool_strict_level: Option<ToolStrictLevel>) -> Self {
        self.tool_strict_level = tool_strict_level;
        self
    }

    /// Configure server-side rewrites of the request's typed reasoning effort.
    pub fn with_reasoning_effort_map(
        mut self,
        reasoning_effort_map: HashMap<String, String>,
    ) -> Self {
        self.reasoning_effort_map = reasoning_effort_map;
        self
    }

    /// Rewrite the typed reasoning effort; `chat_template_kwargs` is left as-is.
    fn map_reasoning_effort(&self, request: &mut ChatRequest) {
        if let Some(EffortValue::String(effort)) = &mut request.chat_options.reasoning_effort
            && let Some(mapped) = self.reasoning_effort_map.get(effort.as_str())
        {
            *effort = mapped.clone();
        }
    }

    /// Configure whether request-level tools are left out of the prompt when
    /// `tool_choice` is `none`.
    pub fn with_exclude_tools_when_tool_choice_none(mut self, exclude: bool) -> Self {
        self.exclude_tools_when_tool_choice_none = exclude;
        self
    }

    async fn finalize_rendered_prompt(
        &self,
        request: &ChatRequest,
        rendered: RenderedPrompt,
        mm_cache: Option<&multimodal::MmProcessorCache>,
    ) -> Result<(Prompt, Option<MmFeatures>)> {
        let media_is_empty = match &rendered.media_order {
            Some(media_order) => media_order.is_empty(),
            None => !request.has_multimodal(),
        };
        match self.model_dtype {
            Some(model_dtype) => {
                multimodal::finalize_rendered_prompt(
                    request,
                    rendered,
                    self.backend.multimodal_model_info(),
                    model_dtype,
                    self.max_model_len,
                    mm_cache,
                )
                .await
            }
            None if media_is_empty => Ok((rendered.prompt, None)),
            None => Err(Error::UnsupportedMultimodalRenderer),
        }
    }

    /// Prepare media for an already-tokenized request.
    async fn prepare_media(
        &self,
        media: multimodal::MultimodalInput,
        token_ids: &mut Vec<u32>,
    ) -> Result<Option<MmFeatures>> {
        if media.is_empty() {
            return Ok(None);
        }
        let info = self
            .backend
            .multimodal_model_info()
            .ok_or(Error::UnsupportedMultimodalRenderer)?;
        let multimodal::MultimodalInput { preprocessed, raw } = media;
        let mut features = info.prepare_preprocessed(preprocessed, token_ids.len())?;
        if !raw.is_empty() {
            let model_dtype = self.model_dtype.ok_or(Error::UnsupportedMultimodalRenderer)?;
            info.append_multimodal(
                &mut features,
                raw,
                token_ids,
                model_dtype,
                self.max_model_len,
                self.mm_processor_cache.as_deref(),
            )
            .await?;
        }
        Ok(Some(features))
    }

    /// Render one request into a text request, also returning the rendered
    /// prompt text when the request asked for it and the renderer produced
    /// text.
    async fn prepare_text_request(
        &self,
        mut request: ChatRequest,
        mm_cache: Option<&multimodal::MmProcessorCache>,
    ) -> Result<(TextRequest, Option<String>)> {
        // Stamp before rendering so render and tokenize count toward TTFT/e2e.
        let arrival_time = vllm_llm::current_unix_timestamp_secs();
        if self.exclude_tools_when_tool_choice_none {
            request.tool_context.exclude_initial_tools_if_none();
        }
        let renderer = self.backend.chat_renderer();
        if request.chat_options.chat_template.is_some() && !renderer.renders_request_chat_template()
        {
            return Err(Error::UnsupportedRequestChatTemplate);
        }
        let (mut rendered, request) = tokio::task::spawn_blocking(move || {
            renderer.render(&request).map(|rendered| (rendered, request))
        })
        .await
        .map_err(|e| Error::ChatTemplate(format!("render task join error: {e}")))??;
        let chat_template_kwargs = std::mem::take(&mut rendered.effective_template_kwargs);
        // Taken before media placeholders are expanded, like Python.
        let prompt_text =
            request.return_prompt_text.then(|| rendered.prompt.as_text().cloned()).flatten();
        let (prompt, mm_features) =
            self.finalize_rendered_prompt(&request, rendered, mm_cache).await?;
        let text_request = TextRequest {
            request_id: request.request_id,
            prompt,
            mm_features,
            sampling_params: request.sampling_params,
            decode_options: request.decode_options,
            intermediate: request.intermediate,
            prompt_truncation: request.prompt_truncation,
            priority: request.priority,
            cache_salt: request.cache_salt,
            add_special_tokens: request.add_special_tokens,
            data_parallel_rank: request.data_parallel_rank,
            session_id: request.session_id,
            kv_hints: None,
            reasoning_parser_kwargs: ReasoningParserKwargs {
                chat_template_kwargs,
            },
            reasoning_ended: None,
            lora_request: request.lora_request,
            arrival_time: Some(arrival_time),
        };
        Ok((text_request, prompt_text))
    }

    /// Render an OpenAI completions `prompt` and `suffix` into the model's
    /// fill-in-the-middle prompt text, or `None` if the model has none.
    pub fn render_completion_suffix(&self, prompt: &str, suffix: &str) -> Option<String> {
        self.backend.chat_renderer().render_completion_suffix(prompt, suffix)
    }

    /// Render one request's chat template, without media, tokenization or
    /// validation. Rendering blocks, so call it off the async workers.
    pub fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
        self.backend.chat_renderer().render(request)
    }

    /// Prepare one chat request for tokenization without constructing an output processor.
    ///
    /// Tokenization never submits to the engine, so it bypasses the shm
    /// multimodal processor cache: no worker would read the shm chunks, and
    /// cached puts would leak writer references. Python uses a separate
    /// processor-only cache for tokenize.
    pub async fn prepare_for_tokenization(&self, mut request: ChatRequest) -> Result<TextRequest> {
        request.validate()?;
        self.map_reasoning_effort(&mut request);
        request.chat_options.normalize_template_kwargs()?;
        let (text_request, _) = self.prepare_text_request(request, None).await?;
        Ok(text_request)
    }

    /// Prepare one chat request without submitting it to an engine.
    ///
    /// The returned text request is already tokenized: the output processors
    /// are initialized from the final prompt token IDs and their grammar, if
    /// any, is applied to the request before it is handed to `text_processor`
    /// again for lowering. The prompt is rendered once; each of the `n`
    /// samples gets its own output processor, since parsing is stateful.
    ///
    /// Media goes through the shm multimodal processor cache, if any, so the
    /// prepared request must be submitted to the engine whose workers consume
    /// its shm handles.
    pub async fn prepare(
        &self,
        request: ChatRequest,
        n: NonZeroU32,
        text_processor: &TextRequestProcessor,
    ) -> Result<PreparedChatRequest> {
        self.prepare_with_mm_cache(
            request,
            n,
            text_processor,
            self.mm_processor_cache.as_deref(),
        )
        .await
    }

    /// Like [`Self::prepare`], for a request returned to the client rather
    /// than submitted to the engine.
    ///
    /// It bypasses the shm multimodal processor cache, whose handles only the
    /// engine's workers can consume, so the media features carry their tensors.
    pub async fn prepare_for_render(
        &self,
        request: ChatRequest,
        n: NonZeroU32,
        text_processor: &TextRequestProcessor,
    ) -> Result<PreparedChatRequest> {
        self.prepare_with_mm_cache(request, n, text_processor, None).await
    }

    async fn prepare_with_mm_cache(
        &self,
        mut request: ChatRequest,
        n: NonZeroU32,
        text_processor: &TextRequestProcessor,
        mm_cache: Option<&multimodal::MmProcessorCache>,
    ) -> Result<PreparedChatRequest> {
        request.validate()?;
        self.map_reasoning_effort(&mut request);
        request.chat_options.normalize_template_kwargs()?;

        let mut output_processors = (0..n.get())
            .map(|_| self.new_output_processor(&mut request))
            .collect::<Result<Vec<_>>>()?;
        let (mut text_request, prompt_text) = self.prepare_text_request(request, mm_cache).await?;

        // Initialize the output processors from the final prompt token IDs and
        // apply the output grammar to the request, if any. The processors of
        // one request build the same grammar, so the first one's is applied.
        let prompt_token_ids = text_processor.tokenize_in_place(&mut text_request)?;
        for output_processor in &mut output_processors {
            output_processor.initialize(prompt_token_ids)?;
        }
        let grammar = output_processors[0].build_output_grammar()?;
        // Output grammars are xgrammar structural tags. With another backend the
        // request keeps its own constraint and parsing runs unconstrained.
        match text_processor.structured_outputs_backend() {
            StructuredOutputBackend::Xgrammar => apply_output_grammar(&mut text_request, grammar)?,
            backend => {
                if grammar.is_some() {
                    OUTPUT_GRAMMAR_SKIPPED_ONCE.call_once(|| {
                        warn!(
                            ?backend,
                            "output grammars need the xgrammar structured outputs backend; \
                             tool calls and composed response formats are not constrained"
                        );
                    });
                }
            }
        }

        Ok(PreparedChatRequest {
            text_request,
            output_processors,
            prompt_text,
        })
    }

    /// Parse output chunks generated elsewhere for a prepared request,
    /// emitting deltas, without an engine.
    ///
    /// `request` must be the request passed to [`Self::prepare`] and
    /// `prompt_token_ids` the prompt it produced, so that parsers resolve and
    /// initialize the same way as they would during generation.
    ///
    /// The stream ends at the first chunk with a finish reason, or earlier when
    /// a stop string in `request.decode_options` matches, dropping `outputs`.
    /// It fails if `outputs` ends without a finish reason. With
    /// `request.intermediate` the events are incremental deltas, otherwise the
    /// output arrives whole at the end.
    ///
    /// The returned stream's [`ChatEventStream::sampling`] holds only the
    /// request's own values, as model defaults are resolved where generation
    /// happens.
    pub fn detokenize_stream(
        &self,
        mut request: ChatRequest,
        text_processor: &TextRequestProcessor,
        prompt_token_ids: Vec<u32>,
        outputs: impl Stream<Item = DetokenizeChunk> + Send + Unpin + 'static,
    ) -> Result<ChatEventStream> {
        request.validate()?;
        // Decoding skips the text request, which validates these in generation.
        request.decode_options.validate(&request.request_id)?;
        self.map_reasoning_effort(&mut request);

        let mut output_processor = self.new_output_processor(&mut request)?;
        output_processor.initialize(&prompt_token_ids)?;
        // Resolve the generation-config default like the text request would, so
        // that decoding matches the worker's.
        let decode_options = &mut request.decode_options;
        decode_options.skip_special_tokens = decode_options
            .skip_special_tokens
            .or(text_processor.default_skip_special_tokens()?);

        let request_id = request.request_id.clone();
        let sampling = EffectiveSampling {
            temperature: request.sampling_params.temperature.unwrap_or(1.0),
            top_p: request.sampling_params.top_p.unwrap_or(1.0),
            max_tokens: request.sampling_params.max_tokens.unwrap_or(0),
            presence_penalty: request.sampling_params.presence_penalty.unwrap_or(0.0),
            frequency_penalty: request.sampling_params.frequency_penalty.unwrap_or(0.0),
        };
        // The decoder reads the prompt from the first output.
        let mut prompt_info = Some(Box::new(GeneratePromptInfo {
            prompt_token_ids: prompt_token_ids.into(),
            prompt_logprobs: None,
            prompt_token_id_logprobs: None,
        }));
        let outputs = outputs.map(move |chunk| {
            Ok(GenerateOutput {
                request_id: request_id.clone(),
                prompt_info: prompt_info.take(),
                token_ids: chunk.token_ids,
                logprobs: chunk.logprobs,
                finish_reason: chunk.finish_reason,
                prompt_cache_usage: PromptCacheUsage {
                    cached_token_count: chunk.num_cached_tokens,
                    ..Default::default()
                },
                kv_transfer_params: chunk.kv_transfer_params,
                ec_transfer_params: chunk.ec_transfer_params,
                sampling_mask: None,
                spec_decode_metrics: None,
                weight_versions: Default::default(),
                routed_experts: Default::default(),
                timestamps: Default::default(),
            })
        });
        let decoded_stream = vllm_text::output::decoded_text_event_stream(
            request.request_id.clone(),
            text_processor.tokenizer(),
            outputs,
            request.decode_options,
            request.intermediate,
        )
        .map_err(Error::from)
        .boxed();

        let events = output_processor.process(decoded_stream)?;
        Ok(ChatEventStream::new(request.request_id, sampling, events))
    }

    /// Effective reasoning parser name for this model, if parsing is enabled.
    pub fn reasoning_parser_name(&self) -> Option<&str> {
        self.backend.reasoning_parser_name()
    }

    fn new_output_processor(&self, request: &mut ChatRequest) -> Result<DynChatOutputProcessor> {
        self.backend.new_chat_output_processor(
            request,
            NewChatOutputProcessorOptions {
                tool_strict_level: self.tool_strict_level,
            },
        )
    }
}

/// One chat request rendered, tokenized, and ready for submission.
pub struct PreparedChatRequest {
    /// The tokenized text request, with any output grammar applied.
    pub text_request: TextRequest,
    /// Request-scoped processors for the decoded output, one per sample.
    pub output_processors: Vec<DynChatOutputProcessor>,
    /// The rendered prompt text, when the request asked for it and the
    /// renderer produced text.
    pub prompt_text: Option<String>,
}

/// Structured chat facade above [`TextLlm`].
///
/// This layer stays above raw text semantics: it takes care of chat-template
/// rendering, exposes structured assistant events, and adds chat-specific
/// request semantics such as tool calls.
pub struct ChatLlm {
    text: TextLlm,
    processor: ChatRequestProcessor,
}

impl ChatLlm {
    /// Create a new chat facade from a text-generation facade plus a chat
    /// backend.
    pub fn new(text: TextLlm, backend: DynChatBackend) -> Self {
        let info = text.llm().info();
        let processor =
            ChatRequestProcessor::new(backend, info.model_dtype, Some(info.max_model_len));

        Self { text, processor }
    }

    /// Convenience constructor for one shared backend object that implements
    /// both text and chat responsibilities.
    pub fn from_shared_backend(llm: impl Llm, backend: DynChatTextBackend) -> Self {
        let text = TextLlm::new(llm, backend.clone());
        Self::new(text, backend)
    }

    /// Set the served model name that labels frontend metrics; see
    /// [`TextLlm::with_served_model_name`].
    pub fn with_served_model_name(mut self, served_model_name: impl Into<String>) -> Self {
        self.text = self.text.with_served_model_name(served_model_name);
        self
    }

    /// Set the server-side floor for tool-call structural tags, or `None` for
    /// the tool parser's default level.
    pub fn with_tool_strict_level(mut self, tool_strict_level: Option<ToolStrictLevel>) -> Self {
        self.processor.tool_strict_level = tool_strict_level;
        self
    }

    /// Set server-side rewrites of the request's typed reasoning effort.
    pub fn with_reasoning_effort_map(
        mut self,
        reasoning_effort_map: HashMap<String, String>,
    ) -> Self {
        self.processor.reasoning_effort_map = reasoning_effort_map;
        self
    }

    /// Set whether request-level tools are left out of the prompt when
    /// `tool_choice` is `none`.
    pub fn with_exclude_tools_when_tool_choice_none(mut self, exclude: bool) -> Self {
        self.processor.exclude_tools_when_tool_choice_none = exclude;
        self
    }

    /// Set the shm multimodal processor cache shared with the engine's
    /// workers, which requests submitted to the engine use.
    pub fn with_mm_processor_cache(
        mut self,
        mm_processor_cache: Option<Arc<multimodal::MmProcessorCache>>,
    ) -> Self {
        self.processor.mm_processor_cache = mm_processor_cache;
        self
    }

    /// The shm multimodal processor cache, when enabled.
    pub fn mm_processor_cache(&self) -> Option<&multimodal::MmProcessorCache> {
        self.processor.mm_processor_cache.as_deref()
    }

    /// Override the effective model dtype used for multimodal tensor encoding.
    pub fn with_model_dtype(mut self, model_dtype: ModelDtype) -> Self {
        self.processor.model_dtype = Some(model_dtype);
        self
    }

    /// Tokenizer vocabulary size.
    pub fn tokenizer_vocab_size(&self) -> usize {
        self.text.tokenizer_vocab_size()
    }

    /// Model vocabulary size from the model config.
    pub fn model_vocab_size(&self) -> usize {
        self.text.model_vocab_size()
    }

    /// Expose the underlying text facade for raw text-generation routes such as
    /// `/v1/completions`.
    pub fn text(&self) -> &TextLlm {
        &self.text
    }

    /// Return the chat request processor.
    pub fn request_processor(&self) -> &ChatRequestProcessor {
        &self.processor
    }

    /// Return the model ID reported by the underlying text backend.
    pub fn model_id(&self) -> &str {
        self.text.model_id()
    }

    /// Return the served model name that labels frontend metrics.
    pub fn served_model_name(&self) -> &str {
        self.text.served_model_name()
    }

    /// Whether the loaded backend has a registered multimodal processor.
    pub fn supports_multimodal(&self) -> bool {
        self.processor.backend.multimodal_model_info().is_some()
    }

    /// Prepare media for an already-tokenized request.
    /// Raw content is preprocessed; inline features are checked against model
    /// capabilities, modality limits, and the final prompt positions. With
    /// both, raw content expands only the tokens after the last feature range.
    pub async fn prepare_media(
        &self,
        media: impl Into<multimodal::MultimodalInput>,
        token_ids: &mut Vec<u32>,
    ) -> Result<Option<MmFeatures>> {
        self.processor.prepare_media(media.into(), token_ids).await
    }

    /// Effective tool-call parser name for this model, if parsing is enabled.
    pub fn tool_call_parser_name(&self) -> Option<&str> {
        self.processor.backend.tool_call_parser_name()
    }

    /// Effective reasoning parser name for this model, if parsing is enabled.
    pub fn reasoning_parser_name(&self) -> Option<&str> {
        self.processor.backend.reasoning_parser_name()
    }

    /// Render, tokenize, and submit one chat request.
    pub async fn chat(&self, request: ChatRequest) -> Result<ChatEventStream> {
        let mut streams = self.chat_n(request, NonZeroU32::MIN).await?;
        Ok(streams.pop().expect("one event stream per sample"))
    }

    /// Render and tokenize one chat request once, submit it as `n` parallel
    /// samples, and return one event stream per sample, in index order.
    pub async fn chat_n(
        &self,
        request: ChatRequest,
        n: NonZeroU32,
    ) -> Result<Vec<ChatEventStream>> {
        // Like Python's `render_chat`, record successful renders: templating,
        // multimodal preprocessing, and tokenization.
        let render_start = Instant::now();
        let PreparedChatRequest {
            text_request,
            output_processors,
            prompt_text,
        } = self.processor.prepare(request, n, self.text.request_processor()).await?;
        METRICS.renderer.observe_request_render_duration(
            self.served_model_name(),
            RenderRequestType::Chat,
            render_start.elapsed(),
        );
        let request_id = text_request.request_id.clone();
        let prepared = self.text.request_processor().prepare(text_request)?;
        let sampling = prepared.effective_sampling();
        let decoded_streams = self.text.generate_prepared_n(prepared, n).await?;

        output_processors
            .into_iter()
            .zip(decoded_streams)
            .map(|(output_processor, decoded_stream)| {
                let structured_stream =
                    output_processor.process(decoded_stream.map_err(Error::from).boxed())?;
                Ok(
                    ChatEventStream::new(request_id.clone(), sampling, structured_stream)
                        .with_prompt_text(prompt_text.clone()),
                )
            })
            .collect()
    }

    /// Abort in-flight requests by their external (user-supplied) request ids.
    pub async fn abort(&self, external_ids: &[String]) -> Result<()> {
        self.text.abort(external_ids).await?;
        Ok(())
    }

    /// Shut down the underlying LLM client and its background tasks.
    pub async fn shutdown(self) -> Result<()> {
        self.text.shutdown().await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use thiserror_ext::AsReport;

    use super::{ParserSelection, validate_parser_overrides};
    use crate::parser::reasoning::names;

    #[test]
    fn validate_parser_overrides_accepts_registered_names() {
        validate_parser_overrides(
            &ParserSelection::Explicit("llama3_json".to_string()),
            &ParserSelection::Explicit(names::QWEN3.to_string()),
        )
        .unwrap();
    }

    #[test]
    fn validate_parser_overrides_accepts_explicit_kimi_k3() {
        let selection = ParserSelection::Explicit("kimi_k3".to_string());
        validate_parser_overrides(&selection, &selection).unwrap();
    }

    #[test]
    fn validate_parser_overrides_accepts_explicit_hf() {
        let selection = ParserSelection::Explicit("hf".to_string());
        validate_parser_overrides(&selection, &selection).unwrap();
    }

    #[test]
    fn validate_parser_overrides_accepts_auto_and_none() {
        validate_parser_overrides(&ParserSelection::Auto, &ParserSelection::None).unwrap();
    }

    #[test]
    fn validate_parser_overrides_rejects_unknown_tool_parser() {
        let error = validate_parser_overrides(
            &ParserSelection::Explicit("definitely_missing_tool_parser".to_string()),
            &ParserSelection::Auto,
        )
        .unwrap_err();

        expect_test::expect!["tool parser `definitely_missing_tool_parser` is not registered (choose from: beam, deepseek_v3, deepseek_v31, deepseek_v32, deepseek_v4, deepseek_v41, gemma4, glm45, glm47, granite4, hermes, hf, hy_v3, hy_v4, inkling, internlm, kimi_k2, kimi_k3, llama3_json, llama4_json, mimo, minimax_m2, minimax_m3, mistral, muse, musespark, openai, openai_gptoss, qwen3_coder, qwen3_json, qwen3_xml, seed_oss, step5)"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn validate_parser_overrides_rejects_unknown_reasoning_parser() {
        let error = validate_parser_overrides(
            &ParserSelection::Auto,
            &ParserSelection::Explicit("definitely_missing_reasoning_parser".to_string()),
        )
        .unwrap_err();

        expect_test::expect!["reasoning parser `definitely_missing_reasoning_parser` is not registered (choose from: beam, cohere_cmd, deepseek_r1, deepseek_v3, deepseek_v4, deepseek_v41, gemma4, glm45, glm47, hf, hy_v3, hy_v4, inkling, kimi, kimi_k2, kimi_k3, mimo, minimax_m2, minimax_m3, mistral, muse, musespark, nemotron_v3, openai, openai_gptoss, qwen3, seed_oss, step3, step3p5, step5)"].assert_eq(&error.to_report_string());
    }
}
