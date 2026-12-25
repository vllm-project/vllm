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
    AssistantToolCall, ChatEvent, ChatTokenUsage, Phase,
};
use futures::{StreamExt, TryStreamExt as _};
pub use llm_multimodal::MediaContentPart;
pub use multimodal::{InputAudioFormat, MultimodalRegistry, mm_request_span, mm_timing_layer};
use output::apply_output_grammar;
pub use output::{
    ChatOutputProcessor, DefaultChatOutputProcessor, DynChatOutputProcessor, ResolvedParsers,
};
pub use parser::reasoning::{
    ReasoningDelta, ReasoningError, ReasoningParser, ReasoningParserRegistry,
};
pub use parser::tool::{ToolParser, ToolParserError, ToolParserRegistry};
pub use parser::unified::UnifiedParserRegistry;
pub use parser::{ParserSelection, ToolStrictLevel};
pub use reasoning::EffortValue;
pub use registry::{ModelRegistry, Registry, register_builtin_models};
pub use renderer::hf::ChatTemplateContentFormatOption;
pub use renderer::{
    ChatRenderer, DeepSeekV4ChatRenderer, DeepSeekV32ChatRenderer, DeepSeekV41ChatRenderer,
    DynChatRenderer, HarmonyChatRenderer, InklingChatRenderer, KimiK3ChatRenderer, KimiK3Variant,
    MediaPartSource, Qwen4ChatRenderer, RenderedPrompt, RendererContext, RendererRegistry,
    RendererSelection,
};
pub use request::{
    AllowedToolsMode, ChatContent, ChatContentPart, ChatDocument, ChatMessage, ChatOptions,
    ChatRequest, ChatRole, ChatTool, ChatToolChoice, GenerationPromptMode, OperatorRole,
    OperatorText, ResolvedToolContext, SamplingParams,
};
pub use stream::{ChatEventStream, ChatEventStreamTrait, CollectedAssistantMessage};
pub use vllm_engine_core_client::protocol::multimodal::MmFeatures;
pub use vllm_llm::FinishReason;
pub use vllm_text::GenerationConfigMode;

mod backend;
mod beam_search;
mod error;
mod event;
pub mod multimodal;
mod output;
mod parser;
mod reasoning;
mod registry;
mod renderer;
mod request;
mod stream;

use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Instant;

use tokio::sync::{Semaphore, SemaphorePermit};
use tracing::warn;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::multimodal::MmFeatureSpec;
use vllm_engine_core_client::protocol::request::ReasoningParserKwargs;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
use vllm_llm::Llm;
use vllm_metrics::{METRICS, RenderRequestType};
use vllm_text::tokenizer::DynTokenizer;
use vllm_text::{Prompt, TextLlm, TextRequest, TextRequestProcessor};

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
    /// One permit per request preparing media, which holds the fetched media
    /// and processed tensors until its features are built.
    media_permits: Semaphore,
    /// One permit per render job. Rendering is CPU-bound, but Tokio's blocking
    /// pool starts up to 512 threads, and a renderer that tokenizes leaves a
    /// fastokens cache of 16 MiB or more on each thread it runs on.
    render_permits: Arc<Semaphore>,
}

/// Cap on concurrent render jobs, for hosts with more cores.
const MAX_RENDER_CONCURRENCY: usize = 32;

static OUTPUT_GRAMMAR_SKIPPED_ONCE: Once = Once::new();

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
            media_permits: Semaphore::new(Semaphore::MAX_PERMITS),
            render_permits: Arc::new(Semaphore::new(
                std::thread::available_parallelism()
                    .map_or(MAX_RENDER_CONCURRENCY, NonZeroUsize::get)
                    .min(MAX_RENDER_CONCURRENCY),
            )),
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
    ///
    /// `none` without an entry, or mapped to `auto`, becomes the renderer's
    /// fallback if it cannot turn reasoning off.
    fn map_reasoning_effort(&self, request: &mut ChatRequest) {
        let Some(EffortValue::String(effort)) = &mut request.chat_options.reasoning_effort else {
            return;
        };
        let mapped = match self.reasoning_effort_map.get(effort.as_str()).map(String::as_str) {
            None | Some("auto") if effort == "none" => {
                self.backend.chat_renderer().none_effort_fallback()
            }
            mapped => mapped,
        };
        if let Some(mapped) = mapped {
            *effort = mapped.to_owned();
        }
    }

    /// Configure whether request-level tools are left out of the prompt when
    /// `tool_choice` is `none`.
    pub fn with_exclude_tools_when_tool_choice_none(mut self, exclude: bool) -> Self {
        self.exclude_tools_when_tool_choice_none = exclude;
        self
    }

    /// Configure how many requests may prepare media at once; unbounded by
    /// default.
    pub fn with_media_concurrency(mut self, media_concurrency: NonZeroUsize) -> Self {
        self.media_permits = Semaphore::new(media_concurrency.get().min(Semaphore::MAX_PERMITS));
        self
    }

    async fn acquire_media_permit(&self) -> SemaphorePermit<'_> {
        (self.media_permits.acquire().await).expect("media permits are never closed")
    }

    async fn finalize_rendered_prompt(
        &self,
        request: &ChatRequest,
        rendered: RenderedPrompt,
        mm_cache: Option<&multimodal::MmCachePins>,
    ) -> Result<(Prompt, Option<MmFeatures>)> {
        let media_is_empty = match &rendered.media_order {
            Some(media_order) => media_order.is_empty(),
            None => !request.has_multimodal(),
        };
        match self.model_dtype {
            Some(model_dtype) => {
                let _permit = if media_is_empty {
                    None
                } else {
                    Some(self.acquire_media_permit().await)
                };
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
        mm_cache: Option<&multimodal::MmCachePins>,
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
            let _permit = self.acquire_media_permit().await;
            match raw {
                multimodal::RawMedia::Unexpanded(parts) => {
                    info.append_multimodal(
                        &mut features,
                        parts,
                        token_ids,
                        model_dtype,
                        self.max_model_len,
                        mm_cache,
                    )
                    .await?;
                }
                multimodal::RawMedia::AtPlaceholders(items) => {
                    info.append_raw_at_placeholders(
                        &mut features,
                        items,
                        token_ids,
                        model_dtype,
                        self.max_model_len,
                        mm_cache,
                    )
                    .await?;
                }
            }
        }
        Ok(Some(features))
    }

    /// Render one request into a text request. With `prompt_text_tokenizer`,
    /// also return the rendered prompt text, decoded with that tokenizer when
    /// the renderer produced token IDs.
    async fn prepare_text_request(
        &self,
        mut request: ChatRequest,
        mm_cache: Option<&multimodal::MmCachePins>,
        prompt_text_tokenizer: Option<DynTokenizer>,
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
        let permit = (Arc::clone(&self.render_permits).acquire_owned().await)
            .expect("render permits are never closed");
        let (mut rendered, prompt_text, request) = tokio::task::spawn_blocking(move || {
            // Held by the job itself, which keeps running if the request is dropped.
            let _permit = permit;
            let rendered = renderer.render(&request)?;
            // Taken before media placeholders are expanded, like Python.
            let prompt_text = prompt_text_tokenizer
                .map(|tokenizer| match &rendered.prompt {
                    Prompt::Text(text) => Ok(text.clone()),
                    Prompt::TokenIds(token_ids) => tokenizer.decode(token_ids, false),
                })
                .transpose()?;
            Ok::<_, Error>((rendered, prompt_text, request))
        })
        .await
        .map_err(|e| Error::ChatTemplate(format!("render task join error: {e}")))??;
        let chat_template_kwargs = std::mem::take(&mut rendered.effective_template_kwargs);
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
        let (text_request, _) = self.prepare_text_request(request, None, None).await?;
        Ok(text_request)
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
        self.prepare(request, n, text_processor, None).await
    }

    /// Prepare one chat request without submitting it to an engine.
    ///
    /// The returned text request is already tokenized: the output processors
    /// are initialized from the final prompt token IDs and their grammar, if
    /// any, is applied to the request before it is handed to `text_processor`
    /// again for lowering. The prompt is rendered once; each of the `n`
    /// samples gets its own output processor, since parsing is stateful.
    ///
    /// Media goes through the request's pins on the shm multimodal processor
    /// cache, if any, so the prepared request must be submitted before they
    /// drop to the engine whose workers consume its shm handles.
    pub async fn prepare(
        &self,
        mut request: ChatRequest,
        n: NonZeroU32,
        text_processor: &TextRequestProcessor,
        mm_cache: Option<&multimodal::MmCachePins>,
    ) -> Result<PreparedChatRequest> {
        request.validate()?;
        self.map_reasoning_effort(&mut request);
        request.chat_options.normalize_template_kwargs()?;

        let mut output_processors = (0..n.get())
            .map(|_| {
                self.backend.new_chat_output_processor(
                    &mut request,
                    NewChatOutputProcessorOptions {
                        tool_strict_level: self.tool_strict_level,
                    },
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let prompt_text_tokenizer = request.return_prompt_text.then(|| text_processor.tokenizer());
        let (mut text_request, prompt_text) =
            self.prepare_text_request(request, mm_cache, prompt_text_tokenizer).await?;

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
}

/// One chat request rendered, tokenized, and ready for submission.
pub struct PreparedChatRequest {
    /// The tokenized text request, with any output grammar applied.
    pub text_request: TextRequest,
    /// Request-scoped processors for the decoded output, one per sample.
    pub output_processors: Vec<DynChatOutputProcessor>,
    /// The rendered prompt text, when the request asked for it.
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

    /// Set how many requests may prepare media at once.
    pub fn with_media_concurrency(mut self, media_concurrency: NonZeroUsize) -> Self {
        self.processor = self.processor.with_media_concurrency(media_concurrency);
        self
    }

    /// The shm multimodal processor cache, when enabled.
    pub fn mm_processor_cache(&self) -> Option<&multimodal::MmProcessorCache> {
        self.processor.mm_processor_cache.as_deref()
    }

    /// New pins on the shm multimodal processor cache, when enabled, for the
    /// media of one request submitted to the engine.
    pub fn mm_cache_pins(&self) -> Option<multimodal::MmCachePins> {
        self.processor.mm_processor_cache.as_ref().map(|cache| cache.pins())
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
    /// Inline features without an encoder input are marked metadata-only and
    /// need an engine that allows missing multimodal embeddings.
    ///
    /// Raw content goes through `mm_cache`, as in [`ChatRequestProcessor::prepare`].
    pub async fn prepare_media(
        &self,
        media: impl Into<multimodal::MultimodalInput>,
        token_ids: &mut Vec<u32>,
        mm_cache: Option<&multimodal::MmCachePins>,
    ) -> Result<Option<MmFeatures>> {
        let mut media = media.into();
        // A language-model-only server has no multimodal processor, but an
        // engine that accepts missing embeddings (a KV consumer started with
        // `--enable-mm-embeds`) still takes items whose embeddings arrive by
        // transfer. Only their structure can be checked.
        if !self.supports_multimodal()
            && self.text.llm().info().allow_missing_mm_embeddings
            && media.raw.is_empty()
            && !media.preprocessed.is_empty()
            && media.preprocessed.iter().all(|feature| feature.is_metadata_only)
        {
            multimodal::preprocessed::validate_features(&mut media.preprocessed, token_ids.len())?;
            return Ok(Some(media.preprocessed));
        }
        self.check_encoder_inputs(&mut media.preprocessed)?;
        self.processor.prepare_media(media, token_ids, mm_cache).await
    }

    /// Mark inline features without an encoder input as metadata-only, and
    /// reject them unless the engine allows missing multimodal embeddings, as
    /// an EC or KV consumer does.
    fn check_encoder_inputs(&self, features: &mut [MmFeatureSpec]) -> Result<()> {
        for feature in features.iter_mut() {
            feature.is_metadata_only = !feature.has_encoder_input();
        }
        if self.text.llm().info().allow_missing_mm_embeddings {
            return Ok(());
        }
        match features.iter().find(|feature| feature.is_metadata_only) {
            Some(feature) => Err(Error::MissingEncoderInput {
                modality: feature.modality.as_str().to_owned(),
            }),
            None => Ok(()),
        }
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
        // multimodal preprocessing, tokenization, and the prompt length check.
        let render_start = Instant::now();
        let mm_cache = self.mm_cache_pins();
        let PreparedChatRequest {
            text_request,
            output_processors,
            prompt_text,
        } = (self.processor)
            .prepare(request, n, self.text.request_processor(), mm_cache.as_ref())
            .await?;
        let request_id = text_request.request_id.clone();
        let prepared = self.text.request_processor().prepare(text_request)?;
        METRICS.renderer.observe_request_render_duration(
            self.served_model_name(),
            RenderRequestType::Chat,
            render_start.elapsed(),
        );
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
    /// Returns the number of engine requests aborted.
    pub async fn abort(&self, external_ids: &[String]) -> Result<usize> {
        Ok(self.text.abort(external_ids).await?)
    }

    /// Shut down the underlying LLM client and its background tasks.
    pub async fn shutdown(self) -> Result<()> {
        self.text.shutdown().await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::num::NonZeroU32;
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    use thiserror_ext::AsReport;
    use tokio::sync::Semaphore;
    use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};
    use tokio::time::timeout;
    use vllm_engine_core_client::protocol::dtype::ModelDtype;
    use vllm_text::{Prompt, TextRequestProcessor};

    use super::{
        ChatBackend, ChatContentPart, ChatMessage, ChatRenderer, ChatRequest, ChatRequestProcessor,
        DynChatOutputProcessor, DynChatRenderer, NewChatOutputProcessorOptions, ParserSelection,
        RenderedPrompt, Result, load_model_backends,
    };
    use crate::parser::reasoning::names;
    use crate::registry::{builtin, test_registry};

    /// A prompt rendered as token IDs is reported as the text the renderer
    /// wrote: control tokens kept, client text unchanged, and one placeholder
    /// per image. The checkpoints cover the ways token IDs decode: byte-level
    /// BPE, tiktoken, and SentencePiece-style byte fallback.
    #[tokio::test]
    async fn prompt_text_is_the_text_of_a_token_id_prompt() {
        const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        // Spaces at both ends, NFC and NFD, a ZWJ sequence, a character split
        // over several tokens, U+FFFD itself, control characters, and each
        // checkpoint's own control-token spellings.
        let text = "  \u{e9} e\u{301} 👩🏽\u{200d}💻 𒀀 \u{fffd}\0\r\n\t\t<|sep|><ctrl100><｜User｜> ";

        for (model_id, has_image, expected) in [
            (
                "deepseek-ai/DeepSeek-V4.1-Flash",
                true,
                format!(
                    "<｜begin▁of▁sentence｜><｜System｜>Be terse.<｜User｜>{text}\n\n\
                     <｜deepseek_image｜><｜Assistant｜></think>"
                ),
            ),
            (
                "moonshotai/Kimi-K3",
                true,
                format!(
                    "<|open|>message role=\"system\"<|sep|>Be terse.<|close|>message<|sep|><|end_of_msg|>\
                     <|open|>message role=\"user\"<|sep|>{text}<|media_pad|><|close|>message<|sep|><|end_of_msg|>\
                     <|open|>message role=\"assistant\"<|sep|><|open|>response<|sep|>"
                ),
            ),
            (
                "Amazon-FMR/Ergo",
                false,
                format!(
                    "System<ctrl0>Be terse.<ctrl100>\nUser<ctrl0>{text}<ctrl100>\n\
                     Assistant<ctrl0><ctrl1><ctrl2>"
                ),
            ),
        ] {
            let backends =
                load_model_backends(model_id, Default::default(), &builtin()).await.unwrap();
            let processor =
                ChatRequestProcessor::new(backends.chat_backend, Some(ModelDtype::Float32), None);
            let text_processor = TextRequestProcessor::new(backends.text_backend, 8192);
            let mut parts = vec![ChatContentPart::text(text)];
            parts.extend(has_image.then(|| ChatContentPart::image_url(PNG)));
            let mut request = ChatRequest {
                messages: vec![ChatMessage::system("Be terse."), ChatMessage::user(parts)],
                return_prompt_text: true,
                ..ChatRequest::for_test()
            };
            request
                .chat_options
                .template_kwargs
                .insert("thinking".to_string(), false.into());

            let prepared = processor
                .prepare_for_render(request, NonZeroU32::MIN, &text_processor)
                .await
                .unwrap();

            assert_eq!(
                prepared.prompt_text.as_deref(),
                Some(expected.as_str()),
                "{model_id}"
            );
            // The prompt itself holds the expanded image.
            let features = prepared.text_request.mm_features.unwrap_or_default();
            assert_eq!(features.len(), usize::from(has_image), "{model_id}");
            assert!(
                features.iter().all(|feature| feature.mm_position.length > 1),
                "{model_id}"
            );
        }
    }

    /// Reports each render's request ID when it starts, then blocks until the
    /// test releases one render.
    #[derive(Clone)]
    struct BlockingRenderer {
        started: UnboundedSender<String>,
        release: Arc<Mutex<mpsc::Receiver<()>>>,
    }

    impl ChatRenderer for BlockingRenderer {
        fn render(&self, request: &ChatRequest) -> Result<RenderedPrompt> {
            self.started.send(request.request_id.clone()).unwrap();
            self.release.lock().unwrap().recv().unwrap();
            Ok(RenderedPrompt {
                prompt: Prompt::Text(String::new()),
                media_order: None,
                effective_template_kwargs: HashMap::new(),
            })
        }
    }

    impl ChatBackend for BlockingRenderer {
        fn chat_renderer(&self) -> DynChatRenderer {
            Arc::new(self.clone())
        }

        fn new_chat_output_processor(
            &self,
            _request: &mut ChatRequest,
            _options: NewChatOutputProcessorOptions,
        ) -> Result<DynChatOutputProcessor> {
            unreachable!("the test only renders")
        }
    }

    /// A render waits for a permit, and a dropped request's render holds its
    /// permit until it returns, since a blocking job cannot be cancelled.
    #[tokio::test]
    async fn render_waits_for_running_renders_even_if_their_request_is_dropped() {
        let (started_tx, mut started) = unbounded_channel();
        let (release, release_rx) = mpsc::channel();
        let renderer = BlockingRenderer {
            started: started_tx,
            release: Arc::new(Mutex::new(release_rx)),
        };
        let processor = Arc::new(ChatRequestProcessor {
            render_permits: Arc::new(Semaphore::new(1)),
            ..ChatRequestProcessor::new(Arc::new(renderer), None, None)
        });
        let prepare = |request_id: &str| {
            let processor = Arc::clone(&processor);
            let request = ChatRequest {
                request_id: request_id.to_string(),
                ..ChatRequest::for_test()
            };
            tokio::spawn(async move { processor.prepare_for_tokenization(request).await })
        };

        let dropped = prepare("dropped");
        assert_eq!(started.recv().await.as_deref(), Some("dropped"));
        dropped.abort();
        assert!(dropped.await.unwrap_err().is_cancelled());

        let waiting = prepare("waiting");
        // No signal exists for a render that has not started, so a bounded wait
        // stands in: with a free permit it starts within milliseconds.
        let early = timeout(Duration::from_millis(200), started.recv()).await;
        assert!(early.is_err(), "rendered without a permit");

        release.send(()).unwrap();
        assert_eq!(started.recv().await.as_deref(), Some("waiting"));
        release.send(()).unwrap();
        waiting.await.unwrap().unwrap();
    }

    #[test]
    fn validate_parser_overrides_accepts_registered_names() {
        builtin()
            .validate_parser_overrides(
                &ParserSelection::Explicit("llama3_json".to_string()),
                &ParserSelection::Explicit(names::QWEN3.to_string()),
            )
            .unwrap();
    }

    #[test]
    fn validate_parser_overrides_accepts_explicit_kimi_k3() {
        let selection = ParserSelection::Explicit("kimi_k3".to_string());
        builtin().validate_parser_overrides(&selection, &selection).unwrap();
    }

    #[test]
    fn validate_parser_overrides_accepts_explicit_hf() {
        let selection = ParserSelection::Explicit("hf".to_string());
        builtin().validate_parser_overrides(&selection, &selection).unwrap();
    }

    #[test]
    fn validate_parser_overrides_accepts_auto_and_none() {
        test_registry()
            .validate_parser_overrides(&ParserSelection::Auto, &ParserSelection::None)
            .unwrap();
    }

    #[test]
    fn validate_parser_overrides_rejects_unknown_tool_parser() {
        let error = test_registry()
            .validate_parser_overrides(
                &ParserSelection::Explicit("definitely_missing_tool_parser".to_string()),
                &ParserSelection::Auto,
            )
            .unwrap_err();

        expect_test::expect!["tool parser `definitely_missing_tool_parser` is not registered (choose from: hf, test_tool, test_tool_alias, test_unified)"].assert_eq(&error.to_report_string());
    }

    #[test]
    fn validate_parser_overrides_rejects_unknown_reasoning_parser() {
        let error = test_registry()
            .validate_parser_overrides(
                &ParserSelection::Auto,
                &ParserSelection::Explicit("definitely_missing_reasoning_parser".to_string()),
            )
            .unwrap_err();

        expect_test::expect!["reasoning parser `definitely_missing_reasoning_parser` is not registered (choose from: hf, test_reasoning, test_unified)"].assert_eq(&error.to_report_string());
    }
}
