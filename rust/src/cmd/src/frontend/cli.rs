// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! CLI argument definitions for the serving commands of `vllm-rs`.
//!
//! Python vLLM references:
//! - Engine args: <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/engine/arg_utils.py#L657-L1311>
//! - Environment variables: <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/envs.py#L472>

mod args_json;
mod engine_core;
mod listener;
mod logging;
mod media;
mod mm_cache;
mod model;
mod ssl;
mod unsupported;

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use anyhow::Context as _;
use clap::builder::TypedValueParser as _;
use clap::{ArgAction, Args, Subcommand};
use educe::Educe;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::{DefaultOnNull, OneOrMany, serde_as};
use thiserror_ext::AsReport as _;
use uuid::Uuid;
use vllm_chat::GenerationConfigMode;
use vllm_chat::ModelRegistry;
use vllm_chat::ToolStrictLevel;
use vllm_chat::multimodal::{MediaFetchPolicy, MmLimitPerPrompt};
use vllm_engine_core_client::TransportMode;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
use vllm_managed_engine::ManagedEngineConfig;
use vllm_managed_engine::cli::{ManagedEngineArgs, parse_human_readable_int};
use vllm_managed_engine::data_parallel::{DataParallelLbArgs, DataParallelTopology};
use vllm_mm_cache::MmCacheConfig;
use vllm_server::{
    AccessLogConfig, ApiServerOptions, ChatTemplateContentFormatOption, CoordinatorMode,
    CorsConfig, DEFAULT_KEEP_ALIVE_TIMEOUT, DEFAULT_MAX_COMPLETION_PROMPTS,
    DEFAULT_MAX_N_SEQUENCES, DEFAULT_REQUEST_BODY_LIMIT_BYTES, DecisionsReadStrategy,
    EngineCoreConfig, FingerprintMode, HttpListenerMode, LlmSource, LoraModulePath,
    OutputLogConfig, OutputLogging, ParserSelection, ReasoningEffort, RenderConfig,
    RendererSelection, Server, ServerConfig,
};
use vllm_text::backend::hf::{HfOverrides, ModelFileSources};
use vllm_tracing::{LogFormatter, LogLevel, LogStream};

pub use crate::frontend::cli::args_json::ArgsJsonError;
use crate::frontend::cli::args_json::parse_runtime_args_json;
use crate::frontend::cli::engine_core::EngineCoreArgs;
pub use crate::frontend::cli::listener::ListenerArgs;
use crate::frontend::cli::logging::LoggingArgs;
use crate::frontend::cli::media::MediaArgs;
use crate::frontend::cli::mm_cache::MmProcessorCacheArgs;
use crate::frontend::cli::model::ModelArgs;
use crate::frontend::cli::ssl::SslArgs;
use crate::frontend::cli::unsupported::{AtMost, Fixed, UnsupportedArgs};

/// The serving commands of `vllm-rs`.
#[derive(Debug, Subcommand)]
#[allow(
    clippy::large_enum_variant,
    reason = "parsed once per process, so boxing the arguments would only burden callers"
)]
pub enum FrontendCommand {
    /// Run the Rust OpenAI frontend as a Python-supervised worker.
    Frontend(FrontendArgs),
    /// Launch a managed Python headless engine, then run the Rust OpenAI
    /// frontend.
    Serve(ServeArgs),
    /// Run engine-free request rendering and preprocessing.
    // `--help` lists it after `bench`, which follows this group.
    #[command(display_order = 4)]
    Render(RenderArgs),
}

impl FrontendCommand {
    /// The level of the Rust frontend's own logs for this command.
    pub fn log_level(&self) -> LogLevel {
        self.logging().map_or_else(LogLevel::from_env, LoggingArgs::effective_log_level)
    }

    /// The formatter of the Rust frontend's own logs for this command.
    pub fn log_formatter(&self) -> LogFormatter {
        self.logging().map_or_else(LogFormatter::default, LoggingArgs::log_formatter)
    }

    /// Where the Rust frontend's own logs go for this command: stderr for a
    /// dry run, whose verdict is on stdout.
    pub fn log_stream(&self) -> LogStream {
        match self {
            Self::Frontend(args) if args.dry_run => LogStream::Stderr,
            _ => LogStream::from_env(),
        }
    }

    fn logging(&self) -> Option<&LoggingArgs> {
        match self {
            Self::Serve(args) => Some(&args.logging),
            Self::Frontend(args) => Some(&args.logging),
            Self::Render(_) => None,
        }
    }

    /// Under `serve --debug-cli`, print how the command line was split between
    /// this process and Python, and exit.
    pub fn debug_cli(&self, original_args: &[OsString], repartitioned_args: &[OsString]) {
        if let Self::Serve(serve) = self
            && serve.debug_cli
        {
            println!(
                "Original CLI args: {}\n",
                original_args.join(OsStr::new(" ")).display()
            );
            println!(
                "Repartitioned CLI args: {}\n",
                repartitioned_args.join(OsStr::new(" ")).display()
            );
            println!(
                "Passthrough Python args: {}",
                serve.managed_engine.python_args.join(" ")
            );
            std::process::exit(0);
        }
    }
}

/// Arguments for the engine-free text renderer.
#[derive(Debug, Args, PartialEq, Eq)]
pub struct RenderArgs {
    /// The model and the sources of its tokenizer and config files.
    #[command(flatten)]
    model: ModelArgs,
    /// JSON Merge Patch (RFC 7396) for config.json; null removes a field.
    #[arg(long, value_parser = parse_json::<HfOverrides>, default_value = "{}", value_name = "JSON")]
    hf_overrides: HfOverrides,
    /// HTTP bind host.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// HTTP bind port.
    #[arg(long, default_value_t = 8000)]
    port: u16,
    /// Public model names accepted by the API.
    #[arg(long, num_args = 0..)]
    served_model_name: Vec<String>,
    /// Accept any requested model name. Replaces the deprecated
    /// `VLLM_SKIP_MODEL_NAME_VALIDATION` environment variable.
    #[arg(
        long,
        env = "VLLM_SKIP_MODEL_NAME_VALIDATION",
        value_parser = parse_truthy_flag,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    skip_model_name_validation: bool,
    /// Select the tool-call parser. Use `auto` to infer from the model or
    /// `none` to disable parsing.
    #[arg(long, default_value_t)]
    tool_call_parser: ParserSelection,
    /// Select the reasoning parser. Use `auto` to infer from the model or
    /// `none` to disable parsing.
    #[arg(long, default_value_t)]
    reasoning_parser: ParserSelection,
    /// Server-side floor for structural-tag based tool calling: `auto`,
    /// `function`, or `parameter`. When unset, the tool parser's default
    /// level applies, else `auto`.
    #[arg(long)]
    tool_strict_level: Option<ToolStrictLevel>,
    /// Whether tool calls are constrained to the tool-call format. Like
    /// Python, it is set only through `VLLM_ENFORCE_STRICT_TOOL_CALLING`. The
    /// Rust renderer always builds the tool-call grammar, so only on is
    /// accepted.
    #[arg(
        long,
        hide = true,
        env = "VLLM_ENFORCE_STRICT_TOOL_CALLING",
        value_parser = parse_truthy_flag.try_map(Fixed::<true>::try_from)
    )]
    pub enforce_strict_tool_calling: Option<Fixed<true>>,
    /// Select the native chat renderer implementation.
    #[arg(long = "tokenizer-mode", default_value_t)]
    renderer: RendererSelection,
    /// Override the model chat template with a file path or inline template.
    /// Only the `hf` renderer supports it.
    #[arg(long)]
    chat_template: Option<String>,
    /// Default JSON keyword arguments merged into every chat-template render.
    #[arg(long, value_parser = parse_json::<HashMap<String, Value>>, value_name = "JSON")]
    default_chat_template_kwargs: Option<HashMap<String, Value>>,
    /// JSON mapping that rewrites a request's reasoning effort to a value the
    /// chat template supports. Efforts not listed pass through unchanged, and
    /// `reasoning_effort` in `chat_template_kwargs` is not rewritten.
    /// Without a `none` entry, `none` becomes `low` for models that cannot turn
    /// reasoning off; `{"none": "none"}` keeps it.
    ///
    /// Example: `{"medium": "low", "xhigh": "max"}` for a template that only
    /// knows low, high and max.
    #[arg(long, value_parser = parse_json::<ReasoningEffortMap>, value_name = "JSON")]
    reasoning_effort_map: Option<ReasoningEffortMap>,
    /// Legacy alias for the `none` entry of `--reasoning-effort-map`; an explicit entry wins.
    #[arg(long, hide = true)]
    anthropic_disabled_thinking_effort: Option<String>,
    /// Whether to trust the chat template provided in the request. Only the HF
    /// chat-template renderer honors request templates; native renderers ignore
    /// them.
    #[arg(long, default_missing_value = "true", num_args = 0..=1)]
    trust_request_chat_template: bool,
    /// Exclude tool definitions from the prompt when `tool_choice` is `none`.
    #[arg(long, default_missing_value = "true", num_args = 0..=1)]
    exclude_tools_when_tool_choice_none: bool,
    /// How message content is exposed to the chat template.
    #[arg(long, default_value_t)]
    chat_template_content_format: ChatTemplateContentFormatOption,
    /// Maximum model context length used for request validation. When not set,
    /// prompt-length validation is skipped and the engine enforces its own limit in later stage.
    /// Set it to the engine's for multimodal models: some image processors size
    /// images to fit it.
    #[arg(long)]
    max_model_len: Option<u32>,
    /// Maximum accepted logprobs count; -1 disables the cap.
    #[arg(long, value_parser = clap::value_parser!(i32).range(-1..), allow_negative_numbers = true)]
    max_logprobs: Option<i32>,
    /// LoRA adapters whose names are accepted as the request model, each as
    /// `name=path` or a JSON object: `{"name": "name", "path": "lora_path",
    /// "base_model_name": "id"}`. Rendering does not load adapter weights.
    #[arg(long, num_args = 1.., value_name = "MODULE")]
    lora_modules: Vec<LoraModulePath>,
    /// Disable multimodal preprocessing and treat the model as language-only.
    #[arg(long)]
    language_model_only: bool,
    /// Dtype that multimodal inputs are preprocessed in; set it to the
    /// engine's `--dtype`. `auto` follows the model config's dtype (or its
    /// `text_config`'s), running float32 checkpoints in bfloat16 like vLLM; it
    /// does not inspect weights or the GPU, so pass the engine's dtype when it
    /// differs.
    #[arg(long, value_enum, default_value_t)]
    dtype: DtypeArg,
    /// The maximum number of input items allowed per prompt for each
    /// modality, as a JSON object (e.g. `{"image": 16, "video": 2}`); set it
    /// to the engine's `--limit-mm-per-prompt`. Unspecified modalities
    /// default to the model's default, else 999 items.
    ///
    /// Also accepts the engine's configurable form
    /// (e.g. `{"video": {"count": 1, "num_frames": 32}}`); only `count`
    /// applies to rendering.
    #[arg(long, value_parser = parse_json::<MmLimitPerPrompt>, value_name = "JSON", default_value = "{}")]
    limit_mm_per_prompt: MmLimitPerPrompt,
    /// Multimodal processor options as JSON, merged into each modality's
    /// checkpoint configuration before its processor is constructed.
    #[arg(long, value_parser = parse_json::<HashMap<String, Value>>, value_name = "JSON", default_value = "{}")]
    mm_processor_kwargs: HashMap<String, Value>,
    /// Python's media access, fetching and decoding settings; the render
    /// server fetches media too.
    #[command(flatten)]
    pub media: MediaArgs,
    /// TLS options for HTTPS/mTLS.
    #[command(flatten)]
    ssl: SslArgs,
}

impl RenderArgs {
    pub(super) fn into_config(self) -> RenderConfig {
        let tls = self.ssl.tls_config();
        let ModelFileSources {
            model,
            tokenizer,
            hf_config,
            skip_tokenizer_init,
            hf_token,
        } = self.model.file_sources();

        RenderConfig {
            model: model.id,
            revision: model.revision,
            tokenizer,
            hf_config,
            skip_tokenizer_init,
            hf_token,
            hf_overrides: self.hf_overrides,
            served_model_name: self.served_model_name,
            skip_model_name_validation: self.skip_model_name_validation,
            host: self.host,
            port: self.port,
            tool_call_parser: self.tool_call_parser,
            reasoning_parser: self.reasoning_parser,
            tool_strict_level: self.tool_strict_level,
            renderer: self.renderer.clone(),
            chat_template: self.chat_template,
            default_chat_template_kwargs: self.default_chat_template_kwargs.unwrap_or_default(),
            reasoning_effort_map: ReasoningEffortMap::lower(
                self.reasoning_effort_map.as_ref(),
                self.anthropic_disabled_thinking_effort.as_deref(),
            ),
            trust_request_chat_template: self.trust_request_chat_template,
            exclude_tools_when_tool_choice_none: self.exclude_tools_when_tool_choice_none,
            chat_template_content_format: self.chat_template_content_format,
            max_model_len: self.max_model_len,
            max_logprobs: self.max_logprobs,
            lora_modules: self.lora_modules,
            language_model_only: self.language_model_only,
            dtype: self.dtype.model_dtype(),
            limit_mm_per_prompt: self.limit_mm_per_prompt,
            mm_processor_kwargs: self.mm_processor_kwargs,
            media_access: self.media.media_access(),
            media_concurrency: self.media.media_concurrency(),
            tls,
        }
    }
}

/// `vllm-rs render --dtype` values: vLLM's `--dtype` choices.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum DtypeArg {
    /// Follow the model config.
    #[default]
    Auto,
    #[value(name = "float16", alias = "half")]
    Float16,
    #[value(name = "bfloat16")]
    BFloat16,
    #[value(name = "float32", alias = "float")]
    Float32,
}

impl DtypeArg {
    /// The fixed model dtype, or `None` for `auto`.
    fn model_dtype(self) -> Option<ModelDtype> {
        match self {
            Self::Auto => None,
            Self::Float16 => Some(ModelDtype::Float16),
            Self::BFloat16 => Some(ModelDtype::BFloat16),
            Self::Float32 => Some(ModelDtype::Float32),
        }
    }
}

/// A JSON-encoded list of strings, matching Python's `json.loads` CLI type for
/// the CORS list arguments (e.g. `--allowed-origins '["*"]'`). Parsing the whole
/// value as one item keeps clap from treating the field as a repeated flag.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(transparent)]
pub struct JsonStringList(pub Vec<String>);

/// Arguments of the OpenAI-compatible server over any `Llm`, converted into its
/// [`ServerConfig`] by [`Self::server_config`].
///
/// An application that serves its own `Llm` flattens them into its CLI. An
/// argument that also configures the engine keeps its whole value, such as
/// [`StructuredOutputsConfig::extra`], for the application to read. The
/// `Deserialize` impl is for the Python launcher's `--args-json`, with the
/// defaults of that contract.
#[serde_as]
#[derive(Educe, Clone, Args, PartialEq, Deserialize)]
#[educe(Debug)]
pub struct ServerArgs {
    /// The model and the sources of its tokenizer and config files.
    #[command(flatten)]
    #[serde(flatten)]
    pub model: ModelArgs,

    /// JSON Merge Patch (RFC 7396) for config.json; null removes a field.
    /// Objects merge recursively and arrays/scalars replace existing values.
    #[arg(long, value_parser = parse_json::<HfOverrides>, default_value = "{}", value_name = "JSON")]
    #[serde(default)]
    pub hf_overrides: HfOverrides,

    /// The source of generation-config sampling defaults. `"auto"` loads the
    /// model's defaults, while `"vllm"` uses vLLM's neutral defaults.
    #[arg(long, default_value_t)]
    #[serde(default)]
    pub generation_config: GenerationConfigMode,

    /// Overrides or sets generation config. e.g. `{"temperature": 0.5}`. If
    /// used with `--generation-config auto`, the override parameters will be
    /// merged with the default config from the model. If used with
    /// `--generation-config vllm`, only the override parameters are used.
    /// `max_new_tokens` here also caps every request's `max_tokens`, while
    /// `default_max_new_tokens` only applies to requests that do not set it.
    #[arg(
        long,
        value_parser = parse_json::<Map<String, Value>>,
        default_value = "{}",
        value_name = "JSON"
    )]
    #[serde(default)]
    pub override_generation_config: Map<String, Value>,

    /// Select the tool call parser depending on the model that you're using.
    /// Use `auto` to infer from the model or `none` to disable parsing.
    #[arg(long, default_value_t)]
    #[serde(default = "default_py_bootstrap_parser_selection")]
    pub tool_call_parser: ParserSelection,
    /// Select the reasoning parser depending on the model that you're using.
    /// Use `auto` to infer from the model or `none` to disable parsing.
    #[arg(long, default_value_t)]
    #[serde(default = "default_py_bootstrap_parser_selection")]
    pub reasoning_parser: ParserSelection,
    /// Server-side floor for structural-tag based tool calling, applied on
    /// top of the per-tool `strict` field: `auto` follows the request's
    /// tool choice and per-tool strictness,
    /// `function` constrains the tool-call envelope for every request with
    /// tools, `parameter` additionally pins argument schemas. When unset, the
    /// tool parser's default level applies, else `auto`.
    #[arg(long)]
    #[serde(default)]
    pub tool_strict_level: Option<ToolStrictLevel>,
    /// Whether tool calls are constrained to the tool-call format. Like
    /// Python, it is set only through `VLLM_ENFORCE_STRICT_TOOL_CALLING`. The
    /// Rust frontend always constrains them, so only on is accepted.
    #[arg(
        long,
        hide = true,
        env = "VLLM_ENFORCE_STRICT_TOOL_CALLING",
        value_parser = parse_truthy_flag.try_map(Fixed::<true>::try_from)
    )]
    #[serde(default)]
    pub enforce_strict_tool_calling: Option<Fixed<true>>,
    /// Structured outputs configuration as a JSON object. The Rust frontend
    /// reads `backend`, which compiles every constraint (default xgrammar);
    /// the other fields configure the engine.
    #[arg(long, value_parser = parse_json::<StructuredOutputsConfig>, value_name = "JSON")]
    #[serde(default)]
    pub structured_outputs_config: Option<StructuredOutputsConfig>,
    /// Select the chat renderer implementation.
    #[arg(long = "tokenizer-mode", default_value_t)]
    #[serde(default, rename = "tokenizer_mode")]
    pub renderer: RendererSelection,
    /// Disable multimodal inputs and treat the model as language-only.
    #[arg(long, default_missing_value = "true", num_args = 0..=1)]
    #[serde(default)]
    pub language_model_only: bool,
    /// Maximum number of log probabilities to return when `logprobs` is
    /// specified in sampling parameters. `-1` means no cap.
    #[arg(long, value_parser = clap::value_parser!(i32).range(-1..), allow_negative_numbers = true)]
    #[serde(default)]
    pub max_logprobs: Option<i32>,
    /// Maximum time to wait for active requests to drain during shutdown.
    #[arg(long, default_value_t = 0)]
    #[serde(default)]
    pub shutdown_timeout: u64,
    /// Maximum idle time (seconds) on a keep-alive HTTP connection before the
    /// server closes it (default 5).
    #[arg(long = "http-timeout-keep-alive", env = "VLLM_HTTP_TIMEOUT_KEEP_ALIVE")]
    #[serde(default)]
    pub http_timeout_keep_alive: Option<u64>,

    /// The file path to the chat template, or the template in single-line form
    /// for the specified model. Only the `hf` renderer supports it.
    #[arg(long)]
    #[serde(default)]
    pub chat_template: Option<String>,

    /// Default keyword arguments to pass to the chat template renderer.
    ///
    /// These will be merged with request-level chat_template_kwargs, with
    /// request values taking precedence. Useful for setting default
    /// behavior for reasoning models.
    ///
    /// Example: `{"enable_thinking": false}` to disable thinking mode by
    /// default for Qwen3/DeepSeek models.
    #[arg(long, value_parser = parse_json::<HashMap<String, Value>>, value_name = "JSON")]
    #[serde(default)]
    pub default_chat_template_kwargs: Option<HashMap<String, Value>>,

    /// JSON mapping that rewrites a request's reasoning effort to a value the
    /// chat template supports. Efforts not listed pass through unchanged, and
    /// `reasoning_effort` in `chat_template_kwargs` is not rewritten.
    /// Without a `none` entry, `none` becomes `low` for models that cannot turn
    /// reasoning off; `{"none": "none"}` keeps it.
    ///
    /// Example: `{"medium": "low", "xhigh": "max"}` for a template that only
    /// knows low, high and max.
    #[arg(long, value_parser = parse_json::<ReasoningEffortMap>, value_name = "JSON")]
    #[serde(default)]
    pub reasoning_effort_map: Option<ReasoningEffortMap>,
    /// Legacy alias for the `none` entry of `--reasoning-effort-map`; an explicit entry wins.
    #[arg(long, hide = true)]
    #[serde(default)]
    pub anthropic_disabled_thinking_effort: Option<String>,
    /// Whether to trust the chat template provided in the request. If False,
    /// the server will always use the chat template specified by
    /// `--chat-template` or the ones from tokenizer. Only the HF chat-template
    /// renderer honors request templates; native renderers ignore them.
    #[arg(long, default_missing_value = "true", num_args = 0..=1)]
    #[serde(default)]
    pub trust_request_chat_template: bool,

    /// If specified, exclude tool definitions in prompts when
    /// tool_choice='none'.
    #[arg(long, default_missing_value = "true", num_args = 0..=1)]
    #[serde(default)]
    pub exclude_tools_when_tool_choice_none: bool,

    /// The maximum number of input items allowed per prompt for each
    /// modality, as a JSON object (e.g. `{"image": 16, "video": 2}`).
    ///
    /// Also accepts the engine's configurable form
    /// (e.g. `{"video": {"count": 1, "num_frames": 32}}`); the extra
    /// profiling options are forwarded to the engine untouched.
    /// Unspecified modalities default to the model's default, else 999 items.
    #[arg(long, value_parser = parse_json::<MmLimitPerPrompt>, value_name = "JSON", default_value = "{}")]
    #[serde(default)]
    pub limit_mm_per_prompt: MmLimitPerPrompt,

<<<<<<< HEAD:rust/src/cmd/src/cli.rs
    /// Allowing API requests to read local images or videos from directories
    /// specified by the server file system. This is a security risk. Should
    /// only be enabled in trusted environments.
    #[arg(long, value_name = "PATH")]
    #[serde(default)]
    pub allowed_local_media_path: Option<PathBuf>,

    /// If set, only media URLs that belong to this domain can be used for
    /// multi-modal inputs. Listed hosts are fetched by name even when they
    /// resolve to loopback or private addresses; without the list only
    /// public addresses are fetched.
    #[arg(long, num_args = 1.., value_name = "DOMAIN")]
    #[serde(default)]
    pub allowed_media_domains: Option<Vec<String>>,

    /// LoRA adapters to load before serving, each as `name=path` or a JSON
    /// object: `{"name": "name", "path": "lora_path", "base_model_name": "id"}`.
    /// Requires `--enable-lora`; startup fails if any adapter cannot be loaded.
    #[arg(long, num_args = 1.., value_name = "MODULE")]
=======
    /// Arguments to be forwarded to the model's processor for multi-modal data,
    /// e.g., image processor.
    /// Merged into the checkpoint processor configuration at startup.
    #[arg(long, value_parser = parse_json::<HashMap<String, Value>>, value_name = "JSON", default_value = "{}")]
>>>>>>> origin/main:rust/src/cmd/src/frontend/cli.rs
    #[serde(default)]
    pub mm_processor_kwargs: HashMap<String, Value>,

    /// Fraction of video tokens the engine prunes from each video; pruning is
    /// enabled when it is greater than 0. The Rust frontend's multimodal
    /// processors expand every video token, so only values up to 0 (no
    /// pruning) are accepted; use the Python frontend for video pruning.
    #[arg(long, value_parser = f64::from_str.try_map(AtMost::<0, f64>::try_from))]
    #[serde(default)]
    pub video_pruning_rate: Option<AtMost<0, f64>>,

    /// Python's media access, fetching and decoding settings.
    #[command(flatten)]
    #[serde(flatten)]
    pub media: MediaArgs,

    /// The format to render message content within a chat template.
    ///
    /// * "auto" detects the format from the template
    /// * "string" renders content as a string. Example: `"Hello World"`
    /// * "openai" renders content as a list of dictionaries, similar to OpenAI schema. Example:
    ///   `[{"type": "text", "text": "Hello world!"}]`
    #[arg(long, default_value_t)]
    #[serde(default)]
    pub chat_template_content_format: ChatTemplateContentFormatOption,

    /// When `--max-logprobs` is specified, represents single tokens as
    /// strings of the form 'token_id:{token_id}' so that tokens that are not
    /// JSON-encodable can be identified.
    ///
    /// A request's own `return_tokens_as_token_ids` overrides this default.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    #[serde(default)]
    pub return_tokens_as_token_ids: bool,

    /// Log a summary line for each completed request, including prompt/output
    /// token counts and finish reason.
    #[arg(long, default_missing_value = "true", num_args = 0..=1)]
    #[serde(default)]
    pub enable_log_requests: bool,

    /// Level at which Python logs each request's JSON body under
    /// `--enable-log-requests` (default `DEBUG`). Like Python, it is set only
    /// through `VLLM_REQUEST_BODY_LOG_LEVEL`, and read only when a body is
    /// logged, so a name that is no logging level is not an error.
    #[arg(long, hide = true, env = "VLLM_REQUEST_BODY_LOG_LEVEL")]
    #[serde(default)]
    pub request_body_log_level: Option<String>,

    /// If set to True, log model outputs (generations). Output text and
    /// finish reasons are logged at INFO, while output token IDs are logged at
    /// DEBUG. Requires `--enable-log-requests`.
    #[arg(long, default_missing_value = "true", num_args = 0..=1)]
    #[serde(default)]
    pub enable_log_outputs: bool,

    /// If set to False, output deltas will not be logged. Relevant only if
    /// `--enable-log-outputs` is set.
    #[arg(
        long,
        action = ArgAction::Set,
        default_value_t = true,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    #[serde(default = "default_enable_log_deltas")]
    pub enable_log_deltas: bool,

    /// Max number of prompt characters or prompt ID numbers being printed in
    /// log. The default of None means unlimited.
    ///
    /// Also bounds logged output characters and output token IDs.
    #[arg(long)]
    #[serde(default)]
    pub max_log_len: Option<usize>,

    /// Include prompt_tokens_details in usage, including cached and newly
    /// cached prompt tokens.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    #[serde(default)]
    pub enable_prompt_tokens_details: bool,

    /// Include per-request timing metrics in API responses.
    #[arg(long, default_missing_value = "true", num_args = 0..=1)]
    #[serde(default)]
    pub enable_per_request_metrics: bool,

    /// If set to True, including usage on every request.
    #[arg(long, default_missing_value = "true", num_args = 0..=1)]
    #[serde(default)]
    pub enable_force_include_usage: bool,

    /// If specified, API server will add X-Request-Id header to responses.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    #[serde(default)]
    pub enable_request_id_headers: bool,

    /// If set to True, log the stack trace of error responses. Defaults to
    /// `VLLM_SERVER_DEV_MODE`.
    #[arg(long, default_missing_value = "true", num_args = 0..=1)]
    #[serde(default)]
    pub log_error_stack: Option<bool>,

    /// Register the scale-out `/inference/v1/generate` endpoint. Defaults to
    /// `VLLM_SERVER_DEV_MODE`.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    #[serde(default)]
    pub enable_scale_out: Option<bool>,

    /// If set to True, only enable the Tokens In<>Out endpoint.
    /// This is intended for use in a Disaggregated Everything setup.
    ///
    /// Implies `--enable-scale-out` and `--skip-tokenizer-init`. Unlike Python,
    /// it does not serve the unauthenticated legacy `/abort_requests`; use
    /// `/inference/v1/abort_requests`.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    #[serde(default)]
    pub tokens_only: bool,

    /// Send an SSE keep-alive comment line every this many seconds when a
    /// streaming response is idle (queued, prefill, or between tokens), to
    /// prevent reverse proxies/tunnels with read timeouts from closing the
    /// connection. Defaults to 0, which disables keep-alive comments entirely.
    #[arg(long, default_value_t = 0)]
    #[serde(default)]
    pub sse_keep_alive_interval: u64,

    /// Controls the `system_fingerprint` field on responses: `full`
    /// (`vllm-<version>[-<parallelism>]-<config hash>`), `hash` (without the
    /// parallelism), `custom` (`--fingerprint-value`), or `none`.
    #[arg(long, value_enum, default_value_t)]
    #[serde(default)]
    pub fingerprint_mode: FingerprintModeArg,

    /// Literal fingerprint string used when `--fingerprint-mode=custom`.
    #[arg(long)]
    #[serde(default)]
    pub fingerprint_value: Option<String>,

    /// If provided, the server will require one of these keys to be presented
    /// in the Authorization header.
    #[educe(Debug(ignore))]
    #[arg(long, env = "VLLM_API_KEY", value_delimiter = ' ')]
    #[serde_as(as = "DefaultOnNull<OneOrMany<_>>")]
    #[serde(default)]
    pub api_key: Vec<String>,

    /// Keep the API server running after the engine becomes permanently
    /// unhealthy. Replaces the deprecated
    /// `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH` environment variable.
    #[arg(
        long,
        env = "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH",
        action = ArgAction::Set,
        value_parser = parse_int_flag,
        default_value = "0"
    )]
    #[serde(default)]
    pub keep_alive_on_engine_death: bool,

    /// Maximum size in bytes of an HTTP request body and of a gRPC request
    /// message (default 32 MiB); `0` removes the limit, like the Python
    /// frontend, which has none. It is set only through
    /// `VLLM_HTTP_MAX_REQUEST_BODY_SIZE`.
    #[arg(
        long,
        hide = true,
        env = "VLLM_HTTP_MAX_REQUEST_BODY_SIZE",
        value_parser = parse_byte_count
    )]
    #[serde(default)]
    pub http_max_request_body_size: Option<usize>,

    /// Accept any requested model name, served by the base model unless it
    /// names a loaded LoRA adapter. Replaces the deprecated
    /// `VLLM_SKIP_MODEL_NAME_VALIDATION` environment variable.
    #[arg(
        long,
        env = "VLLM_SKIP_MODEL_NAME_VALIDATION",
        value_parser = parse_truthy_flag,
        default_missing_value = "true",
        num_args = 0..=1,
    )]
    #[serde(default)]
    pub skip_model_name_validation: bool,

    /// Default `--log-error-stack` and `--enable-scale-out`, and register the
    /// development routes, which the server has only over engine-core. Like
    /// Python, it is set only through `VLLM_SERVER_DEV_MODE`, which must be an
    /// integer.
    #[arg(
        long,
        hide = true,
        env = "VLLM_SERVER_DEV_MODE",
        action = ArgAction::Set,
        value_parser = parse_int_flag,
        default_value = "0"
    )]
    #[serde(default)]
    pub server_dev_mode: bool,

    /// Expose the Cohere Chat v2 API at `/cohere/v2/chat`. Like Python, it is
    /// set only through `VLLM_ENABLE_COHERE_API`. The Rust frontend does not
    /// serve it, so only off is accepted.
    #[arg(
        long,
        hide = true,
        env = "VLLM_ENABLE_COHERE_API",
        value_parser = parse_int_flag.try_map(Fixed::<false>::try_from)
    )]
    #[serde(default)]
    pub enable_cohere_api: Option<Fixed<false>>,

    /// Keep Responses API responses in memory for retrieval, `background`, and
    /// `previous_response_id`. Like Python, it is set only through
    /// `VLLM_ENABLE_RESPONSES_API_STORE`. The Rust frontend has no response
    /// store, so only off is accepted.
    #[arg(
        long,
        hide = true,
        env = "VLLM_ENABLE_RESPONSES_API_STORE",
        value_parser = parse_int_flag.try_map(Fixed::<false>::try_from)
    )]
    #[serde(default)]
    pub enable_responses_api_store: Option<Fixed<false>>,

    /// Upper bound on a request's `n` (default 16384). Like Python, it is set
    /// only through `VLLM_MAX_N_SEQUENCES`.
    #[arg(long, hide = true, env = "VLLM_MAX_N_SEQUENCES", value_parser = parse_int)]
    #[serde(default)]
    pub max_n_sequences: Option<i64>,

    /// Upper bound on the prompts in one completions request (default 1024).
    /// Like Python, it is set only through `VLLM_MAX_COMPLETION_PROMPTS`.
    #[arg(long, hide = true, env = "VLLM_MAX_COMPLETION_PROMPTS", value_parser = parse_int)]
    #[serde(default)]
    pub max_completion_prompts: Option<i64>,

    /// How `/v1/decisions` reads the model: the class name of the read
    /// strategy Python's `select_read_strategy` picks, set by the Python
    /// launcher. Without one, the endpoint answers 501. A strategy the Rust
    /// frontend does not implement fails startup.
    #[arg(long, hide = true, value_enum)]
    #[serde(default)]
    pub decisions_read_strategy: Option<DecisionsReadStrategyArg>,

    /// The model name(s) used in the API. If multiple names are provided, the
    /// server will respond to any of the provided names. The model name in the
    /// model field of a response will be the first name in this list. If not
    /// specified, the model name will be the same as the `--model` argument.
    /// Noted that this name(s) will also be used in `model_name` tag
    /// content of prometheus metrics, if multiple names provided, metrics
    /// tag will take the first one.
    #[arg(long, num_args = 0..)]
    #[serde(default)]
    pub served_model_name: Vec<String>,

    /// CORS allowed origins as a JSON list. Defaults to `[]` (no cross-origin access).
    #[arg(long, value_parser = parse_json::<JsonStringList>, value_name = "JSON", default_value = "[]")]
    #[serde(default = "default_cors_origins")]
    pub allowed_origins: JsonStringList,

    /// CORS allowed methods as a JSON list. `["*"]` allows the standard set.
    #[arg(long, value_parser = parse_json::<JsonStringList>, value_name = "JSON", default_value = r#"["*"]"#)]
    #[serde(default = "default_cors_wildcard")]
    pub allowed_methods: JsonStringList,

    /// CORS allowed request headers as a JSON list. `["*"]` mirrors the request.
    #[arg(long, value_parser = parse_json::<JsonStringList>, value_name = "JSON", default_value = r#"["*"]"#)]
    #[serde(default = "default_cors_wildcard")]
    pub allowed_headers: JsonStringList,

    /// Allow CORS credentials (cookies, authorization headers).
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    #[serde(default)]
    pub allow_credentials: bool,

    /// Disable the per-response HTTP access log.
    #[arg(
        long,
        visible_alias = "disable-uvicorn-access-log",
        default_missing_value = "true",
        num_args = 0..=1
    )]
    #[serde(default, alias = "disable_uvicorn_access_log")]
    pub disable_access_log: bool,

    /// Comma-separated request paths whose responses the HTTP access log
    /// skips, such as "/health,/metrics" for frequent probes. Paths match
    /// exactly, without the query string.
    #[arg(long)]
    #[serde(default)]
    pub disable_access_log_for_endpoints: Option<String>,

    /// TLS options for HTTPS/mTLS.
    #[command(flatten)]
    #[serde(default, flatten)]
    pub ssl: SslArgs,

    /// Path prefix for a server behind a path-based routing proxy.
    ///
    /// Every route is served both under this prefix and at its bare path:
    /// with `/llm`, `/llm/v1/models` and `/v1/models` reach the same route.
    #[arg(long)]
    #[serde(default)]
    pub root_path: Option<String>,
}

/// Runtime arguments shared by both paths of the Rust frontend:
///
/// - External-engine mode: Python-supervised bootstrap, `vllm serve` -> `vllm-rs frontend`.
///   Arguments are deserialized from a single JSON object and defaults follow `serde` attrs.
/// - Managed-engine mode: Rust-managed Python engine, `vllm-rs serve`.
///   Arguments are parsed from CLI flags and defaults follow `clap` attrs.
///
/// When adding an argument, ask whether a server using `LlmSource::Provided`
/// can use it. If so, put it in [`ServerArgs`] and keep the full value even
/// when the engine also reads it. Use [`EngineCoreArgs`] only for arguments
/// that require the server to establish its own engine-core connection.
#[derive(Clone, Debug, Args, PartialEq)]
pub struct SharedRuntimeArgs {
    /// Arguments that the server reads over any engine.
    #[command(flatten)]
    pub server: ServerArgs,

    /// Arguments that need engine-core.
    #[command(flatten)]
    pub engine_core: EngineCoreArgs,

    /// The multi-modal processor cache shared with a managed engine.
    #[command(flatten)]
    pub mm_processor_cache: MmProcessorCacheArgs,

    /// Unsupported Python vLLM frontend arguments recognized but not yet
    /// implemented in Rust.
    #[command(flatten)]
    pub unsupported: UnsupportedArgs,
}

/// The server and engine-core settings of one Rust frontend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontendConfig {
    pub server: ServerConfig,
    pub engine_core: EngineCoreConfig,
}

impl FrontendConfig {
    /// Build the server that serves this engine-core engine with the model
    /// families in `registry`.
    pub fn into_server(self, registry: ModelRegistry) -> Server {
        Server::new(
            self.server,
            LlmSource::EngineCore(self.engine_core),
            registry,
        )
    }
}

impl ServerArgs {
    /// Maximum time to wait for active requests to drain during shutdown.
    pub(crate) fn shutdown_timeout(&self) -> Duration {
        Duration::from_secs(self.shutdown_timeout)
    }

    /// Maximum idle time on a keep-alive HTTP connection before the server
    /// closes it.
    fn keep_alive_timeout(&self) -> Duration {
        self.http_timeout_keep_alive
            .map_or(DEFAULT_KEEP_ALIVE_TIMEOUT, Duration::from_secs)
    }

    /// Return the backend that compiles every structured-output constraint.
    fn structured_outputs_backend(&self) -> StructuredOutputBackend {
        self.structured_outputs_config
            .as_ref()
            .map(|config| config.backend)
            .unwrap_or_default()
    }

    /// Return the structured outputs config JSON for managed Python engine
    /// forwarding.
    fn structured_outputs_config_json(&self) -> Option<String> {
        self.structured_outputs_config.as_ref().map(|config| {
            serde_json::to_string(config)
                .expect("structured outputs config serialization should not fail")
        })
    }

    /// Return the per-modality limits as JSON for managed Python engine
    /// forwarding, or `None` when nothing is configured.
    ///
    /// Round-tripping the parsed map rather than the raw argument keeps the
    /// engine's own profiling options (`num_frames`, `width`, ...) intact.
<<<<<<< HEAD:rust/src/cmd/src/cli.rs
    /// The `--allowed-local-media-path` / `--allowed-media-domains` policy;
    /// an empty path disables local media, as in Python.
    fn media_fetch_policy(&self) -> MediaFetchPolicy {
        MediaFetchPolicy {
            allowed_local_media_path: self
                .allowed_local_media_path
                .clone()
                .filter(|path| !path.as_os_str().is_empty()),
            allowed_media_domains: self.allowed_media_domains.clone(),
        }
    }

    pub fn limit_mm_per_prompt_json(&self) -> Option<String> {
=======
    fn limit_mm_per_prompt_json(&self) -> Option<String> {
>>>>>>> origin/main:rust/src/cmd/src/frontend/cli.rs
        (!self.limit_mm_per_prompt.is_empty()).then(|| {
            serde_json::to_string(&self.limit_mm_per_prompt)
                .expect("limit-mm-per-prompt serialization should not fail")
        })
    }

    /// Return the multimodal processor kwargs as JSON for managed Python engine
    /// forwarding, or `None` when nothing is configured.
    fn mm_processor_kwargs_json(&self) -> Option<String> {
        (!self.mm_processor_kwargs.is_empty()).then(|| {
            serde_json::to_string(&self.mm_processor_kwargs)
                .expect("mm-processor-kwargs serialization should not fail")
        })
    }

<<<<<<< HEAD:rust/src/cmd/src/cli.rs
    /// Build the OpenAI-server config for the Python-bootstrap worker contract.
    ///
    /// The resulting config binds the Python-supplied transport addresses and
    /// inherits an already open HTTP listener from the supervisor process.
    fn into_bootstrapped_config(
        self,
        listen_fd: i32,
        grpc_listen_fd: Option<i32>,
        input_listener_fd: i32,
        output_listener_fd: i32,
        coordinator_address: Option<String>,
        engine_start_index: u32,
        engine_count: usize,
        data_parallel_size: usize,
    ) -> Config {
        let ready_timeout = self.ready_timeout();
        let shutdown_timeout = self.shutdown_timeout();
        let keep_alive_timeout = self.keep_alive_timeout();
        let log_stats_interval = self.log_stats_interval();
        let api_server_options = self.api_server_options();
        let fingerprint_mode = self.fingerprint_mode_config();
        let cors = self.cors_config();
        let access_log = self.access_log_config();
        let tls = self.ssl.tls_config();
        let profiler = self.profiler();
        let structured_outputs_backend = self.structured_outputs_backend();
        let media_fetch_policy = self.media_fetch_policy();
        let ModelFileSources {
            model,
            tokenizer,
            hf_config,
            skip_tokenizer_init,
        } = self.model.file_sources();

        Config {
            transport_mode: TransportMode::Bootstrapped {
                input_listener_fd,
                output_listener_fd,
                engine_start_index,
                engine_count,
                data_parallel_size,
                ready_timeout,
            },
            coordinator_mode: match coordinator_address {
                Some(address) => CoordinatorMode::External { address },
                None => CoordinatorMode::None,
            },
            model: model.id,
            revision: model.revision,
            tokenizer,
            hf_config,
            skip_tokenizer_init,
            hf_overrides: self.hf_overrides,
            generation_config: self.generation_config,
            served_model_name: self.served_model_name,
            listener_mode: HttpListenerMode::InheritedFd { fd: listen_fd },
            grpc_listener_mode: grpc_listen_fd.map(|fd| HttpListenerMode::InheritedFd { fd }),
            tool_call_parser: self.tool_call_parser,
            reasoning_parser: self.reasoning_parser,
            tool_strict_level: self.tool_strict_level,
            structured_outputs_backend,
            renderer: self.renderer,
            language_model_only: self.language_model_only,
            chat_template: self.chat_template,
            default_chat_template_kwargs: self.default_chat_template_kwargs,
            reasoning_effort_map: self.reasoning_effort_map.unwrap_or_default(),
            trust_request_chat_template: self.trust_request_chat_template,
            exclude_tools_when_tool_choice_none: self.exclude_tools_when_tool_choice_none,
            limit_mm_per_prompt: self.limit_mm_per_prompt,
            media_fetch_policy,
            lora_modules: self.lora_modules,
            chat_template_content_format: self.chat_template_content_format,
            max_logprobs: self.max_logprobs,
            stream_interval: self.stream_interval,
            api_server_options,
            fingerprint_mode,
            cors,
            access_log,
            tls,
            root_path: self.root_path.filter(|root_path| !root_path.is_empty()),
            api_keys: self.api_key,
            disable_log_stats: self.disable_log_stats,
            custom_histogram_buckets: self.custom_histogram_buckets,
            log_stats_interval,
            disable_request_id_randomization: self.disable_request_id_randomization,
            shutdown_timeout,
            // The engine is launched and supervised by another process.
            manages_engine: false,
            keep_alive_timeout,
            profiler,
        }
    }

    /// Build the OpenAI-server config for the managed `serve` path that still
    /// owns the startup handshake and binds its own HTTP listener.
    fn into_managed_config(
        self,
        listener_mode: HttpListenerMode,
        grpc_listener_mode: Option<HttpListenerMode>,
        handshake_address: String,
        advertised_host: String,
        topology: &DataParallelTopology,
        local_input_address: Option<String>,
        local_output_address: Option<String>,
        manages_engine: bool,
    ) -> Config {
        let ready_timeout = self.ready_timeout();
        let shutdown_timeout = self.shutdown_timeout();
        let keep_alive_timeout = self.keep_alive_timeout();
        let log_stats_interval = self.log_stats_interval();
        let api_server_options = self.api_server_options();
        let fingerprint_mode = self.fingerprint_mode_config();
        let cors = self.cors_config();
        let access_log = self.access_log_config();
        let tls = self.ssl.tls_config();
        let profiler = self.profiler();
        let structured_outputs_backend = self.structured_outputs_backend();
        let media_fetch_policy = self.media_fetch_policy();
=======
    /// Build the OpenAI-server config serving on the given HTTP and gRPC
    /// listeners.
    pub fn server_config(
        &self,
        listener_mode: HttpListenerMode,
        grpc_listener_mode: Option<HttpListenerMode>,
    ) -> ServerConfig {
>>>>>>> origin/main:rust/src/cmd/src/frontend/cli.rs
        let ModelFileSources {
            model,
            tokenizer,
            hf_config,
            skip_tokenizer_init,
            hf_token,
        } = self.model_args().file_sources();

        ServerConfig {
            model: model.id,
            revision: model.revision,
            tokenizer,
            hf_config,
            skip_tokenizer_init,
            hf_token,
            hf_overrides: self.hf_overrides.clone(),
            generation_config: self.generation_config,
            override_generation_config: self.override_generation_config.clone(),
            served_model_name: self.served_model_name.clone(),
            listener_mode,
            grpc_listener_mode,
            tool_call_parser: self.tool_call_parser.clone(),
            reasoning_parser: self.reasoning_parser.clone(),
            tool_strict_level: self.tool_strict_level,
            structured_outputs_backend: self.structured_outputs_backend(),
            renderer: self.renderer.clone(),
            language_model_only: self.language_model_only,
            chat_template: self.chat_template.clone(),
            decisions_read_strategy: self.decisions_read_strategy.map(Into::into),
            default_chat_template_kwargs: self.default_chat_template_kwargs.clone(),
            reasoning_effort_map: ReasoningEffortMap::lower(
                self.reasoning_effort_map.as_ref(),
                self.anthropic_disabled_thinking_effort.as_deref(),
            ),
            trust_request_chat_template: self.trust_request_chat_template,
            exclude_tools_when_tool_choice_none: self.exclude_tools_when_tool_choice_none,
<<<<<<< HEAD:rust/src/cmd/src/cli.rs
            limit_mm_per_prompt: self.limit_mm_per_prompt,
            media_fetch_policy,
            lora_modules: self.lora_modules,
=======
            limit_mm_per_prompt: self.limit_mm_per_prompt.clone(),
            mm_processor_kwargs: self.mm_processor_kwargs.clone(),
            media_access: self.media.media_access(),
            media_concurrency: self.media.media_concurrency(),
>>>>>>> origin/main:rust/src/cmd/src/frontend/cli.rs
            chat_template_content_format: self.chat_template_content_format,
            max_logprobs: self.max_logprobs,
            api_server_options: self.api_server_options(),
            fingerprint_mode: self.fingerprint_mode_config(),
            cors: self.cors_config(),
            access_log: self.access_log_config(),
            tls: self.ssl.tls_config(),
            root_path: self.root_path.clone().filter(|root_path| !root_path.is_empty()),
            api_keys: self.api_key.clone(),
            shutdown_timeout: self.shutdown_timeout(),
            keep_alive_on_engine_death: self.keep_alive_on_engine_death,
            keep_alive_timeout: self.keep_alive_timeout(),
        }
    }

    /// The model arguments with `--tokens-only` applied, which implies
    /// `--skip-tokenizer-init` as in Python's `EngineArgs`.
    fn model_args(&self) -> ModelArgs {
        ModelArgs {
            skip_tokenizer_init: self.model.skip_tokenizer_init || self.tokens_only,
            ..self.model.clone()
        }
    }

    fn api_server_options(&self) -> ApiServerOptions {
        ApiServerOptions {
            enable_log_requests: self.enable_log_requests,
            log_outputs: OutputLogConfig {
                outputs: match (self.enable_log_outputs, self.enable_log_deltas) {
                    (false, _) => OutputLogging::Disabled,
                    (true, false) => OutputLogging::Complete,
                    (true, true) => OutputLogging::CompleteAndDeltas,
                },
                max_log_len: self.max_log_len,
            },
            enable_prompt_tokens_details: self.enable_prompt_tokens_details,
            default_return_tokens_as_token_ids: self.return_tokens_as_token_ids,
            enable_per_request_metrics: self.enable_per_request_metrics,
            force_include_usage: self.enable_force_include_usage,
            enable_request_id_headers: self.enable_request_id_headers,
            log_error_stack: self.log_error_stack.unwrap_or(self.server_dev_mode),
            enable_scale_out: self.tokens_only
                || self.enable_scale_out.unwrap_or(self.server_dev_mode),
            skip_model_name_validation: self.skip_model_name_validation,
            server_dev_mode: self.server_dev_mode,
            sse_keep_alive_interval: (self.sse_keep_alive_interval > 0)
                .then(|| Duration::from_secs(self.sse_keep_alive_interval)),
            request_body_limit_bytes: match self.http_max_request_body_size {
                None => Some(DEFAULT_REQUEST_BODY_LIMIT_BYTES),
                Some(0) => None,
                Some(limit) => Some(limit),
            },
            max_n_sequences: self.max_n_sequences.unwrap_or(DEFAULT_MAX_N_SEQUENCES),
            max_completion_prompts: self
                .max_completion_prompts
                .unwrap_or(DEFAULT_MAX_COMPLETION_PROMPTS),
            request_body_log_level: match self.request_body_log_level.as_deref() {
                None => Some(LogLevel::Debug),
                // Like Python, a name that is no logging level logs no bodies.
                Some(name) => name.parse().ok(),
            },
        }
    }

    fn fingerprint_mode_config(&self) -> FingerprintMode {
        match self.fingerprint_mode {
            FingerprintModeArg::Full => FingerprintMode::Full,
            FingerprintModeArg::Hash => FingerprintMode::Hash,
            // Like Python, `custom` without a value reports no fingerprint.
            FingerprintModeArg::Custom => (self.fingerprint_value.clone())
                .map_or(FingerprintMode::None, FingerprintMode::Custom),
            FingerprintModeArg::None => FingerprintMode::None,
        }
    }

    fn access_log_config(&self) -> AccessLogConfig {
        AccessLogConfig {
            enabled: !self.disable_access_log,
            excluded_paths: (self.disable_access_log_for_endpoints.iter())
                .flat_map(|paths| paths.split(','))
                .map(str::trim)
                .filter(|path| !path.is_empty())
                .map(str::to_owned)
                .collect(),
        }
    }

    fn cors_config(&self) -> CorsConfig {
        CorsConfig {
            allow_origins: self.allowed_origins.0.clone(),
            allow_methods: self.allowed_methods.0.clone(),
            allow_headers: self.allowed_headers.0.clone(),
            allow_credentials: self.allow_credentials,
        }
    }
}

/// `--decisions-read-strategy` values: the Python read strategies the Rust
/// frontend implements, by class name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
pub enum DecisionsReadStrategyArg {
    #[serde(rename = "NextTokenStrategy")]
    #[value(name = "NextTokenStrategy")]
    NextToken,
}

impl From<DecisionsReadStrategyArg> for DecisionsReadStrategy {
    fn from(strategy: DecisionsReadStrategyArg) -> Self {
        match strategy {
            DecisionsReadStrategyArg::NextToken => Self::NextToken,
        }
    }
}

/// `--fingerprint-mode` values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FingerprintModeArg {
    #[default]
    Full,
    Hash,
    Custom,
    None,
}

fn default_enable_log_deltas() -> bool {
    true
}

fn default_cors_wildcard() -> JsonStringList {
    JsonStringList(vec!["*".to_string()])
}

fn default_cors_origins() -> JsonStringList {
    JsonStringList(Vec::new())
}

fn default_py_bootstrap_parser_selection() -> ParserSelection {
    ParserSelection::None
}

/// Structured outputs configuration parsed from `--structured-outputs-config`.
///
/// The Rust frontend reads only `backend`. The other fields configure the
/// engine: `vllm-rs serve` forwards them to the Python one.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct StructuredOutputsConfig {
    /// Backend that compiles every structured-output constraint.
    #[serde(default)]
    pub backend: StructuredOutputBackend,
    /// The other fields as given, unchecked.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

/// Keys are API effort names, so unknown efforts fail at startup. `auto` is a
/// value only for `none`, where it means the same as no entry.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(try_from = "HashMap<ReasoningEffort, String>")]
pub struct ReasoningEffortMap(HashMap<ReasoningEffort, String>);

impl TryFrom<HashMap<ReasoningEffort, String>> for ReasoningEffortMap {
    type Error = String;

    fn try_from(map: HashMap<ReasoningEffort, String>) -> Result<Self, Self::Error> {
        match map
            .iter()
            .find(|(effort, value)| **effort != ReasoningEffort::None && *value == "auto")
        {
            Some((effort, _)) => Err(format!(
                "`auto` is a value only for `none`, not for `{}`",
                effort.as_str()
            )),
            None => Ok(Self(map)),
        }
    }
}

impl ReasoningEffortMap {
    /// The map, with `disabled_thinking_effort` as its `none` entry unless it
    /// has one or is `auto`.
    fn lower(
        map: Option<&Self>,
        disabled_thinking_effort: Option<&str>,
    ) -> HashMap<ReasoningEffort, String> {
        let mut map = map.map(|map| map.0.clone()).unwrap_or_default();
        if let Some(effort) = disabled_thinking_effort.filter(|effort| *effort != "auto") {
            map.entry(ReasoningEffort::None).or_insert_with(|| effort.to_owned());
        }
        map
    }
}

/// Parse an integer environment variable as Python's `int(value)`, for
/// decimal integers in the `i64` range.
fn parse_int(value: &str) -> Result<i64, String> {
    value.trim().parse().map_err(|_| format!("`{value}` is not an integer"))
}

/// Parse an integer flag environment variable as Python's `bool(int(value))`,
/// for decimal integers in the `i64` range.
fn parse_int_flag(value: &str) -> Result<bool, String> {
    Ok(parse_int(value)? != 0)
}

/// Parse a boolean flag environment variable as Python's
/// `value.strip().lower() in ("1", "true")`; any other value is `false`.
fn parse_truthy_flag(value: &str) -> Result<bool, String> {
    Ok(matches!(value.trim().to_lowercase().as_str(), "1" | "true"))
}

/// Parse a byte count environment variable as a non-negative decimal integer.
fn parse_byte_count(value: &str) -> Result<usize, String> {
    value.trim().parse().map_err(|_| format!("`{value}` is not a number of bytes"))
}

/// Deserialize JSON, naming the path of a failing field, such as `formatter`
/// in `--logging-config`.
fn from_json_str<T: DeserializeOwned>(value: &str) -> Result<T, String> {
    let mut deserializer = serde_json::Deserializer::from_str(value);
    let value =
        serde_path_to_error::deserialize(&mut deserializer).map_err(|e| e.to_report_string())?;
    deserializer.end().map_err(|e| e.to_report_string())?;
    Ok(value)
}

fn parse_json<T: DeserializeOwned>(value: &str) -> Result<T, String> {
    from_json_str(value).map_err(|e| format!("invalid JSON object: {e}"))
}

/// Arguments for running the Rust frontend as a Python-bootstrapped worker.
#[derive(Educe, Clone, Args, PartialEq)]
#[educe(Debug)]
pub struct FrontendArgs {
    /// Only check whether this frontend can serve `--args-json`: run the
    /// startup checks before the engine connection, print the verdict as one
    /// JSON object on stdout, and exit. Needs no inherited sockets.
    #[arg(long)]
    pub dry_run: bool,
    /// Inherited listening socket file descriptor passed by the Python
    /// supervisor.
    #[arg(long, required_unless_present = "dry_run")]
    pub listen_fd: Option<i32>,
    /// Inherited gRPC listening socket file descriptor passed by the Python
    /// supervisor. When not set, no gRPC server is started.
    #[arg(long)]
    pub grpc_listen_fd: Option<i32>,
    /// Inherited frontend input ROUTER listener file descriptor.
    #[arg(long, required_unless_present = "dry_run")]
    pub input_listener_fd: Option<i32>,
    /// Inherited frontend output PULL listener file descriptor.
    #[arg(long, required_unless_present = "dry_run")]
    pub output_listener_fd: Option<i32>,
    /// Optional Python-owned frontend-side DP coordinator socket address for
    /// external coordinator mode in the bootstrapped frontend path, i.e.,
    /// `stats_update_address`.
    #[arg(long)]
    pub coordinator_address: Option<String>,
    /// First data-parallel engine rank expected to register with this
    /// bootstrapped frontend.
    #[arg(long, default_value_t = 0)]
    pub engine_start_index: u32,
    /// Total number of data-parallel engines expected for this frontend.
    #[arg(long, default_value_t = 1)]
    pub engine_count: usize,
    /// Deployment-wide configured data-parallel size. Defaults to engine count.
    #[arg(long)]
    pub data_parallel_size: Option<usize>,

    /// Logging of this process, as the Python supervisor resolves it.
    #[command(flatten)]
    pub logging: LoggingArgs,

    /// Shared frontend arguments as one JSON object, from the Python
    /// supervisor. The object is an internal contract, so clap takes it as a
    /// string and [`Self::read_args_json`] reads it: a value in it the frontend
    /// does not accept is a startup error, not a usage error.
    #[arg(long = "args-json", value_name = "JSON")]
    // It may hold the API key.
    #[educe(Debug(ignore))]
    pub args_json: String,
}

impl FrontendArgs {
    /// Validate the multi-modal processor cache options: the Python-supervised
    /// frontend has no shm cache, which only managed `vllm-rs serve` creates.
    fn check_mm_shm_cache_support(runtime: &SharedRuntimeArgs) -> Result<(), String> {
        runtime.mm_processor_cache.validate()?;
        if runtime.mm_processor_cache.mm_processor_cache_type.is_some() {
            return Err(
                "`--mm-processor-cache-type` is only supported by managed `vllm-rs serve` mode; \
                 the Python-supervised frontend cannot create the shm object-storage buffer"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Read `--args-json`.
    fn read_args_json(&self) -> Result<SharedRuntimeArgs, ArgsJsonError> {
        parse_runtime_args_json(&self.args_json)
    }

    /// Convert the CLI arguments into the OpenAI server's runtime config.
    ///
    /// The resulting config binds the Python-supplied transport addresses and
    /// inherits an already open HTTP listener from the supervisor process.
    pub fn into_config(self) -> Result<FrontendConfig, ArgsJsonError> {
        let runtime = &self.read_args_json()?;
        Self::check_mm_shm_cache_support(runtime).map_err(ArgsJsonError::Rejected)?;
        let data_parallel_size = self.data_parallel_size.unwrap_or(self.engine_count);
        // The placeholder is never used: clap requires these unless
        // `--dry-run`, which returns before any listener or transport is
        // adopted.
        let inherited = |fd: Option<i32>| fd.unwrap_or(-1);
        Ok(FrontendConfig {
            server: runtime.server.server_config(
                HttpListenerMode::InheritedFd {
                    fd: inherited(self.listen_fd),
                },
                self.grpc_listen_fd.map(|fd| HttpListenerMode::InheritedFd { fd }),
            ),
            engine_core: runtime.engine_core.config(
                TransportMode::Bootstrapped {
                    input_listener_fd: inherited(self.input_listener_fd),
                    output_listener_fd: inherited(self.output_listener_fd),
                    engine_start_index: self.engine_start_index,
                    engine_count: self.engine_count,
                    data_parallel_size,
                    ready_timeout: runtime.engine_core.ready_timeout(),
                },
                match self.coordinator_address {
                    Some(address) => CoordinatorMode::External { address },
                    None => CoordinatorMode::None,
                },
                // The engine is launched and supervised by another process.
                false,
            ),
        })
    }
}

/// Command-line arguments for `vllm-rs serve`.
#[derive(Educe, Clone, Args, PartialEq)]
#[educe(Debug)]
#[command(override_usage = "vllm-rs serve <MODEL> [OPTIONS] [-- <PYTHON_ARGS>...]")]
pub struct ServeArgs {
    /// Only launch the managed Python headless engine and do not start the Rust
    /// frontend.
    #[arg(long)]
    pub headless: bool,
    /// Listener addresses of the Rust frontend.
    #[command(flatten)]
    pub listeners: ListenerArgs,
    /// Send token generation to a vllm.Inference gRPC endpoint. Set
    /// `--max-model-len` to the worker's effective context limit.
    #[arg(long, requires = "max_model_len", conflicts_with = "headless")]
    pub remote_generation_url: Option<String>,

    /// Flag to print debug information about CLI argument parsing and exit.
    #[educe(Debug(ignore))]
    #[arg(long, hide = true, env = "VLLM_RS_DEBUG_CLI")]
    pub debug_cli: bool,

    /// Logging of this process and the managed engine.
    #[command(flatten)]
    pub logging: LoggingArgs,

    /// Shared frontend arguments.
    #[command(flatten)]
    pub runtime: SharedRuntimeArgs,

    /// Managed Python headless-engine arguments.
    #[command(flatten)]
    pub managed_engine: ManagedEngineArgs,

    /// Data parallel load-balancing arguments.
    #[command(flatten)]
    pub data_parallel_lb: DataParallelLbArgs,
}

impl ServeArgs {
    /// Validate that a requested SHM cache has a frontend and a local engine.
    pub fn check_mm_shm_cache_support(&self) -> Result<(), String> {
        self.runtime.mm_processor_cache.validate()?;
        if !self.runtime.mm_processor_cache.enabled() {
            return Ok(());
        }
        if self.headless {
            return Err(
                "`--mm-processor-cache-type shm` requires the Rust frontend, which is \
                 disabled by `--headless`"
                    .to_string(),
            );
        }
        if self.remote_generation_url.is_some() {
            return Err(
                "`--mm-processor-cache-type shm` requires a colocated managed engine, which \
                 is disabled by `--remote-generation-url`"
                    .to_string(),
            );
        }
        if self.managed_engine.data_parallel_size_local == Some(0) {
            return Err(
                "`--mm-processor-cache-type shm` requires a colocated managed engine, which \
                 is disabled by `--data-parallel-size-local 0`"
                    .to_string(),
            );
        }
        Ok(())
    }

    pub(super) fn to_server_config(&self) -> ServerConfig {
        self.runtime.server.server_config(
            self.listeners.http_listener_mode(),
            self.listeners.grpc_listener_mode(),
        )
    }

    /// The context limit for `--remote-generation-url`. Without an engine to
    /// resolve `--max-model-len`, the frontend parses it itself, so `auto` is
    /// rejected.
    pub(super) fn remote_max_model_len(&self) -> anyhow::Result<NonZeroU32> {
        let max_model_len = self.managed_engine.max_model_len.as_deref();
        max_model_len
            .and_then(parse_human_readable_int)
            .and_then(|n| u32::try_from(n).ok())
            .and_then(NonZeroU32::new)
            .with_context(|| {
                format!(
                    "remote --max-model-len must be a positive token count, got `{}`",
                    max_model_len.unwrap_or_default()
                )
            })
    }

    pub(super) fn to_engine_core_config(
        &self,
        handshake_address: String,
        topology: &DataParallelTopology,
    ) -> EngineCoreConfig {
        // Prefer IPC sockets for local engine input/output.
        let (local_input_address, local_output_address) =
            topology.frontend_local_only().then(frontend_ipc_addresses).unzip();
        let runtime = &self.runtime;

        runtime.engine_core.config(
            TransportMode::HandshakeOwner {
                handshake_address,
                advertised_host: self.managed_engine.handshake_host.clone(),
                engine_start_index: topology.frontend_engine_start_index(),
                engine_count: topology.frontend_engine_count(),
                data_parallel_size: topology.data_parallel_size,
                ready_timeout: runtime.engine_core.ready_timeout(),
                local_input_address,
                local_output_address,
            },
            CoordinatorMode::MaybeInProc,
            // `--data-parallel-size-local 0` runs the frontend without a local engine.
            self.managed_engine.data_parallel_size_local != Some(0),
        )
    }

    /// Build the managed Python-engine spawn configuration with the given
    /// handshake port, and the shm cache segment its workers open, if any.
    pub fn to_managed_engine_config(
        &self,
        handshake_port: u16,
        topology: &DataParallelTopology,
        client_handshake_address: Option<String>,
        mm_cache: Option<&MmCacheConfig>,
        registry: &ModelRegistry,
    ) -> ManagedEngineConfig {
        let reasoning_parser = effective_engine_reasoning_parser(
            &self.runtime.server.reasoning_parser,
            &self.runtime.server.model.id,
            registry,
        );
        let profiler_config = self.runtime.engine_core.profiler_config_json();
        let hf_overrides = (!self.runtime.server.hf_overrides.is_empty()).then(|| {
            serde_json::to_string(&self.runtime.server.hf_overrides)
                .expect("JSON object serializes")
        });
        // The engine reads it too, e.g. Llama 4 attention temperature tuning.
        let override_generation_config =
            (!self.runtime.server.override_generation_config.is_empty()).then(|| {
                serde_json::to_string(&self.runtime.server.override_generation_config)
                    .expect("JSON object serializes")
            });

        let mut managed_engine = self.managed_engine.clone();
        managed_engine
            .python_args
            .extend(self.runtime.server.model_args().python_args());
        if let Some(logging_config) = self.logging.logging_config_json() {
            managed_engine
                .python_args
                .extend(["--logging-config".to_string(), logging_config]);
        }
        if let Some(mm_processor_kwargs) = self.runtime.server.mm_processor_kwargs_json() {
            managed_engine
                .python_args
                .extend(["--mm-processor-kwargs".to_string(), mm_processor_kwargs]);
        }
        // Without a segment, the engine keeps the launcher's
        // `--mm-processor-cache-gb 0`.
        if let Some(mm_cache) = mm_cache {
            managed_engine.python_args.extend([
                "--mm-processor-cache-type".to_string(),
                "shm".to_string(),
                "--mm-processor-cache-gb".to_string(),
                self.runtime.mm_processor_cache.mm_processor_cache_gb.to_string(),
                "--mm-shm-cache-max-object-size-mb".to_string(),
                self.runtime.mm_processor_cache.mm_shm_cache_max_object_size_mb.to_string(),
                "--mm-shm-cache-buffer-name".to_string(),
                mm_cache.shm_name.clone(),
            ]);
        }
        // The engine checks the adapters against the model at startup, as it
        // does under the Python frontend.
        if !self.runtime.engine_core.default_mm_loras.is_empty() {
            let default_mm_loras =
                serde_json::to_string(&self.runtime.engine_core.default_mm_loras)
                    .expect("default-mm-loras serialization should not fail");
            managed_engine
                .python_args
                .extend(["--default-mm-loras".to_string(), default_mm_loras]);
        }
        managed_engine.into_config(
            self.runtime.server.model.id.clone(),
            self.runtime.server.max_logprobs,
            profiler_config,
            reasoning_parser.as_deref(),
            self.runtime.server.language_model_only,
            self.runtime.engine_core.disable_log_stats,
            self.runtime.server.shutdown_timeout,
            handshake_port,
            self.runtime.server.limit_mm_per_prompt_json(),
            hf_overrides,
            override_generation_config,
            self.runtime.server.structured_outputs_config_json(),
            topology,
            client_handshake_address,
        )
    }
}

fn effective_engine_reasoning_parser(
    selection: &ParserSelection,
    model: &str,
    registry: &ModelRegistry,
) -> Option<String> {
    registry.resolve_reasoning_parser(selection, model).map(str::to_owned)
}

/// Allocate a fresh IPC handshake endpoint for a frontend that serves only its
/// node's engines (hybrid or external DP LB).
pub fn frontend_ipc_handshake_address() -> String {
    let preferred_base_path = std::env::var_os("VLLM_RPC_BASE_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let handshake = preferred_base_path.join(format!("vllm-rs-h-{}", Uuid::new_v4().simple()));
    format!("ipc://{}", handshake.to_string_lossy())
}

/// Allocate fresh IPC endpoints for one managed frontend instance.
fn frontend_ipc_addresses() -> (String, String) {
    let preferred_base_path = std::env::var_os("VLLM_RPC_BASE_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let input_name = format!("vllm-rs-i-{}", Uuid::new_v4().simple());
    let output_name = format!("vllm-rs-o-{}", Uuid::new_v4().simple());

    let input = preferred_base_path.join(input_name);
    let output = preferred_base_path.join(output_name);

    (
        format!("ipc://{}", input.to_string_lossy()),
        format!("ipc://{}", output.to_string_lossy()),
    )
}

#[cfg(test)]
mod tests;
