// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! CLI argument definitions for the `vllm-rs` binary.
//!
//! Python vLLM references:
//! - Engine args: <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/engine/arg_utils.py#L657-L1311>
//! - Environment variables: <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/envs.py#L472>

mod logging;
mod media;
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
use clap::{ArgAction, Args, Parser, Subcommand};
use educe::Educe;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::{DefaultOnNull, OneOrMany, serde_as};
use thiserror_ext::AsReport as _;
use uuid::Uuid;
use vllm_chat::GenerationConfigMode;
use vllm_chat::ToolStrictLevel;
use vllm_chat::multimodal::MmLimitPerPrompt;
use vllm_engine_core_client::TransportMode;
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
use vllm_managed_engine::ManagedEngineConfig;
use vllm_managed_engine::cli::{
    ManagedEngineArgs, parse_human_readable_int, repartition_managed_engine_args,
};
use vllm_managed_engine::data_parallel::{DataParallelLbArgs, DataParallelTopology};
use vllm_mm_cache::MmCacheConfig;
use vllm_server::{
    AccessLogConfig, AdmissionLimits, ApiServerOptions, ChatTemplateContentFormatOption,
    CoordinatorMode, CorsConfig, CustomHistogramBuckets, DEFAULT_KEEP_ALIVE_TIMEOUT,
    DEFAULT_LOG_STATS_INTERVAL, DEFAULT_MAX_COMPLETION_PROMPTS, DEFAULT_MAX_N_SEQUENCES,
    DEFAULT_REQUEST_BODY_LIMIT_BYTES, DecisionsReadStrategy, DefaultMmLoras, EngineCoreConfig,
    FingerprintMode, HttpListenerMode, LlmSource, LoraModulePath, OutputLogConfig, OutputLogging,
    ParserSelection, ReasoningEffort, RenderConfig, RendererSelection, Server, ServerConfig,
};
use vllm_text::backend::hf::{HfOverrides, ModelFileSources};
use vllm_tracing::{LogFormatter, LogLevel};

use crate::cli::logging::LoggingConfig;
use crate::cli::media::MediaArgs;
use crate::cli::model::ModelArgs;
use crate::cli::ssl::SslArgs;
use crate::cli::unsupported::{Fixed, UnsupportedArgs, warn_noops};

/// Top-level parser for the `vllm-rs` binary.
#[derive(Debug, Parser)]
#[command(
    name = "vllm-rs",
    about = "Rust frontend and managed-engine CLI for vLLM.",
    version = vllm_build_info::VERSION
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

impl Cli {
    /// The level of the Rust frontend's own logs for this command.
    pub fn log_level(&self) -> LogLevel {
        self.runtime()
            .map_or_else(LogLevel::from_env, SharedRuntimeArgs::effective_log_level)
    }

    /// The formatter of the Rust frontend's own logs for this command.
    pub fn log_formatter(&self) -> LogFormatter {
        self.runtime()
            .map_or_else(LogFormatter::default, SharedRuntimeArgs::log_formatter)
    }

    fn runtime(&self) -> Option<&SharedRuntimeArgs> {
        match &self.command {
            Command::Serve(args) => Some(&args.runtime),
            Command::Frontend(args) => Some(&args.runtime),
            _ => None,
        }
    }

    pub fn parse() -> Self {
        Self::try_parse_from(std::env::args_os()).unwrap_or_else(|error| error.exit())
    }

    pub fn try_parse_from<I, T>(itr: I) -> Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<OsString>,
    {
        let args: Vec<OsString> = itr.into_iter().map(Into::into).collect();
        let repartitioned_args = repartition_managed_engine_args::<Self>(&args, Some("serve"))?;
        <Self as Parser>::try_parse_from(&repartitioned_args).inspect(|cli| {
            if let Command::Serve(serve) = &cli.command
                && serve.debug_cli
            {
                println!(
                    "Original CLI args: {}\n",
                    args.join(OsStr::new(" ")).display()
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
        })
    }
}

/// Supported top-level CLI commands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Run the Rust OpenAI frontend as a Python-supervised worker.
    Frontend(FrontendArgs),
    /// Launch a managed Python headless engine, then run the Rust OpenAI
    /// frontend.
    Serve(ServeArgs),
    /// Run vLLM benchmarks.
    #[command(subcommand)]
    Bench(BenchCommand),
    /// Run engine-free request rendering and preprocessing.
    Render(RenderArgs),
}

/// Supported benchmark commands.
#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// Benchmark online serving throughput.
    Serve(vllm_bench::BenchServeArgs),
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
    /// TCP port for the gRPC Render service, bound on the HTTP host. When not
    /// set, no gRPC server is started.
    #[arg(long)]
    grpc_port: Option<u16>,
    /// Public model names accepted by the API.
    #[arg(long, num_args = 0..)]
    served_model_name: Vec<String>,
    /// Accept any requested model name. Like Python, it is set only through
    /// `VLLM_SKIP_MODEL_NAME_VALIDATION`.
    #[arg(
        long,
        hide = true,
        env = "VLLM_SKIP_MODEL_NAME_VALIDATION",
        action = ArgAction::Set,
        value_parser = parse_truthy_flag,
        default_value = "0"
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
    ///
    /// Example: `{"medium": "low", "xhigh": "max"}` for a template that only
    /// knows low, high and max.
    #[arg(long, value_parser = parse_json::<ReasoningEffortMap>, value_name = "JSON")]
    reasoning_effort_map: Option<ReasoningEffortMap>,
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
    /// Video sampling and decoding defaults (fps, num_frames, backend).
    #[arg(long, value_parser = parse_json::<vllm_chat::multimodal::MediaIoKwargs>, value_name = "JSON", default_value = "{}")]
    media_io_kwargs: vllm_chat::multimodal::MediaIoKwargs,
    /// Frontend GPU video decode admission budget in GiB.
    #[arg(long, value_parser = parse_json::<vllm_chat::multimodal::GpuMemoryGb>, default_value = "0")]
    mm_ipc_gpu_memory_gb: vllm_chat::multimodal::GpuMemoryGb,
    /// Python's media fetching and decoding settings, each set only through
    /// its environment variable; the render server fetches media too.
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
            grpc_port: self.grpc_port,
            tool_call_parser: self.tool_call_parser,
            reasoning_parser: self.reasoning_parser,
            tool_strict_level: self.tool_strict_level,
            renderer: self.renderer,
            chat_template: self.chat_template,
            default_chat_template_kwargs: self.default_chat_template_kwargs.unwrap_or_default(),
            reasoning_effort_map: self.reasoning_effort_map.unwrap_or_default(),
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
            media_io_kwargs: self.media_io_kwargs,
            gpu_video_decoder: vllm_chat::multimodal::GpuVideoDecoderConfig {
                memory_gb: self.mm_ipc_gpu_memory_gb,
                python: std::env::var("VLLM_RS_PYTHON").unwrap_or_else(|_| "python3".into()),
            },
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

/// Type of cache to use for the multi-modal preprocessor/mapper.
///
/// Python vLLM accepts `lru` (mirrored LRU cache) and `shm` (shared memory
/// FIFO cache); only `shm` is implemented in the Rust frontend.
///
/// Original Python definition (`MMCacheType`):
/// <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/config/multimodal.py>
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde_with::DeserializeFromStr)]
pub enum MmProcessorCacheType {
    /// Shared memory FIFO cache: the frontend writes processed items into a
    /// POSIX shm ring buffer and sends only the address to the engine.
    Shm,
}

impl FromStr for MmProcessorCacheType {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "shm" => Ok(Self::Shm),
            _ => Err(format!(
                "unsupported multi-modal processor cache type `{value}`: \
                 only `shm` is implemented in the Rust frontend"
            )),
        }
    }
}

/// Runtime arguments shared by both paths of the Rust frontend:
///
/// - External-engine mode: Python-supervised bootstrap, `vllm serve` -> `vllm-rs frontend`.
///   Arguments are deserialized from a single JSON object and defaults follow `serde` attrs.
/// - Managed-engine mode: Rust-managed Python engine, `vllm-rs serve`.
///   Arguments are parsed from CLI flags and defaults follow `clap` attrs.
#[serde_as]
#[derive(Educe, Clone, Args, PartialEq, Deserialize)]
#[educe(Debug)]
pub struct SharedRuntimeArgs {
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
    /// `max_new_tokens` here also caps every request's `max_tokens`.
    #[arg(
        long,
        value_parser = parse_json::<Map<String, Value>>,
        default_value = "{}",
        value_name = "JSON"
    )]
    #[serde(default)]
    pub override_generation_config: Map<String, Value>,

    /// Maximum time to wait for the expected engines to register on the
    /// frontend transport.
    #[arg(
        long = "engine-ready-timeout-secs",
        env = "VLLM_ENGINE_READY_TIMEOUT_S",
        default_value_t = default_engine_ready_timeout_secs()
    )]
    #[serde(default = "default_engine_ready_timeout_secs")]
    pub engine_ready_timeout_secs: u64,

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
    /// the other fields are forwarded to the engine.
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
    /// The interval (or buffer size) for streaming in terms of token length.
    /// A smaller value (1) makes streaming smoother by sending each token
    /// immediately, while a larger value (e.g., 10) reduces host overhead and
    /// may increase throughput by batching multiple tokens before sending.
    #[arg(long, default_value_t = NonZeroU32::MIN)]
    #[serde(default = "default_stream_interval")]
    pub stream_interval: NonZeroU32,
    /// Maximum number of requests that can be in-flight (waiting or running)
    /// at the same time. A request with `n` samples counts as `n`. When the
    /// limit is reached, new requests are rejected with HTTP 503 so the
    /// client can retry on another instance.
    #[arg(long)]
    #[serde(default)]
    pub max_num_queued_reqs: Option<u64>,
    /// Maximum total prompt tokens of requests currently in the prefill phase.
    /// Once the backlog reaches it, new requests are rejected with HTTP 503.
    /// Accepts human-readable counts such as `32k`, like Python.
    #[arg(long, value_parser = parse_token_count)]
    #[serde(default)]
    pub max_num_queued_tokens: Option<u64>,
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
    ///
    /// Example: `{"medium": "low", "xhigh": "max"}` for a template that only
    /// knows low, high and max.
    #[arg(long, value_parser = parse_json::<ReasoningEffortMap>, value_name = "JSON")]
    #[serde(default)]
    pub reasoning_effort_map: Option<ReasoningEffortMap>,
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

    /// Type of cache to use for the multi-modal preprocessor/mapper. Only
    /// `shm` (shared memory FIFO cache) is implemented in the Rust frontend.
    #[arg(long, value_name = "TYPE")]
    #[serde(default)]
    pub mm_processor_cache_type: Option<MmProcessorCacheType>,

    /// The size (in GiB) of the multi-modal processor cache.
    ///
    /// With `--mm-processor-cache-type shm` this is the exact size of the
    /// POSIX shared-memory ring buffer shared with the engine workers. Set to
    /// `0` to disable the cache completely (not recommended).
    #[arg(long, default_value_t = 4.0)]
    #[serde(default = "default_mm_processor_cache_gb")]
    pub mm_processor_cache_gb: f64,

    /// Size limit (in MiB) for each object stored in the multi-modal
    /// processor shared memory cache. Only effective when
    /// `--mm-processor-cache-type` is `shm`.
    #[arg(long, default_value_t = 128)]
    #[serde(default = "default_mm_shm_cache_max_object_size_mb")]
    pub mm_shm_cache_max_object_size_mb: u64,

    /// Arguments to be forwarded to the model's processor for multi-modal data,
    /// e.g., image processor.
    /// Merged into the checkpoint processor configuration at startup.
    #[arg(long, value_parser = parse_json::<HashMap<String, Value>>, value_name = "JSON", default_value = "{}")]
    #[serde(default)]
    pub mm_processor_kwargs: HashMap<String, Value>,
    /// Video sampling and decoding defaults (fps, num_frames, backend).
    #[arg(long, value_parser = parse_json::<vllm_chat::multimodal::MediaIoKwargs>, value_name = "JSON", default_value = "{}")]
    #[serde(default)]
    pub media_io_kwargs: vllm_chat::multimodal::MediaIoKwargs,
    /// Frontend GPU video decode admission budget in GiB.
    #[arg(long, value_parser = parse_json::<vllm_chat::multimodal::GpuMemoryGb>, default_value = "0")]
    #[serde(default)]
    pub mm_ipc_gpu_memory_gb: vllm_chat::multimodal::GpuMemoryGb,

    /// Python's media fetching and decoding settings, each set only through
    /// its environment variable.
    #[command(flatten)]
    #[serde(flatten)]
    pub media: MediaArgs,

    /// LoRA adapters to load before serving, each as `name=path` or a JSON
    /// object: `{"name": "name", "path": "lora_path", "base_model_name": "id"}`.
    /// Requires `--enable-lora`; startup fails if any adapter cannot be loaded.
    #[arg(long, num_args = 1.., value_name = "MODULE")]
    #[serde(default)]
    pub lora_modules: Vec<LoraModulePath>,

    /// Default LoRA adapter per modality, as a JSON object mapping a modality
    /// to an adapter path or repo id (e.g. `{"audio": "org/speech-lora"}`).
    /// Each adapter is loaded at startup under its modality's name and serves
    /// chat requests that name no adapter but carry that modality. Requires
    /// `--enable-lora`.
    #[arg(long, value_parser = parse_json::<DefaultMmLoras>, value_name = "JSON", default_value = "{}")]
    #[serde(default)]
    pub default_mm_loras: DefaultMmLoras,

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

    /// Disable periodic logging of engine statistics (throughput, queue depth,
    /// cache usage). Engines also stop recording stats, so metrics derived from
    /// engine-reported scheduler stats and request lifecycle events are not
    /// exported.
    #[arg(long)]
    #[serde(default)]
    pub disable_log_stats: bool,

    /// Custom Prometheus histogram bucket boundaries, as a JSON mapping from
    /// bucket-family key to a list of strictly increasing, positive, finite
    /// upper bounds. When a family key is present, its list replaces the
    /// default buckets for every histogram in that family; families not listed
    /// keep their defaults. Known families: `request_latency`,
    /// `time_to_first_token`, `inter_token_latency`, `iteration_tokens`,
    /// `request_params_n`, `request_num_preemptions`, `request_tokens`,
    /// `kv_cache_residency`.
    #[arg(long, value_parser = parse_json::<CustomHistogramBuckets>, default_value = "{}", value_name = "JSON")]
    #[serde(default)]
    pub custom_histogram_buckets: CustomHistogramBuckets,

    /// Seconds between periodic engine statistics logs (default 10). Like
    /// Python, it is set only through `VLLM_LOG_STATS_INTERVAL`.
    #[arg(long, hide = true, env = "VLLM_LOG_STATS_INTERVAL")]
    #[serde(default)]
    pub log_stats_interval: Option<LogStatsInterval>,

    /// Keep external request IDs as engine-core request IDs instead of adding
    /// a random suffix. Like Python, it is set only through the deprecated
    /// `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION`.
    #[arg(
        long,
        hide = true,
        env = "VLLM_DISABLE_REQUEST_ID_RANDOMIZATION",
        action = ArgAction::Set,
        value_parser = parse_int_flag,
        default_value = "0"
    )]
    #[serde(default)]
    pub disable_request_id_randomization: bool,

    /// Keep the API server running after the engine becomes permanently
    /// unhealthy. Like Python, it is set only through
    /// `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH`.
    #[arg(
        long,
        hide = true,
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
    /// names a loaded LoRA adapter. Like Python, it is set only through
    /// `VLLM_SKIP_MODEL_NAME_VALIDATION`.
    #[arg(
        long,
        hide = true,
        env = "VLLM_SKIP_MODEL_NAME_VALIDATION",
        action = ArgAction::Set,
        value_parser = parse_truthy_flag,
        default_value = "0"
    )]
    #[serde(default)]
    pub skip_model_name_validation: bool,

    /// Register the development routes and default `--log-error-stack`. Like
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

    /// Register the routes that load and unload LoRA adapters at runtime. Like
    /// Python, it is set only through `VLLM_ALLOW_RUNTIME_LORA_UPDATING`.
    #[arg(
        long,
        hide = true,
        env = "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
        action = ArgAction::Set,
        value_parser = parse_truthy_flag,
        default_value = "0"
    )]
    #[serde(default)]
    pub allow_runtime_lora_updating: bool,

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

    /// Profiler configuration forwarded by the Python supervisor.
    ///
    /// When set with a non-null `profiler` type, the Rust frontend registers
    /// the `/start_profile` and `/stop_profile` routes and forwards calls to
    /// the engine via the `"profile"` utility RPC.
    #[arg(long, value_parser = parse_json::<ProfilerConfig>, value_name = "JSON")]
    #[serde(default)]
    pub profiler_config: Option<ProfilerConfig>,

    /// Log level of the Rust frontend and the managed Python engine, one of
    /// Python's level names (CRITICAL, ERROR, WARNING, INFO, DEBUG, NOTSET; any
    /// case). Overrides `--logging-config.log_level` and `VLLM_LOGGING_LEVEL`.
    #[arg(long)]
    #[serde(default)]
    pub log_level: Option<LogLevel>,

    /// vLLM logging configuration as a JSON object. The Rust frontend's own
    /// logs honor `log_level` and `formatter` (`text` or `json`); the
    /// remaining fields apply to Python logging only. The Python supervisor
    /// sends the resolved `log_level` and `formatter`.
    #[arg(long, value_parser = parse_json::<LoggingConfig>, value_name = "JSON")]
    #[serde(default)]
    pub logging_config: Option<LoggingConfig>,

    /// Unsupported Python vLLM frontend arguments recognized but not yet
    /// implemented in Rust.
    #[educe(Debug(ignore))]
    #[command(flatten)]
    #[serde(default, flatten)]
    pub unsupported: UnsupportedArgs,
}

/// The server and engine-core settings of one Rust frontend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontendConfig {
    pub server: ServerConfig,
    pub engine_core: EngineCoreConfig,
}

impl FrontendConfig {
    /// Build the server that serves this engine-core engine.
    pub fn into_server(self) -> Server {
        Server::new(self.server, LlmSource::EngineCore(self.engine_core))
    }
}

impl SharedRuntimeArgs {
    /// Maximum time to wait for the expected engines to register on the
    /// frontend transport.
    pub fn ready_timeout(&self) -> Duration {
        Duration::from_secs(self.engine_ready_timeout_secs)
    }

    /// Maximum time to wait for active requests to drain during shutdown.
    pub fn shutdown_timeout(&self) -> Duration {
        Duration::from_secs(self.shutdown_timeout)
    }

    /// Maximum idle time on a keep-alive HTTP connection before the server
    /// closes it.
    pub fn keep_alive_timeout(&self) -> Duration {
        self.http_timeout_keep_alive
            .map_or(DEFAULT_KEEP_ALIVE_TIMEOUT, Duration::from_secs)
    }

    /// Interval between periodic engine statistics logs, or `None` to never
    /// log.
    pub fn log_stats_interval(&self) -> Option<Duration> {
        match self.log_stats_interval {
            None => Some(DEFAULT_LOG_STATS_INTERVAL),
            Some(LogStatsInterval::Every(interval)) => Some(interval),
            Some(LogStatsInterval::Never) => None,
        }
    }

    /// Return the configured profiler mode, when profiling is enabled.
    pub fn profiler(&self) -> Option<String> {
        self.profiler_config.as_ref().and_then(|c| c.profiler.clone())
    }

    /// Return the profiler config JSON for managed Python engine forwarding.
    pub fn profiler_config_json(&self) -> Option<String> {
        self.profiler_config
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .expect("profiler config serialization should not fail")
    }

    /// Return the backend that compiles every structured-output constraint.
    pub fn structured_outputs_backend(&self) -> StructuredOutputBackend {
        self.structured_outputs_config
            .as_ref()
            .map(|config| config.backend)
            .unwrap_or_default()
    }

    /// Return the structured outputs config JSON for managed Python engine
    /// forwarding.
    pub fn structured_outputs_config_json(&self) -> Option<String> {
        self.structured_outputs_config.as_ref().map(|config| {
            serde_json::to_string(config)
                .expect("structured outputs config serialization should not fail")
        })
    }

    /// The level of the Rust frontend's own logs, with Python's precedence:
    /// `--log-level`, then `--logging-config.log_level`, then
    /// `VLLM_LOGGING_LEVEL`, then `INFO`. `RUST_LOG` still refines it per
    /// target (`vllm_tracing`).
    pub fn effective_log_level(&self) -> LogLevel {
        self.log_level
            .or_else(|| self.logging_config.as_ref()?.log_level)
            .unwrap_or_else(LogLevel::from_env)
    }

    /// The formatter of the Rust frontend's own logs,
    /// `--logging-config.formatter`, `text` by default.
    pub fn log_formatter(&self) -> LogFormatter {
        self.logging_config
            .as_ref()
            .and_then(|config| config.formatter)
            .unwrap_or_default()
    }

    /// Return the logging config as JSON for managed Python engine forwarding,
    /// with the level resolved as for this frontend, or `None` when no logging
    /// argument is given and the engine reads the env vars itself.
    pub fn logging_config_json(&self) -> Option<String> {
        if self.log_level.is_none() && self.logging_config.is_none() {
            return None;
        }
        let config = LoggingConfig {
            log_level: Some(self.effective_log_level()),
            ..self.logging_config.clone().unwrap_or_default()
        };
        Some(serde_json::to_string(&config).expect("logging config serialization should not fail"))
    }

    /// Return the per-modality limits as JSON for managed Python engine
    /// forwarding, or `None` when nothing is configured.
    ///
    /// Round-tripping the parsed map rather than the raw argument keeps the
    /// engine's own profiling options (`num_frames`, `width`, ...) intact.
    pub fn limit_mm_per_prompt_json(&self) -> Option<String> {
        (!self.limit_mm_per_prompt.is_empty()).then(|| {
            serde_json::to_string(&self.limit_mm_per_prompt)
                .expect("limit-mm-per-prompt serialization should not fail")
        })
    }

    fn validate_mm_processor_cache(&self) -> Result<(), String> {
        if self.mm_processor_cache_gb < 0.0 {
            return Err(format!(
                "`--mm-processor-cache-gb` must be non-negative, got {}",
                self.mm_processor_cache_gb
            ));
        }
        if self.mm_processor_cache_type == Some(MmProcessorCacheType::Shm) {
            return Ok(());
        }
        if self.mm_processor_cache_gb != default_mm_processor_cache_gb() {
            return Err(
                "`--mm-processor-cache-gb` requires `--mm-processor-cache-type shm`".to_string(),
            );
        }
        if self.mm_shm_cache_max_object_size_mb != default_mm_shm_cache_max_object_size_mb() {
            return Err(
                "`--mm-shm-cache-max-object-size-mb` requires `--mm-processor-cache-type shm`"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Whether the shm multi-modal processor cache is enabled.
    ///
    /// Mirrors the disable check in Python's `_get_cache_type`
    /// (vllm/multimodal/cache/factories.py): zero `mm_processor_cache_gb`
    /// disables the cache entirely; negative values are rejected during validation.
    pub fn mm_shm_cache_enabled(&self) -> bool {
        self.mm_processor_cache_type == Some(MmProcessorCacheType::Shm)
            && self.mm_processor_cache_gb > 0.0
    }

    /// The shm segment that the frontend and the managed workers share, or
    /// `None` when media is sent inline.
    pub fn mm_shm_cache_config(&self, topology: &DataParallelTopology) -> Option<MmCacheConfig> {
        let MmProcessorCacheType::Shm = self.mm_processor_cache_type?;
        let colocated = topology.frontend_engine_count() == 1 && topology.frontend_local_only();
        if !colocated && self.mm_processor_cache_gb != 0.0 {
            tracing::warn!(
                "The SHM multimodal cache requires one colocated engine. Sending media inline."
            );
        }
        if !colocated || self.mm_processor_cache_gb == 0.0 {
            return None;
        }
        Some(MmCacheConfig {
            shm_name: MmCacheConfig::unique_shm_name(),
            data_buffer_size: gib_to_bytes(self.mm_processor_cache_gb),
            max_object_size: (self.mm_shm_cache_max_object_size_mb as usize) << 20,
        })
    }

    /// Return the multimodal processor kwargs as JSON for managed Python engine
    /// forwarding, or `None` when nothing is configured.
    pub fn mm_processor_kwargs_json(&self) -> Option<String> {
        (!self.mm_processor_kwargs.is_empty()).then(|| {
            serde_json::to_string(&self.mm_processor_kwargs)
                .expect("mm-processor-kwargs serialization should not fail")
        })
    }

    /// Build the OpenAI-server config serving on the given HTTP and gRPC
    /// listeners.
    fn server_config(
        &self,
        listener_mode: HttpListenerMode,
        grpc_listener_mode: Option<HttpListenerMode>,
    ) -> ServerConfig {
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
            renderer: self.renderer,
            language_model_only: self.language_model_only,
            chat_template: self.chat_template.clone(),
            decisions_read_strategy: self.decisions_read_strategy.map(Into::into),
            default_chat_template_kwargs: self.default_chat_template_kwargs.clone(),
            reasoning_effort_map: self.reasoning_effort_map.clone().unwrap_or_default(),
            trust_request_chat_template: self.trust_request_chat_template,
            exclude_tools_when_tool_choice_none: self.exclude_tools_when_tool_choice_none,
            limit_mm_per_prompt: self.limit_mm_per_prompt.clone(),
            mm_processor_kwargs: self.mm_processor_kwargs.clone(),
            media_io_kwargs: self.media_io_kwargs,
            gpu_video_decoder: vllm_chat::multimodal::GpuVideoDecoderConfig {
                memory_gb: self.mm_ipc_gpu_memory_gb,
                python: std::env::var("VLLM_RS_PYTHON").unwrap_or_else(|_| "python3".into()),
            },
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

    /// Build the engine-core config reaching the engines over `transport_mode`.
    fn engine_core_config(
        &self,
        transport_mode: TransportMode,
        coordinator_mode: CoordinatorMode,
        manages_engine: bool,
    ) -> EngineCoreConfig {
        EngineCoreConfig {
            transport_mode,
            coordinator_mode,
            lora_modules: self.lora_modules.clone(),
            default_mm_loras: self.default_mm_loras.clone(),
            stream_interval: self.stream_interval,
            admission_limits: self.admission_limits(),
            disable_log_stats: self.disable_log_stats,
            log_stats_interval: self.log_stats_interval(),
            custom_histogram_buckets: self.custom_histogram_buckets.clone(),
            disable_request_id_randomization: self.disable_request_id_randomization,
            manages_engine,
            profiler: self.profiler(),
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
            allow_runtime_lora_updating: self.allow_runtime_lora_updating,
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

    fn admission_limits(&self) -> AdmissionLimits {
        AdmissionLimits {
            max_num_queued_reqs: self.max_num_queued_reqs,
            max_num_queued_tokens: self.max_num_queued_tokens,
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

fn default_engine_ready_timeout_secs() -> u64 {
    600
}

fn default_enable_log_deltas() -> bool {
    true
}

/// Parse a token count written as Python's `human_readable_int`.
fn parse_token_count(value: &str) -> Result<u64, String> {
    parse_human_readable_int(value)
        .and_then(|count| u64::try_from(count).ok())
        .ok_or_else(|| format!("expected a token count such as 32768 or 32k, got `{value}`"))
}

fn default_stream_interval() -> NonZeroU32 {
    NonZeroU32::MIN
}

fn default_cors_wildcard() -> JsonStringList {
    JsonStringList(vec!["*".to_string()])
}

/// Python default: `mm_processor_cache_gb: float = Field(default=4, ge=0)`.
fn default_mm_processor_cache_gb() -> f64 {
    4.0
}

/// Python default: `mm_shm_cache_max_object_size_mb: int = Field(default=128,
/// ge=0)`.
fn default_mm_shm_cache_max_object_size_mb() -> u64 {
    128
}

fn gib_to_bytes(gib: f64) -> usize {
    (gib * (1u64 << 30) as f64) as usize
}

fn default_cors_origins() -> JsonStringList {
    JsonStringList(Vec::new())
}

fn default_py_bootstrap_parser_selection() -> ParserSelection {
    ParserSelection::None
}

/// Minimal profiler configuration parsed from `--profiler-config`.
///
/// Only the `profiler` field is inspected by the Rust frontend to decide
/// whether to register the `/start_profile` and `/stop_profile` routes.
/// All other fields are accepted but ignored — they are consumed by the
/// Python engine layer.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ProfilerConfig {
    /// Profiler backend type (e.g. `"torch"`, `"cuda"`). When `null` or
    /// absent, profiling is disabled.
    #[serde(default)]
    pub profiler: Option<String>,
    /// Additional Python profiler config fields consumed by the engine layer.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

/// Structured outputs configuration parsed from `--structured-outputs-config`.
///
/// Only `backend` is read by the Rust frontend. All other fields are accepted
/// but ignored — they are consumed by the Python engine layer.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct StructuredOutputsConfig {
    /// Backend that compiles every structured-output constraint.
    #[serde(default)]
    pub backend: StructuredOutputBackend,
    /// Additional Python structured outputs config fields consumed by the
    /// engine layer.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

/// Keys are API effort names, so unknown efforts fail at startup.
type ReasoningEffortMap = HashMap<ReasoningEffort, String>;

/// Parsed `VLLM_LOG_STATS_INTERVAL`, deserialized from seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(from = "f64")]
pub enum LogStatsInterval {
    Every(Duration),
    /// Too long to ever elapse, such as `inf`, which Python sleeps forever on.
    Never,
}

/// Interpret seconds like Python: a non-positive value falls back to the
/// default, and any positive one is slept on as is.
impl From<f64> for LogStatsInterval {
    fn from(seconds: f64) -> Self {
        if seconds.is_nan() || seconds <= 0.0 {
            return Self::Every(DEFAULT_LOG_STATS_INTERVAL);
        }
        Duration::try_from_secs_f64(seconds).map_or(Self::Never, Self::Every)
    }
}

impl FromStr for LogStatsInterval {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let seconds: f64 = value
            .trim()
            .parse()
            .map_err(|_| format!("`{value}` is not a number of seconds"))?;
        Ok(seconds.into())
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

/// Deserialize JSON, naming the path of a failing field, such as
/// `logging_config.formatter` in `--args-json`.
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

fn parse_runtime_args_json(value: &str) -> Result<SharedRuntimeArgs, String> {
    // --args-json is parsed with serde, so clap's env support does not run for
    // the Python-supervised frontend path; Python passes the settings it
    // resolves from the environment instead.
    let mut deserializer = serde_json::Deserializer::from_str(value);
    let args: SharedRuntimeArgs =
        serde_path_to_error::deserialize(&mut deserializer).map_err(|error| {
            let path = error.path().to_string();
            let (path, error) = if is_known_path(&path) {
                (path, error.into_inner())
            } else if let Some(failure) = failing_key(value) {
                failure
            } else {
                return format!("invalid JSON arguments: {}", error.into_inner().as_report());
            };
            // Python resolves an environment variable into the argument bound
            // to it, so name the variable too.
            match env_bound_to::<SharedRuntimeArgs>(&path) {
                Some(env) => {
                    format!(
                        "invalid JSON arguments: {path} ({env}): {}",
                        error.as_report()
                    )
                }
                None => format!("invalid JSON arguments: {path}: {}", error.as_report()),
            }
        })?;
    deserializer
        .end()
        .map_err(|e| format!("invalid JSON arguments: {}", e.as_report()))?;
    args.validate_mm_processor_cache()?;
    if let Ok(object) = serde_json::from_str(value) {
        warn_noops::<SharedRuntimeArgs>(&object);
    }
    if args.mm_processor_cache_type.is_some() {
        return Err(
            "`mm_processor_cache_type` is only supported by managed `vllm-rs serve` mode; \
             the Python-supervised frontend cannot create the shm object-storage buffer"
                .to_string(),
        );
    }
    Ok(args)
}

/// The top-level key of the `--args-json` object `value` that fails to
/// deserialize, with its error, for an error serde reports without a path:
/// inside a `#[serde(flatten)]` group of `SharedRuntimeArgs`, serde loses it.
///
/// Every field but `model_tag` has a default, and serde checks each field on
/// its own, so each key is deserialized alone next to `model_tag`.
fn failing_key(value: &str) -> Option<(String, serde_json::Error)> {
    let object: Map<String, Value> = serde_json::from_str(value).ok()?;
    let model_tag = object.get_key_value("model_tag")?;
    // `model_tag` goes first, since every other key is checked next to it.
    let others = object.iter().filter(|&(key, _)| key != "model_tag");
    std::iter::once(model_tag).chain(others).find_map(|(key, field)| {
        let alone = Map::from_iter([
            (model_tag.0.clone(), model_tag.1.clone()),
            (key.clone(), field.clone()),
        ]);
        let error = serde_json::from_value::<SharedRuntimeArgs>(Value::Object(alone)).err()?;
        Some((key.clone(), error))
    })
}

/// Whether a serde error path names a field, rather than being empty (`.`) or
/// starting at a field serde could not track (`?`).
fn is_known_path(path: &str) -> bool {
    path != "." && !path.starts_with('?')
}

/// The environment variable bound to the argument `id` of `T`, if any.
fn env_bound_to<T: Args>(id: &str) -> Option<String> {
    let cmd = T::augment_args(clap::Command::new("vllm-rs"));
    let env = cmd.get_arguments().find(|arg| arg.get_id() == id)?.get_env()?;
    Some(env.to_string_lossy().into_owned())
}

/// Parser for `--args-json`. Unlike a function value parser, it reports an
/// error without echoing the JSON, which holds every non-default argument from
/// Python and would bury the error.
#[derive(Clone)]
struct RuntimeArgsJsonParser;

impl clap::builder::TypedValueParser for RuntimeArgsJsonParser {
    type Value = SharedRuntimeArgs;

    fn parse_ref(
        &self,
        cmd: &clap::Command,
        _arg: Option<&clap::Arg>,
        value: &OsStr,
    ) -> Result<Self::Value, clap::Error> {
        let error = |message: String| {
            clap::Error::raw(
                clap::error::ErrorKind::ValueValidation,
                format!("{message}\n"),
            )
            .with_cmd(cmd)
        };
        let value = value.to_str().ok_or_else(|| error("--args-json is not valid UTF-8".into()))?;
        parse_runtime_args_json(value).map_err(error)
    }
}

/// Arguments for running the Rust frontend as a Python-bootstrapped worker.
#[derive(Educe, Clone, Args, PartialEq)]
#[educe(Debug)]
pub struct FrontendArgs {
    /// Inherited listening socket file descriptor passed by the Python
    /// supervisor.
    #[arg(long)]
    pub listen_fd: i32,
    /// Inherited gRPC listening socket file descriptor passed by the Python
    /// supervisor. When not set, no gRPC server is started.
    #[arg(long)]
    pub grpc_listen_fd: Option<i32>,
    /// Inherited frontend input ROUTER listener file descriptor.
    #[arg(long)]
    pub input_listener_fd: i32,
    /// Inherited frontend output PULL listener file descriptor.
    #[arg(long)]
    pub output_listener_fd: i32,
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

    /// Shared frontend arguments as one JSON object.
    #[arg(long = "args-json", value_parser = RuntimeArgsJsonParser, value_name = "JSON")]
    pub runtime: SharedRuntimeArgs,
}

impl FrontendArgs {
    /// Convert the CLI arguments into the OpenAI server's runtime config.
    ///
    /// The resulting config binds the Python-supplied transport addresses and
    /// inherits an already open HTTP listener from the supervisor process.
    pub fn into_config(self) -> FrontendConfig {
        let runtime = &self.runtime;
        let data_parallel_size = self.data_parallel_size.unwrap_or(self.engine_count);
        FrontendConfig {
            server: runtime.server_config(
                HttpListenerMode::InheritedFd { fd: self.listen_fd },
                self.grpc_listen_fd.map(|fd| HttpListenerMode::InheritedFd { fd }),
            ),
            engine_core: runtime.engine_core_config(
                TransportMode::Bootstrapped {
                    input_listener_fd: self.input_listener_fd,
                    output_listener_fd: self.output_listener_fd,
                    engine_start_index: self.engine_start_index,
                    engine_count: self.engine_count,
                    data_parallel_size,
                    ready_timeout: runtime.ready_timeout(),
                },
                match self.coordinator_address {
                    Some(address) => CoordinatorMode::External { address },
                    None => CoordinatorMode::None,
                },
                // The engine is launched and supervised by another process.
                false,
            ),
        }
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
    /// HTTP bind host for the OpenAI-compatible server.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// HTTP bind port for the OpenAI-compatible server.
    #[arg(long, default_value_t = 8000)]
    pub port: u16,
    /// Unix domain socket path. If set, host and port arguments are ignored.
    #[arg(long)]
    pub uds: Option<String>,
    /// TCP port for the gRPC Inference and Render services, and Control when
    /// the server drives engine-core. When not set, no gRPC server is started.
    #[arg(long)]
    pub grpc_port: Option<u16>,
    /// Send token generation to a vllm.Inference gRPC endpoint. Set
    /// `--max-model-len` to the worker's effective context limit.
    #[arg(long, requires = "max_model_len", conflicts_with = "headless")]
    pub remote_generation_url: Option<String>,

    /// Flag to print debug information about CLI argument parsing and exit.
    #[educe(Debug(ignore))]
    #[arg(long, hide = true, env = "VLLM_RS_DEBUG_CLI")]
    pub debug_cli: bool,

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
        self.runtime.validate_mm_processor_cache()?;
        if !self.runtime.mm_shm_cache_enabled() {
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
        let listener_mode = match &self.uds {
            Some(path) => HttpListenerMode::BindUnix { path: path.clone() },
            None => HttpListenerMode::BindTcp {
                host: self.host.clone(),
                port: self.port,
            },
        };
        // gRPC follows the HTTP TCP host. With a Unix socket it defaults to IPv4
        // loopback rather than all interfaces, so the side-car is never
        // accidentally network-exposed.
        let grpc_listener_mode = self.grpc_port.map(|port| HttpListenerMode::BindTcp {
            host: match self.uds {
                Some(_) => "127.0.0.1".to_string(),
                None => self.host.clone(),
            },
            port,
        });

        let mut config = self.runtime.server_config(listener_mode, grpc_listener_mode);
        config.gpu_video_decoder.python = self.managed_engine.python.clone();
        config
    }

    /// The context limit for `--remote-generation-url`. Without an engine to
    /// resolve `--max-model-len`, the frontend parses it itself, so `auto` is
    /// rejected.
    pub(super) fn remote_max_model_len(&self) -> anyhow::Result<NonZeroU32> {
        self.managed_engine
            .max_model_len
            .as_deref()
            .and_then(parse_human_readable_int)
            .and_then(|n| u32::try_from(n).ok())
            .and_then(NonZeroU32::new)
            .context("remote --max-model-len must be a positive token count")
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

        runtime.engine_core_config(
            TransportMode::HandshakeOwner {
                handshake_address,
                advertised_host: self.managed_engine.handshake_host.clone(),
                engine_start_index: topology.frontend_engine_start_index(),
                engine_count: topology.frontend_engine_count(),
                data_parallel_size: topology.data_parallel_size,
                ready_timeout: runtime.ready_timeout(),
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
    ) -> ManagedEngineConfig {
        let reasoning_parser = effective_engine_reasoning_parser(
            &self.runtime.reasoning_parser,
            &self.runtime.model.id,
        );
        let profiler_config = self.runtime.profiler_config_json();
        let hf_overrides = (!self.runtime.hf_overrides.is_empty()).then(|| {
            serde_json::to_string(&self.runtime.hf_overrides).expect("JSON object serializes")
        });
        // The engine reads it too, e.g. Llama 4 attention temperature tuning.
        let override_generation_config = (!self.runtime.override_generation_config.is_empty())
            .then(|| {
                serde_json::to_string(&self.runtime.override_generation_config)
                    .expect("JSON object serializes")
            });

        let mut managed_engine = self.managed_engine.clone();
        managed_engine.python_args.extend(self.runtime.model_args().python_args());
        if let Some(logging_config) = self.runtime.logging_config_json() {
            managed_engine
                .python_args
                .extend(["--logging-config".to_string(), logging_config]);
        }
        if let Some(mm_processor_kwargs) = self.runtime.mm_processor_kwargs_json() {
            managed_engine
                .python_args
                .extend(["--mm-processor-kwargs".to_string(), mm_processor_kwargs]);
        }
        if self.runtime.mm_ipc_gpu_memory_gb.get() > 0.0 {
            managed_engine.python_args.extend([
                "--mm-ipc-gpu-memory-gb".to_string(),
                self.runtime.mm_ipc_gpu_memory_gb.get().to_string(),
            ]);
        }
        if !self.runtime.media_io_kwargs.video.is_empty() {
            managed_engine.python_args.extend([
                "--media-io-kwargs".to_string(),
                serde_json::to_string(&self.runtime.media_io_kwargs)
                    .expect("validated media settings serialize"),
            ]);
        }
        // Without a segment, the engine keeps the launcher's
        // `--mm-processor-cache-gb 0`.
        if let Some(mm_cache) = mm_cache {
            managed_engine.python_args.extend([
                "--mm-processor-cache-type".to_string(),
                "shm".to_string(),
                "--mm-processor-cache-gb".to_string(),
                self.runtime.mm_processor_cache_gb.to_string(),
                "--mm-shm-cache-max-object-size-mb".to_string(),
                self.runtime.mm_shm_cache_max_object_size_mb.to_string(),
                "--mm-shm-cache-buffer-name".to_string(),
                mm_cache.shm_name.clone(),
            ]);
        }
        // The engine checks the adapters against the model at startup, as it
        // does under the Python frontend.
        if !self.runtime.default_mm_loras.is_empty() {
            let default_mm_loras = serde_json::to_string(&self.runtime.default_mm_loras)
                .expect("default-mm-loras serialization should not fail");
            managed_engine
                .python_args
                .extend(["--default-mm-loras".to_string(), default_mm_loras]);
        }
        managed_engine.into_config(
            self.runtime.model.id.clone(),
            self.runtime.max_logprobs,
            profiler_config,
            reasoning_parser.as_deref(),
            self.runtime.language_model_only,
            self.runtime.disable_log_stats,
            self.runtime.shutdown_timeout,
            handshake_port,
            self.runtime.limit_mm_per_prompt_json(),
            hf_overrides,
            override_generation_config,
            self.runtime.structured_outputs_config_json(),
            topology,
            client_handshake_address,
        )
    }
}

fn effective_engine_reasoning_parser(selection: &ParserSelection, model: &str) -> Option<String> {
    selection.resolve_reasoning_name(model).map(str::to_owned)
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
