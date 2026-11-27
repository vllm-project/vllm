// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#![allow(clippy::doc_lazy_continuation)]

use std::fmt::Display;
use std::marker::PhantomData;
use std::str::FromStr;

use clap::Args;
use clap::builder::{TypedValueParser, ValueParserFactory};
use serde::{Deserialize, Deserializer};

/// Marker type for frontend-owned `serve` arguments that `vllm-rs` recognizes
/// but does not support yet. Parsing any value fails, on the CLI and in JSON
/// args alike, so it can sit in any argument group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Unsupported;

impl FromStr for Unsupported {
    type Err = String;

    fn from_str(_s: &str) -> Result<Self, Self::Err> {
        Err("argument is not implemented in Rust frontend yet

Remove this argument, or unset the environment variable bound to it, to continue."
            .to_string())
    }
}

impl<'de> Deserialize<'de> for Unsupported {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        serde::de::IgnoredAny::deserialize(deserializer)?;
        Err(serde::de::Error::custom(
            "argument is not implemented in Rust frontend yet",
        ))
    }
}

/// Marker type for a Python switch that the Rust frontend implements only in
/// one position, `ON`, such as following media URL redirects, which it always
/// does. Parsing the other position fails, on the CLI and in JSON args alike.
///
/// Its CLI value parser is the switch's Python parser mapped through
/// `try_from`, such as `parse_int_flag.try_map(Fixed::<true>::try_from)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fixed<const ON: bool>;

impl<const ON: bool> TryFrom<bool> for Fixed<ON> {
    type Error = String;

    fn try_from(value: bool) -> Result<Self, Self::Error> {
        let position = |on| if on { "on" } else { "off" };
        (value == ON).then_some(Self).ok_or_else(|| {
            format!(
                "only {} is implemented in Rust frontend, not {}",
                position(ON),
                position(value)
            )
        })
    }
}

impl<'de, const ON: bool> Deserialize<'de> for Fixed<ON> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::try_from(bool::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Marker type for a Python numeric setting of type `T` that the Rust frontend
/// implements only up to `MAX`, such as one fetch attempt per media URL, or a
/// video pruning rate of 0 (no pruning). Parsing a larger value fails, on the
/// CLI and in JSON args alike.
///
/// Its CLI value parser is the setting's Python parser mapped through
/// `try_from`, such as `parse_int.try_map(AtMost::<1>::try_from)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtMost<const MAX: i64, T = i64>(PhantomData<T>);

impl<const MAX: i64, T: PartialOrd + Display> AtMost<MAX, T> {
    fn check(value: T, max: T) -> Result<Self, String> {
        (value <= max).then_some(Self(PhantomData)).ok_or_else(|| {
            format!("only values up to {max} are implemented in Rust frontend, not {value}")
        })
    }
}

impl<const MAX: i64> TryFrom<i64> for AtMost<MAX> {
    type Error = String;

    fn try_from(value: i64) -> Result<Self, Self::Error> {
        Self::check(value, MAX)
    }
}

impl<const MAX: i64> TryFrom<f64> for AtMost<MAX, f64> {
    type Error = String;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::check(value, MAX as f64)
    }
}

impl<'de, const MAX: i64, T> Deserialize<'de> for AtMost<MAX, T>
where
    T: Deserialize<'de>,
    Self: TryFrom<T, Error = String>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::try_from(T::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Marker type for no-op arguments that are accepted by the Rust frontend but
/// have no effect.
///
/// When passed as JSON args, it can be deserialized from any value; the
/// `--args-json` parser warns about it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Noop;

impl<'de> Deserialize<'de> for Noop {
    fn deserialize<D>(_deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(Noop)
    }
}

impl ValueParserFactory for Noop {
    type Parser = NoopValueParser;

    fn value_parser() -> Self::Parser {
        NoopValueParser
    }
}

#[derive(Copy, Clone, Debug)]
pub struct NoopValueParser;

#[track_caller]
fn noop_warn(arg: impl Display) {
    tracing::warn!("argument '{arg}' currently has no effect in Rust frontend, ignoring");
}

impl TypedValueParser for NoopValueParser {
    type Value = Noop;

    fn parse_ref(
        &self,
        _cmd: &clap::Command,
        arg: Option<&clap::Arg>,
        _value: &std::ffi::OsStr,
    ) -> Result<Self::Value, clap::Error> {
        if let Some(arg) = arg {
            noop_warn(arg);
        }
        Ok(Noop)
    }
}

/// Frontend-owned Python `serve` arguments that `vllm-rs` recognizes but does
/// not support yet.
#[derive(Debug, Clone, PartialEq, Eq, Default, Args, Deserialize)]
#[command(next_help_heading = "Options not implemented in Rust frontend yet")]
pub struct UnsupportedArgs {
    #[command(flatten)]
    #[serde(default, flatten)]
    top_level: TopLevelUnsupportedArgs,
    #[command(flatten)]
    #[serde(default, flatten)]
    engine: EngineUnsupportedArgs,
    #[command(flatten)]
    #[serde(default, flatten)]
    server: ServerUnsupportedArgs,
}

/// Warn about each [`Noop`] argument of `T` set in the `--args-json` object
/// `args`, as the CLI value parser does.
pub(crate) fn warn_noops<T: Args>(args: &serde_json::Map<String, serde_json::Value>) {
    let cmd = T::augment_args(clap::Command::new("noops"));
    let noop = std::any::TypeId::of::<Noop>();
    for arg in cmd.get_arguments() {
        let id = arg.get_id().as_str();
        if arg.get_value_parser().type_id() == noop
            && args.get(id).is_some_and(|value| !value.is_null())
        {
            noop_warn(id);
        }
    }
}

/// Frontend-owned Python `vllm serve` top-level arguments that `vllm-rs`
/// recognizes but does not support yet.
///
/// Source of truth in Python vLLM:
/// - `vllm.entrypoints.common.cli_args.make_arg_parser(...)`
/// - `vllm.entrypoints.cli.serve.ServeSubcommand.subparser_init(...)`
///
/// These are not part of `EngineArgs`, `AsyncEngineArgs`, `BaseFrontendArgs`,
/// or `FrontendArgs`. They live on the `serve` command itself and control
/// managed-engine / multi-process orchestration rather than the shared frontend
/// runtime config.
#[derive(Debug, Clone, PartialEq, Eq, Default, Args, Deserialize)]
pub struct TopLevelUnsupportedArgs {
    /// How many API server processes to run. Defaults to data_parallel_size if
    /// not specified.
    #[arg(long, hide = true)]
    pub api_server_count: Option<Noop>,

    /// Read CLI options from a config file. Must be a YAML with the following
    /// options: https://docs.vllm.ai/en/latest/configuration/serve_args.html
    #[arg(long)]
    pub config: Option<Unsupported>,

    /// Launch a gRPC server instead of the HTTP OpenAI-compatible server.
    /// Requires: pip install vllm[grpc].
    #[arg(long, default_missing_value = "true", num_args = 0..=1)]
    pub grpc: Option<Unsupported>,
}

/// Frontend-owned Python engine arguments that `vllm-rs` recognizes but does
/// not support yet.
///
/// Source of truth in Python vLLM:
/// - `vllm.engine.arg_utils.EngineArgs.add_cli_args(...)`
/// - `vllm.engine.arg_utils.AsyncEngineArgs.add_cli_args(...)`
///
/// These arguments are declared through the Python engine-args surface, but
/// they are still frontend-owned: the API server / AsyncLLM layer reads them
/// for tokenizer setup, request validation, routing, logging, and other
/// frontend behavior, so Rust must recognize them rather than treating them as
/// pure engine passthrough.
#[derive(Debug, Clone, PartialEq, Eq, Default, Args, Deserialize)]
pub struct EngineUnsupportedArgs {
    /// If `True`, enables passing text embeddings as inputs via the
    /// `prompt_embeds` key.
    ///
    /// WARNING: The vLLM engine may crash if incorrect shape of embeddings is
    /// passed. Only enable this flag for trusted users!
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    pub enable_prompt_embeds: Option<Unsupported>,

    /// IOProcessor plugin name to load at model startup
    #[arg(long)]
    pub io_processor_plugin: Option<Unsupported>,

    /// Number of worker threads in the renderer thread pool. The pool is
    /// consumed by the async renderer path to parallelize tokenization, chat
    /// template rendering, and multimodal preprocessing across concurrent
    /// requests.
    #[arg(long)]
    pub renderer_num_workers: Option<Noop>,

    /// Path to a dynamically reasoning parser plugin that can be dynamically
    /// loaded and registered.
    #[arg(long)]
    pub reasoning_parser_plugin: Option<Unsupported>,

    /// Enable fault tolerance for detailed error recovery, such as scaling
    /// down fault DPEngineCore.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    pub enable_fault_tolerance: Option<Unsupported>,

    /// Enable elastic expert parallelism with stateless NCCL groups for DP/EP.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    pub enable_elastic_ep: Option<Unsupported>,

    /// If `True`, LoRA support for the tower (vision encoder) and connector
    /// of multimodal models will be enabled. This is an experimental feature
    /// and currently only supports some MM models such as the Qwen VL series.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    pub enable_tower_connector_lora: Option<Unsupported>,

    /// Additional args passed to process media inputs, keyed by modalities.
    #[arg(long)]
    pub media_io_kwargs: Option<Unsupported>,

    /// Hash algorithm to use for multi-modal input caching. Use `"sha256"` or
    /// `"sha512"` for FIPS-compliant deployments.
    #[arg(long)]
    pub mm_hasher_algorithm: Option<Unsupported>,

    /// IPC (inter-process communication) method for multimodal tensors.
    /// - "direct_rpc": Use msgspec serialization via RPC
    /// - "torch_shm": Use torch.multiprocessing shared memory for zero-copy IPC
    #[arg(long)]
    pub mm_tensor_ipc: Option<Unsupported>,

    /// Device the HF multi-modal processor runs the image/video transform on.
    /// Convenience for `--mm-processor-kwargs '{"device": ...}'`.
    #[arg(long)]
    pub mm_processor_device: Option<Unsupported>,

    /// Amount of GPU memory (in GiB) sequestered on the engine's device for
    /// GPU-side multimodal work in the API-server (frontend) process, such as
    /// hardware video decoding.
    #[arg(long)]
    pub mm_ipc_gpu_memory_gb: Option<Unsupported>,

    /// Target URL to which OpenTelemetry traces will be sent.
    #[arg(long)]
    pub otlp_traces_endpoint: Option<Unsupported>,

    /// It makes sense to set this only if `--otlp-traces-endpoint` is set.
    #[arg(long)]
    pub collect_detailed_traces: Option<Unsupported>,

    /// Log aggregate rather than per-engine statistics when using data
    /// parallelism.
    ///
    /// Accepted as a no-op: the Rust frontend's periodic stats line always
    /// aggregates across engines.
    #[arg(long, default_missing_value = "true", num_args = 0..=1, hide = true)]
    pub aggregate_engine_logging: Option<Noop>,
}

/// Frontend-owned Python OpenAI server arguments that `vllm-rs` recognizes but
/// does not support yet.
///
/// Source of truth in Python vLLM:
/// - `vllm.entrypoints.common.cli_args.BaseFrontendArgs`
/// - `vllm.entrypoints.common.cli_args.FrontendArgs`
/// - `vllm.envs`, for switches that Python exposes only as environment
///   variables, which `vllm-rs` binds to hidden flags
///
/// These are not engine args. They belong to the Python OpenAI-compatible
/// frontend / API-server layer itself, for example chat-template configuration,
/// tool/frontend behavior, TLS / CORS / HTTP server settings, and other
/// northbound server knobs.
#[derive(Debug, Clone, PartialEq, Eq, Default, Args, Deserialize)]
pub struct ServerUnsupportedArgs {
    /// Whether to trust per-request multimodal kwargs (`mm_processor_kwargs`
    /// and `media_io_kwargs`). If False, the server rejects non-empty values
    /// because they can change multimodal preprocessing resource usage.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    pub trust_request_mm_kwargs: Option<Unsupported>,

    /// Reuse caller-supplied prompt token ids without a KV transfer connector.
    /// The Python frontend owns this opt-in; the Rust frontend does not implement it.
    #[arg(
        long,
        visible_alias = "no-enable-prompt-token-ids",
        default_missing_value = "true",
        num_args = 0..=1
    )]
    pub enable_prompt_token_ids: Option<Unsupported>,

    /// The role name to return if `request.add_generation_prompt=true`.
    #[arg(long)]
    pub response_role: Option<Unsupported>,

    /// Enable auto tool choice for supported models. Use `--tool-call-parser`
    /// to specify which parser to use.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1,
        hide = true
    )]
    pub enable_auto_tool_choice: Option<Noop>,

    /// Special the tool parser plugin write to parse the model-generated tool
    /// into OpenAI API format, the name register in this plugin can be used in
    /// `--tool-call-parser`.
    #[arg(long)]
    pub tool_parser_plugin: Option<Unsupported>,

    /// Comma-separated list of host:port pairs (IPv4, IPv6, or hostname).
    /// Examples: 127.0.0.1:8000, [::1]:8000, localhost:1234. Or `demo` for
    /// built-in demo tools (browser and Python code interpreter). WARNING:
    /// The `demo` Python tool executes model-generated code in Docker without
    /// network isolation by default. See the security guide for more
    /// information.
    #[arg(long)]
    pub tool_server: Option<Unsupported>,

    /// If set to True, enable tracking server_load_metrics in the app state.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    pub enable_server_load_tracking: Option<Noop>,

    /// Log level for uvicorn.
    ///
    /// Accepted as a no-op: the Rust frontend does not run uvicorn.
    #[arg(long, hide = true)]
    pub uvicorn_log_level: Option<Noop>,

    /// Refresh SSL Context when SSL certificate files change
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    pub enable_ssl_refresh: Option<Unsupported>,

    /// Additional ASGI middleware to apply to the app. We accept multiple
    /// --middleware arguments. The value should be an import path. If a
    /// function is provided, vLLM will add it to the server using
    /// `@app.middleware('http')`. If a class is provided, vLLM will
    /// add it to the server using `app.add_middleware()`.
    #[arg(long)]
    pub middleware: Option<Unsupported>,

    /// If set to True, log the full body of every API server response,
    /// including streamed SSE payloads, for debugging. CAUTION: logged
    /// responses can include sensitive information and should be avoided
    /// in production.
    #[arg(
        long,
        visible_alias = "no-debug-log-api-server-response",
        default_missing_value = "true",
        num_args = 0..=1
    )]
    pub debug_log_api_server_response: Option<Unsupported>,

    /// Disable FastAPI's OpenAPI schema, Swagger UI, and ReDoc endpoint.
    ///
    /// Accepted as a no-op: the Rust frontend does not serve these docs
    /// endpoints at all.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1,
        hide = true
    )]
    pub disable_fastapi_docs: Option<Noop>,

    /// Maximum size (bytes) of an incomplete HTTP event (header or body) for
    /// h11 parser. Helps mitigate header abuse. Default: 4194304 (4 MB).
    #[arg(long)]
    pub h11_max_incomplete_event_size: Option<Unsupported>,

    /// Maximum number of HTTP headers allowed in a request for h11 parser.
    /// Helps mitigate header abuse. Default: 256.
    #[arg(long)]
    pub h11_max_header_count: Option<Unsupported>,

    /// Maximum number of tokens allowed in /tokenize, /detokenize, and
    /// /v1/messages/count_tokens requests. Like Python, it can also be set
    /// through `VLLM_MAX_TOKENIZE_TOKENS`.
    #[arg(long, env = "VLLM_MAX_TOKENIZE_TOKENS")]
    pub max_tokenize_tokens: Option<Unsupported>,

    /// Enable `features.kwargs_refs` in `/inference/v1/generate`, which loads
    /// processed multimodal tensors that clients upload to an S3-compatible
    /// store.
    #[arg(long)]
    pub mm_tensor_refs_config: Option<Unsupported>,

    /// Enable offline FastAPI documentation for air-gapped environments.
    /// Uses vendored static assets bundled with vLLM.
    ///
    /// Accepted as a no-op: the Rust frontend does not serve these docs
    /// endpoints at all.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1,
        hide = true
    )]
    pub enable_offline_docs: Option<Noop>,

    /// If set, run pooling score MaxSim on GPU in the API server process.
    /// Can significantly improve late-interaction scoring performance.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    pub enable_flash_late_interaction: Option<Noop>,

    /// Enable the `/tokenizer_info` endpoint. May expose chat
    /// templates and other tokenizer configuration.
    #[arg(
        long,
        default_missing_value = "true",
        num_args = 0..=1
    )]
    pub enable_tokenizer_info_endpoint: Option<Unsupported>,

    /// Directory where Python's filesystem LoRA resolver plugin looks for
    /// adapters that requests name but no one loaded. Like Python, it is set
    /// only through `VLLM_LORA_RESOLVER_CACHE_DIR`. LoRA resolvers are Python
    /// plugins, which the Rust frontend cannot load.
    #[arg(long, hide = true, env = "VLLM_LORA_RESOLVER_CACHE_DIR")]
    pub lora_resolver_cache_dir: Option<Unsupported>,

    /// Comma-separated Hugging Face repositories that Python's Hub LoRA
    /// resolver plugin downloads such adapters from. Like Python, it is set
    /// only through `VLLM_LORA_RESOLVER_HF_REPO_LIST`.
    #[arg(long, hide = true, env = "VLLM_LORA_RESOLVER_HF_REPO_LIST")]
    pub lora_resolver_hf_repo_list: Option<Unsupported>,

    /// Total seconds the API server waits for all endpoint plugin `stop` hooks
    /// during shutdown.
    ///
    /// Accepted as a no-op: the Rust frontend does not load endpoint plugins.
    #[arg(long)]
    pub endpoint_plugin_stop_timeout: Option<Noop>,
}
