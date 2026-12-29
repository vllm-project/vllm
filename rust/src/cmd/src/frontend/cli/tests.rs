// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::assert_matches;
use std::collections::HashMap;
use std::ffi::OsString;
use std::time::Duration;

use expect_test::expect;
use thiserror_ext::AsReport as _;
use vllm_chat::multimodal::{MmModality, VideoPruningMethod};
use vllm_engine_core_client::protocol::dtype::ModelDtype;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
use vllm_engine_core_client::{CoordinatorMode as EngineCoreCoordinatorMode, TransportMode};
use vllm_managed_engine::data_parallel::DataParallelTopology;
use vllm_server::{
    AdmissionLimits, DecisionsReadStrategy, EngineCoreConfig, FingerprintMode,
    GenerationConfigMode, HttpListenerMode, LoraModulePath, OutputLogConfig, OutputLogging,
    ParserSelection, ReasoningEffort, RendererSelection,
};
use vllm_text::backend::hf::{HfToken, ModelSource};
use vllm_tracing::{LogFormatter, LogLevel};

use super::{
    ArgsJsonError, DtypeArg, FrontendCommand as Command, FrontendConfig, ServeArgs,
    SharedRuntimeArgs, parse_int_flag, parse_runtime_args_json,
};

use super::engine_core::LogStatsInterval;
use super::mm_cache::MmProcessorCacheType;
use crate::command;
use crate::frontend::model_registry;

/// Read `--args-json` as the frontend does, with the error as it prints.
fn read_args_json(value: &str) -> Result<SharedRuntimeArgs, String> {
    parse_runtime_args_json(value).map_err(|error| error.to_string())
}

/// A serving command, as the whole `vllm-rs` command line parses it.
#[derive(Debug)]
struct Cli {
    command: Command,
}

impl Cli {
    fn try_parse_from<I, T>(itr: I) -> Result<Self, clap::Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<OsString>,
    {
        let command::Command::Frontend(command) = command::Cli::try_parse_from(itr)?.command else {
            panic!("expected a serving command");
        };
        Ok(Self { command })
    }

    /// Read the `--args-json` of `vllm-rs frontend`.
    fn read_args_json(self) -> Result<SharedRuntimeArgs, ArgsJsonError> {
        let Command::Frontend(args) = self.command else {
            panic!("expected frontend args");
        };
        args.read_args_json()
    }

    /// Convert `vllm-rs frontend`'s arguments into its config.
    fn frontend_config(self) -> Result<FrontendConfig, ArgsJsonError> {
        let Command::Frontend(args) = self.command else {
            panic!("expected frontend args");
        };
        args.into_config()
    }
}

impl FrontendConfig {
    /// Validate both halves, as the server does before starting.
    fn validate(&self) -> anyhow::Result<()> {
        self.server.validate(&model_registry())?;
        self.engine_core.validate(&self.server)
    }
}

/// Resolve the data parallel topology the way `vllm-rs serve` does at startup.
fn topology(args: &ServeArgs) -> DataParallelTopology {
    args.data_parallel_lb.resolve(&args.managed_engine, args.headless).unwrap()
}

/// Build both halves of the config `vllm-rs serve` starts with.
fn frontend_config(
    args: &ServeArgs,
    handshake_address: String,
    topology: &DataParallelTopology,
) -> FrontendConfig {
    FrontendConfig {
        server: args.to_server_config(),
        engine_core: args.to_engine_core_config(handshake_address, topology),
    }
}

#[test]
fn remote_generation_requires_the_worker_context_limit() {
    let args = [
        "vllm-rs",
        "serve",
        "org/model",
        "--remote-generation-url",
        "http://worker:50051",
    ];
    let error = Cli::try_parse_from(args).unwrap_err();
    assert_eq!(
        error.kind(),
        clap::error::ErrorKind::MissingRequiredArgument
    );
    assert!(error.to_string().contains("--max-model-len"));
}

#[test]
fn remote_generation_rejects_unresolved_context_limit() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "org/model",
        "--remote-generation-url",
        "http://worker:50051",
        "--max-model-len",
        "auto",
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };

    expect![["remote --max-model-len must be a positive token count, got `auto`"]]
        .assert_eq(&args.remote_max_model_len().unwrap_err().to_string());
}

/// `--dtype` takes vLLM's choices, including the `half` and `float` aliases.
#[test]
fn render_dtype_accepts_vllm_choices() {
    use clap::ValueEnum as _;

    for (value, expected) in [
        ("auto", None),
        ("half", Some(ModelDtype::Float16)),
        ("float16", Some(ModelDtype::Float16)),
        ("bfloat16", Some(ModelDtype::BFloat16)),
        ("float", Some(ModelDtype::Float32)),
        ("float32", Some(ModelDtype::Float32)),
    ] {
        let arg = DtypeArg::from_str(value, false).unwrap();
        assert_eq!(arg.model_dtype(), expected, "{value}");
    }
}

#[test]
fn render_args_build_config_without_tls() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "render",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "--revision",
        "release",
        "--tokenizer",
        "Qwen/Qwen2.5-0.5B",
        "--port",
        "8080",
        "--dtype",
        "float16",
        "--lora-modules",
        "adapter-a=org/adapter-a",
        "--max-model-len",
        "32768",
        "--served-model-name",
        "qwen",
        "--tokenizer-mode",
        "deepseek_v32",
        "--max-logprobs",
        "-1",
        "--limit-mm-per-prompt",
        r#"{"image": 2, "video": {"count": 1, "num_frames": 32}}"#,
        "--skip-model-name-validation",
    ])
    .unwrap();

    let Command::Render(args) = cli.command else {
        panic!("expected render args");
    };
    let config = args.into_config();

    assert_eq!(config.model, "Qwen/Qwen2.5-0.5B-Instruct");
    assert_eq!(config.revision.as_deref(), Some("release"));
    assert_eq!(
        config.tokenizer,
        Some(ModelSource {
            id: "Qwen/Qwen2.5-0.5B".to_string(),
            revision: Some("release".to_string()),
        })
    );
    assert_eq!(config.hf_config, None);
    assert_eq!(config.host, "127.0.0.1");
    assert_eq!(config.port, 8080);
    assert_eq!(config.dtype, Some(ModelDtype::Float16));
    assert_eq!(config.lora_modules[0].name, "adapter-a");
    assert!(!config.language_model_only);
    assert_eq!(config.max_model_len, Some(32768));
    assert_eq!(config.served_model_name, ["qwen"]);
    assert!(config.skip_model_name_validation);
    assert_eq!(config.tool_call_parser, ParserSelection::Auto);
    assert_eq!(config.reasoning_parser, ParserSelection::Auto);
    assert_eq!(
        config.renderer,
        RendererSelection::Explicit("deepseek_v32".to_string())
    );
    assert_eq!(config.max_logprobs, Some(-1));
    let limit = |modality| config.limit_mm_per_prompt[&modality].count();
    assert_eq!(limit(MmModality::Image), Some(2));
    assert_eq!(limit(MmModality::Video), Some(1));
    assert!(config.tls.is_none());
}

#[test]
fn render_args_allow_omitted_max_model_len() {
    let cli = Cli::try_parse_from(["vllm-rs", "render", "Qwen/Qwen2.5-0.5B-Instruct"]).unwrap();

    let Command::Render(args) = cli.command else {
        panic!("expected render args");
    };
    let config = args.into_config();

    assert_eq!(config.max_model_len, None);
    assert!(!config.skip_model_name_validation);
}

#[test]
fn render_args_select_native_glm5_next() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "render",
        "local-glm5_next",
        "--tokenizer-mode",
        "glm5_next",
    ])
    .unwrap();
    let Command::Render(args) = cli.command else {
        panic!("expected render args");
    };
    assert_eq!(
        args.into_config().renderer,
        RendererSelection::Explicit("glm5_next".to_string())
    );
}

/// `serve`, `render` and the `--args-json` Python passes read the media flags
/// into one access policy.
#[test]
fn serve_render_and_args_json_read_media_access_flags() {
    let parse = |subcommand| {
        let flags = [
            "--allowed-media-domains",
            "media.example",
            "cdn.example",
            "--allowed-local-media-path",
            "/srv/media",
            "--media-fetch-max-retries",
            "3",
        ];
        let args = ["vllm-rs", subcommand, "Qwen/Qwen3-0.6B"].into_iter();
        Cli::try_parse_from(args.chain(flags)).unwrap().command
    };
    let Command::Serve(serve) = parse("serve") else {
        panic!("expected serve args");
    };
    let Command::Render(render) = parse("render") else {
        panic!("expected render args");
    };
    let media_access = serve.to_server_config().media_access;

    expect![[r#"
        MediaAccess {
            allowed_domains: Some(
                [
                    "media.example",
                    "cdn.example",
                ],
            ),
            allowed_local_media_path: Some(
                "/srv/media",
            ),
            fetch_max_retries: 2,
        }
    "#]]
    .assert_debug_eq(&media_access);
    assert_eq!(render.into_config().media_access, media_access);
    let args = parse_runtime_args_json(
        r#"{"model_tag": "Qwen/Qwen3-0.6B",
            "allowed_media_domains": ["media.example", "cdn.example"],
            "allowed_local_media_path": "/srv/media", "media_fetch_max_retries": 3}"#,
    )
    .unwrap();
    assert_eq!(args.server.media.media_access(), media_access);
}

/// `serve`, `render` and the `--args-json` Python passes read
/// `--renderer-num-workers` into one media concurrency, Python's 4 by default.
#[test]
fn serve_render_and_args_json_read_renderer_num_workers() {
    let parse = |subcommand: &str, flags: &[&str]| {
        let args = ["vllm-rs", subcommand, "Qwen/Qwen3-0.6B"].into_iter();
        Cli::try_parse_from(args.chain(flags.iter().copied())).map(|cli| cli.command)
    };
    let media_concurrency = |command| match command {
        Command::Serve(serve) => serve.to_server_config().media_concurrency.get(),
        Command::Render(render) => render.into_config().media_concurrency.get(),
        _ => panic!("expected serve or render args"),
    };
    for subcommand in ["serve", "render"] {
        assert_eq!(media_concurrency(parse(subcommand, &[]).unwrap()), 4);
        let flags = ["--renderer-num-workers", "2"];
        assert_eq!(media_concurrency(parse(subcommand, &flags).unwrap()), 2);
        parse(subcommand, &["--renderer-num-workers", "0"]).unwrap_err();
    }
    let json = |workers| {
        format!(r#"{{"model_tag": "Qwen/Qwen3-0.6B", "renderer_num_workers": {workers}}}"#)
    };
    let args = parse_runtime_args_json(&json("2")).unwrap();
    assert_eq!(args.server.media.media_concurrency().get(), 2);
    let args = parse_runtime_args_json(&json("null")).unwrap();
    assert_eq!(args.server.media.media_concurrency().get(), 4);
    parse_runtime_args_json(&json("0")).unwrap_err();
}

#[test]
fn render_args_build_config_with_tls() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "render",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "--max-model-len",
        "32768",
        "--ssl-certfile",
        "/tmp/cert.pem",
        "--ssl-keyfile",
        "/tmp/key.pem",
        "--enable-ssl-refresh",
    ])
    .unwrap();

    let Command::Render(args) = cli.command else {
        panic!("expected render args");
    };
    let config = args.into_config();

    let tls = config.tls.expect("TLS should be enabled");
    assert_eq!(tls.cert_file.as_deref(), Some("/tmp/cert.pem"));
    assert_eq!(tls.key_file.as_deref(), Some("/tmp/key.pem"));
    assert!(tls.enable_ssl_refresh);
}

#[test]
fn render_args_reject_tls_without_certificate() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "render",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "--max-model-len",
        "32768",
        "--ssl-keyfile",
        "/tmp/key.pem",
    ])
    .unwrap();

    let Command::Render(args) = cli.command else {
        panic!("expected render args");
    };
    let error = args.into_config().validate(&model_registry()).unwrap_err();

    assert!(error.to_string().contains("--ssl-certfile is required"));
}

#[test]
fn render_args_reject_client_cert_verification_without_ca() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "render",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "--max-model-len",
        "32768",
        "--ssl-certfile",
        "/tmp/cert.pem",
        "--ssl-cert-reqs",
        "2",
    ])
    .unwrap();

    let Command::Render(args) = cli.command else {
        panic!("expected render args");
    };
    let error = args.into_config().validate(&model_registry()).unwrap_err();

    assert!(error.to_string().contains("--ssl-ca-certs is required"));
}

#[test]
fn serve_args_forward_python_flags_with_separator() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--python",
        "../vllm/.venv/bin/python",
        "--max-model-len",
        "512",
        "--",
        "--dtype",
        "float16",
    ])
    .unwrap();

    expect![[r#"
        Cli {
            command: Serve(
                ServeArgs {
                    headless: false,
                    listeners: ListenerArgs {
                        host: "127.0.0.1",
                        port: 8000,
                        uds: None,
                        grpc_port: None,
                    },
                    remote_generation_url: None,
                    logging: LoggingArgs {
                        log_level: None,
                        logging_config: None,
                    },
                    runtime: SharedRuntimeArgs {
                        server: ServerArgs {
                            model: ModelArgs {
                                id: "Qwen/Qwen3-0.6B",
                                revision: None,
                                tokenizer: None,
                                tokenizer_revision: None,
                                hf_config_path: None,
                                skip_tokenizer_init: false,
                                hf_token: None,
                                use_modelscope: None,
                            },
                            hf_overrides: HfOverrides(
                                {},
                            ),
                            generation_config: Auto,
                            override_generation_config: {},
                            tool_call_parser: Auto,
                            reasoning_parser: Auto,
                            tool_strict_level: None,
                            enforce_strict_tool_calling: None,
                            structured_outputs_config: None,
                            renderer: Auto,
                            language_model_only: false,
                            max_logprobs: None,
                            shutdown_timeout: 0,
                            http_timeout_keep_alive: None,
                            chat_template: None,
                            default_chat_template_kwargs: None,
                            reasoning_effort_map: None,
                            anthropic_disabled_thinking_effort: None,
                            trust_request_chat_template: false,
                            exclude_tools_when_tool_choice_none: false,
                            limit_mm_per_prompt: {},
                            mm_processor_kwargs: {},
                            video_pruning_rate: None,
                            video_pruning_method: None,
                            media: MediaArgs {
                                allowed_local_media_path: None,
                                allowed_media_domains: None,
                                renderer_num_workers: None,
                                media_cache: None,
                                media_fetch_max_retries: None,
                                media_url_allow_redirects: None,
                                max_media_preprocessing_bytes: None,
                                max_image_pixels: None,
                                max_audio_decode_duration_s: None,
                                max_audio_decode_bytes: None,
                                video_loader_backend: None,
                                media_connector: None,
                            },
                            chat_template_content_format: Auto,
                            return_tokens_as_token_ids: false,
                            enable_log_requests: false,
                            request_body_log_level: None,
                            enable_log_outputs: false,
                            enable_log_deltas: true,
                            max_log_len: None,
                            enable_prompt_tokens_details: false,
                            enable_per_request_metrics: false,
                            enable_force_include_usage: false,
                            enable_request_id_headers: false,
                            log_error_stack: None,
                            enable_scale_out: None,
                            tokens_only: false,
                            sse_keep_alive_interval: 0,
                            fingerprint_mode: Full,
                            fingerprint_value: None,
                            keep_alive_on_engine_death: false,
                            http_max_request_body_size: None,
                            skip_model_name_validation: false,
                            server_dev_mode: false,
                            enable_cohere_api: None,
                            enable_responses_api_store: None,
                            max_n_sequences: None,
                            max_completion_prompts: None,
                            decisions_read_strategy: None,
                            served_model_name: [],
                            allowed_origins: JsonStringList(
                                [],
                            ),
                            allowed_methods: JsonStringList(
                                [
                                    "*",
                                ],
                            ),
                            allowed_headers: JsonStringList(
                                [
                                    "*",
                                ],
                            ),
                            allow_credentials: false,
                            disable_access_log: false,
                            disable_access_log_for_endpoints: None,
                            ssl: SslArgs {
                                ssl_keyfile: None,
                                ssl_certfile: None,
                                ssl_ca_certs: None,
                                ssl_cert_reqs: 0,
                                ssl_ciphers: None,
                                enable_ssl_refresh: false,
                            },
                            root_path: None,
                        },
                        engine_core: EngineCoreArgs {
                            engine_ready_timeout_secs: None,
                            stream_interval: 1,
                            max_num_queued_reqs: None,
                            max_num_queued_tokens: None,
                            lora_modules: [],
                            default_mm_loras: {},
                            disable_log_stats: false,
                            custom_histogram_buckets: CustomHistogramBuckets(
                                {},
                            ),
                            log_stats_interval: None,
                            disable_request_id_randomization: false,
                            allow_runtime_lora_updating: false,
                            profiler_config: None,
                        },
                        mm_processor_cache: MmProcessorCacheArgs {
                            mm_processor_cache_type: None,
                            mm_processor_cache_gb: 4.0,
                            mm_shm_cache_max_object_size_mb: 128,
                        },
                        unsupported: UnsupportedArgs {
                            top_level: TopLevelUnsupportedArgs {
                                api_server_count: None,
                                config: None,
                                grpc: None,
                            },
                            engine: EngineUnsupportedArgs {
                                enable_prompt_embeds: None,
                                io_processor_plugin: None,
                                reasoning_parser_plugin: None,
                                enable_fault_tolerance: None,
                                enable_elastic_ep: None,
                                enable_tower_connector_lora: None,
                                media_io_kwargs: None,
                                mm_hasher_algorithm: None,
                                mm_tensor_ipc: None,
                                mm_processor_device: None,
                                mm_ipc_gpu_memory_gb: None,
                                otlp_traces_endpoint: None,
                                collect_detailed_traces: None,
                                aggregate_engine_logging: None,
                            },
                            server: ServerUnsupportedArgs {
                                trust_request_mm_kwargs: None,
                                enable_prompt_token_ids: None,
                                response_role: None,
                                enable_auto_tool_choice: None,
                                tool_parser_plugin: None,
                                tool_server: None,
                                enable_server_load_tracking: None,
                                uvicorn_log_level: None,
                                middleware: None,
                                disable_fastapi_docs: None,
                                h11_max_incomplete_event_size: None,
                                h11_max_header_count: None,
                                max_tokenize_tokens: None,
                                mm_tensor_refs_config: None,
                                enable_offline_docs: None,
                                enable_flash_late_interaction: None,
                                enable_tokenizer_info_endpoint: None,
                                lora_resolver_cache_dir: None,
                                lora_resolver_hf_repo_list: None,
                                endpoint_plugin_stop_timeout: None,
                            },
                        },
                    },
                    managed_engine: ManagedEngineArgs {
                        python: "../vllm/.venv/bin/python",
                        handshake_host: "127.0.0.1",
                        handshake_port: None,
                        data_parallel_size: 1,
                        data_parallel_size_local: None,
                        max_model_len: Some(
                            "512",
                        ),
                        python_args: [
                            "--dtype",
                            "float16",
                        ],
                    },
                    data_parallel_lb: DataParallelLbArgs {
                        data_parallel_rank: None,
                        data_parallel_start_rank: None,
                        data_parallel_hybrid_lb: false,
                        data_parallel_external_lb: false,
                    },
                },
            ),
        }
    "#]]
    .assert_debug_eq(&cli);
}

#[test]
fn serve_args_auto_forward_python_flags_without_separator() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--python",
        "python3",
        "--quantization",
        "awq",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    expect![[r#"
        [
            "--quantization",
            "awq",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);
}

#[test]
fn serve_args_auto_forward_enable_lora_to_python() {
    let cli =
        Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B", "--enable-lora"]).unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    expect![[r#"
        [
            "--enable-lora",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);
}

#[test]
fn serve_args_accept_python_underscore_flag_names() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--served_model_name",
        "qwen",
        "--max_model_len=1024",
        "--enforce_eager",
        "--kv_transfer_config.kv_role",
        "kv_both",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert_eq!(args.runtime.server.served_model_name, ["qwen"]);
    assert_eq!(args.managed_engine.max_model_len.as_deref(), Some("1024"));
    expect![[r#"
        [
            "--enforce-eager",
            "--kv-transfer-config.kv_role",
            "kv_both",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);
}

/// Python gives each boolean flag a `--no-<flag>` spelling and pairs
/// `--enable-<x>` with `--disable-<x>`; the frontend must read those spellings
/// of the flags it owns instead of forwarding them to the engine.
#[test]
fn serve_args_accept_python_bool_flag_inverses() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--disable-log-requests",
        "--disable-log-deltas",
        "--no-enable-prompt-tokens-details",
        "--no-trust-request-chat-template",
        "--no-log-error-stack",
        "--enable-uvicorn-access-log",
        "--disable_scale_out",
        "--no-language-model-only",
        "--no-data-parallel-hybrid-lb",
        "--no-data-parallel-external-lb",
        "--no-enforce-eager",
        "--disable-ssl-refresh",
        "--no-enable-flash-late-interaction",
        "--no-hf-token",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert!(!args.runtime.server.enable_log_requests);
    assert!(!args.runtime.server.enable_log_deltas);
    assert!(!args.runtime.server.enable_prompt_tokens_details);
    assert!(!args.runtime.server.trust_request_chat_template);
    assert_eq!(args.runtime.server.log_error_stack, Some(false));
    assert!(!args.runtime.server.disable_access_log);
    assert!(!args.runtime.server.ssl.enable_ssl_refresh);
    assert_eq!(args.runtime.server.enable_scale_out, Some(false));
    // Undeclared flags, and the off spellings of flags the frontend does not
    // implement, go to Python unchanged.
    expect![[r#"
        [
            "--no-enforce-eager",
            "--no-enable-flash-late-interaction",
            "--no-hf-token",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);

    let error = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--enable-log-outputs",
        "--disable-log-outputs",
    ])
    .unwrap_err();
    assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
}

#[test]
fn serve_args_merge_dotted_forms_of_frontend_flags() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--hf-overrides.rope_parameters.rope_type",
        "yarn",
        "--compilation-config.mode",
        "3",
        "--hf-overrides.rope_parameters.factor=4",
        "--hf-overrides.max_position_embeddings",
        "32k",
        "--hf-overrides.sliding_window=4K",
        "--hf-overrides.note",
        "1.5K",
        "--structured-outputs-config.backend",
        "guidance",
        "--default-chat-template-kwargs.enable_thinking",
        "false",
        "--default-chat-template-kwargs.tags+",
        "a,b",
        "--default-chat-template-kwargs.tags+=c",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let hf_overrides = serde_json::json!({
        "rope_parameters": {"rope_type": "yarn", "factor": 4},
        "max_position_embeddings": 32000,
        "sliding_window": 4096,
        "note": "1.5K",
    });
    assert_eq!(
        serde_json::to_value(&args.runtime.server.hf_overrides).unwrap(),
        hf_overrides
    );
    assert_eq!(
        serde_json::to_value(&args.runtime.server.default_chat_template_kwargs).unwrap(),
        serde_json::json!({"enable_thinking": false, "tags": ["a", "b", "c"]})
    );
    // Shared flags still reach the engine; dotted forms of engine-only flags
    // are left for Python to expand.
    let engine =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    let forwarded = |flag: &str| {
        let index = engine.python_args.iter().position(|arg| arg == flag).unwrap();
        serde_json::from_str::<serde_json::Value>(&engine.python_args[index + 1]).unwrap()
    };
    assert_eq!(forwarded("--hf-overrides"), hf_overrides);
    assert_eq!(
        forwarded("--structured-outputs-config"),
        serde_json::json!({"backend": "guidance"})
    );
    expect![[r#"
        [
            "--compilation-config.mode",
            "3",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);
}

#[test]
fn serve_args_reject_dotted_frontend_flag_without_value() {
    let error = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--hf-overrides.max_position_embeddings",
    ])
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("a value is required for '--hf-overrides.max_position_embeddings'"),
        "{error}"
    );
}

#[test]
fn serve_args_forward_shutdown_timeout_to_managed_engine() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--shutdown-timeout",
        "60",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert_eq!(args.runtime.server.shutdown_timeout, 60);

    let config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    expect![[r#"
        [
            "--reasoning-parser",
            "qwen3",
            "--shutdown-timeout",
            "60",
        ]
    "#]]
    .assert_debug_eq(&config.python_args);
}

#[test]
fn skip_tokenizer_init_reaches_backends_and_managed_engine() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--skip-tokenizer-init",
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert!(args.to_server_config().skip_tokenizer_init);
    // The engine must not load a tokenizer for structured outputs either.
    expect![[r#"
        [
            "--skip-tokenizer-init",
            "--reasoning-parser",
            "qwen3",
        ]
    "#]]
    .assert_debug_eq(
        &args
            .to_managed_engine_config(5555, &topology(&args), None, None, &model_registry())
            .python_args,
    );

    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","skip_tokenizer_init":true}"#,
    ])
    .unwrap();
    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert!(args.into_config().unwrap().server.skip_tokenizer_init);
}

#[test]
fn serve_args_forward_log_level_to_managed_engine() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--log-level",
        "debug",
    ])
    .unwrap();
    assert_eq!(cli.command.log_level(), LogLevel::Debug);

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };

    // Python's level choices are upper case only.
    let config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    expect![[r#"
        [
            "--logging-config",
            "{\"log_level\":\"DEBUG\"}",
            "--reasoning-parser",
            "qwen3",
        ]
    "#]]
    .assert_debug_eq(&config.python_args);
}

/// Level names are case-insensitive, with Python logging's `WARN` and `FATAL`
/// aliases, as `VLLM_LOGGING_LEVEL` already was.
#[test]
fn serve_accepts_log_level_names_in_any_case() {
    let cases: &[(&[&str], LogLevel)] = &[
        (&["--log-level", "Warning"], LogLevel::Warning),
        (&["--log-level", "warn"], LogLevel::Warning),
        (&["--log-level", "fatal"], LogLevel::Critical),
        (&["--logging-config.log_level", "debug"], LogLevel::Debug),
        (
            &["--logging-config", r#"{"log_level":"notset"}"#],
            LogLevel::Notset,
        ),
    ];
    for &(case, expected) in cases {
        let cli = Cli::try_parse_from(
            ["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].into_iter().chain(case.iter().copied()),
        )
        .unwrap();
        assert_eq!(cli.command.log_level(), expected, "{case:?}");
    }

    for case in [
        &["--log-level", "verbose"][..],
        &["--logging-config.log_level", "verbose"],
    ] {
        let error = Cli::try_parse_from(
            ["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].into_iter().chain(case.iter().copied()),
        )
        .unwrap_err();
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::ValueValidation,
            "{case:?}"
        );
    }
}

/// Python's `--logging-config` and its dotted forms set the level, and
/// `--log-level` overrides it in either order.
#[test]
fn serve_resolves_log_level_like_python() {
    let cases: &[(&[&str], LogLevel)] = &[
        (&["--logging-config.log_level", "ERROR"], LogLevel::Error),
        (
            &["--logging-config", r#"{"log_level":"ERROR"}"#],
            LogLevel::Error,
        ),
        (
            &[
                "--logging-config.log_level",
                "DEBUG",
                "--log-level",
                "ERROR",
            ],
            LogLevel::Error,
        ),
        (
            &["--log-level", "ERROR", "--logging-config.log_level=DEBUG"],
            LogLevel::Error,
        ),
        // The text formatter is what Rust implements, and the Python-only
        // fields do not affect the level.
        (
            &[
                "--logging-config.log_level",
                "WARNING",
                "--logging-config.formatter",
                "text",
                "--logging-config.configure_logging=true",
            ],
            LogLevel::Warning,
        ),
    ];
    for &(case, expected) in cases {
        let cli = Cli::try_parse_from(
            ["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].into_iter().chain(case.iter().copied()),
        )
        .unwrap();
        assert_eq!(cli.command.log_level(), expected, "{case:?}");

        let Command::Serve(args) = cli.command else {
            panic!("expected serve args");
        };
        assert!(args.managed_engine.python_args.is_empty(), "{case:?}");
    }
}

/// The managed engine gets the logging config with the level this frontend
/// resolved. The fields only Python logging reads are forwarded as given, an
/// explicit `null` included, and validated by the engine.
#[test]
fn serve_forwards_logging_config_to_managed_engine() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--logging-config.log_level",
        "debug",
        "--logging-config.configure_logging",
        "false",
        "--logging-config.pylogging_config_file",
        "null",
        "--log-level",
        "ERROR",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    expect![[r#"
        [
            "--logging-config",
            "{\"log_level\":\"ERROR\",\"configure_logging\":false,\"pylogging_config_file\":null}",
            "--reasoning-parser",
            "qwen3",
        ]
    "#]]
    .assert_debug_eq(&config.python_args);
}

/// The JSON formatter drives the frontend's own logs and reaches the managed
/// engine; a formatter Python does not have fails startup.
#[test]
fn serve_logging_config_formatter() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--log-level",
        "ERROR",
        "--logging-config.formatter",
        "json",
    ])
    .unwrap();
    assert_eq!(cli.command.log_formatter(), LogFormatter::Json);
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    expect![[r#"
        [
            "--logging-config",
            "{\"log_level\":\"ERROR\",\"formatter\":\"json\"}",
            "--reasoning-parser",
            "qwen3",
        ]
    "#]]
    .assert_debug_eq(&config.python_args);

    let error = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--logging-config.formatter",
        "xml",
    ])
    .unwrap_err();
    expect![[r#"
        error: invalid value '{"formatter":"xml"}' for '--logging-config <JSON>': invalid JSON object: formatter: unknown variant `xml`, expected `text` or `json` at line 1 column 18

        For more information, try '--help'.
    "#]].assert_eq(&error.to_string());
}

/// The Python supervisor sends the resolved level and formatter as
/// `--logging-config`, outside `--args-json`, so they apply before the frontend
/// arguments are read.
#[test]
fn frontend_takes_logging_config_flag() {
    let parse = |logging_config: &str| {
        Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--listen-fd",
            "3",
            "--input-listener-fd",
            "999999",
            "--output-listener-fd",
            "999998",
            "--logging-config",
            logging_config,
            "--args-json",
            r#"{"model_tag":"Qwen/Qwen3-0.6B"}"#,
        ])
    };

    let cli = parse(r#"{"log_level":"DEBUG","formatter":"text"}"#).unwrap();
    assert_eq!(cli.command.log_level(), LogLevel::Debug);
    assert_eq!(cli.command.log_formatter(), LogFormatter::Text);

    // Python-only fields are accepted, not rejected.
    parse(
        r#"{"log_level":"DEBUG","formatter":"text","configure_logging":false,"pylogging_config_file":"/tmp/logging.json"}"#,
    )
    .unwrap();

    let cli = parse(r#"{"log_level":"DEBUG","formatter":"json"}"#).unwrap();
    assert_eq!(cli.command.log_formatter(), LogFormatter::Json);

    let error = parse(r#"{"log_level":"DEBUG","formatter":"xml"}"#).unwrap_err();
    expect![[r#"
        error: invalid value '{"log_level":"DEBUG","formatter":"xml"}' for '--logging-config <JSON>': invalid JSON object: formatter: unknown variant `xml`, expected `text` or `json` at line 1 column 38

        For more information, try '--help'.
    "#]]
    .assert_eq(&error.to_string());
}

#[test]
fn serve_args_forward_disable_log_stats_to_managed_engine() {
    let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B", "--disable-log-stats"])
        .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert!(args.runtime.engine_core.disable_log_stats);

    let config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    expect![[r#"
        [
            "--reasoning-parser",
            "qwen3",
            "--disable-log-stats",
        ]
    "#]]
    .assert_debug_eq(&config.python_args);
}

#[test]
fn serve_args_forward_profiler_config_to_managed_engine() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--profiler-config",
        r#"{"profiler":"torch","torch_profiler_dir":"/tmp/profile"}"#,
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert_eq!(
        args.runtime.engine_core.profiler().as_deref(),
        Some("torch")
    );

    let config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    let profiler_flag_index = config
        .python_args
        .iter()
        .position(|arg| arg == "--profiler-config")
        .expect("profiler config flag");
    let profiler_config: serde_json::Value =
        serde_json::from_str(&config.python_args[profiler_flag_index + 1])
            .expect("profiler config json");
    assert_eq!(
        profiler_config,
        serde_json::json!({
            "profiler": "torch",
            "torch_profiler_dir": "/tmp/profile",
        })
    );
}

#[test]
fn serve_args_select_structured_outputs_backend_and_forward_config() {
    let serve = |extra: &[&str]| {
        let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].iter().chain(extra))
            .unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args");
        };
        let server = args.to_server_config();
        (
            server.structured_outputs_backend,
            args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry())
                .python_args,
        )
    };

    let (backend, python_args) = serve(&[]);
    assert_eq!(backend, StructuredOutputBackend::Xgrammar);
    assert!(!python_args.iter().any(|arg| arg == "--structured-outputs-config"));

    let (backend, _) = serve(&["--structured-outputs-config", r#"{"backend":"auto"}"#]);
    assert_eq!(backend, StructuredOutputBackend::Xgrammar);

    let (backend, python_args) = serve(&[
        "--structured-outputs-config",
        r#"{"backend":"guidance","disable_any_whitespace":true}"#,
    ]);
    assert_eq!(backend, StructuredOutputBackend::Guidance);
    let index = python_args
        .iter()
        .position(|arg| arg == "--structured-outputs-config")
        .expect("structured outputs config flag");
    let forwarded: serde_json::Value = serde_json::from_str(&python_args[index + 1]).unwrap();
    assert_eq!(
        forwarded,
        serde_json::json!({ "backend": "guidance", "disable_any_whitespace": true })
    );

    let error = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--structured-outputs-config",
        r#"{"backend":"llguidance"}"#,
    ])
    .unwrap_err();
    assert!(
        error.to_string().contains("unknown variant `llguidance`"),
        "{error}"
    );
}

#[test]
fn frontend_args_json_reads_python_structured_outputs_config() {
    for (backend, expected) in [
        ("auto", StructuredOutputBackend::Xgrammar),
        ("outlines", StructuredOutputBackend::Outlines),
    ] {
        // The Python supervisor sends the whole config once any field is set.
        let args_json = serde_json::json!({
            "model_tag": "Qwen/Qwen3-0.6B",
            "structured_outputs_config": {
                "backend": backend,
                "disable_any_whitespace": true,
                "disable_additional_properties": false,
                "reasoning_parser": "",
                "reasoning_parser_plugin": "",
                "enable_in_reasoning": false,
            },
        });
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--listen-fd",
            "3",
            "--input-listener-fd",
            "999999",
            "--output-listener-fd",
            "999998",
            "--args-json",
            &args_json.to_string(),
        ])
        .unwrap();

        let Command::Frontend(args) = cli.command else {
            panic!("expected frontend args");
        };
        assert_eq!(
            args.into_config().unwrap().server.structured_outputs_backend,
            expected
        );
    }
}

#[test]
fn serve_args_tool_strict_level_requires_xgrammar() {
    let validate = |strict_level: &str, backend: &str| {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "serve",
            "Qwen/Qwen3-0.6B",
            "--tool-strict-level",
            strict_level,
            "--structured-outputs-config",
            &format!(r#"{{"backend":"{backend}"}}"#),
        ])
        .unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args");
        };
        frontend_config(&args, "tcp://127.0.0.1:0".into(), &topology(&args)).validate()
    };

    validate("function", "xgrammar").unwrap();
    validate("auto", "guidance").unwrap();
    let error = validate("function", "guidance").unwrap_err();
    assert!(
        format!("{error:#}").contains("requires the xgrammar structured outputs backend"),
        "{error:#}"
    );
}

#[test]
fn serve_args_forward_stream_interval_to_frontend_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--stream-interval",
        "4",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let engine_core =
        args.to_engine_core_config("tcp://127.0.0.1:62100".to_string(), &topology(&args));
    assert_eq!(engine_core.stream_interval.get(), 4);

    let error = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--stream-interval",
        "0",
    ])
    .unwrap_err();
    assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
}

#[test]
fn queue_limits_reach_frontend_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--max-num-queued-reqs",
        "64",
        "--max-num-queued-tokens",
        "32k",
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let engine_core =
        args.to_engine_core_config("tcp://127.0.0.1:62100".to_string(), &topology(&args));
    assert_eq!(
        engine_core.admission_limits,
        AdmissionLimits {
            max_num_queued_reqs: Some(64),
            max_num_queued_tokens: Some(32_000),
        }
    );

    // `vllm serve` passes unset limits as JSON nulls.
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","max_num_queued_reqs":null,"max_num_queued_tokens":8192}"#,
    ])
    .unwrap();
    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert_eq!(
        args.into_config().unwrap().engine_core.admission_limits,
        AdmissionLimits {
            max_num_queued_reqs: None,
            max_num_queued_tokens: Some(8192),
        }
    );
}

#[test]
fn decisions_read_strategy_reaches_frontend_config() {
    let parse = |args_json: &str| {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--listen-fd",
            "3",
            "--input-listener-fd",
            "999999",
            "--output-listener-fd",
            "999998",
            "--args-json",
            args_json,
        ])
        .unwrap();
        let Command::Frontend(args) = cli.command else {
            panic!("expected frontend args");
        };
        Ok::<_, ArgsJsonError>(args.into_config()?.server.decisions_read_strategy)
    };
    assert_eq!(
        parse(r#"{"model_tag":"Qwen/Qwen3-0.6B","decisions_read_strategy":"NextTokenStrategy"}"#)
            .unwrap(),
        Some(DecisionsReadStrategy::NextToken)
    );
    assert_eq!(parse(r#"{"model_tag":"Qwen/Qwen3-0.6B"}"#).unwrap(), None);

    // A strategy the Rust frontend does not implement fails startup, rather
    // than leaving the endpoint to answer 501.
    let error =
        parse(r#"{"model_tag":"Qwen/Qwen3-0.6B","decisions_read_strategy":"SlotLMStrategy"}"#)
            .unwrap_err();
    expect![
        "--decisions-read-strategy: unknown variant `SlotLMStrategy`, expected `NextTokenStrategy`"
    ]
    .assert_eq(&error.to_string());
}

#[test]
fn serve_args_forward_env_only_settings_to_frontend_config() {
    let parse = |extra_args: &[&str]| {
        let cli =
            Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].iter().chain(extra_args))
                .unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args");
        };
        frontend_config(&args, "tcp://127.0.0.1:62100".to_string(), &topology(&args))
    };

    let config = parse(&[]);
    assert!(!config.server.api_server_options.server_dev_mode);
    assert!(!config.engine_core.allow_runtime_lora_updating);
    assert_eq!(config.server.api_server_options.max_n_sequences, 16384);
    assert_eq!(
        config.server.api_server_options.max_completion_prompts,
        1024
    );
    assert!(!config.server.keep_alive_on_engine_death);
    assert_eq!(
        config.engine_core.log_stats_interval,
        Some(Duration::from_secs(10))
    );
    assert!(!config.engine_core.disable_request_id_randomization);
    assert!(!config.server.api_server_options.skip_model_name_validation);
    assert_eq!(
        config.server.api_server_options.request_body_limit_bytes,
        Some(32 * 1024 * 1024)
    );

    // Set through `VLLM_LOG_STATS_INTERVAL`,
    // `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION`,
    // `VLLM_KEEP_ALIVE_ON_ENGINE_DEATH`,
    // `VLLM_HTTP_MAX_REQUEST_BODY_SIZE`,
    // `VLLM_SERVER_DEV_MODE`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING`,
    // `VLLM_MAX_N_SEQUENCES`, and `VLLM_MAX_COMPLETION_PROMPTS`, which bind
    // these hidden flags.
    let config = parse(&[
        "--log-stats-interval",
        "2.5",
        "--disable-request-id-randomization",
        "1",
        "--keep-alive-on-engine-death",
        "2",
        "--http-max-request-body-size",
        "1048576",
        "--skip-model-name-validation",
        "1",
        "--server-dev-mode",
        " 1",
        "--allow-runtime-lora-updating",
        " True ",
        "--max-n-sequences",
        " 8 ",
        "--max-completion-prompts",
        " 4 ",
    ]);
    assert!(config.server.api_server_options.server_dev_mode);
    assert!(config.engine_core.allow_runtime_lora_updating);
    assert_eq!(config.server.api_server_options.max_n_sequences, 8);
    assert_eq!(config.server.api_server_options.max_completion_prompts, 4);
    assert!(config.server.keep_alive_on_engine_death);
    assert_eq!(
        config.engine_core.log_stats_interval,
        Some(Duration::from_millis(2500))
    );
    assert!(config.engine_core.disable_request_id_randomization);
    assert!(config.server.api_server_options.skip_model_name_validation);
    assert_eq!(
        config.server.api_server_options.request_body_limit_bytes,
        Some(1024 * 1024)
    );
    // Like Python, any value other than `1` or `true` leaves it off.
    let config = parse(&[
        "--skip-model-name-validation",
        "yes",
        "--allow-runtime-lora-updating",
        "yes",
    ]);
    assert!(!config.server.api_server_options.skip_model_name_validation);
    assert!(!config.engine_core.allow_runtime_lora_updating);
    let config = parse(&["--skip-model-name-validation"]);
    assert!(config.server.api_server_options.skip_model_name_validation);
    let config = parse(&["--http-max-request-body-size", "0"]);
    assert_eq!(
        config.server.api_server_options.request_body_limit_bytes,
        None
    );

    for invalid in [
        ["--http-max-request-body-size", "32MiB"],
        // Python's `int()` fails startup on a non-integer dev mode.
        ["--server-dev-mode", "true"],
        ["--max-n-sequences", "1e3"],
        ["--max-completion-prompts", "1024.0"],
    ] {
        let error =
            Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].iter().chain(&invalid))
                .unwrap_err();
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
    }
}

/// Python resolves the settings it reads only from environment variables and
/// passes them in `--args-json`.
#[test]
fn args_json_reads_env_only_settings() {
    let parse =
        |fields: &str| read_args_json(&format!(r#"{{"model_tag":"Qwen/Qwen3-0.6B"{fields}}}"#));

    let args = parse("").unwrap();
    assert_eq!(
        args.engine_core.log_stats_interval(),
        Some(Duration::from_secs(10))
    );
    assert!(!args.engine_core.disable_request_id_randomization);
    assert!(!args.server.keep_alive_on_engine_death);
    assert!(!args.server.api_server_options().skip_model_name_validation);
    assert!(!args.server.api_server_options().server_dev_mode);
    assert!(!args.engine_core.allow_runtime_lora_updating);
    assert_eq!(args.server.api_server_options().max_n_sequences, 16384);
    assert_eq!(
        args.server.api_server_options().max_completion_prompts,
        1024
    );
    assert_eq!(
        args.server.api_server_options().request_body_limit_bytes,
        Some(32 * 1024 * 1024)
    );

    let args = parse(
        r#","log_stats_interval":0.5,"disable_request_id_randomization":true,
        "keep_alive_on_engine_death":true,"http_max_request_body_size":1048576,
        "skip_model_name_validation":true,"server_dev_mode":true,
        "allow_runtime_lora_updating":true,"max_n_sequences":8,
        "max_completion_prompts":4"#,
    )
    .unwrap();
    assert_eq!(
        args.engine_core.log_stats_interval(),
        Some(Duration::from_millis(500))
    );
    assert!(args.engine_core.disable_request_id_randomization);
    assert!(args.server.keep_alive_on_engine_death);
    assert!(args.server.api_server_options().skip_model_name_validation);
    assert!(args.server.api_server_options().server_dev_mode);
    assert!(args.engine_core.allow_runtime_lora_updating);
    assert_eq!(args.server.api_server_options().max_n_sequences, 8);
    assert_eq!(args.server.api_server_options().max_completion_prompts, 4);
    assert_eq!(
        args.server.api_server_options().request_body_limit_bytes,
        Some(1024 * 1024)
    );
    let args = parse(r#","http_max_request_body_size":0"#).unwrap();
    assert_eq!(
        args.server.api_server_options().request_body_limit_bytes,
        None
    );

    // Python sends the largest float for `inf`, which JSON cannot express.
    let args = parse(r#","log_stats_interval":1.7976931348623157e308"#).unwrap();
    assert_eq!(args.engine_core.log_stats_interval(), None);

    expect!["VLLM_HTTP_MAX_REQUEST_BODY_SIZE: invalid value: integer `-1`, expected usize"]
        .assert_eq(&parse(r#","http_max_request_body_size":-1"#).unwrap_err());
    // Inside a flattened group such as `ModelArgs`, the field is named too.
    expect!["--hf-token: hf_token=false is not supported"]
        .assert_eq(&parse(r#","hf_token":false"#).unwrap_err());
}

/// `--log-error-stack` falls back to `VLLM_SERVER_DEV_MODE`. Python leaves the
/// flag out of `--args-json` when it matches that default, so check both paths.
#[test]
fn log_error_stack_defaults_to_server_dev_mode() {
    let serve = |extra_args: &[&str]| {
        let cli =
            Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].iter().chain(extra_args))
                .unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args");
        };
        args.to_server_config().api_server_options.log_error_stack
    };
    // `--server-dev-mode` is the hidden flag bound to `VLLM_SERVER_DEV_MODE`.
    assert!(!serve(&[]));
    assert!(serve(&["--log-error-stack"]));
    assert!(serve(&["--server-dev-mode", "1"]));
    assert!(!serve(&[
        "--server-dev-mode",
        "1",
        "--log-error-stack",
        "false"
    ]));

    let json = |args_json: &str| {
        let args = read_args_json(args_json).unwrap();
        args.server.api_server_options().log_error_stack
    };
    assert!(!json(r#"{"model_tag":"Qwen/Qwen3-0.6B"}"#));
    assert!(json(
        r#"{"model_tag":"Qwen/Qwen3-0.6B","server_dev_mode":true}"#
    ));
    assert!(!json(
        r#"{"model_tag":"Qwen/Qwen3-0.6B","server_dev_mode":true,"log_error_stack":false}"#
    ));
}

/// `--enable-scale-out` falls back to `VLLM_SERVER_DEV_MODE`, like
/// `--log-error-stack`.
#[test]
fn enable_scale_out_defaults_to_server_dev_mode() {
    let serve = |extra_args: &[&str]| {
        let cli =
            Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].iter().chain(extra_args))
                .unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args");
        };
        args.to_server_config().api_server_options.enable_scale_out
    };
    assert!(!serve(&[]));
    assert!(serve(&["--enable-scale-out"]));
    assert!(serve(&["--server-dev-mode", "1"]));
    assert!(!serve(&[
        "--server-dev-mode",
        "1",
        "--enable-scale-out",
        "false"
    ]));

    let json = |args_json: &str| {
        let args = read_args_json(args_json).unwrap();
        args.server.api_server_options().enable_scale_out
    };
    assert!(!json(r#"{"model_tag":"Qwen/Qwen3-0.6B"}"#));
    assert!(json(
        r#"{"model_tag":"Qwen/Qwen3-0.6B","server_dev_mode":true}"#
    ));
    assert!(!json(
        r#"{"model_tag":"Qwen/Qwen3-0.6B","server_dev_mode":true,"enable_scale_out":false}"#
    ));
}

#[test]
fn log_stats_interval_falls_back_to_default_like_python() {
    let parsed = [
        "10", " 2.5 ", "1e-10", "0", "-1", "nan", "1e30", "inf", "ten",
    ]
    .map(|value| format!("{value:?} -> {:?}", value.parse::<LogStatsInterval>()))
    .join("\n");
    expect![[r#"
        "10" -> Ok(Every(10s))
        " 2.5 " -> Ok(Every(2.5s))
        "1e-10" -> Ok(Every(0ns))
        "0" -> Ok(Every(10s))
        "-1" -> Ok(Every(10s))
        "nan" -> Ok(Every(10s))
        "1e30" -> Ok(Never)
        "inf" -> Ok(Never)
        "ten" -> Err("`ten` is not a number of seconds")"#]]
    .assert_eq(&parsed);
}

#[test]
fn int_flag_parses_like_python_bool_int() {
    let parsed = ["0", "1", " 2 ", "-1", "true", ""]
        .map(|value| format!("{value:?} -> {:?}", parse_int_flag(value)))
        .join("\n");
    expect![[r#"
        "0" -> Ok(false)
        "1" -> Ok(true)
        " 2 " -> Ok(true)
        "-1" -> Ok(true)
        "true" -> Err("`true` is not an integer")
        "" -> Err("`` is not an integer")"#]]
    .assert_eq(&parsed);
}

#[test]
fn serve_args_forward_max_logprobs_to_frontend_and_managed_engine() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--max-logprobs",
        "-1",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert_eq!(args.runtime.server.max_logprobs, Some(-1));

    let server = args.to_server_config();
    assert_eq!(server.max_logprobs, Some(-1));

    let engine_config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    expect![[r#"
        [
            "--max-logprobs",
            "-1",
            "--reasoning-parser",
            "qwen3",
        ]
    "#]]
    .assert_debug_eq(&engine_config.python_args);
}

#[test]
fn serve_args_resolve_auto_reasoning_parser_for_managed_engine() {
    let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"]).unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert_eq!(args.runtime.server.reasoning_parser, ParserSelection::Auto);

    let config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    expect![[r#"
        [
            "--reasoning-parser",
            "qwen3",
        ]
    "#]]
    .assert_debug_eq(&config.python_args);
}

#[test]
fn serve_args_resolve_unified_reasoning_parser_for_managed_engine() {
    let cli = Cli::try_parse_from(["vllm-rs", "serve", "moonshotai/Kimi-K3"]).unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    expect![[r#"
        [
            "--reasoning-parser",
            "kimi_k3",
        ]
    "#]]
    .assert_debug_eq(
        &args
            .to_managed_engine_config(5555, &topology(&args), None, None, &model_registry())
            .python_args,
    );
}

#[test]
fn serve_args_forward_explicit_reasoning_parser_to_managed_engine() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Unknown/Model",
        "--reasoning-parser",
        "deepseek_r1",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };

    let config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    expect![[r#"
        [
            "--reasoning-parser",
            "deepseek_r1",
        ]
    "#]]
    .assert_debug_eq(&config.python_args);
}

#[test]
fn serve_args_do_not_forward_disabled_reasoning_parser_to_managed_engine() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--reasoning-parser",
        "none",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };

    let config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    assert!(config.python_args.is_empty());
}

#[test]
fn serve_args_forward_reasoning_parser_even_with_passthrough_reasoning_parser() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--",
        "--reasoning-parser",
        "deepseek_r1",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };

    let config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    expect![[r#"
        [
            "--reasoning-parser",
            "deepseek_r1",
            "--reasoning-parser",
            "qwen3",
        ]
    "#]]
    .assert_debug_eq(&config.python_args);
}

#[test]
fn serve_args_auto_forward_python_multi_char_alias_without_separator() {
    let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B", "-tp", "2"]).unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    expect![[r#"
        [
            "--tensor-parallel-size",
            "2",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);
}

#[test]
fn serve_args_accept_explicit_deepseek_v32_renderer() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--tokenizer-mode",
        "deepseek_v32",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert_eq!(
        args.runtime.server.renderer,
        RendererSelection::Explicit("deepseek_v32".to_string())
    );
}

/// `--default-mm-loras` reaches the frontend config on both startup paths,
/// and `vllm-rs serve` forwards it to the managed engine, which checks the
/// adapters against the model.
#[test]
fn default_mm_loras_reach_config_and_managed_engine() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-VL-2B-Instruct",
        "--default-mm-loras",
        r#"{"audio": "org/speech-lora"}"#,
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = frontend_config(&args, "tcp://127.0.0.1:62100".to_string(), &topology(&args));
    assert_eq!(
        config.engine_core.default_mm_loras.get(&MmModality::Audio).map(String::as_str),
        Some("org/speech-lora")
    );
    let engine =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    let forwarded = engine.python_args.iter().position(|arg| arg == "--default-mm-loras");
    assert_eq!(
        forwarded.map(|index| engine.python_args[index + 1].as_str()),
        Some(r#"{"audio":"org/speech-lora"}"#)
    );

    let args_json = serde_json::json!({
        "model_tag": "Qwen/Qwen3-VL-2B-Instruct",
        "default_mm_loras": {"image": "org/vision-lora"},
    });
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        &args_json.to_string(),
    ])
    .unwrap();
    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let config = args.into_config().unwrap();
    assert_eq!(
        config.engine_core.default_mm_loras.get(&MmModality::Image).map(String::as_str),
        Some("org/vision-lora")
    );
}

#[test]
fn serve_passes_enable_request_id_headers_into_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--enable-request-id-headers",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = args.to_server_config();
    assert!(config.api_server_options.enable_request_id_headers);
}

#[test]
fn serve_passes_enable_prompt_tokens_details_into_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--enable-prompt-tokens-details",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = args.to_server_config();
    assert!(config.api_server_options.enable_prompt_tokens_details);
}

#[test]
fn serve_passes_return_tokens_as_token_ids_into_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--return-tokens-as-token-ids",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = args.to_server_config();
    assert!(config.api_server_options.default_return_tokens_as_token_ids);
}

#[test]
fn serve_passes_enable_force_include_usage_into_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--enable-force-include-usage",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = args.to_server_config();
    assert!(config.api_server_options.force_include_usage);
}

#[test]
fn serve_rejects_log_outputs_without_log_requests() {
    let config = |flags: &[&str]| {
        let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].iter().chain(flags))
            .unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args");
        };
        frontend_config(&args, "tcp://127.0.0.1:62100".to_string(), &topology(&args))
    };

    let error = config(&["--enable-log-outputs"]).validate().unwrap_err();
    assert!(format!("{error:#}").contains("--enable-log-outputs requires --enable-log-requests"));
    config(&["--enable-log-outputs", "--enable-log-requests"]).validate().unwrap();
}

/// The Rust frontend logs no request bodies, so a body log level other than
/// Python's default DEBUG fails startup where Python would log them: under
/// `--enable-log-requests`.
#[test]
fn request_body_log_level_other_than_debug_fails_under_enable_log_requests() {
    let config = |flags: &[&str]| {
        let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].iter().chain(flags))
            .unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args");
        };
        frontend_config(&args, "tcp://127.0.0.1:62100".to_string(), &topology(&args))
    };
    let level = |level| ["--enable-log-requests", "--request-body-log-level", level];

    config(&level("debug")).validate().unwrap();
    config(&["--request-body-log-level", "INFO"]).validate().unwrap();
    let error = config(&level("INFO")).validate().unwrap_err();
    expect!["VLLM_REQUEST_BODY_LOG_LEVEL=INFO is not implemented in Rust frontend, which does not log request bodies; only DEBUG is supported with --enable-log-requests"]
        .assert_eq(&format!("{error:#}"));
    // Like Python, which only warns, a name that is no logging level logs no
    // bodies, so it is accepted, with or without request logging.
    config(&level("OFF")).validate().unwrap();
    config(&["--request-body-log-level", "OFF"]).validate().unwrap();

    // Python passes the upper-cased name in `--args-json`.
    let args =
        read_args_json(r#"{"model_tag":"Qwen/Qwen3-0.6B","request_body_log_level":"WARNING"}"#)
            .unwrap();
    assert_eq!(
        args.server.api_server_options().request_body_log_level,
        Some(LogLevel::Warning)
    );
}

#[test]
fn serve_resolves_output_logging_from_log_flags() {
    let log_outputs = |flags: &[&str]| {
        let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].iter().chain(flags))
            .unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args");
        };
        args.to_server_config().api_server_options.log_outputs.outputs
    };

    assert_eq!(
        log_outputs(&["--enable-log-requests"]),
        OutputLogging::Disabled
    );
    assert_eq!(
        log_outputs(&["--enable-log-outputs"]),
        OutputLogging::CompleteAndDeltas
    );
    assert_eq!(
        log_outputs(&["--enable-log-outputs", "--enable-log-deltas", "false"]),
        OutputLogging::Complete
    );
}

#[test]
fn frontend_args_json_passes_output_logging_into_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","enable_log_requests":true,"enable_log_outputs":true,"enable_log_deltas":false,"max_log_len":5}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let config = args.into_config().unwrap();
    assert_eq!(
        config.server.api_server_options.log_outputs,
        OutputLogConfig {
            outputs: OutputLogging::Complete,
            max_log_len: Some(5),
        }
    );
}

#[test]
fn fingerprint_flags_select_system_fingerprint_mode() {
    let serve = |flags: &[&str]| {
        let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].iter().chain(flags))
            .unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args");
        };
        args.to_server_config().fingerprint_mode
    };
    let frontend = |args_json: &str| {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--listen-fd",
            "3",
            "--input-listener-fd",
            "999999",
            "--output-listener-fd",
            "999998",
            "--args-json",
            args_json,
        ])
        .unwrap();
        let Command::Frontend(args) = cli.command else {
            panic!("expected frontend args");
        };
        args.into_config().unwrap().server.fingerprint_mode
    };

    assert_eq!(serve(&[]), FingerprintMode::Full);
    assert_eq!(
        serve(&["--fingerprint-mode", "hash"]),
        FingerprintMode::Hash
    );
    assert_eq!(
        serve(&["--fingerprint-mode", "none"]),
        FingerprintMode::None
    );
    assert_eq!(
        serve(&[
            "--fingerprint-mode",
            "custom",
            "--fingerprint-value",
            "fp-1"
        ]),
        FingerprintMode::Custom("fp-1".to_string())
    );
    // Like Python, `custom` without a value reports no fingerprint.
    assert_eq!(
        serve(&["--fingerprint-mode", "custom"]),
        FingerprintMode::None
    );
    // Python ignores the value in other modes.
    assert_eq!(
        serve(&["--fingerprint-value", "fp-1"]),
        FingerprintMode::Full
    );
    assert_eq!(
        frontend(
            r#"{"model_tag":"Qwen/Qwen3-0.6B","fingerprint_mode":"custom","fingerprint_value":"fp-1"}"#
        ),
        FingerprintMode::Custom("fp-1".to_string())
    );
}

#[test]
fn frontend_args_json_passes_access_log_flags_into_config() {
    let config_for = |args_json: &str| {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--listen-fd",
            "3",
            "--input-listener-fd",
            "999999",
            "--output-listener-fd",
            "999998",
            "--args-json",
            args_json,
        ])
        .unwrap();
        let Command::Frontend(args) = cli.command else {
            panic!("expected frontend args");
        };
        args.into_config().unwrap().server.access_log
    };

    expect![[r#"
        AccessLogConfig {
            enabled: true,
            excluded_paths: [],
        }
    "#]]
    .assert_debug_eq(&config_for(r#"{"model_tag":"Qwen/Qwen3-0.6B"}"#));
    // Like Python, the endpoint list is split on commas and trimmed.
    expect![[r#"
        AccessLogConfig {
            enabled: false,
            excluded_paths: [
                "/health",
                "/metrics",
            ],
        }
    "#]]
    .assert_debug_eq(&config_for(
        r#"{"model_tag":"Qwen/Qwen3-0.6B","disable_uvicorn_access_log":true,"disable_access_log_for_endpoints":"/health, /metrics,"}"#,
    ));
}

#[test]
fn serve_disable_access_log_accepts_python_flag_name() {
    let enabled_for = |flag: &str| {
        let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B", flag]).unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args");
        };
        let config = args.to_server_config();
        config.access_log.enabled
    };

    assert!(!enabled_for("--disable-access-log"));
    assert!(!enabled_for("--disable-uvicorn-access-log"));
    assert!(enabled_for("--disable-access-log=false"));
}

#[test]
fn serve_passes_tls_into_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--ssl-certfile",
        "/tmp/cert.pem",
        "--ssl-keyfile",
        "/tmp/key.pem",
        "--ssl-ca-certs",
        "/tmp/ca.pem",
        "--ssl-cert-reqs",
        "2",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = args.to_server_config();
    let tls = config.tls.expect("tls configured");
    assert_eq!(tls.cert_file.as_deref(), Some("/tmp/cert.pem"));
    assert_eq!(tls.key_file.as_deref(), Some("/tmp/key.pem"));
    assert_eq!(tls.ca_certs.as_deref(), Some("/tmp/ca.pem"));
    assert_eq!(tls.cert_reqs, 2);
    assert!(!tls.enable_ssl_refresh);
}

#[test]
fn serve_without_ssl_flags_has_no_tls() {
    let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"]).unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = args.to_server_config();
    assert!(config.tls.is_none());
}

#[test]
fn serve_ssl_keyfile_without_certfile_fails_validation() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--ssl-keyfile",
        "/tmp/key.pem",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = frontend_config(&args, "tcp://127.0.0.1:62100".to_string(), &topology(&args));
    // TLS is requested (a key was given) but there is no certificate, so
    // validation fails loud rather than silently serving plaintext.
    assert_eq!(
        config.server.tls.as_ref().expect("tls requested").cert_file,
        None
    );
    let err = config.validate().unwrap_err().to_string();
    assert!(err.contains("--ssl-certfile is required"), "{err}");
}

#[test]
fn serve_mtls_without_ca_certs_fails_validation() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--ssl-certfile",
        "/tmp/cert.pem",
        "--ssl-cert-reqs",
        "2",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = frontend_config(&args, "tcp://127.0.0.1:62100".to_string(), &topology(&args));
    // Client-cert verification without a CA bundle has nothing to verify
    // against, so it fails loud at startup.
    let err = config.validate().unwrap_err().to_string();
    assert!(err.contains("--ssl-ca-certs is required"), "{err}");
}

#[test]
fn frontend_args_json_passes_tls_into_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","ssl_certfile":"/tmp/cert.pem","ssl_keyfile":"/tmp/key.pem","enable_ssl_refresh":true}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let config = args.into_config().unwrap();
    let tls = config.server.tls.expect("tls configured");
    assert_eq!(tls.cert_file.as_deref(), Some("/tmp/cert.pem"));
    assert_eq!(tls.key_file.as_deref(), Some("/tmp/key.pem"));
    assert!(tls.enable_ssl_refresh);
}

#[test]
fn frontend_args_json_rejects_out_of_range_cert_reqs() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","ssl_certfile":"/tmp/cert.pem","ssl_cert_reqs":5}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    // The JSON path bypasses clap's range check, so validate() is the only guard.
    let config = args.into_config().unwrap();
    let err = config.validate().unwrap_err().to_string();
    assert!(err.contains("--ssl-cert-reqs"), "{err}");
}

#[test]
fn frontend_args_json_passes_enable_request_id_headers_into_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","enable_request_id_headers":true}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let config = args.into_config().unwrap();
    assert!(config.server.api_server_options.enable_request_id_headers);
}

#[test]
fn serve_args_parse_lora_modules_in_both_forms() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--enable-lora",
        "--lora-modules",
        "alice=charent/self_cognition_Alice",
        r#"{"name": "bob", "path": "/adapters/bob", "base_model_name": "base"}"#,
        "--lora-modules",
        "carol=org/carol",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    // Frontend-only flag: the managed Python engine must not see it.
    assert_eq!(args.managed_engine.python_args, vec!["--enable-lora"]);
    let config = args.to_engine_core_config("tcp://127.0.0.1:62100".to_string(), &topology(&args));
    expect![[r#"
        [
            LoraModulePath {
                name: "alice",
                path: "charent/self_cognition_Alice",
                base_model_name: None,
                is_3d_lora_weight: false,
            },
            LoraModulePath {
                name: "bob",
                path: "/adapters/bob",
                base_model_name: Some(
                    "base",
                ),
                is_3d_lora_weight: false,
            },
            LoraModulePath {
                name: "carol",
                path: "org/carol",
                base_model_name: None,
                is_3d_lora_weight: false,
            },
        ]
    "#]]
    .assert_debug_eq(&config.lora_modules);
}

#[test]
fn serve_args_reject_malformed_lora_module() {
    let error = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--lora-modules",
        "alice",
    ])
    .unwrap_err();

    expect![[r#"
        error: invalid value 'alice' for '--lora-modules <MODULE>...': expected `name=path`, got `alice`

        For more information, try '--help'.
    "#]].assert_eq(&error.to_string());
}

#[test]
fn frontend_args_json_passes_lora_modules_into_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","lora_modules":[{"name":"alice","path":"org/alice","base_model_name":null,"is_3d_lora_weight":true}]}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let config = args.into_config().unwrap();
    assert_eq!(
        config.engine_core.lora_modules,
        vec![LoraModulePath {
            name: "alice".to_string(),
            path: "org/alice".to_string(),
            base_model_name: None,
            is_3d_lora_weight: true,
        }]
    );
}

#[test]
fn frontend_args_json_passes_reasoning_effort_map_into_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","reasoning_effort_map":{"medium":"low","xhigh":"max"}}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert_eq!(
        args.into_config().unwrap().server.reasoning_effort_map,
        [
            (ReasoningEffort::Medium, "low".to_string()),
            (ReasoningEffort::XHigh, "max".to_string()),
        ]
        .into()
    );
}

#[test]
fn serve_rejects_unknown_reasoning_effort_map_key() {
    let error = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--reasoning-effort-map",
        r#"{"meduim":"low"}"#,
    ])
    .unwrap_err();
    assert!(error.to_string().contains("unknown variant `meduim`"));
}

/// `--anthropic-disabled-thinking-effort` becomes the `none` entry of
/// `--reasoning-effort-map` on `serve`, `render` and `--args-json`, unless it
/// is `auto` or the map has its own `none` entry.
#[test]
fn disabled_thinking_effort_lowers_into_the_none_entry() {
    let mut actual = String::new();
    for (effort, map) in [
        (None, None),
        (Some("auto"), None),
        (Some("low"), None),
        (Some("not-an-effort"), None),
        (Some("low"), Some(r#"{"none":"none"}"#)),
    ] {
        let flags = (effort.into_iter())
            .flat_map(|effort| ["--anthropic-disabled-thinking-effort", effort])
            .chain(map.into_iter().flat_map(|map| ["--reasoning-effort-map", map]));
        let parse = |subcommand| {
            let args = ["vllm-rs", subcommand, "Qwen/Qwen3-0.6B"].into_iter();
            Cli::try_parse_from(args.chain(flags.clone())).unwrap().command
        };
        let Command::Serve(serve) = parse("serve") else {
            panic!("expected serve args");
        };
        let Command::Render(render) = parse("render") else {
            panic!("expected render args");
        };
        let mut args_json = serde_json::json!({"model_tag": "Qwen/Qwen3-0.6B"});
        if let Some(effort) = effort {
            args_json["anthropic_disabled_thinking_effort"] = effort.into();
        }
        if let Some(map) = map {
            args_json["reasoning_effort_map"] = serde_json::from_str(map).unwrap();
        }
        let args_json = args_json.to_string();
        let frontend = Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--dry-run",
            "--args-json",
            &args_json,
        ])
        .unwrap()
        .frontend_config()
        .unwrap()
        .server
        .reasoning_effort_map;

        let lowered = serve.to_server_config().reasoning_effort_map;
        assert_eq!(render.into_config().reasoning_effort_map, lowered);
        assert_eq!(frontend, lowered);
        let (effort, map) = (effort.unwrap_or("-"), map.unwrap_or("-"));
        actual.push_str(&format!("{effort}, {map}: {lowered:?}\n"));
    }
    expect![[r#"
        -, -: {}
        auto, -: {}
        low, -: {None: "low"}
        not-an-effort, -: {None: "not-an-effort"}
        low, {"none":"none"}: {None: "none"}
    "#]]
    .assert_eq(&actual);
}

/// `auto` hands `none` to the renderer; it means nothing for another effort.
#[test]
fn reasoning_effort_map_accepts_auto_only_for_none() {
    let serve = |map| {
        Cli::try_parse_from([
            "vllm-rs",
            "serve",
            "Qwen/Qwen3-0.6B",
            "--reasoning-effort-map",
            map,
        ])
        .map_err(|error| error.to_string())
    };
    let args_json = |map| {
        read_args_json(&format!(
            r#"{{"model_tag":"Qwen/Qwen3-0.6B","reasoning_effort_map":{map}}}"#
        ))
    };
    serve(r#"{"none":"auto"}"#).unwrap();
    args_json(r#"{"none":"auto"}"#).unwrap();
    let expected = "`auto` is a value only for `none`, not for `low`";
    assert!(serve(r#"{"low":"auto"}"#).unwrap_err().contains(expected));
    assert!(args_json(r#"{"low":"auto"}"#).unwrap_err().contains(expected));
}

#[test]
fn serve_passes_api_keys_into_config() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--api-key",
        "secret-a",
        "--api-key",
        "secret-b",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = frontend_config(&args, "tcp://127.0.0.1:62100".to_string(), &topology(&args));
    assert_eq!(config.server.api_keys, vec!["secret-a", "secret-b"]);
    let debug = format!("{config:#?}");
    assert!(debug.contains("api_keys: [<redacted>; 2]"));
    assert!(!debug.contains("secret-a"));
    assert!(!debug.contains("secret-b"));
}

#[test]
fn frontend_args_json_accepts_api_key_string() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","api_key":"secret"}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let config = args.into_config().unwrap();
    assert_eq!(config.server.api_keys, vec!["secret"]);
}

#[test]
fn frontend_args_json_accepts_api_key_list() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","api_key":["secret-a","secret-b"]}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let config = args.into_config().unwrap();
    assert_eq!(config.server.api_keys, vec!["secret-a", "secret-b"]);
}

#[test]
fn serve_args_reject_unknown_renderer_value() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--tokenizer-mode",
        "definitely_missing",
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let error = frontend_config(&args, "tcp://127.0.0.1:0".into(), &topology(&args))
        .validate()
        .unwrap_err();

    expect!["unknown renderer `definitely_missing` (expected one of: auto, hf, deepseek_v32, deepseek_v4, deepseek_v41, ergo, glm5_next, harmony, hy_v4, inkling, kimi_k3, qwen4)"]
        .assert_eq(&format!("{error:#}"));
}

#[test]
fn serve_args_reject_unsupported_flag_arg() {
    let error = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--tool-server",
        "demo",
    ])
    .unwrap_err();

    expect![[r#"
        error: invalid value 'demo' for '--tool-server <TOOL_SERVER>': argument is not implemented in Rust frontend yet

        Remove this argument, or unset the environment variable bound to it, to continue.

        For more information, try '--help'.
    "#]].assert_eq(&error.to_string());
}

#[test]
fn serve_args_enable_per_request_metrics_requires_engine_stats() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--enable-per-request-metrics",
    ])
    .expect("per-request metrics flag is supported");
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = frontend_config(&args, "tcp://127.0.0.1:0".into(), &topology(&args));
    assert!(config.server.api_server_options.enable_per_request_metrics);
    config.validate().unwrap();

    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--enable-per-request-metrics",
        "--disable-log-stats",
    ])
    .expect("flags parse independently");
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let error = frontend_config(&args, "tcp://127.0.0.1:0".into(), &topology(&args))
        .validate()
        .unwrap_err();
    assert!(
        format!("{error:#}")
            .contains("--enable-per-request-metrics requires engine statistics logging")
    );
}

#[test]
fn serve_args_reject_custom_generation_config_source() {
    let error = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--generation-config",
        "/tmp/custom-config",
    ])
    .unwrap_err();

    expect![[r#"
        error: invalid value '/tmp/custom-config' for '--generation-config <GENERATION_CONFIG>': generation config source `/tmp/custom-config` is not implemented yet (expected one of: auto, vllm)

        For more information, try '--help'.
    "#]].assert_eq(&error.to_string());
}

#[test]
fn frontend_args_accept_json() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--coordinator-address",
        "tcp://127.0.0.1:7000",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","engine_count":2}"#,
    ])
    .unwrap();

    expect![[r#"
        Cli {
            command: Frontend(
                FrontendArgs {
                    dry_run: false,
                    listen_fd: Some(
                        3,
                    ),
                    grpc_listen_fd: None,
                    input_listener_fd: Some(
                        999999,
                    ),
                    output_listener_fd: Some(
                        999998,
                    ),
                    coordinator_address: Some(
                        "tcp://127.0.0.1:7000",
                    ),
                    engine_start_index: 0,
                    engine_count: 1,
                    data_parallel_size: None,
                    logging: LoggingArgs {
                        log_level: None,
                        logging_config: None,
                    },
                },
            ),
        }
    "#]]
    .assert_debug_eq(&cli);
}

#[test]
fn frontend_args_json_applies_defaults() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--engine-count",
        "4",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B"}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let runtime = args.read_args_json().unwrap();
    assert_eq!(runtime.server.model.id, "Qwen/Qwen3-0.6B");
    assert_eq!(runtime.server.generation_config, GenerationConfigMode::Auto);
    assert_eq!(runtime.engine_core.engine_ready_timeout_secs, None);
    assert_eq!(runtime.server.tool_call_parser, ParserSelection::None);
    assert_eq!(runtime.server.reasoning_parser, ParserSelection::None);
    assert_eq!(runtime.server.renderer, RendererSelection::Auto);
    assert_eq!(runtime.server.max_logprobs, None);
    assert_eq!(runtime.server.shutdown_timeout, 0);
    assert_eq!(
        args.into_config().unwrap().engine_core.transport_mode.data_parallel_size(),
        4
    );
}

#[test]
fn frontend_args_json_ignores_engine_owned_max_model_len() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","max_model_len":-1}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert_eq!(
        args.read_args_json().unwrap().server.model.id,
        "Qwen/Qwen3-0.6B"
    );
}

#[test]
fn serve_args_resolve_model_sources_and_forward_them_to_managed_engine() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "org/weights",
        "--revision",
        "release",
        "--tokenizer",
        "org/tokenizer",
        "--hf-config-path",
        "org/config",
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args")
    };

    let config = frontend_config(&args, "tcp://127.0.0.1:1234".to_string(), &topology(&args));
    expect![[r#"
        (
            Some(
                ModelSource {
                    id: "org/tokenizer",
                    revision: Some(
                        "release",
                    ),
                },
            ),
            Some(
                ModelSource {
                    id: "org/config",
                    revision: Some(
                        "release",
                    ),
                },
            ),
        )
    "#]]
    .assert_debug_eq(&(config.server.tokenizer, config.server.hf_config));
    expect![[r#"
        [
            "--revision",
            "release",
            "--tokenizer",
            "org/tokenizer",
            "--hf-config-path",
            "org/config",
        ]
    "#]]
    .assert_debug_eq(
        &args
            .to_managed_engine_config(1234, &topology(&args), None, None, &model_registry())
            .python_args,
    );
}

#[test]
fn frontend_args_json_resolve_tokenizer_revision_against_model() {
    let payload = r#"{"model_tag":"org/weights","revision":"release","tokenizer_revision":"tokenizer-fix","hf_config_path":"org/config"}"#;
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        payload,
    ])
    .unwrap();
    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };

    let config = args.into_config().unwrap();
    expect![[r#"
        (
            Some(
                ModelSource {
                    id: "org/weights",
                    revision: Some(
                        "tokenizer-fix",
                    ),
                },
            ),
            Some(
                ModelSource {
                    id: "org/config",
                    revision: Some(
                        "release",
                    ),
                },
            ),
        )
    "#]]
    .assert_debug_eq(&(config.server.tokenizer, config.server.hf_config));
}

#[test]
fn hf_token_reaches_model_files_and_managed_engine() {
    let serve = |hf_token: &[&str]| {
        let cli =
            Cli::try_parse_from(["vllm-rs", "serve", "org/model"].iter().chain(hf_token).copied())
                .unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args")
        };
        let config = frontend_config(&args, "tcp://127.0.0.1:1234".to_string(), &topology(&args));
        let python_args = args
            .to_managed_engine_config(1234, &topology(&args), None, None, &model_registry())
            .python_args;
        (config, python_args)
    };

    // A bare flag keeps `HF_TOKEN` and the stored login token; the engine gets the flag too.
    let (config, python_args) = serve(&["--hf-token"]);
    assert_eq!(config.server.hf_token, None);
    assert_eq!(python_args, ["--hf-token"]);

    let (config, python_args) = serve(&["--hf-token", "hf_secret"]);
    assert_eq!(
        config.server.hf_token,
        Some(HfToken("hf_secret".to_string()))
    );
    assert_eq!(python_args, ["--hf-token", "hf_secret"]);
    assert!(!format!("{config:?}").contains("hf_secret"));
    // `/server_info` serializes the config.
    assert!(!serde_json::to_string(&config.server).unwrap().contains("hf_secret"));

    let cli =
        Cli::try_parse_from(["vllm-rs", "render", "org/model", "--hf-token", "hf_secret"]).unwrap();
    let Command::Render(args) = cli.command else {
        panic!("expected render args");
    };
    assert_eq!(
        args.into_config().hf_token,
        Some(HfToken("hf_secret".to_string()))
    );

    let frontend = |hf_token: &str| {
        let payload = format!(r#"{{"model_tag":"org/model","hf_token":{hf_token}}}"#);
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--listen-fd",
            "3",
            "--input-listener-fd",
            "999999",
            "--output-listener-fd",
            "999998",
            "--args-json",
            &payload,
        ])
        .unwrap();
        let Command::Frontend(args) = cli.command else {
            panic!("expected frontend args");
        };
        args.into_config().map(|config| config.server.hf_token)
    };
    // Python sends `True` for a bare flag and the string otherwise.
    assert_eq!(frontend("true").unwrap(), None);
    assert_eq!(
        frontend(r#""hf_secret""#).unwrap(),
        Some(HfToken("hf_secret".to_string()))
    );
    frontend("false").unwrap_err();
}

#[test]
fn hf_overrides_preserve_merge_patch_in_cli_and_python_bootstrap() {
    let patch = r#"{"text_config":{"rope_parameters":{"factor":4}},"sliding_window":null}"#;
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--hf-overrides",
        patch,
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args")
    };
    let expected: serde_json::Value = serde_json::from_str(patch).unwrap();
    assert_eq!(
        serde_json::to_value(&args.runtime.server.hf_overrides).unwrap(),
        expected
    );
    let engine =
        args.to_managed_engine_config(1234, &topology(&args), None, None, &model_registry());
    let index = engine.python_args.iter().position(|arg| arg == "--hf-overrides").unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&engine.python_args[index + 1]).unwrap(),
        expected
    );
    assert!(!engine.python_args.iter().any(|arg| arg == "--hf-config-path"));
    let config = args.to_server_config();
    assert_eq!(serde_json::to_value(config.hf_overrides).unwrap(), expected);

    let payload = serde_json::json!({"model_tag":"Qwen/Qwen3-0.6B", "hf_overrides":expected});
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        &payload.to_string(),
    ])
    .unwrap();
    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args")
    };
    assert_eq!(
        serde_json::to_value(args.into_config().unwrap().server.hf_overrides).unwrap(),
        expected
    );
}

#[test]
fn hf_overrides_reject_non_object_inputs() {
    for patch in ["null", "[]", "1", r#""callable""#] {
        let error = Cli::try_parse_from([
            "vllm-rs",
            "serve",
            "Qwen/Qwen3-0.6B",
            "--hf-overrides",
            patch,
        ])
        .unwrap_err();
        assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
    }
}

#[test]
fn override_generation_config_reaches_frontend_and_engine() {
    let overrides = r#"{"temperature":0.5,"max_new_tokens":100,"top_k":null}"#;
    let expected: serde_json::Value = serde_json::from_str(overrides).unwrap();
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--override-generation-config",
        overrides,
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args")
    };
    // The managed Python engine reads it too, so it is forwarded unchanged.
    let engine =
        args.to_managed_engine_config(1234, &topology(&args), None, None, &model_registry());
    let index = engine
        .python_args
        .iter()
        .position(|arg| arg == "--override-generation-config")
        .unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&engine.python_args[index + 1]).unwrap(),
        expected
    );
    let config = args.to_server_config();
    assert_eq!(
        serde_json::Value::Object(config.override_generation_config),
        expected
    );

    let payload = serde_json::json!({
        "model_tag": "Qwen/Qwen3-0.6B",
        "override_generation_config": expected,
    });
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        &payload.to_string(),
    ])
    .unwrap();
    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args")
    };
    assert_eq!(
        serde_json::Value::Object(args.into_config().unwrap().server.override_generation_config),
        expected
    );
}

#[test]
fn frontend_args_json_accepts_supported_non_default_fields() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","generation_config":"vllm","revision":"release","engine_ready_timeout_secs":42,"tool_call_parser":"hermes","reasoning_parser":"qwen3_thinking","tokenizer_mode":"deepseek_v32","language_model_only":true,"max_logprobs":-1,"shutdown_timeout":3}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let runtime = args.read_args_json().unwrap();
    assert_eq!(runtime.engine_core.engine_ready_timeout_secs, Some(42));
    assert_eq!(runtime.server.model.revision.as_deref(), Some("release"));
    assert_eq!(runtime.server.generation_config, GenerationConfigMode::Vllm);
    assert_eq!(
        runtime.server.tool_call_parser,
        ParserSelection::Explicit("hermes".to_string())
    );
    assert_eq!(
        runtime.server.reasoning_parser,
        ParserSelection::Explicit("qwen3_thinking".to_string())
    );
    assert_eq!(
        runtime.server.renderer,
        RendererSelection::Explicit("deepseek_v32".to_string())
    );
    assert!(runtime.server.language_model_only);
    assert_eq!(runtime.server.max_logprobs, Some(-1));
    assert_eq!(runtime.server.shutdown_timeout, 3);
}

#[test]
fn serve_args_forward_auto_max_model_len_to_managed_engine() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--max-model-len",
        "auto",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert_eq!(args.managed_engine.max_model_len.as_deref(), Some("auto"));

    let config =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    expect![[r#"
        [
            "--max-model-len",
            "auto",
            "--reasoning-parser",
            "qwen3",
        ]
    "#]]
    .assert_debug_eq(&config.python_args);
}

#[test]
fn serve_args_accept_none_reasoning_parser() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--reasoning-parser",
        "none",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert_eq!(args.runtime.server.reasoning_parser, ParserSelection::None);
    assert_eq!(args.runtime.server.tool_call_parser, ParserSelection::Auto);
}

#[test]
fn frontend_args_json_ignores_unknown_fields() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","uds":"/tmp/vllm.sock","nested_unknown":{"x":1}}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert_eq!(
        args.read_args_json().unwrap().server.model.id,
        "Qwen/Qwen3-0.6B"
    );
}

#[test]
fn frontend_args_json_sets_prompt_tokens_details_flag() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","api_server_count":2,"enable_prompt_tokens_details":true}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let runtime = args.read_args_json().unwrap();
    assert_eq!(runtime.server.model.id, "Qwen/Qwen3-0.6B");
    assert!(runtime.server.enable_prompt_tokens_details);
}

#[test]
fn frontend_args_json_sets_force_include_usage_flag() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","enable_force_include_usage":true}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert!(args.read_args_json().unwrap().server.enable_force_include_usage);
}

#[test]
fn serve_args_parse_cors_flags() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--allowed-origins",
        r#"["http://a.com","http://b.com"]"#,
        "--allowed-methods",
        r#"["GET","POST"]"#,
        "--allow-credentials",
    ])
    .unwrap();

    let Command::Serve(serve) = cli.command else {
        panic!("expected serve args");
    };
    assert_eq!(
        serve.runtime.server.allowed_origins.0,
        ["http://a.com", "http://b.com"]
    );
    assert_eq!(serve.runtime.server.allowed_methods.0, ["GET", "POST"]);
    assert!(serve.runtime.server.allow_credentials);
    // Unspecified lists keep the permissive default.
    assert_eq!(serve.runtime.server.allowed_headers.0, ["*"]);
}

#[test]
fn serve_args_cors_defaults_restrict_origins() {
    let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"]).unwrap();

    let Command::Serve(serve) = cli.command else {
        panic!("expected serve args");
    };
    assert!(serve.runtime.server.allowed_origins.0.is_empty());
    assert_eq!(serve.runtime.server.allowed_methods.0, ["*"]);
    assert_eq!(serve.runtime.server.allowed_headers.0, ["*"]);
    assert!(!serve.runtime.server.allow_credentials);
}

#[test]
fn frontend_args_json_parses_cors_fields() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","allowed_origins":["http://a.com"],"allow_credentials":true}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let runtime = args.read_args_json().unwrap();
    assert_eq!(runtime.server.allowed_origins.0, ["http://a.com"]);
    assert!(runtime.server.allow_credentials);
    // Unspecified lists fall back to the permissive default via serde.
    assert_eq!(runtime.server.allowed_methods.0, ["*"]);
}

#[test]
fn frontend_args_json_rejects_unsupported_fields() {
    let error = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","tool_server":"demo"}"#,
    ])
    .unwrap()
    .read_args_json()
    .unwrap_err();
    assert_matches!(error, ArgsJsonError::Rejected(_), "{error:?}");

    expect!["--tool-server: argument is not implemented in Rust frontend yet"]
        .assert_eq(&error.to_string());

    // With several failing fields in different flattened groups of
    // `ServerArgs`, the error names the first key with its own error, though
    // serde fails on `ModelArgs`' `hf_token` first.
    expect!["--allowed-media-domains: invalid type: integer `3`, expected a sequence"].assert_eq(
        &read_args_json(
            r#"{"allowed_media_domains":3,"hf_token":false,"model_tag":"Qwen/Qwen3-0.6B"}"#,
        )
        .unwrap_err(),
    );
}

#[test]
fn frontend_args_json_marks_prompt_token_ids_unsupported() {
    expect!["--enable-prompt-token-ids: argument is not implemented in Rust frontend yet"]
        .assert_eq(
            &read_args_json(r#"{"model_tag":"Qwen/Qwen3-0.6B","enable_prompt_token_ids":true}"#)
                .unwrap_err(),
        );
}

/// Python args that have no meaningful Rust equivalent are accepted on both the
/// `vllm-rs serve` and the `--args-json` paths.
#[test]
fn noop_args_are_accepted() {
    Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--disable-fastapi-docs",
        "--enable-offline-docs",
        "--aggregate-engine-logging",
        "--uvicorn-log-level",
        "debug",
    ])
    .expect("no-op flags are accepted");

    Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","disable_fastapi_docs":true,"enable_offline_docs":true,"aggregate_engine_logging":true,"uvicorn_log_level":"debug"}"#,
    ])
    .expect("no-op fields are accepted");
}

/// `--custom-histogram-buckets` reaches the frontend config on both the
/// `vllm-rs serve` and the `--args-json` paths, and invalid bounds fail startup.
#[test]
fn custom_histogram_buckets_reach_frontend_config() {
    let buckets = r#"{"time_to_first_token":[0.5,1.0]}"#;
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--custom-histogram-buckets",
        buckets,
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let serve_config =
        args.to_engine_core_config("tcp://127.0.0.1:62100".to_string(), &topology(&args));

    let args_json =
        format!(r#"{{"model_tag":"Qwen/Qwen3-0.6B","custom_histogram_buckets":{buckets}}}"#);
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        &args_json,
    ])
    .unwrap();
    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let frontend_config = args.into_config().unwrap();

    assert_eq!(
        serve_config.custom_histogram_buckets,
        frontend_config.engine_core.custom_histogram_buckets
    );
    expect![[r#"
        CustomHistogramBuckets(
            {
                TimeToFirstToken: [
                    0.5,
                    1.0,
                ],
            },
        )
    "#]]
    .assert_debug_eq(&serve_config.custom_histogram_buckets);

    let error = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--custom-histogram-buckets",
        r#"{"time_to_first_token":[1.0,0.5]}"#,
    ])
    .unwrap_err();
    assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
}

/// Frontend-read Python args that Rust recognizes but does not support yet must
/// fail startup on both the `vllm-rs serve` and the `--args-json` paths.
#[test]
fn unsupported_args_fail_startup() {
    let cases = [
        (
            "--enable-tower-connector-lora",
            "true",
            "enable_tower_connector_lora",
        ),
        ("--enable-elastic-ep", "true", "enable_elastic_ep"),
        (
            "--enable-tokenizer-info-endpoint",
            "true",
            "enable_tokenizer_info_endpoint",
        ),
    ];
    for (flag, value, key) in cases {
        let error = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B", flag, value])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("argument is not implemented in Rust frontend yet"),
            "{flag}: {error}"
        );

        let args_json =
            serde_json::json!({ "model_tag": "Qwen/Qwen3-0.6B", key: value }).to_string();
        let error = Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--listen-fd",
            "3",
            "--input-listener-fd",
            "999999",
            "--output-listener-fd",
            "999998",
            "--args-json",
            &args_json,
        ])
        .unwrap()
        .read_args_json()
        .unwrap_err()
        .to_string();
        // Named as the flag the user passed to `vllm serve`.
        assert!(
            error.starts_with(&format!("{flag}: argument is not implemented")),
            "{key}: {error}"
        );
    }
}

/// Python settings that an environment variable sets, and that Rust does not
/// support yet, fail startup on both the `vllm-rs serve` path, where the
/// variable binds a flag, and the `--args-json` path, where Python passes the
/// value it resolves from the variable.
#[test]
fn unsupported_env_settings_fail_startup() {
    let serve = |value: &str| {
        Cli::try_parse_from([
            "vllm-rs",
            "serve",
            "Qwen/Qwen3-0.6B",
            "--max-tokenize-tokens",
            value,
        ])
        .map(drop)
        .map_err(|error| error.to_string())
    };
    // Like any `Unsupported` argument, every value is refused.
    for value in ["0", "4096"] {
        let error = serve(value).unwrap_err();
        assert!(error.contains("--max-tokenize-tokens"), "{value}: {error}");
    }
    // LoRA resolvers are Python plugins, refused whether or not
    // `VLLM_ALLOW_RUNTIME_LORA_UPDATING` would consult them.
    for flag in ["--lora-resolver-cache-dir", "--lora-resolver-hf-repo-list"] {
        let error = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B", flag, "x"])
            .unwrap_err()
            .to_string();
        assert!(error.contains(flag), "{flag}: {error}");
    }

    expect!["--max-tokenize-tokens / VLLM_MAX_TOKENIZE_TOKENS: argument is not implemented in Rust frontend yet"]
        .assert_eq(
            &read_args_json(r#"{"model_tag":"Qwen/Qwen3-0.6B","max_tokenize_tokens":4096}"#)
                .unwrap_err(),
        );
    expect!["VLLM_LORA_RESOLVER_CACHE_DIR: argument is not implemented in Rust frontend yet"]
        .assert_eq(
            &read_args_json(
                r#"{"model_tag":"Qwen/Qwen3-0.6B","lora_resolver_cache_dir":"/loras"}"#,
            )
            .unwrap_err(),
        );
}

/// Python switches that the Rust frontend implements only when off, such as
/// `VLLM_ENABLE_COHERE_API`, accept the off value and fail startup on, on
/// both paths.
#[test]
fn env_switches_accept_only_the_implemented_position() {
    let serve = |flag: &str, value: &str| {
        Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B", flag, value])
            .map(drop)
            .map_err(|error| error.to_string())
    };
    let json = |key: &str, value: bool| {
        read_args_json(
            &serde_json::json!({ "model_tag": "Qwen/Qwen3-0.6B", key: value }).to_string(),
        )
        .map(drop)
    };

    for (flag, key) in [
        ("--enable-cohere-api", "enable_cohere_api"),
        ("--enable-responses-api-store", "enable_responses_api_store"),
    ] {
        serve(flag, "0").unwrap();
        json(key, false).unwrap();
        // Python parses these as `bool(int(value))`.
        for value in ["1", "2", "true"] {
            serve(flag, value).unwrap_err();
        }
        // The error names the variable Python reads the switch from.
        let error = json(key, true).unwrap_err();
        let env = format!("VLLM_{}", key.to_uppercase());
        assert!(error.starts_with(&env), "{key}: {error}");
    }

    expect![[r#"
        error: invalid value '1' for '--enable-cohere-api <ENABLE_COHERE_API>': only off is implemented in Rust frontend, not on

        For more information, try '--help'.
    "#]].assert_eq(&serve("--enable-cohere-api", "1").unwrap_err());
    expect!["VLLM_ENABLE_COHERE_API: only off is implemented in Rust frontend, not on"]
        .assert_eq(&json("enable_cohere_api", true).unwrap_err());

    // Python parses `VLLM_USE_MODELSCOPE` as
    // `value.strip().lower() in ("1", "true")`, and `vllm-rs render` loads
    // model files too.
    for value in ["0", "false", "yes"] {
        serve("--use-modelscope", value).unwrap();
    }
    for value in ["1", " True "] {
        serve("--use-modelscope", value).unwrap_err();
    }
    Cli::try_parse_from([
        "vllm-rs",
        "render",
        "Qwen/Qwen3-0.6B",
        "--use-modelscope",
        "1",
    ])
    .unwrap_err();
    json("use_modelscope", false).unwrap();
    expect!["VLLM_USE_MODELSCOPE: only off is implemented in Rust frontend, not on"]
        .assert_eq(&json("use_modelscope", true).unwrap_err());
}

/// The Rust frontend always constrains tool calls, so turning off
/// `VLLM_ENFORCE_STRICT_TOOL_CALLING` fails startup on both paths.
#[test]
fn strict_tool_calling_cannot_be_turned_off() {
    let serve = |value: &str| {
        Cli::try_parse_from([
            "vllm-rs",
            "serve",
            "Qwen/Qwen3-0.6B",
            "--enforce-strict-tool-calling",
            value,
        ])
        .map(drop)
        .map_err(|error| error.to_string())
    };
    for value in ["1", "true", "TRUE"] {
        serve(value).unwrap();
    }
    for value in ["0", "false", "yes"] {
        let error = serve(value).unwrap_err();
        assert!(error.contains("only on is implemented"), "{value}: {error}");
    }
    // The render server builds tool grammars too.
    let render = |value: &str| {
        Cli::try_parse_from([
            "vllm-rs",
            "render",
            "Qwen/Qwen3-0.6B",
            "--enforce-strict-tool-calling",
            value,
        ])
        .map(drop)
    };
    render("1").unwrap();
    render("0").unwrap_err();

    let json = |value: bool| {
        read_args_json(
            &serde_json::json!({
                "model_tag": "Qwen/Qwen3-0.6B",
                "enforce_strict_tool_calling": value,
            })
            .to_string(),
        )
        .map(drop)
    };
    json(true).unwrap();
    expect!["VLLM_ENFORCE_STRICT_TOOL_CALLING: only on is implemented in Rust frontend, not off"]
        .assert_eq(&json(false).unwrap_err());
}

/// The Rust frontend fetches and decodes media with its own settings, so a
/// media setting fails startup on both paths unless the Rust frontend does
/// what its value asks for. The media cache only saves downloads, so any
/// directory is accepted and ignored.
#[test]
fn media_settings_fail_startup_unless_rust_matches_them() {
    let serve = |flags: &[&str]| {
        Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].iter().chain(flags))
            .map(drop)
            .map_err(|error| error.to_string())
    };
    for flags in [
        ["--media-fetch-max-retries", "1"],
        ["--media-fetch-max-retries", "0"],
        ["--media-url-allow-redirects", "1"],
        ["--video-loader-backend", "opencv"],
        ["--media-connector", "http"],
        ["--max-media-preprocessing-bytes", "0"],
        ["--max-media-preprocessing-bytes", "-1"],
        ["--media-cache", ""],
        ["--media-cache", "/tmp/media"],
    ] {
        serve(&flags).unwrap_or_else(|error| panic!("{flags:?}: {error}"));
    }
    for flags in [
        // Python's defaults are refused too when set explicitly: the Rust
        // frontend does not honor them.
        ["--media-url-allow-redirects", "0"],
        ["--max-image-pixels", "178956970"],
        ["--max-audio-decode-duration-s", "600"],
        ["--max-audio-decode-bytes", "0"],
        ["--video-loader-backend", "opencv_dynamic"],
        ["--media-connector", "custom"],
        ["--max-media-preprocessing-bytes", "715827880"],
    ] {
        let error = serve(&flags).unwrap_err();
        assert!(error.contains(flags[0]), "{flags:?}: {error}");
    }
    // Even with no media to fetch.
    serve(&["--media-connector", "custom", "--language-model-only"]).unwrap_err();

    let json = |fields: serde_json::Value| {
        let mut args = serde_json::json!({ "model_tag": "Qwen/Qwen3-0.6B" });
        args.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        read_args_json(&args.to_string()).map(drop)
    };
    json(serde_json::json!({
        "media_fetch_max_retries": 1,
        "media_url_allow_redirects": true,
        "video_loader_backend": "opencv",
        "media_connector": "http",
        "media_cache": "/tmp/media",
    }))
    .unwrap();

    expect!["VLLM_VIDEO_LOADER_BACKEND: unknown variant `identity`, expected `opencv`"]
        .assert_eq(&json(serde_json::json!({ "video_loader_backend": "identity" })).unwrap_err());
    expect!["VLLM_MAX_IMAGE_PIXELS: argument is not implemented in Rust frontend yet"]
        .assert_eq(&json(serde_json::json!({ "max_image_pixels": 1 })).unwrap_err());

    // The render server fetches media too, and reads the same variables.
    let render = |flags: &[&str]| {
        Cli::try_parse_from(["vllm-rs", "render", "Qwen/Qwen3-0.6B"].iter().chain(flags))
            .map(drop)
            .map_err(|error| error.to_string())
    };
    render(&["--media-connector", "http", "--media-cache", "/tmp/media"]).unwrap();
    for flags in [["--media-connector", "custom"], ["--max-image-pixels", "1"]] {
        let error = render(&flags).unwrap_err();
        assert!(error.contains(flags[0]), "{flags:?}: {error}");
    }
}

#[tokio::test]
async fn video_pruning_rate_fails_startup_without_a_video_processor() {
    let model = tempfile::tempdir().unwrap();
    std::fs::write(
        model.path().join("config.json"),
        r#"{"model_type":"qwen3","vocab_size":2}"#,
    )
    .unwrap();
    std::fs::write(
        model.path().join("tokenizer.json"),
        r#"{"model":{"type":"WordLevel","vocab":{"<unk>":0,"hello":1},"unk_token":"<unk>"}}"#,
    )
    .unwrap();
    std::fs::write(
        model.path().join("tokenizer_config.json"),
        r#"{"chat_template":"{{ messages[0]['content'] }}"}"#,
    )
    .unwrap();
    let model = model.path().to_str().unwrap();

    for (value, rejected) in [("0", false), ("0.5", true)] {
        let cli = Cli::try_parse_from(["vllm-rs", "serve", model, "--video-pruning-rate", value])
            .unwrap();
        let Command::Serve(args) = cli.command else {
            panic!("expected serve args")
        };
        let cli_config =
            frontend_config(&args, "tcp://127.0.0.1:5555".to_owned(), &topology(&args));
        let payload = serde_json::json!({
            "model_tag": model,
            "video_pruning_rate": value.parse::<f64>().unwrap()
        });
        let json_config = Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--dry-run",
            "--args-json",
            &payload.to_string(),
        ])
        .unwrap()
        .frontend_config()
        .unwrap();
        for config in [cli_config, json_config] {
            let result = config.into_server(model_registry()).dry_run().await;
            if rejected {
                let error = result.unwrap_err().to_report_string();
                assert!(
                    error.contains("--video-pruning-rate requires a supported video processor"),
                    "{error}"
                );
            } else {
                result.unwrap();
            }
        }
    }
}

#[test]
fn frontend_args_json_rejects_malformed_json() {
    let error = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B""#,
    ])
    .unwrap()
    .read_args_json()
    .unwrap_err();
    assert_matches!(error, ArgsJsonError::Malformed(_), "{error:?}");

    expect!["the Python launcher passed `--args-json` the Rust frontend cannot read, which is a vLLM bug: invalid JSON: EOF while parsing an object at line 1 column 30"]
    .assert_eq(&error.to_string());
}

/// A payload that breaks the Python/Rust contract is a vLLM bug, not a
/// configuration the user can change, and its error says so.
#[test]
fn args_json_tells_malformed_from_rejected() {
    let kind = |args_json: &str| match parse_runtime_args_json(args_json) {
        Ok(_) => "ok",
        Err(ArgsJsonError::Rejected(_)) => "rejected",
        Err(ArgsJsonError::Malformed(_)) => "malformed",
    };
    for (args_json, expected) in [
        (r#"{"model_tag":"Qwen/Qwen3-0.6B"}"#, "ok"),
        // A known argument with a value the frontend does not accept.
        (r#"{"model_tag":"m","tool_server":"demo"}"#, "rejected"),
        (r#"{"model_tag":"m","enable_cohere_api":true}"#, "rejected"),
        (
            r#"{"model_tag":"m","media_fetch_max_retries":5000000000}"#,
            "rejected",
        ),
        (
            r#"{"model_tag":"m","video_loader_backend":"identity"}"#,
            "rejected",
        ),
        (
            r#"{"model_tag":"m","http_max_request_body_size":-1}"#,
            "rejected",
        ),
        // Keys Python should never send this way still name the argument; the
        // launcher tests and the forced Rust frontend CI catch them.
        (r#"{"tool_call_parser":"hermes"}"#, "rejected"),
        (r#"{"model_tag":"m","max_logprobs":"5"}"#, "rejected"),
        (r#"{"model_tag":"m","enable_log_requests":1}"#, "rejected"),
        // Not a JSON object: the contract itself is broken.
        (r#"{"model_tag":"m""#, "malformed"),
        (r#"{"model_tag":"m"} {}"#, "malformed"),
        (r#"[]"#, "malformed"),
        (r#""m""#, "malformed"),
    ] {
        assert_eq!(kind(args_json), expected, "{args_json}");
    }

    expect![[r#"--max-logprobs: invalid type: string "5", expected i32"#]]
        .assert_eq(&read_args_json(r#"{"model_tag":"m","max_logprobs":"5"}"#).unwrap_err());
    expect!["the Python launcher passed `--args-json` the Rust frontend cannot read, which is a vLLM bug: expected a JSON object, got `[]`"]
    .assert_eq(&read_args_json("[]").unwrap_err());
}

/// `vllm-rs frontend` requires each inherited descriptor unless `--dry-run`,
/// which returns before it would adopt them.
#[test]
fn frontend_requires_descriptors_unless_dry_run() {
    let fds = [
        ("--listen-fd", "3"),
        ("--input-listener-fd", "4"),
        ("--output-listener-fd", "5"),
    ];
    for (missing, _) in fds {
        let mut argv = vec!["vllm-rs", "frontend", "--args-json", r#"{"model_tag":"m"}"#];
        for (flag, fd) in fds.into_iter().filter(|&(flag, _)| flag != missing) {
            argv.extend([flag, fd]);
        }
        let error = Cli::try_parse_from(&argv).unwrap_err();
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );
        assert!(error.to_string().contains(missing), "{error}");

        argv.push("--dry-run");
        Cli::try_parse_from(&argv).unwrap();
    }
}

/// An `--args-json` rejection names the argument and the part of its value
/// serde can name, up to an enum map key serde loses track of, and names an
/// argument bound to an environment variable by both when it is also a flag.
#[test]
fn args_json_rejection_names_argument_path() {
    let reject =
        |field: &str| read_args_json(&format!(r#"{{"model_tag":"m",{field}}}"#)).unwrap_err();
    expect!["--limit-mm-per-prompt: unknown variant `mm_embeds`, expected one of `image`, `audio`, `video`"].assert_eq(&reject(r#""limit_mm_per_prompt":{"mm_embeds":1}"#));
    expect!["--reasoning-effort-map: unknown variant `extreme`, expected one of `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`"].assert_eq(&reject(r#""reasoning_effort_map":{"extreme":"x"}"#));
    expect![
        "--default-mm-loras: unknown variant `smell`, expected one of `image`, `audio`, `video`"
    ]
    .assert_eq(&reject(r#""default_mm_loras":{"smell":"x"}"#));
    expect![[r#"--custom-histogram-buckets: invalid type: string "x", expected f64"#]].assert_eq(
        &reject(r#""custom_histogram_buckets":{"time_to_first_token":["x"]}"#),
    );
    expect![
        "--structured-outputs-config.backend: invalid type: integer `1`, expected string or map"
    ]
    .assert_eq(&reject(r#""structured_outputs_config":{"backend":1}"#));
    expect!["--max-tokenize-tokens / VLLM_MAX_TOKENIZE_TOKENS: argument is not implemented in Rust frontend yet"].assert_eq(&reject(r#""max_tokenize_tokens":4096"#));
    expect![[r#"
        --api-key / VLLM_API_KEY: OneOrMany could not deserialize any variant:
          One: invalid type: integer `1`, expected a string
          Many: invalid type: integer `1`, expected a sequence"#]]
    .assert_eq(&reject(r#""api_key":1"#));
}

#[test]
fn serve_args_reject_unsupported_modality_in_limit_mm_per_prompt() {
    let error = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--limit-mm-per-prompt",
        r#"{"unsupported_modality": 1}"#,
    ])
    .unwrap_err();

    expect![[r#"
        error: invalid value '{"unsupported_modality": 1}' for '--limit-mm-per-prompt <JSON>': invalid JSON object: unknown variant `unsupported_modality`, expected one of `image`, `audio`, `video` at line 1 column 23

        For more information, try '--help'.
    "#]].assert_eq(&error.to_string());
}

#[test]
fn serve_args_reject_flags_before_model() {
    let error = Cli::try_parse_from(["vllm-rs", "serve", "--python", "python3", "Qwen/Qwen3-0.6B"])
        .unwrap_err();

    expect![[r#"
            error: the model must appear immediately after the command

            Usage: vllm-rs serve <MODEL> [OPTIONS] [-- <PYTHON_ARGS>...]

            For more information, try '--help'.
        "#]]
    .assert_eq(&error.to_string());
}

#[test]
fn serve_args_accept_headless_mode() {
    let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B", "--headless"]).unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert!(args.headless);
}

fn parse_serve_flags(flags: &[&str]) -> Result<super::ServeArgs, clap::Error> {
    let cli = Cli::try_parse_from(
        ["vllm-rs", "serve", "Qwen/Qwen3-0.6B"].into_iter().chain(flags.iter().copied()),
    )?;
    let Command::Serve(args) = cli.command else {
        unreachable!()
    };
    Ok(args)
}

fn managed_mm_cache(
    args: &super::ServeArgs,
) -> (Option<vllm_mm_cache::MmCacheConfig>, Vec<String>) {
    args.check_mm_shm_cache_support().unwrap();
    let topology = topology(args);
    let shm = args.runtime.mm_processor_cache.config(&topology);
    let engine =
        args.to_managed_engine_config(5555, &topology, None, shm.as_ref(), &model_registry());
    (shm, engine.python_args)
}

/// Whether the engine is given any multi-modal cache argument, beyond the
/// launcher's own `--mm-processor-cache-gb 0`.
fn has_mm_cache_args(python_args: &[String]) -> bool {
    (python_args.iter())
        .any(|arg| arg.starts_with("--mm-processor-cache") || arg.starts_with("--mm-shm-cache"))
}

#[test]
fn serve_args_accept_mm_processor_cache_shm() {
    let args = parse_serve_flags(&[
        "--mm-processor-cache-type",
        "shm",
        "--mm-processor-cache-gb",
        "8",
        "--mm-shm-cache-max-object-size-mb",
        "64",
    ])
    .unwrap();

    assert_eq!(
        args.runtime.mm_processor_cache.mm_processor_cache_type,
        Some(MmProcessorCacheType::Shm)
    );
    assert_eq!(args.runtime.mm_processor_cache.mm_processor_cache_gb, 8.0);
    assert_eq!(
        args.runtime.mm_processor_cache.mm_shm_cache_max_object_size_mb,
        64
    );
    let (shm_config, python_args) = managed_mm_cache(&args);
    let shm_config = shm_config.unwrap();
    assert_eq!(shm_config.data_buffer_size, 8 << 30);
    assert_eq!(shm_config.max_object_size, 64 << 20);

    assert_eq!(
        python_args,
        [
            "--mm-processor-cache-type",
            "shm",
            "--mm-processor-cache-gb",
            "8",
            "--mm-shm-cache-max-object-size-mb",
            "64",
            "--mm-shm-cache-buffer-name",
            shm_config.shm_name.as_str(),
            "--reasoning-parser",
            "qwen3",
        ]
    );
}

#[test]
fn serve_args_mm_processor_cache_numeric_defaults_match_python() {
    let args = parse_serve_flags(&[]).unwrap();

    assert_eq!(
        args.runtime.mm_processor_cache.mm_processor_cache_type,
        None
    );
    assert_eq!(args.runtime.mm_processor_cache.mm_processor_cache_gb, 4.0);
    assert_eq!(
        args.runtime.mm_processor_cache.mm_shm_cache_max_object_size_mb,
        128
    );
    assert!(managed_mm_cache(&args).0.is_none());
}

#[test]
fn serve_args_mm_processor_cache_gb_zero_disables_cache() {
    for flags in [
        &["--mm-processor-cache-gb", "0"][..],
        &[
            "--mm-processor-cache-type",
            "shm",
            "--mm-processor-cache-gb",
            "0",
        ],
    ] {
        let args = parse_serve_flags(flags).unwrap();
        let (shm_config, python_args) = managed_mm_cache(&args);
        assert!(shm_config.is_none());
        assert!(!has_mm_cache_args(&python_args), "{python_args:?}");
    }
}

#[test]
fn serve_args_reject_negative_mm_processor_cache_gb() {
    let error = parse_serve_flags(&["--mm-processor-cache-gb", "-1"]).unwrap_err();

    assert!(error.to_string().contains("unexpected argument '-1'"));
}

#[test]
fn serve_args_reject_infinite_mm_shm_cache() {
    let args = parse_serve_flags(&[
        "--mm-processor-cache-type",
        "shm",
        "--mm-processor-cache-gb",
        "inf",
    ])
    .unwrap();

    let error = args.check_mm_shm_cache_support().unwrap_err();
    assert!(error.contains("must be non-negative and finite"), "{error}");
}

#[test]
fn serve_args_reject_mm_shm_options_without_shm_cache() {
    for (flag, value) in [
        ("--mm-processor-cache-gb", "8"),
        ("--mm-shm-cache-max-object-size-mb", "64"),
    ] {
        let args = parse_serve_flags(&[flag, value]).unwrap();
        let error = args.check_mm_shm_cache_support().unwrap_err();
        assert!(error.contains(flag), "{flag}: {error}");
        assert!(error.contains("--mm-processor-cache-type shm"), "{error}");
    }
}

#[test]
fn serve_args_reject_mm_processor_cache_type_lru() {
    let error = parse_serve_flags(&["--mm-processor-cache-type", "lru"]).unwrap_err();

    expect![[r#"
        error: invalid value 'lru' for '--mm-processor-cache-type <TYPE>': unsupported multi-modal processor cache type `lru`: only `shm` is implemented in the Rust frontend

        For more information, try '--help'.
    "#]]
    .assert_eq(&error.to_string());
}

#[test]
fn serve_args_mm_shm_cache_falls_back_when_frontend_serves_multiple_ranks() {
    let base = [
        "--mm-processor-cache-type",
        "shm",
        "--data-parallel-size",
        "4",
        "--data-parallel-rpc-port",
        "5555",
    ];
    for extra in [
        &[][..],
        &["--data-parallel-size-local", "1"],
        &[
            "--data-parallel-hybrid-lb",
            "--data-parallel-size-local",
            "2",
        ],
    ] {
        let args = parse_serve_flags(&[base.as_slice(), extra].concat()).unwrap();
        let (shm_config, python_args) = managed_mm_cache(&args);
        assert!(shm_config.is_none());
        assert!(!has_mm_cache_args(&python_args), "{python_args:?}");
    }
}

#[test]
fn serve_args_mm_shm_cache_accepts_external_data_parallel_lb() {
    let args = parse_serve_flags(&[
        "--mm-processor-cache-type",
        "shm",
        "--data-parallel-size",
        "2",
        "--data-parallel-external-lb",
        "--data-parallel-rank",
        "1",
        "--data-parallel-rpc-port",
        "5555",
    ])
    .unwrap();

    let (shm, python_args) = managed_mm_cache(&args);
    let shm_name = shm.unwrap().shm_name;
    assert!(
        python_args
            .windows(2)
            .any(|pair| pair == ["--mm-shm-cache-buffer-name", shm_name.as_str()]),
        "{python_args:?}"
    );
}

#[test]
fn serve_args_mm_shm_cache_rejects_headless_and_remote_generation() {
    for (flag, args) in [
        ("--headless", &["--headless"][..]),
        (
            "--remote-generation-url",
            &[
                "--remote-generation-url=http://worker:1",
                "--max-model-len=64",
            ],
        ),
    ] {
        let args = parse_serve_flags(&[&["--mm-processor-cache-type=shm"], args].concat()).unwrap();
        let error = args.check_mm_shm_cache_support().unwrap_err();
        assert!(error.contains(flag), "{error}");
    }
}

#[test]
fn serve_args_mm_shm_cache_rejects_remote_only_engines() {
    let args = parse_serve_flags(&[
        "--mm-processor-cache-type",
        "shm",
        "--data-parallel-size-local",
        "0",
    ])
    .unwrap();

    let error = args.check_mm_shm_cache_support().unwrap_err();
    assert!(error.contains("--data-parallel-size-local 0"), "{error}");
}

#[test]
fn frontend_args_json_accepts_zero_mm_processor_cache_gb() {
    Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "4",
        "--output-listener-fd",
        "5",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","mm_processor_cache_gb":0}"#,
    ])
    .unwrap()
    .frontend_config()
    .unwrap();
}

#[test]
fn frontend_args_json_rejects_mm_processor_cache_type() {
    let error = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "4",
        "--output-listener-fd",
        "5",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","mm_processor_cache_type":"shm"}"#,
    ])
    .unwrap()
    .frontend_config()
    .unwrap_err();

    expect!["`--mm-processor-cache-type` is only supported by managed `vllm-rs serve` mode; the Python-supervised frontend cannot create the shm object-storage buffer"]
    .assert_eq(&error.to_string());
}

#[test]
fn frontend_args_json_validates_mm_processor_cache_options() {
    for (cache_args, expected) in [
        (r#""mm_processor_cache_gb":-1"#, "must be non-negative"),
        (r#""mm_processor_cache_gb":8"#, "--mm-processor-cache-gb"),
        (
            r#""mm_shm_cache_max_object_size_mb":64"#,
            "--mm-shm-cache-max-object-size-mb",
        ),
        (
            r#""mm_processor_cache_gb":0,"mm_shm_cache_max_object_size_mb":64"#,
            "--mm-shm-cache-max-object-size-mb",
        ),
    ] {
        let args_json = format!(r#"{{"model_tag":"Qwen/Qwen3-0.6B",{cache_args}}}"#);
        let error = Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--listen-fd",
            "3",
            "--input-listener-fd",
            "4",
            "--output-listener-fd",
            "5",
            "--args-json",
            &args_json,
        ])
        .unwrap()
        .frontend_config()
        .unwrap_err();

        assert!(error.to_string().contains(expected), "{args_json}: {error}");
    }
}

#[test]
fn serve_args_keep_python_passthrough_flags_after_separator() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--python",
        "python3",
        "--",
        "--tensor-parallel-size",
        "2",
        "--dtype",
        "float16",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    expect![[r#"
        [
            "--tensor-parallel-size",
            "2",
            "--dtype",
            "float16",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);
}

#[test]
fn serve_args_keep_python_multi_char_alias_after_separator() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--python",
        "python3",
        "--",
        "-tp",
        "2",
        "--dtype",
        "float16",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    expect![[r#"
        [
            "-tp",
            "2",
            "--dtype",
            "float16",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);
}

#[test]
fn serve_args_keep_frontend_arg_after_separator() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--",
        "--uds",
        "/tmp/vllm.sock",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    expect![[r#"
        [
            "--uds",
            "/tmp/vllm.sock",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);
}

#[test]
fn serve_args_keep_python_multi_char_engine_aliases_after_separator() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--",
        "-dpr",
        "1",
        "-dpl",
        "2",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    expect![[r#"
        [
            "-dpr",
            "1",
            "-dpl",
            "2",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);
}

#[test]
fn serve_args_auto_forward_unknown_flags_without_separator() {
    let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B", "--foo", "bar"]).unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    expect![[r#"
        [
            "--foo",
            "bar",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);
}

#[test]
fn serve_args_auto_forward_negative_value_without_separator() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--num-gpu-blocks-override",
        "-1",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    expect![[r#"
        [
            "--num-gpu-blocks-override",
            "-1",
        ]
    "#]]
    .assert_debug_eq(&args.managed_engine.python_args);
}

#[test]
fn serve_args_accept_handshake_aliases() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--python",
        "python3",
        "--handshake-host",
        "10.99.48.128",
        "--handshake-port",
        "13345",
        "--data-parallel-size",
        "4",
    ])
    .unwrap();

    expect![[r#"
        Cli {
            command: Serve(
                ServeArgs {
                    headless: false,
                    listeners: ListenerArgs {
                        host: "127.0.0.1",
                        port: 8000,
                        uds: None,
                        grpc_port: None,
                    },
                    remote_generation_url: None,
                    logging: LoggingArgs {
                        log_level: None,
                        logging_config: None,
                    },
                    runtime: SharedRuntimeArgs {
                        server: ServerArgs {
                            model: ModelArgs {
                                id: "Qwen/Qwen3-0.6B",
                                revision: None,
                                tokenizer: None,
                                tokenizer_revision: None,
                                hf_config_path: None,
                                skip_tokenizer_init: false,
                                hf_token: None,
                                use_modelscope: None,
                            },
                            hf_overrides: HfOverrides(
                                {},
                            ),
                            generation_config: Auto,
                            override_generation_config: {},
                            tool_call_parser: Auto,
                            reasoning_parser: Auto,
                            tool_strict_level: None,
                            enforce_strict_tool_calling: None,
                            structured_outputs_config: None,
                            renderer: Auto,
                            language_model_only: false,
                            max_logprobs: None,
                            shutdown_timeout: 0,
                            http_timeout_keep_alive: None,
                            chat_template: None,
                            default_chat_template_kwargs: None,
                            reasoning_effort_map: None,
                            anthropic_disabled_thinking_effort: None,
                            trust_request_chat_template: false,
                            exclude_tools_when_tool_choice_none: false,
                            limit_mm_per_prompt: {},
                            mm_processor_kwargs: {},
                            video_pruning_rate: None,
                            video_pruning_method: None,
                            media: MediaArgs {
                                allowed_local_media_path: None,
                                allowed_media_domains: None,
                                renderer_num_workers: None,
                                media_cache: None,
                                media_fetch_max_retries: None,
                                media_url_allow_redirects: None,
                                max_media_preprocessing_bytes: None,
                                max_image_pixels: None,
                                max_audio_decode_duration_s: None,
                                max_audio_decode_bytes: None,
                                video_loader_backend: None,
                                media_connector: None,
                            },
                            chat_template_content_format: Auto,
                            return_tokens_as_token_ids: false,
                            enable_log_requests: false,
                            request_body_log_level: None,
                            enable_log_outputs: false,
                            enable_log_deltas: true,
                            max_log_len: None,
                            enable_prompt_tokens_details: false,
                            enable_per_request_metrics: false,
                            enable_force_include_usage: false,
                            enable_request_id_headers: false,
                            log_error_stack: None,
                            enable_scale_out: None,
                            tokens_only: false,
                            sse_keep_alive_interval: 0,
                            fingerprint_mode: Full,
                            fingerprint_value: None,
                            keep_alive_on_engine_death: false,
                            http_max_request_body_size: None,
                            skip_model_name_validation: false,
                            server_dev_mode: false,
                            enable_cohere_api: None,
                            enable_responses_api_store: None,
                            max_n_sequences: None,
                            max_completion_prompts: None,
                            decisions_read_strategy: None,
                            served_model_name: [],
                            allowed_origins: JsonStringList(
                                [],
                            ),
                            allowed_methods: JsonStringList(
                                [
                                    "*",
                                ],
                            ),
                            allowed_headers: JsonStringList(
                                [
                                    "*",
                                ],
                            ),
                            allow_credentials: false,
                            disable_access_log: false,
                            disable_access_log_for_endpoints: None,
                            ssl: SslArgs {
                                ssl_keyfile: None,
                                ssl_certfile: None,
                                ssl_ca_certs: None,
                                ssl_cert_reqs: 0,
                                ssl_ciphers: None,
                                enable_ssl_refresh: false,
                            },
                            root_path: None,
                        },
                        engine_core: EngineCoreArgs {
                            engine_ready_timeout_secs: None,
                            stream_interval: 1,
                            max_num_queued_reqs: None,
                            max_num_queued_tokens: None,
                            lora_modules: [],
                            default_mm_loras: {},
                            disable_log_stats: false,
                            custom_histogram_buckets: CustomHistogramBuckets(
                                {},
                            ),
                            log_stats_interval: None,
                            disable_request_id_randomization: false,
                            allow_runtime_lora_updating: false,
                            profiler_config: None,
                        },
                        mm_processor_cache: MmProcessorCacheArgs {
                            mm_processor_cache_type: None,
                            mm_processor_cache_gb: 4.0,
                            mm_shm_cache_max_object_size_mb: 128,
                        },
                        unsupported: UnsupportedArgs {
                            top_level: TopLevelUnsupportedArgs {
                                api_server_count: None,
                                config: None,
                                grpc: None,
                            },
                            engine: EngineUnsupportedArgs {
                                enable_prompt_embeds: None,
                                io_processor_plugin: None,
                                reasoning_parser_plugin: None,
                                enable_fault_tolerance: None,
                                enable_elastic_ep: None,
                                enable_tower_connector_lora: None,
                                media_io_kwargs: None,
                                mm_hasher_algorithm: None,
                                mm_tensor_ipc: None,
                                mm_processor_device: None,
                                mm_ipc_gpu_memory_gb: None,
                                otlp_traces_endpoint: None,
                                collect_detailed_traces: None,
                                aggregate_engine_logging: None,
                            },
                            server: ServerUnsupportedArgs {
                                trust_request_mm_kwargs: None,
                                enable_prompt_token_ids: None,
                                response_role: None,
                                enable_auto_tool_choice: None,
                                tool_parser_plugin: None,
                                tool_server: None,
                                enable_server_load_tracking: None,
                                uvicorn_log_level: None,
                                middleware: None,
                                disable_fastapi_docs: None,
                                h11_max_incomplete_event_size: None,
                                h11_max_header_count: None,
                                max_tokenize_tokens: None,
                                mm_tensor_refs_config: None,
                                enable_offline_docs: None,
                                enable_flash_late_interaction: None,
                                enable_tokenizer_info_endpoint: None,
                                lora_resolver_cache_dir: None,
                                lora_resolver_hf_repo_list: None,
                                endpoint_plugin_stop_timeout: None,
                            },
                        },
                    },
                    managed_engine: ManagedEngineArgs {
                        python: "python3",
                        handshake_host: "10.99.48.128",
                        handshake_port: Some(
                            13345,
                        ),
                        data_parallel_size: 4,
                        data_parallel_size_local: None,
                        max_model_len: None,
                        python_args: [],
                    },
                    data_parallel_lb: DataParallelLbArgs {
                        data_parallel_rank: None,
                        data_parallel_start_rank: None,
                        data_parallel_hybrid_lb: false,
                        data_parallel_external_lb: false,
                    },
                },
            ),
        }
    "#]]
    .assert_debug_eq(&cli);
}

#[test]
fn serve_args_accept_data_parallel_primary_flags() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--data-parallel-address",
        "10.99.48.128",
        "--data-parallel-rpc-port",
        "13345",
        "--data-parallel-size",
        "4",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert!(!args.headless);
    assert_eq!(args.managed_engine.handshake_host, "10.99.48.128");
    assert_eq!(args.managed_engine.handshake_port, Some(13345));
    assert_eq!(args.managed_engine.data_parallel_size, 4);
}

#[test]
fn serve_rank_zero_frontend_hosts_the_coordinator_for_its_single_rank() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--data-parallel-rpc-port",
        "13345",
        "--data-parallel-size",
        "2",
        "--data-parallel-size-local",
        "1",
        "--data-parallel-hybrid-lb",
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };

    // Coordinated DP spans both ranks even though this frontend connects to one.
    let config = args.to_engine_core_config("tcp://127.0.0.1:13345".to_string(), &topology(&args));
    assert_eq!(
        config.effective_coordinator_mode(true),
        Some(EngineCoreCoordinatorMode::InProc)
    );
    assert_eq!(config.effective_coordinator_mode(false), None);
}

#[test]
fn serve_hybrid_lb_frontend_connects_only_its_ranks() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--data-parallel-address",
        "10.99.48.128",
        "--data-parallel-rpc-port",
        "13345",
        "--data-parallel-size",
        "4",
        "--data-parallel-size-local",
        "2",
        "--data-parallel-start-rank",
        "2",
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let topology = topology(&args);

    // A non-zero rank's frontend serves only its own engines' second handshake,
    // over local IPC, and runs no coordinator.
    let config = frontend_config(&args, "ipc:///tmp/vllm-rs-h".to_string(), &topology);
    let TransportMode::HandshakeOwner {
        handshake_address,
        engine_start_index,
        engine_count,
        data_parallel_size,
        local_input_address,
        ..
    } = &config.engine_core.transport_mode
    else {
        panic!("expected handshake-owned transport");
    };
    assert_eq!(handshake_address, "ipc:///tmp/vllm-rs-h");
    assert_eq!(
        (*engine_start_index, *engine_count, *data_parallel_size),
        (2, 2, 4)
    );
    assert!(
        local_input_address
            .as_deref()
            .is_some_and(|address| address.starts_with("ipc://"))
    );
    assert_eq!(config.engine_core.effective_coordinator_mode(true), None);

    // The engines dial the rank-0 handshake and this frontend's local one.
    let engine = args.to_managed_engine_config(
        13345,
        &topology,
        Some("ipc:///tmp/vllm-rs-h".to_string()),
        None,
        &model_registry(),
    );
    let command = engine.to_command();
    expect![[r#"
        [
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            "Qwen/Qwen3-0.6B",
            "--headless",
            "--data-parallel-address",
            "10.99.48.128",
            "--data-parallel-rpc-port",
            "13345",
            "--data-parallel-size",
            "4",
            "--mm-processor-cache-gb",
            "0",
            "--headless-client-handshake-address",
            "ipc:///tmp/vllm-rs-h",
            "--reasoning-parser",
            "qwen3",
            "--data-parallel-size-local",
            "2",
            "--data-parallel-start-rank",
            "2",
        ]
    "#]]
    .assert_debug_eq(&command.get_args().collect::<Vec<_>>());
}

#[test]
fn engine_ready_timeout_applies_only_when_set() {
    fn ready_timeout(transport_mode: TransportMode) -> Option<Duration> {
        match transport_mode {
            TransportMode::HandshakeOwner { ready_timeout, .. }
            | TransportMode::Bootstrapped { ready_timeout, .. } => ready_timeout,
        }
    }
    let serve = |flags: &[&str]| {
        let args = parse_serve_flags(flags).unwrap();
        let config = args.to_engine_core_config("tcp://127.0.0.1:29550".into(), &topology(&args));
        ready_timeout(config.transport_mode)
    };
    let frontend = |args_json: &str| {
        let cli = Cli::try_parse_from([
            "vllm-rs",
            "frontend",
            "--listen-fd",
            "3",
            "--input-listener-fd",
            "999999",
            "--output-listener-fd",
            "999998",
            "--args-json",
            args_json,
        ])
        .unwrap();
        let Command::Frontend(args) = cli.command else {
            panic!("expected frontend args");
        };
        ready_timeout(args.into_config().unwrap().engine_core.transport_mode)
    };

    expect![[r#"
        [
            (
                "serve",
                None,
            ),
            (
                "serve, explicit",
                Some(
                    42s,
                ),
            ),
            (
                "frontend",
                None,
            ),
            (
                "frontend, explicit",
                Some(
                    42s,
                ),
            ),
        ]
    "#]]
    .assert_debug_eq(&[
        ("serve", serve(&[])),
        (
            "serve, explicit",
            serve(&["--engine-ready-timeout-secs", "42"]),
        ),
        ("frontend", frontend(r#"{"model_tag":"Qwen/Qwen3-0.6B"}"#)),
        (
            "frontend, explicit",
            frontend(r#"{"model_tag":"Qwen/Qwen3-0.6B","engine_ready_timeout_secs":42}"#),
        ),
    ]);
}

#[test]
fn serve_frontend_config_uses_dp_address_as_advertised_host() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--handshake-host",
        "10.99.48.128",
        "--data-parallel-size",
        "4",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = frontend_config(
        &args,
        "tcp://10.99.48.128:29550".to_string(),
        &topology(&args),
    );

    let TransportMode::HandshakeOwner {
        handshake_address,
        advertised_host,
        engine_start_index,
        engine_count,
        data_parallel_size,
        ready_timeout,
        local_input_address,
        local_output_address,
    } = &config.engine_core.transport_mode
    else {
        panic!("expected handshake-owned transport");
    };

    assert_eq!(handshake_address, "tcp://10.99.48.128:29550");
    assert_eq!(advertised_host, "10.99.48.128");
    assert_eq!(*engine_start_index, 0);
    assert_eq!(*engine_count, 4);
    assert_eq!(*data_parallel_size, 4);
    assert!(
        local_input_address
            .as_deref()
            .is_some_and(|address| address.starts_with("ipc://"))
    );
    assert!(
        local_output_address
            .as_deref()
            .is_some_and(|address| address.starts_with("ipc://"))
    );
    assert_ne!(local_input_address, local_output_address);

    expect![[r#"
        FrontendConfig {
            server: ServerConfig {
                model: "Qwen/Qwen3-0.6B",
                revision: None,
                tokenizer: None,
                hf_config: None,
                skip_tokenizer_init: false,
                hf_token: None,
                hf_overrides: HfOverrides(
                    {},
                ),
                generation_config: Auto,
                override_generation_config: {},
                served_model_name: [],
                listener_mode: BindTcp {
                    host: "127.0.0.1",
                    port: 8000,
                },
                grpc_listener_mode: None,
                tool_call_parser: Auto,
                reasoning_parser: Auto,
                tool_strict_level: None,
                structured_outputs_backend: Xgrammar,
                renderer: Auto,
                language_model_only: false,
                chat_template: None,
                decisions_read_strategy: None,
                default_chat_template_kwargs: None,
                reasoning_effort_map: {},
                trust_request_chat_template: false,
                exclude_tools_when_tool_choice_none: false,
                limit_mm_per_prompt: {},
                mm_processor_kwargs: {},
                media_access: MediaAccess {
                    allowed_domains: None,
                    allowed_local_media_path: None,
                    fetch_max_retries: 0,
                },
                video_pruning: VideoPruningConfig {
                    rate: None,
                    method: Evs,
                },
                media_concurrency: 4,
                chat_template_content_format: Auto,
                max_logprobs: None,
                api_server_options: ApiServerOptions {
                    enable_log_requests: false,
                    log_outputs: OutputLogConfig {
                        outputs: Disabled,
                        max_log_len: None,
                    },
                    enable_prompt_tokens_details: false,
                    default_return_tokens_as_token_ids: false,
                    enable_per_request_metrics: false,
                    force_include_usage: false,
                    enable_request_id_headers: false,
                    log_error_stack: false,
                    enable_scale_out: false,
                    skip_model_name_validation: false,
                    server_dev_mode: false,
                    sse_keep_alive_interval: None,
                    request_body_limit_bytes: Some(
                        33554432,
                    ),
                    max_n_sequences: 16384,
                    max_completion_prompts: 1024,
                    request_body_log_level: Some(
                        Debug,
                    ),
                },
                fingerprint_mode: Full,
                cors: CorsConfig {
                    allow_origins: [],
                    allow_methods: [
                        "*",
                    ],
                    allow_headers: [
                        "*",
                    ],
                    allow_credentials: false,
                },
                access_log: AccessLogConfig {
                    enabled: true,
                    excluded_paths: [],
                },
                tls: None,
                root_path: None,
                api_keys: [],
                shutdown_timeout: 0ns,
                keep_alive_on_engine_death: false,
                keep_alive_timeout: 5s,
            },
            engine_core: EngineCoreConfig {
                transport_mode: HandshakeOwner {
                    handshake_address: "tcp://10.99.48.128:29550",
                    advertised_host: "10.99.48.128",
                    engine_start_index: 0,
                    engine_count: 4,
                    data_parallel_size: 4,
                    ready_timeout: None,
                    local_input_address: Some(
                        "<ipc input>",
                    ),
                    local_output_address: Some(
                        "<ipc output>",
                    ),
                },
                coordinator_mode: MaybeInProc,
                lora_modules: [],
                default_mm_loras: {},
                allow_runtime_lora_updating: false,
                stream_interval: 1,
                admission_limits: AdmissionLimits {
                    max_num_queued_reqs: None,
                    max_num_queued_tokens: None,
                },
                disable_log_stats: false,
                log_stats_interval: Some(
                    10s,
                ),
                custom_histogram_buckets: CustomHistogramBuckets(
                    {},
                ),
                disable_request_id_randomization: false,
                manages_engine: true,
                profiler: None,
            },
        }
    "#]]
    .assert_debug_eq(&FrontendConfig {
        engine_core: EngineCoreConfig {
            transport_mode: TransportMode::HandshakeOwner {
                handshake_address: handshake_address.clone(),
                advertised_host: advertised_host.clone(),
                engine_start_index: 0,
                engine_count: *engine_count,
                data_parallel_size: *engine_count,
                ready_timeout: *ready_timeout,
                local_input_address: Some("<ipc input>".to_string()),
                local_output_address: Some("<ipc output>".to_string()),
            },
            ..config.engine_core.clone()
        },
        ..config.clone()
    });
}

#[test]
fn serve_frontend_config_keeps_tcp_transport_for_non_local_only_topology() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--data-parallel-address",
        "10.99.48.128",
        "--data-parallel-size",
        "4",
        "--data-parallel-size-local",
        "2",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = frontend_config(
        &args,
        "tcp://10.99.48.128:29550".to_string(),
        &topology(&args),
    );

    expect![[r#"
        FrontendConfig {
            server: ServerConfig {
                model: "Qwen/Qwen3-0.6B",
                revision: None,
                tokenizer: None,
                hf_config: None,
                skip_tokenizer_init: false,
                hf_token: None,
                hf_overrides: HfOverrides(
                    {},
                ),
                generation_config: Auto,
                override_generation_config: {},
                served_model_name: [],
                listener_mode: BindTcp {
                    host: "127.0.0.1",
                    port: 8000,
                },
                grpc_listener_mode: None,
                tool_call_parser: Auto,
                reasoning_parser: Auto,
                tool_strict_level: None,
                structured_outputs_backend: Xgrammar,
                renderer: Auto,
                language_model_only: false,
                chat_template: None,
                decisions_read_strategy: None,
                default_chat_template_kwargs: None,
                reasoning_effort_map: {},
                trust_request_chat_template: false,
                exclude_tools_when_tool_choice_none: false,
                limit_mm_per_prompt: {},
                mm_processor_kwargs: {},
                media_access: MediaAccess {
                    allowed_domains: None,
                    allowed_local_media_path: None,
                    fetch_max_retries: 0,
                },
                video_pruning: VideoPruningConfig {
                    rate: None,
                    method: Evs,
                },
                media_concurrency: 4,
                chat_template_content_format: Auto,
                max_logprobs: None,
                api_server_options: ApiServerOptions {
                    enable_log_requests: false,
                    log_outputs: OutputLogConfig {
                        outputs: Disabled,
                        max_log_len: None,
                    },
                    enable_prompt_tokens_details: false,
                    default_return_tokens_as_token_ids: false,
                    enable_per_request_metrics: false,
                    force_include_usage: false,
                    enable_request_id_headers: false,
                    log_error_stack: false,
                    enable_scale_out: false,
                    skip_model_name_validation: false,
                    server_dev_mode: false,
                    sse_keep_alive_interval: None,
                    request_body_limit_bytes: Some(
                        33554432,
                    ),
                    max_n_sequences: 16384,
                    max_completion_prompts: 1024,
                    request_body_log_level: Some(
                        Debug,
                    ),
                },
                fingerprint_mode: Full,
                cors: CorsConfig {
                    allow_origins: [],
                    allow_methods: [
                        "*",
                    ],
                    allow_headers: [
                        "*",
                    ],
                    allow_credentials: false,
                },
                access_log: AccessLogConfig {
                    enabled: true,
                    excluded_paths: [],
                },
                tls: None,
                root_path: None,
                api_keys: [],
                shutdown_timeout: 0ns,
                keep_alive_on_engine_death: false,
                keep_alive_timeout: 5s,
            },
            engine_core: EngineCoreConfig {
                transport_mode: HandshakeOwner {
                    handshake_address: "tcp://10.99.48.128:29550",
                    advertised_host: "10.99.48.128",
                    engine_start_index: 0,
                    engine_count: 4,
                    data_parallel_size: 4,
                    ready_timeout: None,
                    local_input_address: None,
                    local_output_address: None,
                },
                coordinator_mode: MaybeInProc,
                lora_modules: [],
                default_mm_loras: {},
                allow_runtime_lora_updating: false,
                stream_interval: 1,
                admission_limits: AdmissionLimits {
                    max_num_queued_reqs: None,
                    max_num_queued_tokens: None,
                },
                disable_log_stats: false,
                log_stats_interval: Some(
                    10s,
                ),
                custom_histogram_buckets: CustomHistogramBuckets(
                    {},
                ),
                disable_request_id_randomization: false,
                manages_engine: true,
                profiler: None,
            },
        }
    "#]]
    .assert_debug_eq(&config);
}

#[test]
fn frontend_args_reject_legacy_handshake_flags() {
    let error = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B"}"#,
        "--handshake-address",
        "tcp://127.0.0.1:62100",
    ])
    .unwrap_err();

    assert!(error.to_string().contains("--handshake-address"));
}

#[test]
fn serve_frontend_config_does_not_manage_engine_without_local_engines() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--data-parallel-address",
        "10.99.48.128",
        "--data-parallel-size",
        "2",
        "--data-parallel-size-local",
        "0",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config =
        args.to_engine_core_config("tcp://10.99.48.128:29550".to_string(), &topology(&args));

    assert!(!config.manages_engine);
}

#[test]
fn frontend_config_trusts_request_chat_template_from_args_json() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","trust_request_chat_template":true}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert!(args.into_config().unwrap().server.trust_request_chat_template);
}

#[test]
fn root_path_reaches_config_from_serve_args_and_args_json() {
    let cli = Cli::try_parse_from(["vllm-rs", "serve", "Qwen/Qwen3-0.6B", "--root-path", "/llm"])
        .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = args.to_server_config();
    assert_eq!(config.root_path.as_deref(), Some("/llm"));

    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","root_path":"/llm"}"#,
    ])
    .unwrap();
    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert_eq!(
        args.into_config().unwrap().server.root_path.as_deref(),
        Some("/llm")
    );
}

#[test]
fn frontend_config_excludes_tools_when_tool_choice_none_from_args_json() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","exclude_tools_when_tool_choice_none":true}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert!(args.into_config().unwrap().server.exclude_tools_when_tool_choice_none);
}

#[test]
fn frontend_config_uses_external_coordinator_when_coordinator_address_is_present() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--coordinator-address",
        "tcp://127.0.0.1:7000",
        "--engine-start-index",
        "3",
        "--engine-count",
        "1",
        "--data-parallel-size",
        "4",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B"}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let config = args.into_config().unwrap();

    expect![[r#"
        FrontendConfig {
            server: ServerConfig {
                model: "Qwen/Qwen3-0.6B",
                revision: None,
                tokenizer: None,
                hf_config: None,
                skip_tokenizer_init: false,
                hf_token: None,
                hf_overrides: HfOverrides(
                    {},
                ),
                generation_config: Auto,
                override_generation_config: {},
                served_model_name: [],
                listener_mode: InheritedFd {
                    fd: 3,
                },
                grpc_listener_mode: None,
                tool_call_parser: None,
                reasoning_parser: None,
                tool_strict_level: None,
                structured_outputs_backend: Xgrammar,
                renderer: Auto,
                language_model_only: false,
                chat_template: None,
                decisions_read_strategy: None,
                default_chat_template_kwargs: None,
                reasoning_effort_map: {},
                trust_request_chat_template: false,
                exclude_tools_when_tool_choice_none: false,
                limit_mm_per_prompt: {},
                mm_processor_kwargs: {},
                media_access: MediaAccess {
                    allowed_domains: None,
                    allowed_local_media_path: None,
                    fetch_max_retries: 0,
                },
                video_pruning: VideoPruningConfig {
                    rate: None,
                    method: Evs,
                },
                media_concurrency: 4,
                chat_template_content_format: Auto,
                max_logprobs: None,
                api_server_options: ApiServerOptions {
                    enable_log_requests: false,
                    log_outputs: OutputLogConfig {
                        outputs: Disabled,
                        max_log_len: None,
                    },
                    enable_prompt_tokens_details: false,
                    default_return_tokens_as_token_ids: false,
                    enable_per_request_metrics: false,
                    force_include_usage: false,
                    enable_request_id_headers: false,
                    log_error_stack: false,
                    enable_scale_out: false,
                    skip_model_name_validation: false,
                    server_dev_mode: false,
                    sse_keep_alive_interval: None,
                    request_body_limit_bytes: Some(
                        33554432,
                    ),
                    max_n_sequences: 16384,
                    max_completion_prompts: 1024,
                    request_body_log_level: Some(
                        Debug,
                    ),
                },
                fingerprint_mode: Full,
                cors: CorsConfig {
                    allow_origins: [],
                    allow_methods: [
                        "*",
                    ],
                    allow_headers: [
                        "*",
                    ],
                    allow_credentials: false,
                },
                access_log: AccessLogConfig {
                    enabled: true,
                    excluded_paths: [],
                },
                tls: None,
                root_path: None,
                api_keys: [],
                shutdown_timeout: 0ns,
                keep_alive_on_engine_death: false,
                keep_alive_timeout: 5s,
            },
            engine_core: EngineCoreConfig {
                transport_mode: Bootstrapped {
                    input_listener_fd: 999999,
                    output_listener_fd: 999998,
                    engine_start_index: 3,
                    engine_count: 1,
                    data_parallel_size: 4,
                    ready_timeout: None,
                },
                coordinator_mode: External {
                    address: "tcp://127.0.0.1:7000",
                },
                lora_modules: [],
                default_mm_loras: {},
                allow_runtime_lora_updating: false,
                stream_interval: 1,
                admission_limits: AdmissionLimits {
                    max_num_queued_reqs: None,
                    max_num_queued_tokens: None,
                },
                disable_log_stats: false,
                log_stats_interval: Some(
                    10s,
                ),
                custom_histogram_buckets: CustomHistogramBuckets(
                    {},
                ),
                disable_request_id_randomization: false,
                manages_engine: false,
                profiler: None,
            },
        }
    "#]]
    .assert_debug_eq(&config);
}

#[test]
fn serve_frontend_config_uses_unix_listener_when_uds_is_present() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--uds",
        "/tmp/vllm.sock",
        "--grpc-port",
        "50051",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = args.to_server_config();

    assert_eq!(
        config.listener_mode,
        HttpListenerMode::BindUnix {
            path: "/tmp/vllm.sock".to_string(),
        }
    );
    assert_eq!(
        config.grpc_listener_mode,
        Some(HttpListenerMode::BindTcp {
            host: "127.0.0.1".to_string(),
            port: 50051,
        })
    );
}

#[test]
fn serve_frontend_config_binds_grpc_on_http_host() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--host",
        "0.0.0.0",
        "--grpc-port",
        "50051",
    ])
    .unwrap();

    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = args.to_server_config();

    assert_eq!(
        config.grpc_listener_mode,
        Some(HttpListenerMode::BindTcp {
            host: "0.0.0.0".to_string(),
            port: 50051,
        })
    );
}

#[test]
fn frontend_config_adopts_inherited_grpc_listener() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--grpc-listen-fd",
        "4",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","grpc_port":50051}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let config = args.into_config().unwrap();

    assert_eq!(
        config.server.grpc_listener_mode,
        Some(HttpListenerMode::InheritedFd { fd: 4 })
    );
}

#[test]
fn frontend_args_json_enables_profiling_when_profiler_config_set() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","profiler_config":{"profiler":"torch","torch_profiler_dir":"/tmp/profile"}}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert_eq!(
        args.read_args_json().unwrap().engine_core.profiler().as_deref(),
        Some("torch")
    );
    let config = args.into_config().unwrap();
    assert_eq!(config.engine_core.profiler.as_deref(), Some("torch"));
}

#[test]
fn frontend_args_json_disables_profiling_when_profiler_config_absent() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B"}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert_eq!(args.read_args_json().unwrap().engine_core.profiler(), None);
    let config = args.into_config().unwrap();
    assert_eq!(config.engine_core.profiler, None);
}

#[test]
fn frontend_args_json_disables_profiling_when_profiler_type_is_null() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","profiler_config":{"profiler":null}}"#,
    ])
    .unwrap();

    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    assert_eq!(args.read_args_json().unwrap().engine_core.profiler(), None);
    let config = args.into_config().unwrap();
    assert_eq!(config.engine_core.profiler, None);
}

#[test]
fn serve_revision_reaches_frontend_and_managed_engine() {
    let cli =
        Cli::try_parse_from(["vllm-rs", "serve", "test/model", "--revision", "release"]).unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    assert_eq!(args.to_server_config().revision.as_deref(), Some("release"));
    let engine =
        args.to_managed_engine_config(1234, &topology(&args), None, None, &model_registry());
    assert!(engine.python_args.windows(2).any(|args| args == ["--revision", "release"]));
}

#[test]
fn tokens_only_implies_scale_out_and_skip_tokenizer_init() {
    // An explicit `--enable-scale-out false` does not turn the routes off, as
    // in Python's dedicated mode.
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen3-0.6B",
        "--tokens-only",
        "--enable-scale-out",
        "false",
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args");
    };
    let config = frontend_config(&args, "tcp://127.0.0.1:62100".to_string(), &topology(&args));
    assert!(config.server.api_server_options.enable_scale_out);
    assert!(config.server.skip_tokenizer_init);
    let engine =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    assert!(engine.python_args.iter().any(|arg| arg == "--skip-tokenizer-init"));
    assert!(!engine.python_args.iter().any(|arg| arg == "--tokens-only"));

    // The Python-supervised path receives `tokens_only` without
    // `skip_tokenizer_init`, which Python sets on the model config only.
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--listen-fd",
        "3",
        "--input-listener-fd",
        "999999",
        "--output-listener-fd",
        "999998",
        "--args-json",
        r#"{"model_tag":"Qwen/Qwen3-0.6B","tokens_only":true,"skip_tokenizer_init":false}"#,
    ])
    .unwrap();
    let Command::Frontend(args) = cli.command else {
        panic!("expected frontend args");
    };
    let config = args.into_config().unwrap();
    assert!(config.server.api_server_options.enable_scale_out);
    assert!(config.server.skip_tokenizer_init);
}

#[test]
fn video_pruning_rate_reaches_frontend_engine_and_render() {
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "nemotron",
        "--video-pruning-rate",
        "0.5",
        "--video-pruning-method",
        "evs",
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args")
    };
    let pruning = args.to_server_config().video_pruning;
    assert_eq!(pruning.rate.map(f64::from), Some(0.5));
    assert_eq!(pruning.method, VideoPruningMethod::Evs);
    let engine =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    let forwarded = engine
        .python_args
        .windows(2)
        .filter(|args| args[0] == "--video-pruning-rate")
        .collect::<Vec<_>>();
    assert_eq!(
        forwarded,
        [vec!["--video-pruning-rate".to_owned(), "0.5".to_owned()].as_slice()]
    );
    assert!(
        engine
            .python_args
            .windows(2)
            .any(|args| args == ["--video-pruning-method", "evs"])
    );

    let cli = Cli::try_parse_from([
        "vllm-rs",
        "render",
        "nemotron",
        "--video-pruning-rate",
        "0.5",
        "--video-pruning-method",
        "vidcom2",
    ])
    .unwrap();
    let Command::Render(args) = cli.command else {
        panic!("expected render args")
    };
    let pruning = args.into_config().video_pruning;
    assert_eq!(pruning.rate.map(f64::from), Some(0.5));
    assert_eq!(pruning.method, VideoPruningMethod::Vidcom2);
    let json = Cli::try_parse_from([
        "vllm-rs",
        "frontend",
        "--dry-run",
        "--args-json",
        r#"{"model_tag":"nemotron","video_pruning_rate":0.5,"video_pruning_method":"vidcom2"}"#,
    ])
    .unwrap()
    .frontend_config()
    .unwrap();
    assert_eq!(json.server.video_pruning, pruning);

    for value in ["-0.1", "1", "NaN", "inf"] {
        assert!(
            Cli::try_parse_from([
                "vllm-rs",
                "serve",
                "nemotron",
                &format!("--video-pruning-rate={value}"),
            ])
            .is_err()
        );
    }
    for value in [-0.1, 1.0] {
        assert!(
            parse_runtime_args_json(&format!(
                r#"{{"model_tag":"nemotron","video_pruning_rate":{value}}}"#
            ))
            .is_err()
        );
    }
    for (name, value) in [
        ("--video-pruning-rate", "0.5"),
        ("--video_pruning_rate", "0.5"),
        ("--video-pruning-r", "0.5"),
        ("--video_pruning_r", "0.5"),
        ("--video-pruning-method", "vidcom2"),
        ("--video_pruning_m", "vidcom2"),
    ] {
        let equals = format!("{name}={value}");
        for flags in [vec![name, value], vec![equals.as_str()]] {
            let mut args = vec!["vllm-rs", "serve", "nemotron", "--"];
            args.extend(flags);
            let error = Cli::try_parse_from(&args).unwrap_err();
            assert!(error.to_report_string().contains("so frontend and engine pruning agree"));
            args.insert(3, "--headless");
            Cli::try_parse_from(&args)
                .expect("headless serving has no frontend prompt preparation");
        }
    }
}

#[test]
fn managed_serve_passes_expected_video_pruning_with_yaml() {
    for (flags, expected) in [
        (
            vec!["--", "--config", "engine.yaml"],
            Some(serde_json::json!({"video_pruning_rate": null, "video_pruning_method": "evs"})),
        ),
        (
            vec![
                "--video-pruning-rate",
                "0.5",
                "--",
                "--config",
                "engine.yaml",
            ],
            Some(serde_json::json!({"video_pruning_rate": 0.5, "video_pruning_method": "evs"})),
        ),
        (vec!["--headless", "--", "--config", "engine.yaml"], None),
    ] {
        let args = parse_serve_flags(&flags).unwrap();
        let engine =
            args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
        let command = engine.to_command();
        let argv = command.get_args().collect::<Vec<_>>();
        assert!(argv.windows(2).any(|arg| arg == ["--config", "engine.yaml"]));
        // A CLI default must not mask a different method supplied by YAML.
        assert!(!argv.iter().any(|&arg| arg == "--video-pruning-method"));
        let actual = argv
            .windows(2)
            .find(|arg| arg[0] == "--rust-frontend-expected-video-pruning")
            .map(|arg| serde_json::from_str(arg[1].to_str().unwrap()).unwrap());
        assert_eq!(actual, expected);
    }
}

#[test]
fn python_supervised_video_pruning_rate_preserves_cli_bits() {
    for rate in ["0.9999999999999999", "0.12345678901234567", "0.1"] {
        let direct = parse_serve_flags(&["--video-pruning-rate", rate])
            .unwrap()
            .to_server_config()
            .video_pruning;
        let json = format!(r#"{{"model_tag":"nemotron","video_pruning_rate":{rate}}}"#);
        let supervised =
            Cli::try_parse_from(["vllm-rs", "frontend", "--dry-run", "--args-json", &json])
                .unwrap()
                .frontend_config()
                .unwrap()
                .server
                .video_pruning;
        assert_eq!(
            f64::from(supervised.rate.unwrap()).to_bits(),
            f64::from(direct.rate.unwrap()).to_bits(),
            "rate {rate}",
        );
    }
}

#[test]
fn mm_processor_kwargs_reach_frontend_engine_and_render() {
    let kwargs = r#"{"images_kwargs":{"min_pixels":3136,"max_pixels":12544}}"#;
    let expected: HashMap<String, serde_json::Value> = serde_json::from_str(kwargs).unwrap();
    let cli = Cli::try_parse_from([
        "vllm-rs",
        "serve",
        "Qwen/Qwen2-VL-2B-Instruct",
        "--mm-processor-kwargs",
        kwargs,
    ])
    .unwrap();
    let Command::Serve(args) = cli.command else {
        panic!("expected serve args")
    };
    let engine =
        args.to_managed_engine_config(5555, &topology(&args), None, None, &model_registry());
    let forwarded = engine
        .python_args
        .windows(2)
        .find(|args| args[0] == "--mm-processor-kwargs")
        .unwrap();
    assert_eq!(
        serde_json::from_str::<HashMap<String, serde_json::Value>>(&forwarded[1]).unwrap(),
        expected
    );
    assert_eq!(args.to_server_config().mm_processor_kwargs, expected);

    let cli = Cli::try_parse_from([
        "vllm-rs",
        "render",
        "Qwen/Qwen2-VL-2B-Instruct",
        "--mm-processor-kwargs",
        kwargs,
    ])
    .unwrap();
    let Command::Render(args) = cli.command else {
        panic!("expected render args")
    };
    assert_eq!(args.into_config().mm_processor_kwargs, expected);
}
