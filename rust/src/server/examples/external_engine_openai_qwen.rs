// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use async_openai::Client;
use async_openai::config::OpenAIConfig;
use async_openai::types::chat::{
    ChatCompletionRequestUserMessageArgs, CreateChatCompletionRequest,
    CreateChatCompletionRequestArgs,
};
use async_openai::types::models::ListModelResponse;
use clap::Parser;
use futures::StreamExt as _;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::EnvFilter;
use vllm_engine_core_client::TransportMode;
use vllm_engine_core_client::protocol::structured_outputs::StructuredOutputBackend;
use vllm_parser::reasoning::Qwen3ReasoningParser;
use vllm_parser::tool::Qwen3JsonToolParser;
use vllm_server::{
    AccessLogConfig, ApiServerOptions, ChatTemplateContentFormatOption, CoordinatorMode,
    CorsConfig, EngineCoreConfig, HttpListenerMode, LlmSource, ModelRegistry, ParserSelection,
    RendererSelection, Server, ServerConfig,
};

#[derive(Debug, Parser)]
#[command(
    about = "Smoke-test the Rust OpenAI server with async-openai against an external Qwen vLLM engine."
)]
struct Args {
    #[arg(long)]
    handshake_address: String,
    #[arg(long, default_value_t = 1)]
    engine_count: usize,
    #[arg(long, default_value = "Qwen/Qwen3-0.6B")]
    model: String,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 30)]
    ready_timeout_secs: u64,
    #[arg(
        long,
        default_value = "What is the capital of France? Answer with one word."
    )]
    prompt: String,
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    init_tracing();
    let args = Args::parse();
    let port = unique_local_port()?;
    let config = ServerConfig {
        model: args.model,
        revision: None,
        tokenizer: None,
        hf_config: None,
        skip_tokenizer_init: false,
        hf_token: None,
        hf_overrides: Default::default(),
        generation_config: Default::default(),
        override_generation_config: Default::default(),
        served_model_name: vec![],
        listener_mode: HttpListenerMode::BindTcp {
            host: "127.0.0.1".to_string(),
            port,
        },
        grpc_listener_mode: None,
        tool_call_parser: ParserSelection::Auto,
        reasoning_parser: ParserSelection::Auto,
        tool_strict_level: None,
        structured_outputs_backend: StructuredOutputBackend::default(),
        renderer: RendererSelection::Auto,
        language_model_only: false,
        chat_template: None,
        decisions_read_strategy: None,
        default_chat_template_kwargs: None,
        reasoning_effort_map: HashMap::new(),
        trust_request_chat_template: false,
        exclude_tools_when_tool_choice_none: false,
        limit_mm_per_prompt: HashMap::new(),
        mm_processor_kwargs: HashMap::new(),
        media_access: Default::default(),
        chat_template_content_format: ChatTemplateContentFormatOption::Auto,
        max_logprobs: None,
        api_server_options: ApiServerOptions::default(),
        fingerprint_mode: Default::default(),
        cors: CorsConfig::default(),
        access_log: AccessLogConfig::default(),
        tls: None,
        root_path: None,
        api_keys: Vec::new(),
        shutdown_timeout: Duration::ZERO,
        keep_alive_on_engine_death: false,
        keep_alive_timeout: Duration::from_secs(5),
    };
    let engine_core = EngineCoreConfig {
        transport_mode: TransportMode::HandshakeOwner {
            handshake_address: args.handshake_address,
            advertised_host: args.host,
            engine_start_index: 0,
            engine_count: args.engine_count,
            data_parallel_size: args.engine_count,
            ready_timeout: Duration::from_secs(args.ready_timeout_secs),
            local_input_address: None,
            local_output_address: None,
        },
        coordinator_mode: CoordinatorMode::MaybeInProc,
        lora_modules: Vec::new(),
        default_mm_loras: Default::default(),
        stream_interval: NonZeroU32::MIN,
        admission_limits: Default::default(),
        disable_log_stats: false,
        log_stats_interval: Some(Duration::from_secs(10)),
        custom_histogram_buckets: Default::default(),
        disable_request_id_randomization: false,
        manages_engine: false,
        profiler: None,
    };

    let bind_address = format!("127.0.0.1:{port}");
    let shutdown = CancellationToken::new();
    let server_config = config.clone();
    let server_shutdown = shutdown.clone();
    // Model families live in `vllm-models`; this example registers only the
    // Qwen3 parsers the default model selects.
    let mut registry = ModelRegistry::new();
    registry
        .tool_parsers
        .register("qwen3_json", Qwen3JsonToolParser::create)
        .auto_by_model_id("qwen3", "qwen3_json");
    registry
        .reasoning_parsers
        .register("qwen3", Qwen3ReasoningParser::create)
        .auto_by_model_id("qwen3", "qwen3");
    let server_task = tokio::spawn(async move {
        Server::new(server_config, LlmSource::EngineCore(engine_core), registry)
            .serve(server_shutdown)
            .await
    });

    let client = Client::with_config(
        OpenAIConfig::new()
            .with_api_key("unused")
            .with_api_base(format!("http://{bind_address}/v1")),
    );

    print_models(&client).await?;
    let final_text = stream_completion(&client, &config.model, &args.prompt).await?;

    println!();
    println!("final_text={final_text:?}");

    shutdown_server(server_task, shutdown).await
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
}

fn unique_local_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .context("failed to allocate local smoke-test port")?;
    let port = listener.local_addr().context("failed to read local smoke-test port")?.port();
    drop(listener);
    Ok(port)
}

async fn print_models(client: &Client<OpenAIConfig>) -> Result<()> {
    let models = wait_for_models(client).await?;
    let model_ids = models.data.into_iter().map(|model| model.id).collect::<Vec<_>>();
    println!("models={model_ids:?}");
    Ok(())
}

async fn wait_for_models(client: &Client<OpenAIConfig>) -> Result<ListModelResponse> {
    let mut last_error = None;
    for _ in 0..240 {
        match client.models().list().await {
            Ok(models) => return Ok(models),
            Err(error) => {
                last_error = Some(error);
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
        }
    }

    match last_error {
        Some(error) => Err(error).context("OpenAI server did not become ready in time"),
        None => bail!("OpenAI server readiness loop finished without a result"),
    }
}

async fn stream_completion(
    client: &Client<OpenAIConfig>,
    model: &str,
    prompt: &str,
) -> Result<String> {
    // Keep this smoke test on async-openai's standard `create_stream` path so it
    // exercises the ordinary typed chat-completions client without BYOT
    // request/response types.
    //
    // The current async-openai chat-completions stream delta type does not expose
    // our OpenAI-compatible `reasoning_content` extension field, so this
    // example only validates the assistant role chunk, visible `content`
    // deltas, and terminal finish chunk. Reasoning coverage lives in our own
    // route tests and in the `vllm-chat` smoke example.
    let request: CreateChatCompletionRequest = CreateChatCompletionRequestArgs::default()
        .model(model)
        .stream(true)
        .temperature(0.0)
        .max_completion_tokens(128u32)
        .messages([ChatCompletionRequestUserMessageArgs::default()
            .content(prompt)
            .build()
            .context("failed to build user chat message")?
            .into()])
        .build()
        .context("failed to build chat completion request")?;

    let mut stream = client
        .chat()
        .create_stream(request)
        .await
        .context("failed to create streaming chat completion")?;

    let mut final_text = String::new();
    let mut saw_role = false;
    let mut saw_finish_reason = false;
    let mut saw_text = false;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("streaming chat completion failed")?;
        for choice in chunk.choices {
            if choice.delta.role.is_some() {
                saw_role = true;
            }
            if let Some(delta) = choice.delta.content {
                if !saw_text {
                    print!("[answer] ");
                }
                print!("{delta}");
                final_text.push_str(&delta);
                saw_text = true;
            }
            if choice.finish_reason.is_some() {
                saw_finish_reason = true;
            }
        }
    }

    if !saw_role {
        bail!("stream ended without an assistant role chunk");
    }
    if !saw_finish_reason {
        bail!("stream ended without a terminal finish reason");
    }
    if final_text.is_empty() {
        bail!("stream ended without any content deltas");
    }

    Ok(final_text)
}

async fn shutdown_server(
    server_task: tokio::task::JoinHandle<anyhow::Result<()>>,
    shutdown: CancellationToken,
) -> Result<()> {
    shutdown.cancel();
    server_task
        .await
        .context("server task join failed")?
        .context("server task failed")
}
