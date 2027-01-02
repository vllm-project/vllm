// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Serve an engine that lives in this process through vLLM's OpenAI-compatible
//! server, with the server flags of `vllm-rs serve` next to the application's own.
//!
//! The engine here answers every request with `--reply`. Rendering,
//! tokenization, parsing and output processing are the server's.
//!
//! The flags are plain clap arguments here. `vllm-rs serve` also rewrites
//! Python spellings before clap sees them, such as `--flag.key value`, which an
//! application does not get by flattening: pass nested options as JSON.

use std::num::NonZeroU32;
use std::time::Duration;

use anyhow::{Context as _, Result};
use clap::Parser;
use futures::{StreamExt as _, stream};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use vllm_cmd::{ListenerArgs, ServerArgs, build_runtime, raise_nofile_limit, shutdown_signal};
use vllm_llm::{
    BoxGenerateOutputStream, Error, FinishReason, GenerateOutput, GeneratePrompt,
    GeneratePromptInfo, GenerateRequest, GenerationTask, Llm, LlmInfo, MmInputFormat, NotReady,
    PromptContext, WeightVersions,
};
use vllm_server::{LlmSource, ModelRegistry, Server, ServerConfig};
use vllm_text::TextBackend as _;
use vllm_text::backend::hf::{HfTextBackend, ModelFileSources, ModelSource, ResolvedModelFiles};
use vllm_tracing::{LogFormatter, LogLevel, LogStream};

#[derive(Debug, Parser)]
#[command(
    about = "Serve a fixed reply through vLLM's OpenAI-compatible server",
    // Drop the description that the flattened arguments bring.
    long_about = None
)]
struct Args {
    /// What the model answers.
    #[arg(long, default_value = "hello")]
    reply: String,
    #[command(flatten)]
    listeners: ListenerArgs,
    #[command(flatten)]
    server: ServerArgs,
}

fn main() -> Result<()> {
    // Before parsing, which warns about arguments that have no effect.
    vllm_tracing::init_tracing(
        "Example",
        LogLevel::from_env(),
        LogFormatter::default(),
        LogStream::from_env(),
    );
    let args = Args::parse();
    raise_nofile_limit();
    build_runtime()?.block_on(async { serve(args, shutdown_signal()).await })
}

/// Serve `args` until `shutdown` is cancelled.
async fn serve(args: Args, shutdown: CancellationToken) -> Result<()> {
    let config = args.server.server_config(
        args.listeners.http_listener_mode(),
        args.listeners.grpc_listener_mode(),
    );
    let llm = ExampleLlm::load(&config, &args.reply).await?;
    let mut registry = ModelRegistry::new();
    registry.register(vllm_chat::register_builtin_models);
    Server::new(config, LlmSource::Provided(Box::new(llm)), registry)
        .serve(shutdown)
        .await
}

/// An engine whose model always generates the same tokens.
struct ExampleLlm {
    info: LlmInfo,
    /// Stays `true`: this engine is always healthy and ready.
    up: watch::Sender<bool>,
    reply: Vec<u32>,
}

impl ExampleLlm {
    /// Tokenize `reply` with the tokenizer that the server decodes it with.
    async fn load(config: &ServerConfig, reply: &str) -> Result<Self> {
        let files = ResolvedModelFiles::from_sources(&ModelFileSources {
            model: ModelSource {
                id: config.model.clone(),
                revision: config.revision.clone(),
            },
            tokenizer: config.tokenizer.clone(),
            hf_config: config.hf_config.clone(),
            skip_tokenizer_init: config.skip_tokenizer_init,
            hf_token: config.hf_token.clone(),
        })
        .await?;
        let backend = HfTextBackend::from_resolved_model_files(
            files,
            config.model.clone(),
            config.generation_config,
            &config.override_generation_config,
        )?;
        let reply =
            (backend.tokenizer().encode(reply, false)).context("failed to tokenize `--reply`")?;
        Ok(Self {
            info: LlmInfo {
                max_model_len: 32768,
                mm_input_format: MmInputFormat::Images,
                supports_lora: false,
                allow_missing_mm_embeddings: false,
                is_kv_consumer: false,
                writes_aux_objects: false,
                vllm_version: env!("CARGO_PKG_VERSION").to_string(),
                fingerprint: None,
                supported_tasks: vec![GenerationTask::Generate.into()],
                pooling_task: None,
            },
            up: watch::channel(true).0,
            reply,
        })
    }
}

#[async_trait::async_trait]
impl Llm for ExampleLlm {
    fn info(&self) -> &LlmInfo {
        &self.info
    }

    fn subscribe_health(&self) -> watch::Receiver<bool> {
        self.up.subscribe()
    }

    fn subscribe_readiness(&self) -> watch::Receiver<bool> {
        self.up.subscribe()
    }

    async fn check_health_generate(&self, _timeout: Duration) -> Result<(), NotReady> {
        Ok(())
    }

    async fn generate_n(
        &self,
        request: GenerateRequest,
        n: NonZeroU32,
    ) -> vllm_llm::Result<Vec<BoxGenerateOutputStream>> {
        let GeneratePrompt::TokenIds(ids) = request.prompt else {
            return Err(Error::Unsupported {
                field: "prompt_embeds",
            });
        };
        // Reject what a caller would otherwise miss in the output.
        let params = &request.sampling_params;
        for (field, requested) in [
            ("structured_outputs", params.structured_outputs.is_some()),
            ("logprobs", params.logprobs.is_some()),
            ("prompt_logprobs", params.prompt_logprobs.is_some()),
        ] {
            if requested {
                return Err(Error::Unsupported { field });
            }
        }

        let len = self.reply.len().min(params.max_tokens as usize);
        let finish_reason = if len < self.reply.len() {
            FinishReason::Length
        } else {
            FinishReason::stop_eos()
        };
        let mut prompt_info = Some(Box::new(GeneratePromptInfo {
            context: PromptContext::TokenIds(ids.into()),
            prompt_logprobs: None,
            prompt_token_id_logprobs: None,
        }));
        // One token per output, as an engine produces them step by step. The
        // last output carries the finish reason and no token.
        let outputs: Vec<_> = (self.reply[..len].iter())
            .map(|&token| (vec![token], None))
            .chain([(vec![], Some(finish_reason))])
            .map(|(token_ids, finish_reason)| GenerateOutput {
                request_id: request.request_id.clone(),
                prompt_info: prompt_info.take(),
                weight_versions: WeightVersions::new(None, token_ids.len()),
                token_ids,
                finish_reason,
                logprobs: None,
                prompt_cache_usage: Default::default(),
                kv_transfer_params: None,
                ec_transfer_params: None,
                sampling_mask: None,
                spec_decode_chunks: Default::default(),
                routed_experts: Default::default(),
                aux_objects: None,
                remaining_prefill_tokens: None,
                timestamps: Default::default(),
            })
            .collect();
        Ok((0..n.get()).map(|_| stream::iter(outputs.clone()).map(Ok).boxed()).collect())
    }

    /// Nothing to abort: every output exists once `generate_n` returns.
    async fn abort(&self, _external_ids: &[String]) -> vllm_llm::Result<usize> {
        Ok(0)
    }

    async fn shutdown(self: Box<Self>) -> vllm_llm::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use reqwest::Client;
    use serde_json::{Value, json};
    use tokio::task::JoinHandle;

    use super::*;

    fn args(extra: &[&str]) -> Args {
        Args::try_parse_from(["provided_llm", "Qwen/Qwen3-0.6B"].iter().chain(extra)).unwrap()
    }

    async fn wait_until_healthy(socket: &Path, server: &JoinHandle<Result<()>>) -> Client {
        let client = Client::builder().unix_socket(socket.to_owned()).build().unwrap();
        while client.get("http://localhost/health").send().await.is_err() {
            assert!(!server.is_finished(), "server exited during startup");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        client
    }

    async fn chat(client: &Client, options: Value) -> reqwest::Response {
        let mut body = json!({
            "model": "example",
            "messages": [{"role": "user", "content": "Hi"}],
        });
        body.as_object_mut().unwrap().extend(options.as_object().unwrap().clone());
        let url = "http://localhost/v1/chat/completions";
        client.post(url).json(&body).send().await.unwrap()
    }

    #[tokio::test]
    async fn serves_the_reply_with_shared_and_own_flags() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("http.sock");
        let shutdown = CancellationToken::new();
        let server = tokio::spawn(serve(
            args(&[
                "--uds",
                socket.to_str().unwrap(),
                "--served-model-name=example",
                "--reply=The answer is 42.",
            ]),
            shutdown.clone(),
        ));
        let client = wait_until_healthy(&socket, &server).await;

        let completion: Value = chat(&client, json!({"n": 2})).await.json().await.unwrap();
        assert_eq!(completion["model"], "example");
        for choice in completion["choices"].as_array().unwrap() {
            assert_eq!(choice["message"]["content"], "The answer is 42.");
            assert_eq!(choice["finish_reason"], "stop");
        }
        assert_eq!(completion["choices"].as_array().unwrap().len(), 2);

        let body = chat(&client, json!({"stream": true})).await.text().await.unwrap();
        let events: Vec<_> = body.lines().filter_map(|line| line.strip_prefix("data: ")).collect();
        let (done, chunks) = events.split_last().unwrap();
        assert_eq!(*done, "[DONE]");
        let deltas: Vec<_> = chunks
            .iter()
            .map(|chunk| serde_json::from_str::<Value>(chunk).unwrap())
            .filter_map(|chunk| Some(chunk["choices"][0]["delta"]["content"].as_str()?.to_owned()))
            .filter(|delta| !delta.is_empty())
            .collect();
        assert_eq!(deltas, ["The", " answer", " is", " ", "4", "2", "."]);

        let truncated: Value = chat(&client, json!({"max_tokens": 2})).await.json().await.unwrap();
        assert_eq!(truncated["choices"][0]["message"]["content"], "The answer");
        assert_eq!(truncated["choices"][0]["finish_reason"], "length");

        let rejected = chat(&client, json!({"logprobs": true})).await;
        assert_eq!(rejected.status(), 400);

        shutdown.cancel();
        server.await.unwrap().unwrap();
    }
}
