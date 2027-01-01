// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

pub mod openai_chat;
pub mod openai_completions;
pub mod openai_responses;
pub mod pooling;
pub mod streaming;

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

// --- Typed SSE chunk structs for zero-alloc deserialization ---
// Using typed deserialization avoids building a full serde_json::Value tree.
// Only the fields we need are extracted; everything else is skipped by serde.

/// Completions or chat API streaming chunk (minimal fields).
#[derive(Deserialize)]
pub struct StreamChunk<C> {
    #[serde(default = "Vec::new")]
    pub choices: Vec<C>,
    pub usage: Option<ChunkUsage>,
    pub metrics: Option<serde_json::Value>,
    #[serde(flatten)]
    pub stream_error: StreamError,
}

/// A choice of a streaming chunk.
pub trait StreamChoice {
    /// The text this choice adds if it carries a generated token, which can be
    /// empty, or `None` if it carries no token.
    fn streamed_text(&self) -> Option<&str>;
}

#[derive(Deserialize)]
pub struct CompletionChoice {
    pub text: Option<String>,
}

impl StreamChoice for CompletionChoice {
    fn streamed_text(&self) -> Option<&str> {
        Some(self.text.as_deref().unwrap_or(""))
    }
}

/// The error fields of a streaming chunk. An error chunk is either nested
/// (`{"error": {...}}`) or flat (`{"object": "error", ...}`).
#[derive(Deserialize)]
pub struct StreamError {
    pub error: Option<serde_json::Value>,
    pub object: Option<String>,
}

impl StreamError {
    /// The error text if `chunk` is an error chunk.
    pub fn message(&self, chunk: impl AsRef<str>) -> Option<String> {
        match &self.error {
            Some(e) if !e.is_null() => Some(e.to_string()),
            _ if self.object.as_deref() == Some("error") => Some(chunk.as_ref().to_string()),
            _ => None,
        }
    }
}

/// Mark a finished stream as successful only if it produced output, ended
/// with `[DONE]` and carried no error, as the Python client does. A stream
/// that closes early can still deliver tokens and even a usage chunk.
pub fn finish_stream(
    output: &mut RequestFuncOutput,
    stream_error: Option<String>,
    first_token_received: bool,
    saw_done: bool,
) {
    if let Some(error) = stream_error {
        output.error = error;
    } else if !first_token_received {
        output.error = NO_VALID_CHUNK_ERROR.to_string();
    } else if !saw_done {
        output.error = "Stream ended without [DONE]. \
                        This response will be marked as failed!"
            .to_string();
    } else {
        output.success = true;
    }
}

#[derive(Deserialize)]
pub struct ChatChoice {
    pub delta: Option<ChatDelta>,
}

impl StreamChoice for ChatChoice {
    /// The opening role chunk and empty deltas carry no token.
    fn streamed_text(&self) -> Option<&str> {
        let delta = self.delta.as_ref().filter(|d| d.has_streamed_output())?;
        Some(delta.content.as_deref().unwrap_or(""))
    }
}

#[derive(Deserialize)]
pub struct ChatDelta {
    pub role: Option<String>,
    pub content: Option<String>,
    pub reasoning: Option<String>,
    /// Sent by SGLang, and by vLLM before vllm-project/vllm#27752.
    pub reasoning_content: Option<String>,
    pub tool_calls: Option<Vec<serde_json::Value>>,
    pub function_call: Option<serde_json::Value>,
}

impl ChatDelta {
    /// Whether this delta carries a generated token. Mirrors Python's
    /// `_choice_has_streamed_output` (vllm-project/vllm#62341).
    pub fn has_streamed_output(&self) -> bool {
        let non_empty = |s: &Option<String>| s.as_deref().is_some_and(|s| !s.is_empty());
        if non_empty(&self.content)
            || non_empty(&self.reasoning)
            || non_empty(&self.reasoning_content)
            || self.tool_calls.as_ref().is_some_and(|t| !t.is_empty())
            || self
                .function_call
                .as_ref()
                .and_then(|f| f.as_object())
                .is_some_and(|f| !f.is_empty())
        {
            return true;
        }
        // A generated token can decode to an empty string, e.g. a special token
        // under skip_special_tokens. Those chunks carry `content` and no `role`.
        // The opening metadata chunk carries `role`.
        self.content.as_deref() == Some("") && self.role.is_none()
    }
}

#[derive(Deserialize)]
pub struct ChunkUsage {
    pub completion_tokens: Option<u64>,
    pub prompt_tokens: Option<u64>,
    /// Present only when the server was started with
    /// `--enable-prompt-tokens-details`.
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

/// The prompt-token breakdown of one usage block.
#[derive(Deserialize)]
pub struct PromptTokensDetails {
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: Option<u64>,
}

impl ChunkUsage {
    /// Record the server-reported token counts on `output`. A zero
    /// `prompt_tokens` keeps the client estimate: some OpenAI-compatible
    /// servers send placeholder zeros in usage chunks.
    pub fn apply(&self, output: &mut RequestFuncOutput) {
        if let Some(ct) = self.completion_tokens {
            output.output_tokens = ct as usize;
        }
        if let Some(pt) = self.prompt_tokens.filter(|&pt| pt > 0) {
            output.prompt_len = pt as usize;
            output.server_prompt_tokens = Some(pt);
            // A cached count only means something next to the prompt count it
            // was served against, so it records only with this same chunk.
            output.cached_tokens = self
                .prompt_tokens_details
                .as_ref()
                .and_then(|details| details.cached_tokens)
                .filter(|&cached| cached <= pt);
        }
    }
}

use crate::cli::BackendKind;
use crate::error::Result;

/// Error for a 200 stream that never carried a token, shared by the streaming
/// backends so they report it the same way.
pub(crate) const NO_VALID_CHUNK_ERROR: &str =
    "Never received a valid chunk to calculate TTFT. This response will be marked as failed!";

/// Input for a single benchmark request.
#[derive(Debug, Clone)]
pub struct RequestFuncInput {
    pub prompt: Arc<str>,
    pub api_url: String,
    pub prompt_len: usize,
    pub output_len: usize,
    pub model: String,
    pub model_name: Option<String>,
    pub logprobs: Option<usize>,
    pub extra_headers: Option<HashMap<String, String>>,
    pub extra_body: Option<serde_json::Value>,
    pub ignore_eos: bool,
    pub request_id: Option<String>,
    /// Pre-built messages array for multi-turn conversations.
    /// When set, the chat backend uses this instead of building from `prompt`.
    pub messages: Option<serde_json::Value>,
    /// Pre-computed token IDs for this prompt.
    /// When set, the completions backend sends these directly via `prompt_token_ids`
    /// instead of the text `prompt`, skipping server-side tokenization.
    pub prompt_token_ids: Option<Arc<[u32]>>,
    /// Multimodal content as pre-serialized JSON fragments.
    /// When set, the chat backend concatenates these directly into the payload bytes,
    /// avoiding any parsing or deep-cloning of base64 image data.
    pub multi_modal_content: Option<Arc<[Arc<str>]>>,
    /// Complete pre-serialized chat `messages` array (--enable-multimodal-chat).
    /// When set, the chat backend splices it verbatim into the payload bytes,
    /// taking precedence over `messages`, `prompt`, and `multi_modal_content`.
    pub chat_messages_json: Option<Arc<str>>,
    /// Multiple text inputs for one request (pooling backends only):
    /// embeddings batch (`"input": [...]`) or rerank query+documents.
    pub prompt_list: Option<Arc<[Arc<str>]>>,
}

/// Output from a single benchmark request including timing metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestFuncOutput {
    pub generated_text: String,
    pub success: bool,
    pub latency: f64,
    pub output_tokens: usize,
    pub ttft: f64,
    pub itl: Vec<f64>,
    pub tpot: f64,
    pub prompt_len: usize,
    /// The server-reported `usage.prompt_tokens`, kept next to `prompt_len`
    /// because the latter falls back to the client estimate when a server sends
    /// no usage block (or a placeholder zero). Only an API count can anchor the
    /// prefix-cache metrics, so the provenance has to stay visible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_prompt_tokens: Option<u64>,
    /// Prompt tokens the server served from its prefix cache
    /// (`usage.prompt_tokens_details.cached_tokens`). `None` when the server did
    /// not report the breakdown, which is the case unless it runs with
    /// `--enable-prompt-tokens-details`, so `0` and "unknown" stay distinct.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    pub error: String,
    pub start_time: f64,
    pub server_queue_time: Option<f64>,
    pub server_ttft: Option<f64>,
    pub num_input_sequences: usize,
    /// Seconds between the scheduled arrival and the send, i.e. time spent
    /// waiting for a `--max-concurrency` slot.
    #[serde(default)]
    pub client_queue_time: f64,
}

impl Default for RequestFuncOutput {
    fn default() -> Self {
        Self {
            generated_text: String::new(),
            success: false,
            latency: 0.0,
            output_tokens: 0,
            ttft: 0.0,
            itl: Vec::new(),
            tpot: 0.0,
            prompt_len: 0,
            server_prompt_tokens: None,
            cached_tokens: None,
            error: String::new(),
            start_time: 0.0,
            server_queue_time: None,
            server_ttft: None,
            num_input_sequences: 1,
            client_queue_time: 0.0,
        }
    }
}

fn update_server_metrics(output: &mut RequestFuncOutput, metrics: Option<&serde_json::Value>) {
    let Some(metrics) = metrics.and_then(serde_json::Value::as_object) else {
        return;
    };

    let to_seconds = |name| {
        metrics
            .get(name)
            .and_then(serde_json::Value::as_f64)
            .map(|value| value / 1000.0)
    };

    output.server_queue_time = to_seconds("queue_time_ms");
    output.server_ttft = to_seconds("time_to_first_token_ms");
}

impl Default for RequestFuncInput {
    fn default() -> Self {
        Self {
            prompt: Arc::from(""),
            api_url: String::new(),
            prompt_len: 0,
            output_len: 0,
            model: String::new(),
            model_name: None,
            logprobs: None,
            extra_headers: None,
            extra_body: None,
            ignore_eos: false,
            request_id: None,
            messages: None,
            prompt_token_ids: None,
            multi_modal_content: None,
            chat_messages_json: None,
            prompt_list: None,
        }
    }
}

/// Enum dispatch for backend implementations (avoids async trait object issues).
#[derive(Clone)]
pub enum Backend {
    OpenAICompletions(openai_completions::OpenAICompletionsBackend),
    OpenAIChat(openai_chat::OpenAIChatBackend),
    OpenAIResponses(openai_responses::OpenAIResponsesBackend),
    Pooling(pooling::PoolingBackend),
}

impl Backend {
    /// Send a single request and collect timing metrics.
    pub async fn send_request(
        &self,
        input: &RequestFuncInput,
        client: &reqwest::Client,
    ) -> Result<RequestFuncOutput> {
        match self {
            Backend::OpenAICompletions(b) => b.send_request(input, client).await,
            Backend::OpenAIChat(b) => b.send_request(input, client).await,
            Backend::OpenAIResponses(b) => b.send_request(input, client).await,
            Backend::Pooling(b) => b.send_request(input, client).await,
        }
    }
}

/// Get a backend by kind.
pub fn get_backend(kind: BackendKind) -> Result<Backend> {
    match kind {
        BackendKind::Vllm | BackendKind::Openai => Ok(Backend::OpenAICompletions(
            openai_completions::OpenAICompletionsBackend,
        )),
        BackendKind::OpenaiChat => Ok(Backend::OpenAIChat(openai_chat::OpenAIChatBackend)),
        BackendKind::OpenaiResponses => Ok(Backend::OpenAIResponses(
            openai_responses::OpenAIResponsesBackend,
        )),
        kind if kind.is_pooling() => Ok(Backend::Pooling(pooling::PoolingBackend { kind })),
        _ => unreachable!(),
    }
}

/// Cached API key to avoid per-request env var syscall.
static API_KEY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();

fn cached_api_key() -> &'static Option<String> {
    API_KEY.get_or_init(|| std::env::var("OPENAI_API_KEY").ok())
}

/// Build common headers including auth and extras.
pub fn build_headers(
    content_type: Option<&str>,
    extra_headers: &Option<HashMap<String, String>>,
    request_id: &Option<String>,
) -> HashMap<String, String> {
    let mut headers = HashMap::new();

    if let Some(ct) = content_type {
        headers.insert("Content-Type".to_string(), ct.to_string());
    }

    if let Some(api_key) = cached_api_key() {
        headers.insert("Authorization".to_string(), format!("Bearer {api_key}"));
    }

    if let Some(extra) = extra_headers {
        headers.extend(extra.iter().map(|(k, v)| (k.clone(), v.clone())));
    }

    if let Some(rid) = request_id {
        headers.insert("x-request-id".to_string(), rid.clone());
    }

    headers
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A placeholder zero `prompt_tokens` must not replace the client estimate.
    #[test]
    fn chunk_usage_ignores_zero_prompt_tokens() {
        let mut output = RequestFuncOutput {
            prompt_len: 100,
            ..Default::default()
        };
        ChunkUsage {
            completion_tokens: Some(3),
            prompt_tokens: Some(0),
            prompt_tokens_details: None,
        }
        .apply(&mut output);
        assert_eq!((output.prompt_len, output.output_tokens), (100, 3));
    }

    #[test]
    fn test_update_server_metrics_converts_ms_to_seconds() {
        let chunk: StreamChunk<CompletionChoice> = serde_json::from_value(serde_json::json!({
            "metrics": {
                "queue_time_ms": 0.0,
                "time_to_first_token_ms": 1250.0,
            }
        }))
        .unwrap();
        let mut output = RequestFuncOutput::default();

        update_server_metrics(&mut output, chunk.metrics.as_ref());

        assert_eq!(output.server_queue_time, Some(0.0));
        assert_eq!(output.server_ttft, Some(1.25));
    }

    #[test]
    fn test_update_server_metrics_tolerates_unavailable_values() {
        for value in [
            serde_json::json!({}),
            serde_json::json!({"metrics": null}),
            serde_json::json!({"metrics": "invalid"}),
            serde_json::json!({"metrics": {"queue_time_ms": null}}),
        ] {
            let chunk: StreamChunk<ChatChoice> = serde_json::from_value(value).unwrap();
            let mut output = RequestFuncOutput::default();

            update_server_metrics(&mut output, chunk.metrics.as_ref());

            assert_eq!(output.server_queue_time, None);
            assert_eq!(output.server_ttft, None);
        }
    }

    #[test]
    fn test_update_server_metrics_handles_partial_metrics() {
        let metrics = serde_json::json!({"time_to_first_token_ms": 500.0});
        let mut output = RequestFuncOutput::default();

        update_server_metrics(&mut output, Some(&metrics));

        assert_eq!(output.server_queue_time, None);
        assert_eq!(output.server_ttft, Some(0.5));
    }

    /// The cache breakdown rides along with the prompt count it describes.
    #[test]
    fn chunk_usage_records_cached_tokens() {
        let usage: ChunkUsage = serde_json::from_value(serde_json::json!({
            "completion_tokens": 2,
            "prompt_tokens": 4096,
            "prompt_tokens_details": {"cached_tokens": 4095},
        }))
        .unwrap();
        let mut output = RequestFuncOutput::default();
        usage.apply(&mut output);
        assert_eq!(output.prompt_len, 4096);
        assert_eq!(output.cached_tokens, Some(4095));
    }

    /// No breakdown in usage means unknown, not zero: servers report it only
    /// with `--enable-prompt-tokens-details`.
    #[test]
    fn chunk_usage_without_details_leaves_cached_tokens_unknown() {
        let usage: ChunkUsage = serde_json::from_value(serde_json::json!({
            "completion_tokens": 2,
            "prompt_tokens": 4096,
        }))
        .unwrap();
        let mut output = RequestFuncOutput::default();
        usage.apply(&mut output);
        assert_eq!(output.cached_tokens, None);
    }

    /// A cached count larger than the prompt it covers cannot be true, so the
    /// request stays unknown instead of poisoning the hit rate.
    #[test]
    fn chunk_usage_rejects_cached_tokens_above_prompt_tokens() {
        let usage: ChunkUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 200},
        }))
        .unwrap();
        let mut output = RequestFuncOutput::default();
        usage.apply(&mut output);
        assert_eq!(output.prompt_len, 100);
        assert_eq!(output.cached_tokens, None);
    }

    /// A placeholder zero prompt count cannot anchor the breakdown either.
    #[test]
    fn chunk_usage_ignores_details_without_positive_prompt_tokens() {
        let usage: ChunkUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 0,
            "prompt_tokens_details": {"cached_tokens": 0},
        }))
        .unwrap();
        let mut output = RequestFuncOutput {
            prompt_len: 100,
            ..Default::default()
        };
        usage.apply(&mut output);
        assert_eq!((output.prompt_len, output.cached_tokens), (100, None));
    }

    /// Stream cases shared with the Python client, which runs the same file in
    /// `tests/benchmarks/test_stream_conformance.py`.
    const STREAM_CASES: &str = include_str!("../../../../../tests/benchmarks/stream_cases.json");

    /// Accept one request on a local socket, read it to its end and let
    /// `respond` write the raw HTTP response. Shared by the backend tests.
    pub(super) fn spawn_server(
        respond: impl FnOnce(&mut std::net::TcpStream) + Send + 'static,
    ) -> std::net::SocketAddr {
        use std::io::{BufRead, BufReader, Read};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut content_length = 0;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap() == 0 {
                    return;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_length = v.trim().parse().unwrap();
                }
                if line == "\r\n" {
                    break;
                }
            }
            reader.read_exact(&mut vec![0; content_length]).unwrap();
            respond(&mut stream);
        });
        addr
    }

    /// Serve the chunks as one HTTP chunk each, all in a single write, then
    /// close. Hyper never reads past the end of an HTTP chunk but can split
    /// one into several reads, so the reads need not match the fixture's.
    fn spawn_case_server(chunks: Vec<Vec<u8>>) -> std::net::SocketAddr {
        use std::io::Write;

        spawn_server(move |stream| {
            let mut response = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                                 transfer-encoding: chunked\r\nconnection: close\r\n\r\n"
                .to_vec();
            for chunk in chunks {
                response.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
                response.extend_from_slice(&chunk);
                response.extend_from_slice(b"\r\n");
            }
            response.extend_from_slice(b"0\r\n\r\n");
            stream.write_all(&response).unwrap();
        })
    }

    fn case_chunks(case: &serde_json::Value) -> Vec<Vec<u8>> {
        let strings = |key: &str| -> Vec<&str> {
            case[key].as_array().unwrap().iter().map(|c| c.as_str().unwrap()).collect()
        };
        if case.get("chunks_hex").is_some() {
            let byte = |h: &str, i: usize| u8::from_str_radix(&h[i..i + 2], 16).unwrap();
            strings("chunks_hex")
                .into_iter()
                .map(|h| (0..h.len()).step_by(2).map(|i| byte(h, i)).collect())
                .collect()
        } else {
            strings("chunks").into_iter().map(|c| c.as_bytes().to_vec()).collect()
        }
    }

    fn case_observed(output: &RequestFuncOutput) -> serde_json::Value {
        serde_json::json!({
            "success": output.success,
            "itl": output.itl.len(),
            "text": output.generated_text,
            "output_tokens": output.output_tokens,
            "prompt_len": output.prompt_len,
            "error": output.error,
        })
    }

    fn case_mismatches(expect: &serde_json::Value, got: &serde_json::Value) -> Vec<String> {
        let error = got["error"].as_str().unwrap();
        let mut bad = Vec::new();
        for (key, want) in expect.as_object().unwrap() {
            if key == "error_contains" {
                if !error.contains(want.as_str().unwrap()) {
                    bad.push(format!("error {error:?} lacks {want}"));
                }
            } else if key != "success" && expect["success"] == false {
                continue;
            } else if &got[key] != want {
                bad.push(format!("{key}: got {}, want {want}", got[key]));
            }
        }
        bad
    }

    /// The `known_gap` entry `got` that describes this output.
    fn case_gap_got(expect: &serde_json::Value, got: &serde_json::Value) -> serde_json::Value {
        let fields = ["itl", "text", "output_tokens", "prompt_len"];
        let mut record = serde_json::Map::new();
        if got["success"] == true && expect["success"] == false {
            record.insert("success".into(), true.into());
            for key in fields {
                record.insert(key.into(), got[key].clone());
            }
        } else if got["success"] == false {
            record.insert("success".into(), false.into());
        } else {
            for key in fields {
                if expect.get(key).is_some_and(|want| &got[key] != want) {
                    record.insert(key.into(), got[key].clone());
                }
            }
        }
        record.into()
    }

    fn case_gap_expect(
        expect: &serde_json::Value,
        gap_got: &serde_json::Value,
    ) -> serde_json::Value {
        let mut merged = expect.as_object().unwrap().clone();
        merged.extend(gap_got.as_object().unwrap().clone());
        merged.remove("error_contains");
        merged.into()
    }

    fn case_input(api_url: String) -> RequestFuncInput {
        RequestFuncInput {
            prompt: Arc::from("hello"),
            api_url,
            model: "test-model".to_string(),
            // The client-side estimate; a case expects another value only
            // when the stream reports usage.
            prompt_len: 100,
            output_len: 3,
            ..Default::default()
        }
    }

    /// Hand the chunks to the backend's stream reader, one `add_chunk` call
    /// per chunk, without a socket.
    async fn feed_case(backend: &str, chunks: Vec<Vec<u8>>) -> serde_json::Value {
        let input = case_input(String::new());
        let body = futures::stream::iter(chunks.into_iter().map(Ok::<_, std::convert::Infallible>));
        let st = std::time::Instant::now();
        let mut output = RequestFuncOutput {
            prompt_len: input.prompt_len,
            ..Default::default()
        };
        match backend {
            "openai" => {
                streaming::read_stream::<CompletionChoice, _, _, _>(body, &mut output, st).await
            }
            "openai-chat" => {
                streaming::read_stream::<ChatChoice, _, _, _>(body, &mut output, st).await
            }
            "openai-responses" => output = openai_responses::read_stream(body, &input, st).await,
            other => panic!("unknown backend {other}"),
        }
        case_observed(&output)
    }

    #[tokio::test]
    async fn test_stream_cases() {
        let cases: Vec<serde_json::Value> = serde_json::from_str(STREAM_CASES).unwrap();
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut failures = Vec::new();

        for case in &cases {
            let name = case["name"].as_str().unwrap();
            let backend = case["backend"].as_str().unwrap();
            let (kind, path) = match backend {
                "openai" => (BackendKind::Openai, "/v1/completions"),
                "openai-chat" => (BackendKind::OpenaiChat, "/v1/chat/completions"),
                "openai-responses" => (BackendKind::OpenaiResponses, "/v1/responses"),
                other => panic!("{name}: unknown backend {other}"),
            };
            let chunks = case_chunks(case);
            let got = feed_case(backend, chunks.clone()).await;

            // The same case through reqwest and a local socket, unless the
            // result changes when the whole stream arrives in one read or one
            // byte per read: the socket does not keep the fixture's split.
            let joined = chunks.concat();
            let whole = feed_case(backend, vec![joined.clone()]).await;
            let bytewise = feed_case(backend, joined.iter().map(|b| vec![*b]).collect()).await;
            if whole == got && bytewise == got {
                let input = case_input(format!("http://{}{path}", spawn_case_server(chunks)));
                let output =
                    get_backend(kind).unwrap().send_request(&input, &client).await.unwrap();
                let over_socket = case_observed(&output);
                if over_socket != got {
                    failures.push(format!(
                        "{name}: over a socket got {over_socket}, fed directly {got}"
                    ));
                }
            }

            let bad = case_mismatches(&case["expect"], &got);

            match case["known_gap"].get("rust") {
                None if !bad.is_empty() => failures.push(format!("{name}: {}", bad.join("; "))),
                None => {}
                // Strict: closing the gap must also remove it from the case file.
                Some(gap) if bad.is_empty() => failures.push(format!(
                    "{name}: rust now meets this case; drop its known_gap ({})",
                    gap["pr"]
                )),
                // Every field the gap does not name must still match `expect`.
                Some(gap)
                    if !case_mismatches(&case_gap_expect(&case["expect"], &gap["got"]), &got)
                        .is_empty() =>
                {
                    failures.push(format!(
                        "{name}: known_gap.rust.got no longer matches ({}); got\t{}",
                        gap["pr"],
                        case_gap_got(&case["expect"], &got)
                    ))
                }
                Some(_) => {}
            }
        }
        assert!(failures.is_empty(), "\n{}", failures.join("\n"));
    }
}
