// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::time::Instant;

use futures::{Stream, StreamExt};

use super::streaming::{StreamedResponseHandler, sse_data};
use super::{
    ChatChunk, RequestFuncInput, RequestFuncOutput, build_headers, finish_stream,
    update_server_metrics,
};
use crate::error::Result;

/// Backend for OpenAI Chat Completions API (/v1/chat/completions).
#[derive(Clone)]
pub struct OpenAIChatBackend;

impl OpenAIChatBackend {
    pub async fn send_request(
        &self,
        input: &RequestFuncInput,
        client: &reqwest::Client,
    ) -> Result<RequestFuncOutput> {
        // Content-Type is set below by `.json()` / `.header()`; keep it out of
        // headers_map to avoid a duplicate that strict gateways reject.
        let headers_map = build_headers(None, &input.extra_headers, &input.request_id);

        let mut output = RequestFuncOutput {
            prompt_len: input.prompt_len,
            itl: Vec::with_capacity(input.output_len.max(1)),
            ..Default::default()
        };

        let st = Instant::now();

        // Build request: use zero-copy raw JSON for multimodal, serde_json for text-only
        let mut request =
            if input.multi_modal_content.is_some() || input.chat_messages_json.is_some() {
                let payload_bytes = build_mm_payload(input);
                client
                    .post(&input.api_url)
                    .header("content-type", "application/json")
                    .body(payload_bytes)
            } else {
                let payload = build_text_payload(input);
                client.post(&input.api_url).json(&payload)
            };
        for (k, v) in &headers_map {
            request = request.header(k, v);
        }

        match request.send().await {
            Ok(response) => {
                if response.status().is_success() {
                    read_stream(response.bytes_stream(), &mut output, st).await;
                } else {
                    let status = response.status();
                    let body = response.text().await.unwrap_or_default();
                    output.error = if body.is_empty() {
                        format!("HTTP {status}")
                    } else {
                        format!("HTTP {status}: {body}")
                    };
                    output.success = false;
                }
            }
            Err(e) => {
                output.success = false;
                output.error = format!("{e:#}");
            }
        }

        Ok(output)
    }
}

/// Read a chat completions SSE body into `output`, one `add_chunk` call per
/// stream item. `send_request` passes the response body; tests pass recorded
/// chunks directly.
pub(super) async fn read_stream<S, B, E>(mut stream: S, output: &mut RequestFuncOutput, st: Instant)
where
    S: Stream<Item = std::result::Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::fmt::Display,
{
    let mut handler = StreamedResponseHandler::new();
    let mut most_recent_timestamp = st;
    let mut generated_text = String::new();
    let mut first_token_received = false;
    let mut saw_done = false;
    let mut error = None;

    while let Some(chunk_result) = stream.next().await {
        let chunk_bytes = match chunk_result {
            Ok(b) => b,
            Err(e) => {
                output.success = false;
                output.error = format!("Stream error: {e}");
                return;
            }
        };

        let messages = handler.add_chunk(chunk_bytes.as_ref());
        for message in messages {
            // Take the data: line of each event, which may carry other
            // fields (Dynamo sends "event: message\ndata: {...}").
            // Comments and other events without data are skipped.
            let Some(chunk) = sse_data(message) else {
                continue;
            };

            if chunk == "[DONE]" {
                saw_done = true;
                continue;
            }

            let timestamp = Instant::now();

            let data: ChatChunk = match serde_json::from_str(&chunk) {
                Ok(d) => d,
                Err(_) => continue,
            };

            if let Some(e) = data.stream_error.message(chunk) {
                error = Some(e);
                continue;
            }

            update_server_metrics(output, data.metrics.as_ref());

            // The opening role chunk and empty deltas carry no
            // token, so they set neither TTFT nor an ITL sample.
            if let Some(delta) = data
                .choices
                .first()
                .and_then(|c| c.delta.as_ref())
                .filter(|d| d.has_streamed_output())
            {
                let content = delta.content.as_deref().unwrap_or("");

                if !first_token_received {
                    first_token_received = true;
                    output.ttft = timestamp.duration_since(st).as_secs_f64();
                } else {
                    output.itl.push(timestamp.duration_since(most_recent_timestamp).as_secs_f64());
                }

                generated_text.push_str(content);
                // Only token chunks advance the request end;
                // the trailing usage chunk carries no token.
                most_recent_timestamp = timestamp;
            }
            // Separate `if` (not `else if`) — Dynamo may send
            // both choices and usage in the same chunk.
            if let Some(usage) = &data.usage {
                usage.apply(output);
            }
        }
    }

    output.generated_text = generated_text;
    finish_stream(output, error, first_token_received, saw_done);
    output.latency = most_recent_timestamp.duration_since(st).as_secs_f64();
}

/// Build a JSON payload for text-only (non-multimodal) requests using serde_json.
fn build_text_payload(input: &RequestFuncInput) -> serde_json::Value {
    let model = input.model_name.as_deref().unwrap_or(&input.model);

    let messages = if let Some(ref msgs) = input.messages {
        msgs.clone()
    } else {
        let content = serde_json::json!([
            {"type": "text", "text": input.prompt}
        ]);
        serde_json::json!([{"role": "user", "content": content}])
    };

    let mut payload = serde_json::json!({
        "model": model,
        "messages": messages,
        "max_completion_tokens": input.output_len,
        "stream": true,
        "stream_options": {
            "include_usage": true,
        },
    });

    if input.ignore_eos {
        payload["ignore_eos"] = serde_json::json!(true);
    }
    if let Some(serde_json::Value::Object(map)) = input.extra_body.as_ref() {
        for (k, v) in map {
            payload[k] = v.clone();
        }
    }

    payload
}

/// Build the JSON payload as raw bytes for multimodal requests.
///
/// This is the zero-copy fast path: pre-serialized mm content fragments
/// (each ~200KB+ of base64 image data) are concatenated directly into the
/// output buffer without being parsed, cloned, or re-serialized.
///
/// Saves ~200KB of allocation + copy per image per request compared to
/// the serde_json::Value approach.
fn build_mm_payload(input: &RequestFuncInput) -> Vec<u8> {
    let model = input.model_name.as_deref().unwrap_or(&input.model);

    // Estimate total size: JSON overhead (~300 bytes) + prompt + mm fragments
    let mm_total: usize = input
        .multi_modal_content
        .as_ref()
        .map(|mm| mm.iter().map(|f| f.len() + 1).sum())
        .unwrap_or(0)
        + input.chat_messages_json.as_ref().map_or(0, |m| m.len());
    let estimated = 512 + input.prompt.len() * 2 + mm_total;
    let mut json = String::with_capacity(estimated);

    // {"model": <model>
    json.push_str(r#"{"model":"#);
    // serde_json::to_string on &str produces a JSON-escaped quoted string
    json.push_str(&serde_json::to_string(model).unwrap());

    json.push_str(r#","messages":"#);
    if let Some(ref msgs) = input.chat_messages_json {
        // --enable-multimodal-chat: the dataset pre-built the full messages
        // array (text + mm parts); splice it verbatim.
        json.push_str(msgs);
    } else {
        let mm = input.multi_modal_content.as_ref().unwrap();

        // [{"role":"user","content":[ <text part>
        json.push_str(r#"[{"role":"user","content":[{"type":"text","text":""#);
        // JSON-escape the prompt text (handles \n, \t, unicode, quotes)
        push_json_escaped_str(&mut json, &input.prompt);
        json.push_str(r#""}"#);

        // ,<mm fragment 1>,<mm fragment 2>,...
        for fragment in mm.iter() {
            json.push(',');
            json.push_str(fragment);
        }

        // Close content, message, messages
        json.push_str(r#"]}]"#);
    }

    // ,"max_completion_tokens": N, "stream": true, ...
    json.push_str(r##","max_completion_tokens":"##);
    json.push_str(&input.output_len.to_string());
    json.push_str(r##","stream":true,"stream_options":{"include_usage":true}"##);

    if input.ignore_eos {
        json.push_str(r#","ignore_eos":true"#);
    }

    // Merge extra_body key-value pairs, skipping keys already set above
    if let Some(serde_json::Value::Object(map)) = input.extra_body.as_ref() {
        for (k, v) in map {
            match k.as_str() {
                "model"
                | "messages"
                | "max_completion_tokens"
                | "stream"
                | "stream_options"
                | "ignore_eos" => continue,
                _ => {
                    json.push(',');
                    json.push_str(&serde_json::to_string(k).unwrap());
                    json.push(':');
                    json.push_str(&serde_json::to_string(v).unwrap());
                }
            }
        }
    }

    json.push('}');
    json.into_bytes()
}

/// Write a JSON-escaped string (without surrounding quotes) into the buffer.
///
/// Handles: `\n`, `\r`, `\t`, `\\`, `\"`, and control characters.
/// This avoids the allocation of `serde_json::to_string` which produces
/// a new String with surrounding quotes.
fn push_json_escaped_str(buf: &mut String, s: &str) {
    use std::fmt::Write;
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str(r#"\""#),
            '\\' => buf.push_str(r"\\"),
            '\n' => buf.push_str(r"\n"),
            '\r' => buf.push_str(r"\r"),
            '\t' => buf.push_str(r"\t"),
            c if c.is_control() => {
                // \uXXXX escape for control characters
                for unit in c.encode_utf16(&mut [0; 2]) {
                    write!(buf, "\\u{unit:04x}").unwrap();
                }
            }
            c => buf.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::backends::NO_VALID_CHUNK_ERROR;

    fn mm_input() -> RequestFuncInput {
        let frag: Arc<str> =
            Arc::from(r#"{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AAAA"}}"#);
        RequestFuncInput {
            prompt: Arc::from("hello \"world\"\nline2"),
            model: "test-model".to_string(),
            output_len: 128,
            multi_modal_content: Some(Arc::from(vec![frag])),
            ..Default::default()
        }
    }

    /// Regression test: the assembled multimodal payload must be valid JSON
    /// (the text part once shipped without its opening quote — a raw-string
    /// delimiter eating the trailing `"` in `"text":"`).
    #[test]
    fn test_build_mm_payload_is_valid_json() {
        let payload = build_mm_payload(&mm_input());
        let v: serde_json::Value =
            serde_json::from_slice(&payload).expect("mm payload must be valid JSON");
        assert_eq!(v["model"], "test-model");
        assert_eq!(v["messages"][0]["role"], "user");
        let content = v["messages"][0]["content"].as_array().unwrap();
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[0]["text"], "hello \"world\"\nline2");
        assert_eq!(content[1]["type"], "image_url");
        assert_eq!(v["max_completion_tokens"], 128);
        assert_eq!(v["stream"], true);
        assert_eq!(v["stream_options"]["include_usage"], true);
    }

    /// --enable-multimodal-chat (dataset pre-built messages) must produce a
    /// payload semantically identical to the fragment-assembly path.
    #[test]
    fn test_chat_messages_json_path_equivalent_to_fragment_path() {
        let base = mm_input();
        let fragment_payload = build_mm_payload(&base);

        let mut chat = base.clone();
        let mm = chat.multi_modal_content.take().unwrap();
        let msgs = crate::datasets::random_mm::build_chat_messages_json(&chat.prompt, Some(&mm));
        chat.chat_messages_json = Some(Arc::from(msgs.as_str()));
        let chat_payload = build_mm_payload(&chat);

        let a: serde_json::Value = serde_json::from_slice(&fragment_payload).unwrap();
        let b: serde_json::Value = serde_json::from_slice(&chat_payload).unwrap();
        assert_eq!(a, b);
    }

    /// Serve one streaming chat response over a raw socket: `num_tokens`
    /// content chunks back-to-back, then `usage_delay` of silence, then the
    /// choice-less usage chunk and `[DONE]`. Returns the endpoint URL.
    fn spawn_sse_server(
        num_tokens: usize,
        usage_delay: std::time::Duration,
        prompt_tokens: Option<u64>,
    ) -> String {
        let prompt_tokens =
            prompt_tokens.map_or(String::new(), |pt| format!(",\"prompt_tokens\":{pt}"));
        let mut events = vec![r#"{"choices":[{"delta":{"content":"a"}}]}"#.to_string(); num_tokens];
        events.push(format!(
            "{{\"choices\":[],\"usage\":{{\"completion_tokens\":{num_tokens}{prompt_tokens}}}}}"
        ));
        spawn_scripted_sse_server(events, num_tokens, usage_delay)
    }

    /// Serve `events` as `data:` messages, sleeping `delay` before event
    /// `delay_at`, then `[DONE]`. Returns the endpoint URL.
    fn spawn_scripted_sse_server(
        events: Vec<String>,
        delay_at: usize,
        delay: std::time::Duration,
    ) -> String {
        spawn_sse_server_with_body(move |stream| {
            use std::io::Write;

            let mut send = |s: &str| {
                stream.write_all(s.as_bytes()).unwrap();
                stream.flush().unwrap();
            };
            send("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n");
            for (i, event) in events.iter().enumerate() {
                if i == delay_at {
                    std::thread::sleep(delay);
                }
                send(&format!("data: {event}\n\n"));
            }
            send("data: [DONE]\n\n");
        })
    }

    fn spawn_sse_server_with_body(
        write_body: impl FnOnce(&mut std::net::TcpStream) + Send + 'static,
    ) -> String {
        use std::io::{BufRead, BufReader, Read};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut content_length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_length = v.trim().parse().unwrap();
                }
                if line == "\r\n" {
                    break;
                }
            }
            reader.read_exact(&mut vec![0; content_length]).unwrap();

            write_body(&mut stream);
        });
        format!("http://{addr}/v1/chat/completions")
    }

    #[tokio::test]
    async fn test_streaming_backends_preserve_transport_chunk_whitespace() {
        use std::io::Write;

        use crate::backends::get_backend;
        use crate::cli::BackendKind;

        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap();
        for line_ending in ["\n", "\r\n", "\r"] {
            for kind in [BackendKind::Openai, BackendKind::OpenaiChat] {
                let api_url = spawn_sse_server_with_body(move |stream| {
                    stream.write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n").unwrap();
                    for chunk in [
                        "data: {\"choices\":[{\"text\":\"leading ",
                        " ",
                        "trailing\",\"delta\":{\"content\":\"leading ",
                        " ",
                        "trailing\"}}]}",
                        "\n",
                        "\n",
                        "event: message\ndata: {\"choices\":[{\"text\":\"!\",\"delta\":{\"content\":\"!\"}}]}\n\n",
                        "data: {\"choices\":[],\"usage\":{\"completion_tokens\":2}}\n\n",
                        "data: [DONE]\n\n",
                    ] {
                        let chunk = chunk.replace('\n', line_ending);
                        write!(stream, "{:x}\r\n{chunk}\r\n", chunk.len()).unwrap();
                    }
                    stream.write_all(b"0\r\n\r\n").unwrap();
                });
                let input = RequestFuncInput {
                    api_url,
                    model: "test-model".to_string(),
                    output_len: 2,
                    ..Default::default()
                };
                let output =
                    get_backend(kind).unwrap().send_request(&input, &client).await.unwrap();
                assert!(output.success, "{}", output.error);
                assert_eq!(output.generated_text, "leading  trailing!");
                assert_eq!(output.output_tokens, 2);
                assert_eq!(output.itl.len(), 1);
            }
        }
    }

    #[tokio::test]
    async fn test_streaming_backends_preserve_data_with_comments() {
        use std::io::Write;

        use crate::backends::get_backend;
        use crate::cli::BackendKind;

        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap();
        for kind in [BackendKind::Openai, BackendKind::OpenaiChat] {
            for (events, text, tokens, itl_count) in [
                (
                    concat!(
                        ": heartbeat\n\n",
                        ": content\ndata: {\"choices\":[{\"text\":\"hi\",\"delta\":{\"content\":\"hi\"}}]}\n\n",
                        "event: message\ndata: {\"choices\":[{\"text\":\"!\",\"delta\":{\"content\":\"!\"}}]}\n: trailing\n\n",
                        "data: {\"choices\":[],\"usage\":{\"completion_tokens\":3}}\n\n",
                        ": heartbeat\n\n",
                    ),
                    "hi!",
                    3,
                    1,
                ),
                (
                    concat!(
                        "data: {\"choices\":[{\"text\":\"hi\",\"delta\":{\"content\":\"hi\"}}]}\n\n",
                        ": usage\nevent: message\ndata: {\"choices\":[],\"usage\":{\"completion_tokens\":7}}\n\n",
                        ": heartbeat\n\n",
                    ),
                    "hi",
                    7,
                    0,
                ),
            ] {
                let api_url = spawn_sse_server_with_body(move |stream| {
                    write!(stream, "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n{events}data: [DONE]\n\n").unwrap();
                });
                let input = RequestFuncInput {
                    api_url,
                    model: "test-model".to_string(),
                    output_len: tokens,
                    ..Default::default()
                };
                let output =
                    get_backend(kind).unwrap().send_request(&input, &client).await.unwrap();
                assert!(output.success, "{kind:?}: {}", output.error);
                assert_eq!(output.generated_text, text, "{kind:?}");
                assert_eq!(output.output_tokens, tokens, "{kind:?}");
                assert_eq!(output.itl.len(), itl_count, "{kind:?}");
            }
        }
    }

    async fn run_chat(events: &[&str]) -> RequestFuncOutput {
        let input = RequestFuncInput {
            api_url: spawn_scripted_sse_server(
                events.iter().map(|e| e.to_string()).collect(),
                usize::MAX,
                std::time::Duration::ZERO,
            ),
            model: "test-model".to_string(),
            output_len: 3,
            ..Default::default()
        };
        OpenAIChatBackend.send_request(&input, &reqwest::Client::new()).await.unwrap()
    }

    const ROLE: &str = r#"{"choices":[{"delta":{"role":"assistant","content":""}}]}"#;
    const TOKEN: &str = r#"{"choices":[{"delta":{"content":"a"}}]}"#;
    const USAGE: &str = r#"{"choices":[],"usage":{"completion_tokens":3}}"#;

    /// The opening role chunk carries no token, so it must not set TTFT or add
    /// an ITL sample. Mirrors vllm-project/vllm#62341.
    #[tokio::test]
    async fn test_role_chunk_is_not_a_streamed_output() {
        let output = run_chat(&[ROLE, TOKEN, TOKEN, TOKEN, USAGE]).await;

        assert!(output.success, "{}", output.error);
        assert_eq!(output.itl.len(), 2);
        assert_eq!(output.generated_text, "aaa");
    }

    #[tokio::test]
    async fn test_empty_delta_adds_no_interval() {
        let empty = r#"{"choices":[{"delta":{}}]}"#;
        let output = run_chat(&[TOKEN, empty, TOKEN, TOKEN, USAGE]).await;

        assert!(output.success, "{}", output.error);
        assert_eq!(output.itl.len(), 2);
    }

    /// A token that renders as an empty string is still a token.
    #[tokio::test]
    async fn test_empty_string_token_is_counted() {
        let empty_token = r#"{"choices":[{"delta":{"content":""}}]}"#;
        let output = run_chat(&[ROLE, TOKEN, empty_token, TOKEN, USAGE]).await;

        assert!(output.success, "{}", output.error);
        assert_eq!(output.itl.len(), 2);
    }

    #[tokio::test]
    async fn test_reasoning_and_tool_call_deltas_are_streamed_outputs() {
        let reasoning = r#"{"choices":[{"delta":{"reasoning":"hmm"}}]}"#;
        let reasoning_content = r#"{"choices":[{"delta":{"reasoning_content":"hmm"}}]}"#;
        let tool_call = r#"{"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}"#;
        let output = run_chat(&[ROLE, reasoning, reasoning_content, tool_call, TOKEN, USAGE]).await;

        assert!(output.success, "{}", output.error);
        assert_eq!(output.itl.len(), 3);
        assert_eq!(output.generated_text, "a");
    }

    /// The trailing usage chunk carries no token, so it must not extend the
    /// request's end: `latency - ttft` has to equal `sum(itl)`, otherwise
    /// E2EL and TPOT absorb whatever gap precedes the usage chunk. Mirrors the
    /// Python fix in vllm-project/vllm#55508.
    #[tokio::test]
    async fn test_usage_chunk_does_not_extend_latency() {
        // The gap before the usage chunk is the quantity under test, so a
        // real delay is needed here; there is no observable event to wait on.
        let usage_delay = std::time::Duration::from_millis(150);
        let input = RequestFuncInput {
            api_url: spawn_sse_server(3, usage_delay, None),
            model: "test-model".to_string(),
            output_len: 3,
            ..Default::default()
        };

        let output = OpenAIChatBackend.send_request(&input, &reqwest::Client::new()).await.unwrap();

        assert!(output.success, "{}", output.error);
        assert_eq!(output.output_tokens, 3);
        assert_eq!(output.itl.len(), 2);
        let decode_time = output.latency - output.ttft;
        let itl_sum: f64 = output.itl.iter().sum();
        assert!(
            (decode_time - itl_sum).abs() < 1e-6,
            "latency - ttft ({decode_time}s) != sum(itl) ({itl_sum}s)"
        );
    }

    /// A clean 200 stream that never carries a token must fail, as in the
    /// completions backend and Python; otherwise it counts as a success with
    /// zero TTFT and E2EL.
    #[tokio::test]
    async fn test_tokenless_stream_is_failed() {
        let input = RequestFuncInput {
            api_url: spawn_sse_server(0, std::time::Duration::ZERO, None),
            model: "test-model".to_string(),
            output_len: 3,
            ..Default::default()
        };

        let output = OpenAIChatBackend.send_request(&input, &reqwest::Client::new()).await.unwrap();

        assert!(!output.success);
        assert_eq!(output.error, NO_VALID_CHUNK_ERROR);
    }

    /// What vLLM actually streams when it generates nothing: the opening role
    /// chunk, then usage. The role chunk carries no token, so this must fail too.
    #[tokio::test]
    async fn test_role_only_stream_is_failed() {
        let output = run_chat(&[ROLE, USAGE]).await;
        assert!(!output.success);
        assert_eq!(output.error, NO_VALID_CHUNK_ERROR);
    }

    /// ignore_eos and extra_body must survive the raw-splice path.
    #[test]
    fn test_mm_payload_tail_fields() {
        let mut input = mm_input();
        input.ignore_eos = true;
        input.extra_body = Some(serde_json::json!({"temperature": 0.5, "stream": false}));
        let v: serde_json::Value = serde_json::from_slice(&build_mm_payload(&input)).unwrap();
        assert_eq!(v["ignore_eos"], true);
        assert_eq!(v["temperature"], 0.5);
        // keys already set above must not be overridden by extra_body
        assert_eq!(v["stream"], true);
    }

    /// The server's `usage.prompt_tokens` replaces the client-side estimate,
    /// so input-token totals count what the server actually processed
    /// (chat template, multimodal tokens). Mirrors Python #38654.
    #[tokio::test]
    async fn test_usage_prompt_tokens_override_prompt_len() {
        let input = RequestFuncInput {
            api_url: spawn_sse_server(3, std::time::Duration::ZERO, Some(128)),
            model: "test-model".to_string(),
            prompt_len: 100,
            output_len: 3,
            ..Default::default()
        };

        let output = OpenAIChatBackend.send_request(&input, &reqwest::Client::new()).await.unwrap();

        assert!(output.success, "{}", output.error);
        assert_eq!(output.prompt_len, 128);
    }

    /// Servers that omit `usage.prompt_tokens` keep the client-side estimate,
    /// and `completion_tokens` is still recorded.
    #[tokio::test]
    async fn test_missing_prompt_tokens_keeps_client_prompt_len() {
        let input = RequestFuncInput {
            api_url: spawn_sse_server(3, std::time::Duration::ZERO, None),
            model: "test-model".to_string(),
            prompt_len: 100,
            output_len: 3,
            ..Default::default()
        };

        let output = OpenAIChatBackend.send_request(&input, &reqwest::Client::new()).await.unwrap();

        assert!(output.success, "{}", output.error);
        assert_eq!(output.prompt_len, 100);
        assert_eq!(output.output_tokens, 3);
    }

    /// The trailing usage chunk of a chat stream carries the prefix-cache
    /// breakdown, which is what the multi-turn workload needs to see reused
    /// history.
    #[tokio::test]
    async fn test_usage_chunk_reports_cached_tokens() {
        use std::io::Write;

        let input = RequestFuncInput {
            api_url: spawn_sse_server_with_body(|stream| {
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n\
                     data: {{\"choices\":[{{\"delta\":{{\"content\":\"a\"}}}}]}}\n\n\
                     data: {{\"choices\":[],\"usage\":{{\"completion_tokens\":1,\
                     \"prompt_tokens\":4128,\
                     \"prompt_tokens_details\":{{\"cached_tokens\":4096}}}}}}\n\n\
                     data: [DONE]\n\n"
                )
                .unwrap();
            }),
            model: "test-model".to_string(),
            prompt_len: 4096,
            output_len: 1,
            ..Default::default()
        };

        let output = OpenAIChatBackend.send_request(&input, &reqwest::Client::new()).await.unwrap();

        assert!(output.success, "{}", output.error);
        assert_eq!(output.server_prompt_tokens, Some(4128));
        assert_eq!(output.cached_tokens, Some(4096));
    }

    /// Without `--enable-prompt-tokens-details` the usage chunk has no
    /// breakdown, so the cache stays unknown instead of reading as a 0% hit.
    #[tokio::test]
    async fn test_usage_chunk_without_details_leaves_cached_tokens_unknown() {
        use std::io::Write;

        let input = RequestFuncInput {
            api_url: spawn_sse_server_with_body(|stream| {
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n\
                     data: {{\"choices\":[{{\"delta\":{{\"content\":\"a\"}}}}]}}\n\n\
                     data: {{\"choices\":[],\"usage\":{{\"completion_tokens\":1,\
                     \"prompt_tokens\":4128}}}}\n\n\
                     data: [DONE]\n\n"
                )
                .unwrap();
            }),
            model: "test-model".to_string(),
            prompt_len: 4096,
            output_len: 1,
            ..Default::default()
        };

        let output = OpenAIChatBackend.send_request(&input, &reqwest::Client::new()).await.unwrap();

        assert!(output.success, "{}", output.error);
        assert_eq!(output.server_prompt_tokens, Some(4128));
        assert_eq!(output.cached_tokens, None);
    }
}
