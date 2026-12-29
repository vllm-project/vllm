// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::borrow::Cow;
use std::time::Instant;

use futures::{Stream, StreamExt};
use serde::de::DeserializeOwned;

use super::{RequestFuncOutput, StreamChoice, StreamChunk, finish_stream, update_server_metrics};

/// SSE streaming response handler.
///
/// Accumulates incoming byte chunks and extracts complete SSE messages.
/// Derived from Python's `StreamedResponseHandler` in endpoint_request_func.py,
/// but not identical: CR and CRLF line endings are normalized to LF here.
pub struct StreamedResponseHandler {
    buffer: Vec<u8>,
    previous_was_cr: bool,
    /// Reusable message buffer — avoids allocating a new Vec per `add_chunk` call.
    messages: Vec<String>,
}

impl StreamedResponseHandler {
    pub fn new() -> Self {
        Self {
            buffer: Vec::with_capacity(4096),
            previous_was_cr: false,
            messages: Vec::with_capacity(4),
        }
    }

    /// Add a chunk of bytes and return any complete SSE messages.
    ///
    /// The returned slice borrows from the handler and is valid until the next
    /// `add_chunk` call.
    pub fn add_chunk(&mut self, chunk_bytes: &[u8]) -> &[String] {
        self.messages.clear();

        // Normalize SSE line endings, including CRLF split across chunks.
        for &byte in chunk_bytes {
            if byte == b'\n' && self.previous_was_cr {
                self.previous_was_cr = false;
                continue;
            }
            self.previous_was_cr = byte == b'\r';
            self.buffer.push(if self.previous_was_cr { b'\n' } else { byte });
        }

        // Split by double newlines (SSE message separator)
        while let Some(pos) = self.buffer.windows(2).position(|window| window == b"\n\n") {
            let message = String::from_utf8_lossy(&self.buffer[..pos]).trim().to_string();
            // Efficiently remove consumed bytes by shifting remaining data
            self.buffer.drain(..pos + 2);
            if !message.is_empty() {
                self.messages.push(message);
            }
        }

        // Handle buffered data without trailing `\n\n`.
        // Matches Python's speculative json.loads() in StreamedResponseHandler.
        // This matters for TTFT/ITL accuracy: when a data message and its `\n\n`
        // arrive in separate TCP segments, we want to emit the message at the
        // first segment's arrival time, not the second.
        //
        // Also handles multi-field SSE events where the buffer may start with
        // "event: ...\ndata: ..." (Dynamo frontend).
        let buffer = String::from_utf8_lossy(&self.buffer);
        let data_start = if buffer.starts_with("data:") {
            Some(0)
        } else {
            // Look for a "data:" line in multi-field events
            buffer.find("\ndata:").map(|p| p + 1)
        };
        if let Some(offset) = data_start {
            let content = buffer[offset + "data:".len()..].trim();
            if content == "[DONE]"
                || (!content.is_empty()
                    && serde_json::from_str::<&serde_json::value::RawValue>(content).is_ok())
            {
                self.messages.push(buffer.trim().to_string());
                self.buffer.clear();
            }
        }

        &self.messages
    }
}

/// The data payload of an SSE event, or `None` for events without a `data:`
/// line (comments, keep-alives). Other fields such as `event:` are skipped.
/// Per the SSE spec, the space after the colon is optional, and a payload
/// spread over several `data:` lines is joined with newlines.
pub fn sse_data(message: &str) -> Option<Cow<'_, str>> {
    let mut data_lines = message
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(|data| data.strip_prefix(' ').unwrap_or(data));
    let first = data_lines.next()?;
    Some(match data_lines.next() {
        None => Cow::Borrowed(first),
        Some(second) => {
            Cow::Owned([first, second].into_iter().chain(data_lines).collect::<Vec<_>>().join("\n"))
        }
    })
}

/// Read a completions or chat SSE body into `output`, one `add_chunk` call per
/// stream item. The backends pass the response body; tests pass recorded
/// chunks directly. `C` is the API's choice type.
pub(super) async fn read_stream<C, S, B, E>(
    mut stream: S,
    output: &mut RequestFuncOutput,
    st: Instant,
) where
    C: StreamChoice + DeserializeOwned,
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

            // Typed deserialization — avoids allocating a full
            // serde_json::Value tree; only extracts needed fields.
            let data: StreamChunk<C> = match serde_json::from_str(&chunk) {
                Ok(d) => d,
                Err(_) => continue,
            };

            if let Some(e) = data.stream_error.message(chunk) {
                error = Some(e);
                continue;
            }

            // Text comes from the first choice, but any choice can abort the request.
            if error.is_none() && data.choices.iter().any(C::is_aborted) {
                error = Some("Server aborted the request.".to_string());
            }

            update_server_metrics(output, data.metrics.as_ref());

            if let Some(text) = data.choices.first().and_then(C::streamed_text) {
                if !first_token_received {
                    first_token_received = true;
                    output.ttft = timestamp.duration_since(st).as_secs_f64();
                } else {
                    output.itl.push(timestamp.duration_since(most_recent_timestamp).as_secs_f64());
                }

                generated_text.push_str(text);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_sse() {
        let mut handler = StreamedResponseHandler::new();
        let msgs =
            handler.add_chunk(b"data: {\"choices\":[{\"text\":\"hi\"}]}\n\ndata: [DONE]\n\n");
        assert_eq!(msgs.len(), 2);
        assert!(msgs[0].contains("choices"));
        assert!(msgs[1].contains("[DONE]"));
    }

    #[test]
    fn test_split_chunks() {
        let mut handler = StreamedResponseHandler::new();
        let msgs1 = handler.add_chunk(b"data: {\"cho");
        assert!(msgs1.is_empty());
        let msgs2 = handler.add_chunk(b"ices\":[{\"text\":\"a\"}]}\n\n");
        assert_eq!(msgs2.len(), 1);
    }

    #[test]
    fn test_split_multibyte_utf8() {
        let mut handler = StreamedResponseHandler::new();
        let message = "data: {\"test\":\"中😀\"}\n\n";
        let mut messages = Vec::new();

        for chunk in message.as_bytes().chunks(1) {
            messages.extend_from_slice(handler.add_chunk(chunk));
        }

        assert_eq!(messages, &[message.trim().to_string()]);
    }

    #[test]
    fn test_invalid_utf8_remains_lossy() {
        let mut handler = StreamedResponseHandler::new();
        let msgs = handler.add_chunk(b"data: {\"test\":\"\xFF\"}\n\n");
        assert_eq!(msgs, &["data: {\"test\":\"�\"}".to_string()]);
    }

    #[test]
    fn test_comment_lines() {
        let mut handler = StreamedResponseHandler::new();
        let msgs = handler.add_chunk(b": ping\n\ndata: {\"test\":1}\n\n");
        assert_eq!(msgs.len(), 2);
        assert!(msgs[0].starts_with(":"));
    }

    #[test]
    fn test_done_without_newlines() {
        let mut handler = StreamedResponseHandler::new();
        let msgs = handler.add_chunk(b"data: [DONE]");
        assert_eq!(msgs.len(), 1);
        assert!(msgs[0].contains("[DONE]"));
    }

    #[test]
    fn test_incomplete_json_in_buffer() {
        let mut handler = StreamedResponseHandler::new();
        let msgs = handler.add_chunk(b"data: {\"partial\":");
        assert!(msgs.is_empty());
        // Complete JSON without \n\n — speculative parse emits it
        let msgs2 = handler.add_chunk(b"true}");
        assert_eq!(msgs2.len(), 1);
        assert!(msgs2[0].contains("partial"));
    }

    #[test]
    fn test_multi_field_sse_event() {
        // Dynamo frontend sends "event: message\ndata: {...}\n\n"
        let mut handler = StreamedResponseHandler::new();
        let msgs =
            handler.add_chunk(b"event: message\ndata: {\"choices\":[{\"text\":\"hi\"}]}\n\n");
        assert_eq!(msgs.len(), 1);
        assert!(msgs[0].contains("choices"));
        assert!(msgs[0].contains("event: message"));
    }

    #[test]
    fn test_multi_field_sse_speculative_parse() {
        // Multi-field event without trailing \n\n — speculative parse should emit it
        let mut handler = StreamedResponseHandler::new();
        let msgs = handler.add_chunk(b"event: message\ndata: {\"choices\":[{\"text\":\"hi\"}]}");
        assert_eq!(msgs.len(), 1);
        assert!(msgs[0].contains("choices"));
    }

    #[test]
    fn test_sse_line_endings_across_transport_chunks() {
        let expected = [
            "data: {\"text\":\" leading 中 trailing \"}",
            "event: message\ndata: {\"usage\":{\"completion_tokens\":3}}",
            "data: [DONE]",
        ];
        for line_ending in ["\n", "\r\n", "\r"] {
            let stream = expected
                .iter()
                .map(|message| {
                    format!(
                        "{}{line_ending}{line_ending}",
                        message.replace('\n', line_ending)
                    )
                })
                .collect::<String>();
            for chunk_size in 1..=stream.len() {
                let mut handler = StreamedResponseHandler::new();
                let mut messages = Vec::new();
                for chunk in stream.as_bytes().chunks(chunk_size) {
                    messages.extend_from_slice(handler.add_chunk(chunk));
                }
                assert_eq!(
                    messages, expected,
                    "line ending {line_ending:?}, chunk size {chunk_size}"
                );
            }
        }
    }

    #[test]
    fn test_data_without_space() {
        let mut handler = StreamedResponseHandler::new();
        // Speculative emit without a trailing blank line.
        let msgs = handler.add_chunk(b"data:{\"text\":\"a\"}");
        assert_eq!(msgs, &["data:{\"text\":\"a\"}".to_string()]);
        let msgs = handler.add_chunk(b"\n\ndata:[DONE]");
        assert_eq!(msgs, &["data:[DONE]".to_string()]);
    }

    #[test]
    fn test_sse_data() {
        assert_eq!(sse_data("data: {\"a\":1}").as_deref(), Some("{\"a\":1}"));
        assert_eq!(sse_data("data:{\"a\":1}").as_deref(), Some("{\"a\":1}"));
        assert_eq!(sse_data("data:  x").as_deref(), Some(" x"));
        assert_eq!(
            sse_data("event: message\ndata:[DONE]").as_deref(),
            Some("[DONE]")
        );
        assert_eq!(
            sse_data("data: {\"a\":\ndata:1}").as_deref(),
            Some("{\"a\":\n1}")
        );
        assert_eq!(sse_data(": ping"), None);
    }

    #[test]
    fn test_mixed_sse_line_endings() {
        let mut handler = StreamedResponseHandler::new();
        let messages = handler.add_chunk(
            b": ping\r\ndata: {\"text\":\"a\"}\r\r\nevent: message\ndata: {\"text\":\"b\"}\r\n\ndata: [DONE]\n\n",
        );
        assert_eq!(
            messages,
            &[
                ": ping\ndata: {\"text\":\"a\"}",
                "event: message\ndata: {\"text\":\"b\"}",
                "data: [DONE]",
            ]
        );
    }
}
