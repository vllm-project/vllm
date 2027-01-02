// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use thiserror::Error;
use vllm_engine_core_client::protocol::output::RequestError;

pub type Result<T> = std::result::Result<T, Error>;

/// Public error type for the Rust `llm` facade.
#[derive(Debug, Error)]
pub enum Error {
    #[error("request `{request_id}` has an empty prompt_token_ids")]
    EmptyPromptTokenIds { request_id: String },
    /// Engine-core finished the request with an error. The engine's error,
    /// when it sent one, is the source, so a report of this error carries it.
    #[error("request `{request_id}` failed in engine-core")]
    EngineRequestFailed {
        request_id: String,
        #[source]
        error: Option<Box<RequestError>>,
    },
    /// Engine-core finished a pooling request without one valid pooling output.
    #[error("invalid pooling output for request `{request_id}`: {message}")]
    InvalidPoolingOutput { request_id: String, message: String },
    #[error("engine-core error")]
    EngineCoreClient(#[from] vllm_engine_core_client::Error),
    #[error(
        "sampling mask for request `{request_id}` has {row_count} rows for {token_count} generated tokens"
    )]
    SamplingMaskTokenCountMismatch {
        request_id: String,
        token_count: usize,
        row_count: usize,
    },
    #[error("speculative decoding histogram width changed during request `{request_id}`")]
    SpecDecodeWidthChanged { request_id: String },
    #[error(
        "request `{request_id}` accepted {accepted} tokens, exceeding the speculative width {width}"
    )]
    InvalidSpecDecodeCount {
        request_id: String,
        accepted: u32,
        width: u32,
    },
    #[error("invalid auxiliary output rows")]
    AuxOutputRows(#[from] vllm_engine_core_client::protocol::tensor::ArrayRowsError),
    /// The request asks for prompt logprobs, which the engine does not compute,
    /// for example under `--kv-sharing-fast-prefill`.
    #[error(
        "`{parameter}` is not supported: the engine does not compute prompt logprobs \
         (for example, it runs with --kv-sharing-fast-prefill)"
    )]
    PromptLogprobsUnsupported { parameter: &'static str },
    /// A multimodal item needs more encoder cache than the engine has, so the
    /// request could never be scheduled.
    #[error(
        "The decoder prompt contains a(n) {modality} item with {num_embeds} embedding tokens, \
         which exceeds the pre-allocated encoder cache size {max_embeds}. Please reduce the \
         input size or increase the encoder cache size by setting --limit-mm-per-prompt at \
         startup."
    )]
    MmItemExceedsEncoderCache {
        modality: &'static str,
        num_embeds: u64,
        max_embeds: u64,
    },
    /// Without chunked prefill, the request's multimodal items are all encoded
    /// in one step, and need more encoder cache than the engine has.
    #[error(
        "The prompt's multimodal items need {num_embeds} encoder cache tokens, more than the \
         encoder cache size of {max_embeds}. They must fit together when chunked prefill is \
         disabled."
    )]
    MmEmbedsExceedEncoderCache { num_embeds: u64, max_embeds: u64 },
    /// The request's multimodal inputs are malformed.
    #[error("invalid multimodal input: {message}")]
    InvalidMultimodalInput { message: String },
    /// The request uses a field this implementation does not carry out.
    #[error("`{field}` is not supported")]
    Unsupported { field: &'static str },
    /// The request cannot be taken now; retrying later may succeed.
    #[error("unavailable: {message}")]
    Unavailable { message: String },
    /// Admitting the request would exceed `--max-num-queued-reqs`.
    #[error(
        "The engine is currently busy and cannot accept new requests. Please try again later \
         or on a different instance."
    )]
    QueueFull,
    /// The prefill backlog has reached `--max-num-queued-tokens`.
    #[error(
        "The engine has reached its prefill token backlog limit. Please try again later or on \
         a different instance."
    )]
    PrefillBacklogFull,
    /// A remote implementation rejected the request as invalid.
    #[error("{message}")]
    RemoteInvalidRequest { message: String },
    /// A remote implementation failed the request.
    #[error("remote error: {message}")]
    Remote { message: String },
}
