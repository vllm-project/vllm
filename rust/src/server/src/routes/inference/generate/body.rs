// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The non-streaming response body, with its logprobs rendered as the client
//! reads them instead of all at once.

use asynk_strim_attr::{TryYielder, try_stream};
use axum::body::{Body, Bytes};
use axum::http::header::CONTENT_TYPE;
use axum::response::{IntoResponse, Response};
use futures::channel::mpsc;
use futures::{StreamExt as _, TryStreamExt as _, stream};
use itertools::Either;
use tracing::{Instrument as _, Span, error};

use super::types::{ChoiceLogprobs, GenerateLogProbsContent, GenerateResponse};
use super::{position_to_generate_logprobs_content, position_to_text_logprobs_content};
use crate::error::ApiError;
use crate::utils::Json;

/// Size at which a chunk of JSON is sent.
const CHUNK_BYTES: usize = 256 * 1024;

/// How a choice whose logprobs were taken out serializes them.
const NO_LOGPROBS: &str = r#""logprobs":null"#;

/// Send `response` as JSON. A body of one chunk is sent whole, with its length.
/// The rest of a longer one is rendered on the current runtime, inside `span`.
pub(super) async fn json_response(
    mut response: GenerateResponse,
    return_tokens_as_token_ids: bool,
    span: Span,
) -> Result<Response, ApiError> {
    let logprobs: Vec<_> = response
        .choices
        .iter_mut()
        .filter_map(|choice| choice.logprobs.take())
        .collect();
    if logprobs.is_empty() {
        return Ok(Json(response).into_response());
    }

    let mut chunks = Box::pin(response_chunks(
        response,
        logprobs,
        return_tokens_as_token_ids,
    ));
    let first = chunks.try_next().await?.unwrap_or_default();
    let body = match chunks.try_next().await? {
        None => Body::from(first),
        Some(second) => {
            let (tx, rx) = mpsc::channel(0);
            let chunks = stream::iter([Ok(first), Ok(second)]).chain(chunks).map_err(|error| {
                let message = error.to_unsanitized_error_response().error.message;
                error!(error = %message, "raw generate response cut short");
                message
            });
            // Ends early when the client disconnects.
            tokio::spawn(chunks.map(Ok).forward(tx).instrument(span));
            Body::from_stream(rx)
        }
    };
    Ok(([(CONTENT_TYPE, mime::APPLICATION_JSON.as_ref())], body).into_response())
}

/// The JSON of `response` with the `logprobs` of each choice put back, freeing
/// them on the way.
#[try_stream]
async fn response_chunks(
    response: GenerateResponse,
    logprobs: Vec<ChoiceLogprobs>,
    return_tokens_as_token_ids: bool,
    mut y: TryYielder<Bytes, ApiError>,
) -> Result<(), ApiError> {
    let json = serde_json::to_string(&response).expect("response must serialize to JSON");
    drop(response);

    let mut rest = json.as_str();
    let mut chunk = Vec::new();
    for logprobs in logprobs {
        let (before, after) = rest.split_once(NO_LOGPROBS).expect("each choice has logprobs");
        rest = after;
        chunk.extend_from_slice(before.as_bytes());
        chunk.extend_from_slice(br#""logprobs":{"content":["#);
        let positions = match logprobs {
            ChoiceLogprobs::Tokens(rows) => {
                Either::Left(rows.positions.into_iter().map(Either::Left))
            }
            ChoiceLogprobs::Text(rows) => {
                Either::Right(rows.positions.into_iter().map(Either::Right))
            }
        };
        for (i, position) in positions.enumerate() {
            if i > 0 {
                chunk.push(b',');
            }
            match position {
                Either::Left(position) => write_content(
                    &mut chunk,
                    &position_to_generate_logprobs_content(&position)?,
                ),
                Either::Right(position) => serde_json::to_writer(
                    &mut chunk,
                    &position_to_text_logprobs_content(&position, return_tokens_as_token_ids)?,
                ),
            }
            .expect("logprobs must serialize to JSON");
            if chunk.len() >= CHUNK_BYTES {
                let next = Vec::with_capacity(chunk.capacity());
                y.yield_ok(std::mem::replace(&mut chunk, next).into()).await;
            }
        }
        chunk.extend_from_slice(b"]}");
    }
    chunk.extend_from_slice(rest.as_bytes());
    y.yield_ok(chunk.into()).await;
    Ok(())
}

/// Write what `content` serializes to. Most of a large response is spent here,
/// and the derived code, which writes each key and separator on its own, takes
/// about twice as long.
fn write_content(chunk: &mut Vec<u8>, content: &GenerateLogProbsContent) -> serde_json::Result<()> {
    write_logprob(chunk, content.token_id, content.logprob, content.rank)?;
    chunk.extend_from_slice(br#","top_logprobs":["#);
    for (i, top) in content.top_logprobs.iter().enumerate() {
        if i > 0 {
            chunk.push(b',');
        }
        write_logprob(chunk, top.token_id, top.logprob, top.rank)?;
        chunk.push(b'}');
    }
    chunk.extend_from_slice(b"]}");
    Ok(())
}

/// Write the fields of one token, leaving the object open.
fn write_logprob(
    chunk: &mut Vec<u8>,
    token_id: u32,
    logprob: f64,
    rank: Option<u32>,
) -> serde_json::Result<()> {
    chunk.extend_from_slice(br#"{"token_id":"#);
    serde_json::to_writer(&mut *chunk, &token_id)?;
    chunk.extend_from_slice(br#","logprob":"#);
    serde_json::to_writer(&mut *chunk, &logprob)?;
    chunk.extend_from_slice(br#","rank":"#);
    serde_json::to_writer(chunk, &rank)
}
