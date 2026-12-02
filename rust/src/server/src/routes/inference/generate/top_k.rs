// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! `packed_top_k_logprobs` encoding of raw generate output logprobs (the
//! `PackedTopK` layout, base64 `.npy` arrays). Every engine step is encoded as
//! it arrives, and the encoded segments are sent in the response body without
//! being copied into one buffer.

use std::convert::Infallible;
use std::io::Write as _;

use axum::body::Body;
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::engine::GeneralPurpose;
use base64::engine::general_purpose::STANDARD;
use base64::write::EncoderWriter;
use bytes::Bytes;
use vllm_text::DecodedLogprobs;

use super::types::{GenerateChoiceLogProbs, GenerateLogProbs, GenerateResponse, PackedTopK};
use crate::error::ApiError;
use crate::utils::npy_header;

/// Upper bound on one encoded segment handed to the HTTP body.
const TARGET_BYTES: usize = 1 << 20;

/// Encoded output kept as immutable segments of at most `TARGET_BYTES`, so
/// the response body can send them without copying.
#[derive(Default)]
struct Segments {
    done: Vec<Bytes>,
    current: Vec<u8>,
}

impl std::io::Write for Segments {
    fn write(&mut self, mut buf: &[u8]) -> std::io::Result<usize> {
        // Always accepts all of `buf`: `EncoderWriter` reports a partial
        // write as `Ok(0)`, which `write_all` treats as an error.
        let len = buf.len();
        while !buf.is_empty() {
            if self.current.len() == TARGET_BYTES {
                self.done.push(Bytes::from(std::mem::take(&mut self.current)));
            }
            if self.current.capacity() == 0 && !self.done.is_empty() {
                // After the first full segment, one allocation per segment; the
                // first grows normally so short outputs stay small.
                self.current.reserve_exact(TARGET_BYTES);
            }
            let (now, rest) = buf.split_at(buf.len().min(TARGET_BYTES - self.current.len()));
            self.current.extend_from_slice(now);
            buf = rest;
        }
        Ok(len)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

type Encoder = EncoderWriter<'static, GeneralPurpose, Segments>;

fn finish_encoder(mut encoder: Encoder) -> Vec<Bytes> {
    let mut segments = encoder.finish().expect("encoding into memory cannot fail");
    if !segments.current.is_empty() {
        segments.current.shrink_to_fit();
        segments.done.push(Bytes::from(segments.current));
    }
    segments.done
}

/// Base64 of one `.npy` array whose data is written before its header is known.
///
/// The header length does not depend on the first dimension, so the first data
/// bytes that share a base64 group with the header's tail are held back and
/// encoded with the header at the end; the rest is encoded as it arrives.
struct NpyEncoder {
    descr: &'static str,
    /// Data bytes held back to complete the header's last base64 group.
    lead: Vec<u8>,
    lead_len: usize,
    data: Encoder,
}

impl NpyEncoder {
    fn new(descr: &'static str, k: usize) -> Self {
        let header_len = npy_header(descr, &[0, k]).len();
        Self {
            descr,
            lead: Vec::new(),
            lead_len: (3 - header_len % 3) % 3,
            data: EncoderWriter::new(Segments::default(), &STANDARD),
        }
    }

    fn write(&mut self, mut bytes: &[u8]) {
        let held = bytes.len().min(self.lead_len - self.lead.len());
        self.lead.extend_from_slice(&bytes[..held]);
        bytes = &bytes[held..];
        self.data.write_all(bytes).expect("encoding into memory cannot fail");
    }

    /// The base64 segments of the whole `.npy` file of `shape`.
    fn finish(self, shape: &[usize]) -> Vec<Bytes> {
        let mut head = npy_header(self.descr, shape);
        head.extend_from_slice(&self.lead);
        let mut segments = vec![Bytes::from(STANDARD.encode(head))];
        segments.extend(finish_encoder(self.data));
        segments
    }
}

/// Accumulates sample logprobs directly into the `top_k` encoding.
pub(super) struct TopKLogprobsAccumulator {
    /// Engine row width `k + 1`. Wider (padded) rows are truncated to it;
    /// narrower rows are an error.
    width: usize,
    num_positions: usize,
    token_ids: NpyEncoder,
    logprobs: NpyEncoder,
    row: Vec<u8>,
    error: Option<String>,
}

impl TopKLogprobsAccumulator {
    /// `k` is the requested `sampling_params.logprobs`.
    pub(super) fn new(k: usize) -> Self {
        Self {
            width: k + 1,
            num_positions: 0,
            token_ids: NpyEncoder::new("<i4", k),
            logprobs: NpyEncoder::new("<f4", k),
            row: Vec::new(),
            error: None,
        }
    }

    /// Consume one engine output: `new_tokens` generated tokens and their
    /// logprobs, which must hold exactly one position per token. The first
    /// malformed output fails the whole block.
    pub(super) fn push(&mut self, new_tokens: usize, logprobs: Option<DecodedLogprobs>) {
        if self.error.is_none()
            && let Err(error) = self.try_push(new_tokens, logprobs)
        {
            self.error = Some(error);
        }
    }

    fn try_push(
        &mut self,
        new_tokens: usize,
        logprobs: Option<DecodedLogprobs>,
    ) -> Result<(), String> {
        let positions = logprobs.as_ref().map_or(0, |logprobs| logprobs.positions.len());
        if positions != new_tokens {
            return Err(format!(
                "raw generate output carried {positions} logprob positions for {new_tokens} new tokens"
            ));
        }
        let Some(logprobs) = logprobs else {
            return Ok(());
        };
        let rows = &logprobs.positions;
        if let Some(narrow) = rows.iter().find(|p| p.entries.len() < self.width) {
            return Err(format!(
                "raw generate logprobs row has {} candidates, expected at least {}",
                narrow.entries.len(),
                self.width
            ));
        }
        let top_k = || rows.iter().flat_map(|p| &p.entries[1..self.width]);
        if let Some(id) = top_k().map(|e| e.token_id).find(|&id| i32::try_from(id).is_err()) {
            return Err(format!(
                "raw generate logprobs token id {id} does not fit int32"
            ));
        }
        self.row.clear();
        self.row.extend(top_k().flat_map(|e| e.token_id.to_le_bytes()));
        self.token_ids.write(&self.row);
        self.row.clear();
        self.row.extend(top_k().flat_map(|e| e.logprob.to_le_bytes()));
        self.logprobs.write(&self.row);
        self.num_positions += positions;
        Ok(())
    }

    /// Finish encoding and return the logprobs of the choice.
    pub(super) fn finish(self) -> Result<TopKLogprobs, String> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let shape = [self.num_positions, self.width - 1];
        Ok(TopKLogprobs {
            token_ids: self.token_ids.finish(&shape),
            logprobs: self.logprobs.finish(&shape),
        })
    }
}

/// Finished `packed_top_k_logprobs` output for one choice, with the arrays as
/// base64 segments.
pub(super) struct TopKLogprobs {
    pub token_ids: Vec<Bytes>,
    pub logprobs: Vec<Bytes>,
}

/// Build the HTTP response for a non-streaming generate request whose choices
/// carry `logprobs` as `top_k` blocks, one per choice in order.
///
/// The response is serialized by serde with a random placeholder for each
/// encoded array; the body then sends the encoded segments in place of the
/// placeholders, with an exact `Content-Length`.
pub(super) fn top_k_response(mut response: GenerateResponse, top_k: Vec<TopKLogprobs>) -> Response {
    let tag = uuid::Uuid::new_v4().simple();
    let mut arrays = Vec::with_capacity(2 * top_k.len());
    for (index, (choice, logprobs)) in response.choices.iter_mut().zip(top_k).enumerate() {
        let ids_placeholder = format!("vllm-top-k-{index}-token-ids-{tag}");
        let logprobs_placeholder = format!("vllm-top-k-{index}-logprobs-{tag}");
        choice.logprobs = Some(GenerateChoiceLogProbs::Tokens(GenerateLogProbs {
            top_k: Some(PackedTopK {
                token_ids: ids_placeholder.clone(),
                logprobs: logprobs_placeholder.clone(),
            }),
            ..Default::default()
        }));
        arrays.push((ids_placeholder, logprobs.token_ids));
        arrays.push((logprobs_placeholder, logprobs.logprobs));
    }
    let Ok(body) = serde_json::to_vec(&response) else {
        return serialize_error();
    };
    let body = Bytes::from(body);
    // The placeholders are unguessable, so each occurs only in its field, in
    // the order they were pushed.
    let mut parts = Vec::new();
    let mut from = 0;
    for (placeholder, segments) in arrays {
        let Some(at) = (body[from..].windows(placeholder.len()))
            .position(|window| window == placeholder.as_bytes())
            .map(|offset| from + offset)
        else {
            return serialize_error();
        };
        parts.push(body.slice(from..at));
        parts.extend(segments);
        from = at + placeholder.len();
    }
    parts.push(body.slice(from..));

    let content_length: usize = parts.iter().map(Bytes::len).sum();
    let parts = parts.into_iter().map(Ok::<_, Infallible>);
    let mut response = Body::from_stream(futures::stream::iter(parts)).into_response();
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(content_length));
    response
}

fn serialize_error() -> Response {
    ApiError::server_error("failed to serialize raw generate response".to_string()).into_response()
}

#[cfg(test)]
pub(super) mod tests {
    use vllm_text::DecodedPositionLogprobs;

    use super::super::tests::position;
    use super::*;

    /// Decoded `top_k` arrays: (token_ids, logprob bits).
    pub(crate) fn decode_top_k(
        block: &serde_json::Value,
        shape: [usize; 2],
    ) -> (Vec<i32>, Vec<u32>) {
        let words = |key: &str, descr: &str| {
            let bytes = STANDARD
                .decode(block[key].as_str().expect("base64 string"))
                .expect("valid base64");
            let header = npy_header(descr, &shape);
            assert_eq!(bytes[..header.len()], header);
            let data = &bytes[header.len()..];
            assert_eq!(data.len(), 4 * shape[0] * shape[1]);
            data.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let ids = words("token_ids", "<i4").into_iter().map(|w| w as i32).collect();
        (ids, words("logprobs", "<f4"))
    }

    /// Engine slots `1..=k` of each row: (ids, logprob bits).
    pub(crate) fn engine_top_k(rows: &[DecodedPositionLogprobs], k: usize) -> (Vec<i32>, Vec<u32>) {
        let slots = || rows.iter().flat_map(|p| &p.entries[1..=k]);
        (
            slots().map(|e| e.token_id as i32).collect(),
            slots().map(|e| e.logprob.to_bits()).collect(),
        )
    }

    fn push_rows(accumulator: &mut TopKLogprobsAccumulator, rows: Vec<DecodedPositionLogprobs>) {
        accumulator.push(rows.len(), Some(DecodedLogprobs { positions: rows }));
    }

    #[test]
    fn segments_are_bounded_and_concatenate_to_one_shot_npy_encoding() {
        // Empty, one position, and several segments long.
        for positions in [0_usize, 1, 1_750_001] {
            let data: Vec<u8> = (0..4 * positions as u32).map(|i| (i * 31 + 7) as u8).collect();
            let mut encoder = NpyEncoder::new("<i4", 1);
            let mut offset = 0;
            // Tiny writes (carry across groups) and writes several segments long.
            for size in [1_usize, 2, 300_000, 5, 3_000_001, 700_000, 1].iter().cycle() {
                if offset >= data.len() {
                    break;
                }
                let end = (offset + size).min(data.len());
                encoder.write(&data[offset..end]);
                offset = end;
            }
            let segments = encoder.finish(&[positions, 1]);
            assert!(segments.iter().all(|s| !s.is_empty() && s.len() <= TARGET_BYTES));
            let mut npy = npy_header("<i4", &[positions, 1]);
            npy.extend_from_slice(&data);
            assert!(segments.concat() == STANDARD.encode(&npy).into_bytes());
        }
    }

    #[test]
    fn top_k_round_trip_preserves_engine_rows_and_raw_bits() {
        let nan_payload = f32::from_bits(0x7fc0_1234);
        // The first row is padded to a wider batch-wide top-k and truncated.
        let rows = [
            position(&[
                (5, -0.25, 3),
                (9, -0.1, 1),
                (7, -0.2, 2),
                (5, -0.25, 3),
                (4, -9.0, 9),
            ]),
            position(&[
                (11, f32::NEG_INFINITY, 40),
                (1, -0.0, 1),
                (2, f32::NEG_INFINITY, 2),
                (3, nan_payload, 3),
            ]),
        ];
        let mut accumulator = TopKLogprobsAccumulator::new(3);
        push_rows(&mut accumulator, rows[..1].to_vec());
        push_rows(&mut accumulator, rows[1..].to_vec());
        let logprobs = accumulator.finish().unwrap();
        let value = serde_json::json!({
            "token_ids": String::from_utf8(logprobs.token_ids.concat()).unwrap(),
            "logprobs": String::from_utf8(logprobs.logprobs.concat()).unwrap(),
        });
        let (token_ids, bits) = decode_top_k(&value, [2, 3]);
        assert_eq!((token_ids.clone(), bits.clone()), engine_top_k(&rows, 3));
        // Top-k slots only, in engine order.
        assert_eq!(token_ids, vec![9, 7, 5, 1, 2, 3]);
        // No clamp: -0.0 sign, -inf and the NaN payload are preserved.
        assert_eq!(bits[3], (-0.0_f32).to_bits());
        assert_eq!(f32::from_bits(bits[4]), f32::NEG_INFINITY);
        assert_eq!(bits[5], 0x7fc0_1234);
    }
}
