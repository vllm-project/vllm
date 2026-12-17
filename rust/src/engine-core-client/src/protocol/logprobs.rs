// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

pub(crate) mod array;
#[cfg(test)]
mod tests;
mod wire;

use std::ops::{Deref, DerefMut};

use bytes::Bytes;
use enum_as_inner::EnumAsInner;
use serde::{Deserialize, Deserializer, Serialize};

pub use self::wire::WireLogprobs;
use crate::error::{Error, Result, bail_ext_value_decode};
use crate::protocol::dtype::{NumpyDtype, TensorDtype};
use crate::protocol::tensor::{WireArrayData, WireNdArray};

/// One token candidate and its logprob metadata for a single sequence position.
///
/// The first entry in a [`PositionLogprobs`] is always the sampled/selected
/// token for that position. Any remaining entries follow the engine's returned
/// top-k candidate order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token_id: u32,
    /// Preserves the engine's value, including NaN and infinities.
    pub logprob: f32,
    /// Vocab rank for this token. 2D wire payloads supply a rank per entry;
    /// 1D payloads use the sampled/selected rank for the first entry and
    /// 1-based top-k ranks for the rest.
    /// A sampled/selected rank of 0 occurs when its logprob is NaN: the engine's
    /// `(logprobs >= selected_logprob).sum(-1)` counts no matching values.
    pub rank: u32,
}

/// Logprob payload for one sequence position.
///
/// This is the semantic Rust representation used by the public client API after
/// the lower-level ndarray/tensor wire payload has been decoded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PositionLogprobs {
    pub entries: Vec<TokenLogprob>,
}

impl PositionLogprobs {
    /// Convert one decoded logprobs row into this per-position form by grouping
    /// each token/logprob pair together with the sampled/selected token's
    /// actual vocab rank. Remaining entries use 1-based sequential top-k ranks.
    fn from_decoded_row(token_ids: &[u32], logprobs: &[f32], sampled_rank: u32) -> Result<Self> {
        let ranks: Vec<u32> =
            std::iter::once(sampled_rank).chain(1..).take(token_ids.len()).collect();
        Self::from_decoded_row_with_ranks(token_ids, logprobs, &ranks)
    }

    /// Convert one decoded logprobs row using exact per-token ranks.
    fn from_decoded_row_with_ranks(
        token_ids: &[u32],
        logprobs: &[f32],
        ranks: &[u32],
    ) -> Result<Self> {
        if token_ids.len() != logprobs.len() || token_ids.len() != ranks.len() {
            bail_ext_value_decode!(
                "logprobs row length mismatch: token_ids={}, logprobs={}, ranks={}",
                token_ids.len(),
                logprobs.len(),
                ranks.len()
            );
        }
        let mut entries = Vec::with_capacity(token_ids.len());
        for ((&token_id, &logprob), &rank) in token_ids.iter().zip(logprobs.iter()).zip(ranks) {
            entries.push(TokenLogprob {
                token_id,
                logprob,
                rank,
            });
        }
        Ok(Self { entries })
    }
}

/// Decoded per-request logprobs payload for one engine-core output.
///
/// Unlike the Python wire payload, this public Rust type is already fully
/// semantic: one [`PositionLogprobs`] per scored position, each containing the
/// sampled/selected token plus any returned top-k alternatives for that same
/// position.
///
/// The Python engine still sends logprobs as ndarray/tensor-shaped wire tuples.
/// Rust resolves that lower-level representation during decode and exposes only
/// this per-position form to callers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Logprobs {
    /// One decoded logprobs record per scored position in this engine-core
    /// output.
    pub positions: Vec<PositionLogprobs>,
}

impl Logprobs {
    /// Returns the number of scored positions in this payload.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Returns whether the payload contains no scored positions.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }
}

/// Output field wrapper that is initially deserialized from the Python wire
/// shape, then resolved into [`Logprobs`] before the decoded message is
/// returned to callers.
#[derive(Clone, PartialEq, Debug, EnumAsInner)]
pub enum MaybeWireLogprobs {
    /// The logprobs are still in the wire format and need to be resolved by
    /// looking up aux frames and decoding raw views. Should only be used
    /// internally during deserialization.
    Wire(Box<WireLogprobs>),
    /// The actual decoded logprobs value,
    Direct(Logprobs),
}

impl Deref for MaybeWireLogprobs {
    type Target = Logprobs;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Wire(_) => panic!("Logprobs is still in wire format"),
            Self::Direct(value) => value,
        }
    }
}

impl DerefMut for MaybeWireLogprobs {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Wire(_) => panic!("Logprobs is still in wire format"),
            Self::Direct(value) => value,
        }
    }
}

impl<'de> Deserialize<'de> for MaybeWireLogprobs {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        // When deserializing, it's always in the wire form.
        WireLogprobs::deserialize(deserializer).map(|v| Self::Wire(Box::new(v)))
    }
}

impl Serialize for MaybeWireLogprobs {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        // An engine serializes the wire form (`EngineCoreOutputs::into_frames`);
        // `Direct` serves mocked outputs in tests.
        match self {
            Self::Wire(value) => value.serialize(serializer),
            Self::Direct(value) => WireLogprobs::from_direct(value)
                .map_err(serde::ser::Error::custom)?
                .serialize(serializer),
        }
    }
}

impl MaybeWireLogprobs {
    /// Resolve the wire representation into decoded logprobs by looking up aux
    /// frames and decoding raw views as needed.
    pub(super) fn resolve(self, frames: &[Bytes], field_prefix: &str) -> Result<Self> {
        match self {
            Self::Direct(value) => Ok(Self::Direct(value)),
            Self::Wire(value) => value.resolve(frames, field_prefix).map(Self::Direct),
        }
    }
}

impl MaybeWireLogprobs {
    /// Move the large arrays of a wire payload into the ordered auxiliary-frame
    /// list.
    pub(super) fn extract_aux_frames(&mut self, aux_frames: &mut Vec<Bytes>, threshold: usize) {
        if let Self::Wire(value) = self {
            value.extract_aux_frames(aux_frames, threshold);
        }
    }
}

impl WireLogprobs {
    /// Move the large arrays into the ordered auxiliary-frame list.
    pub(super) fn extract_aux_frames(&mut self, aux_frames: &mut Vec<Bytes>, threshold: usize) {
        self.logprob_token_ids.extract_aux_frame(aux_frames, threshold);
        self.logprobs.extract_aux_frame(aux_frames, threshold);
        self.token_ranks.extract_aux_frame(aux_frames, threshold);
    }
}

impl WireLogprobs {
    /// Convert semantic per-position logprobs into the Python wire tuple shape.
    ///
    /// This exists mainly so Rust-side tests can inject semantic logprobs into
    /// mocked engine-core outputs without manually building ndarray
    /// raw-view tuples.
    pub(super) fn from_direct(value: &Logprobs) -> std::result::Result<Self, String> {
        let rows = value.positions.len();
        let cols = value.positions.first().map(|position| position.entries.len()).unwrap_or(0);

        let mut token_ids = Vec::with_capacity(rows.saturating_mul(cols).saturating_mul(8));
        let mut logprobs = Vec::with_capacity(rows.saturating_mul(cols).saturating_mul(4));
        let mut token_ranks = Vec::with_capacity(rows.saturating_mul(cols).saturating_mul(8));

        for (row_index, position) in value.positions.iter().enumerate() {
            if position.entries.len() != cols {
                return Err(format!(
                    "logprobs row {row_index} length mismatch: expected {cols}, got {}",
                    position.entries.len()
                ));
            }
            if position.entries.is_empty() {
                return Err(format!("logprobs row {row_index} is empty"));
            }

            for entry in &position.entries {
                token_ids.extend_from_slice(&(entry.token_id as i64).to_le_bytes());
                logprobs.extend_from_slice(&entry.logprob.to_le_bytes());
                token_ranks.extend_from_slice(&(entry.rank as i64).to_le_bytes());
            }
        }

        Ok(Self {
            logprob_token_ids: WireNdArray {
                dtype: NumpyDtype::little(TensorDtype::I64),
                shape: vec![rows, cols],
                data: WireArrayData::RawView(token_ids.into()),
            },
            logprobs: WireNdArray {
                dtype: NumpyDtype::little(TensorDtype::F32),
                shape: vec![rows, cols],
                data: WireArrayData::RawView(logprobs.into()),
            },
            token_ranks: WireNdArray {
                dtype: NumpyDtype::little(TensorDtype::I64),
                shape: vec![rows, cols],
                data: WireArrayData::RawView(token_ranks.into()),
            },
            cu_num_generated_tokens: None,
            cu_num_generated_tokens_tensor: None,
        })
    }

    /// Resolve the wire-format logprobs into semantic [`Logprobs`] records by
    /// looking up aux frames, decoding raw views, and grouping each row
    /// into one [`PositionLogprobs`].
    pub(super) fn resolve(self, frames: &[Bytes], field_prefix: &str) -> Result<Logprobs> {
        if let Some(indices) = self.cu_num_generated_tokens {
            bail_ext_value_decode!(
                "{field_prefix}.cu_num_generated_tokens: \
                 expected None for per-request engine-core logprobs payload, got {indices:?}"
            );
        }

        // Unlike the sibling check above, don't Debug-print the payload:
        // an opaque non-None value here may embed a full tensor blob.
        if self.cu_num_generated_tokens_tensor.is_some() {
            bail_ext_value_decode!(
                "{field_prefix}.cu_num_generated_tokens_tensor: \
                 expected None for per-request engine-core logprobs payload"
            );
        }

        let token_ids = array::decode_array2_u32(
            self.logprob_token_ids,
            &format!("{field_prefix}.logprob_token_ids"),
            frames,
        )?;
        let logprobs =
            array::decode_array2_f32(self.logprobs, &format!("{field_prefix}.logprobs"), frames)?;
        let token_ranks = array::decode_ranks_u32(
            self.token_ranks,
            &format!("{field_prefix}.token_ranks"),
            frames,
        )?;

        if token_ids.rows != logprobs.rows || token_ids.cols != logprobs.cols {
            bail_ext_value_decode!(
                "{field_prefix}: row shape mismatch between token ids ({}, {}) and logprobs ({}, {})",
                token_ids.rows,
                token_ids.cols,
                logprobs.rows,
                logprobs.cols
            );
        }

        // Empty position lists may be encoded as either [0, 0] or [0, k + 1].
        if token_ids.rows == 0 {
            return Ok(Logprobs {
                positions: Vec::new(),
            });
        }
        if token_ids.cols == 0 {
            bail_ext_value_decode!(
                "{field_prefix}: zero-column logprobs payload with {} rows",
                token_ids.rows
            );
        }

        let mut positions = Vec::with_capacity(token_ids.rows);
        match token_ranks {
            array::DecodedRanks::Sampled(token_ranks) => {
                if token_ids.rows != token_ranks.len() {
                    bail_ext_value_decode!(
                        "{field_prefix}: token_ranks length {} does not match row count {}",
                        token_ranks.len(),
                        token_ids.rows
                    );
                }
                for ((token_ids_row, logprobs_row), sampled_rank) in token_ids
                    .data
                    .chunks(token_ids.cols)
                    .zip(logprobs.data.chunks(logprobs.cols))
                    .zip(token_ranks)
                {
                    positions.push(PositionLogprobs::from_decoded_row(
                        token_ids_row,
                        logprobs_row,
                        sampled_rank,
                    )?);
                }
            }
            array::DecodedRanks::PerToken(token_ranks) => {
                if token_ids.rows != token_ranks.rows || token_ids.cols != token_ranks.cols {
                    bail_ext_value_decode!(
                        "{field_prefix}: token_ranks shape ({}, {}) does not match token ids ({}, {})",
                        token_ranks.rows,
                        token_ranks.cols,
                        token_ids.rows,
                        token_ids.cols
                    );
                }
                for ((token_ids_row, logprobs_row), ranks_row) in token_ids
                    .data
                    .chunks(token_ids.cols)
                    .zip(logprobs.data.chunks(logprobs.cols))
                    .zip(token_ranks.data.chunks(token_ranks.cols))
                {
                    positions.push(PositionLogprobs::from_decoded_row_with_ranks(
                        token_ids_row,
                        logprobs_row,
                        ranks_row,
                    )?);
                }
            }
        }

        Ok(Logprobs { positions })
    }
}

impl WireLogprobs {
    /// Batch per-output logprobs, as the Python scheduler sends them in
    /// `EngineCoreOutputs.packed_logprobs`: every output's rows concatenated in
    /// order, with each output's first row in `cu_num_generated_tokens`;
    /// `None` when no output has rows. All rows must share their dtypes and
    /// width. Wire arrays, as an engine builds them, are concatenated as bytes,
    /// without decoding. The inverse of [`Self::scatter`].
    pub(super) fn gather(
        outputs: impl IntoIterator<Item = Option<MaybeWireLogprobs>>,
    ) -> std::result::Result<Option<Self>, String> {
        let mut starts = Vec::new();
        let mut num_rows = 0;
        let (mut token_ids, mut logprobs, mut token_ranks) = (Vec::new(), Vec::new(), Vec::new());
        for output in outputs {
            starts.push(num_rows);
            let wire = match output {
                None => continue,
                Some(MaybeWireLogprobs::Wire(wire)) => *wire,
                Some(MaybeWireLogprobs::Direct(direct)) => Self::from_direct(&direct)?,
            };
            let rows = wire.token_ranks.shape.first().copied().unwrap_or(0);
            if rows == 0 {
                // No rows decodes as no logprobs; its arrays may lack the width.
                continue;
            }
            num_rows += rows;
            token_ids.push(wire.logprob_token_ids);
            logprobs.push(wire.logprobs);
            token_ranks.push(wire.token_ranks);
        }
        let concat = |arrays| WireNdArray::concat_rows(arrays).map_err(|error| error.to_string());
        let (Some(logprob_token_ids), Some(logprobs), Some(token_ranks)) =
            (concat(token_ids)?, concat(logprobs)?, concat(token_ranks)?)
        else {
            return Ok(None);
        };
        Ok(Some(Self {
            logprob_token_ids,
            logprobs,
            token_ranks,
            cu_num_generated_tokens: Some(starts),
            cu_num_generated_tokens_tensor: None,
        }))
    }

    /// Split a batch of [`Self::gather`] back into `num_outputs` per-output
    /// logprobs by each output's first row; an output with no rows gets none.
    pub(super) fn scatter(
        mut self,
        frames: &[Bytes],
        num_outputs: usize,
        field_prefix: &str,
    ) -> Result<Vec<Option<Logprobs>>> {
        let Some(starts) = self.cu_num_generated_tokens.take() else {
            bail_ext_value_decode!("{field_prefix}.cu_num_generated_tokens is missing");
        };
        if starts.len() != num_outputs {
            bail_ext_value_decode!(
                "{field_prefix}.cu_num_generated_tokens has {} entries for {num_outputs} outputs",
                starts.len()
            );
        }
        let Logprobs { positions } = self.resolve(frames, field_prefix)?;
        let total = positions.len();
        let mut positions = positions.into_iter();
        let mut next_start = 0;
        let mut outputs = Vec::with_capacity(num_outputs);
        for (index, &start) in starts.iter().enumerate() {
            let end = starts.get(index + 1).copied().unwrap_or(total);
            if start != next_start || end < next_start || end > total {
                bail_ext_value_decode!(
                    "{field_prefix}.cu_num_generated_tokens {starts:?} does not split {total} rows"
                );
            }
            outputs.push((end > next_start).then(|| Logprobs {
                positions: positions.by_ref().take(end - next_start).collect(),
            }));
            next_start = end;
        }
        if next_start != total {
            bail_ext_value_decode!("{field_prefix} has {total} rows for no outputs");
        }
        Ok(outputs)
    }
}
