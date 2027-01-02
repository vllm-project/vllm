// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeSet;
use std::sync::Arc;

use bytes::Bytes;
use enum_as_inner::EnumAsInner;
use serde::{Deserialize, Serialize, Serializer};
use serde_default::DefaultFromSerde;
use serde_repr::{Deserialize_repr, Serialize_repr};
use serde_tuple::{Deserialize_tuple, Serialize_tuple};
use serde_with::serde_as;

use super::serde_utils::AllowTrailingFields;
use super::utility::UtilityOutput;
use crate::error::{Error, Result, ext_value_decode};
use crate::protocol::logprobs::{MaybeWireLogprobs, WireLogprobs};
use crate::protocol::sampling_mask::MaybeWireSamplingMask;
use crate::protocol::stats::{PrefillStats, SchedulerStats};
use crate::protocol::tensor::{WireNdArray, WireTensor};
use crate::protocol::{OpaqueValue, decode_msgpack, encode_msgpack};

/// The stop reason associated with a finished output.
///
/// Python models this as the union-typed `stop_reason: int | str | None`
/// field on `EngineCoreOutput`; the Rust client narrows it into a tagged enum.
///
/// Original Python field:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L155>
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopReason {
    TokenId(u32),
    Text(String),
}

/// Reason a request finished: stop, length, abort, error, repetition, or
/// input complete.
///
/// This mirrors the Python enum and uses integer encoding for compact wire
/// representation.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L41-L63>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize_repr, Deserialize_repr)]
#[repr(u8)]
pub enum EngineCoreFinishReason {
    /// A stop string was emitted.
    Stop = 0,
    /// `max_tokens` or `max_model_len` was reached.
    Length = 1,
    /// The request was aborted by the client.
    Abort = 2,
    /// A retryable request-level internal error occurred.
    Error = 3,
    /// A repetitive token pattern was detected.
    Repetition = 4,
    /// An input of an input-driven persistent-state request was applied: a
    /// stream's completion report, or a plain request's finish. It has no
    /// public string of its own and shows as `"stop"`.
    InputComplete = 5,
}

/// Event types emitted by engine-core for one request.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L113-L118>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize_repr, Deserialize_repr)]
#[repr(u8)]
pub enum EngineCoreEventType {
    Queued = 1,
    Scheduled = 2,
    Preempted = 3,
}

/// A timestamped engine-core event associated with one request.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L121-L130>
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EngineCoreEvent {
    pub r#type: EngineCoreEventType,
    pub timestamp: f64,
}

/// Engine-core output for a single request.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/d3af8c18317c0dc008d42e4367fbb9045cfb7bf6/vllm/v1/engine/__init__.py#L154-L184>
///
/// Fields that are set on few outputs (first or final output, or opt-in
/// features) are boxed: outputs are moved by value through the dispatcher and
/// the request stream once per engine step, so their inline size matters.
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple, DefaultFromSerde)]
pub struct EngineCoreOutput {
    pub request_id: String,
    pub new_token_ids: Vec<u32>,
    /// Decoded sample logprobs for the newly generated positions in this
    /// output. Not a wire field: the engine sends the outputs' sample logprobs
    /// batched in `EngineCoreOutputs.packed_logprobs`, which decoding splits
    /// back into this field and encoding gathers it into.
    #[serde(skip)]
    pub new_logprobs: Option<MaybeWireLogprobs>,
    /// Decoded prompt logprobs for the scored prompt positions emitted in this
    /// output.
    #[serde(default)]
    pub new_prompt_logprobs_tensors: Option<MaybeWireLogprobs>,
    #[serde(default)]
    pub pooling_output: Option<Box<WireTensor>>,
    #[serde(default)]
    pub finish_reason: Option<EngineCoreFinishReason>,
    #[serde(default)]
    pub stop_reason: Option<StopReason>,
    #[serde(default)]
    pub events: Option<Vec<EngineCoreEvent>>,
    #[serde(default)]
    pub kv_transfer_params: Option<Box<serde_json::Value>>,
    #[serde(default)]
    pub ec_transfer_params: Option<Box<serde_json::Value>>,
    #[serde(default)]
    pub trace_headers: Option<Box<OpaqueValue>>,
    /// Breakdown of the scheduled prefill computation, set on the first output
    /// of a newly scheduled prefill and elided for subsequent decode outputs.
    #[serde(default)]
    pub prefill_stats: Option<Box<PrefillStats>>,
    /// Routed-expert rows `[num_rows, num_layers, top_k]` captured for this
    /// output, when `enable_return_routed_experts` is on.
    #[serde(default)]
    pub routed_experts: Option<Box<WireNdArray>>,
    /// Number of NaNs seen in logits. Values above zero indicate corruption.
    #[serde(default)]
    pub num_nans_in_logits: u32,
    /// Multi-modal hashes the engine could not find in its receiver cache,
    /// because the frontend sent `data: None` for an item the engine had
    /// already evicted. Non-empty makes the output retryable: a frontend that
    /// keeps a metadata-only shadow of the engine cache drops these entries and
    /// resends the request with the item data attached.
    ///
    /// TODO: always `None` here, since this client has no multi-modal processor
    /// cache and always sends item data inline. Act on it once the Rust
    /// frontend grows one.
    #[serde(default)]
    pub mm_cache_miss_hashes: Option<Vec<String>>,
    #[serde(default)]
    pub new_sampling_mask: Option<MaybeWireSamplingMask>,
    /// Verification steps for this request since its previous output.
    #[serde(default)]
    pub spec_decode_stats: Option<Box<SpecDecodeOutputStats>>,
    /// Log probabilities of `SamplingParams.prompt_logprob_token_ids`, set on
    /// the first output of a request that asked for them.
    #[serde(default)]
    pub prompt_token_id_logprobs: Option<Box<WireNdArray>>,
    /// Request-level error sent with [`EngineCoreFinishReason::Error`], e.g.
    /// when a paused engine rejects a request.
    #[serde(default)]
    pub error: Option<Box<RequestError>>,
    /// Whether the sampler watermarks this request, after EngineCore applied
    /// `watermark_config.enforce`. Set on the first output, and only when the
    /// engine has a `watermark_config`.
    #[serde(default)]
    pub watermarking: Option<bool>,
    /// Object listing of the request's auxiliary outputs, set on its final
    /// output when `AuxOutputConfig.object_key_prefix` is set.
    #[serde(default)]
    pub aux_objects: Option<Vec<AuxObject>>,
    /// Prefill tokens the request still has to compute, while it prefills,
    /// when `--enable-prefill-progress` is on. See [`Self::is_progress_only`].
    #[serde(default)]
    pub remaining_prefill_tokens: Option<u64>,
}

/// One entry of an auxiliary-output object listing: token positions
/// `[start, end)` are the first rows of the object `key`.
///
/// Serialized as a tuple, as Python's `tuple[str, int, int]`, on the engine
/// wire and in the generate response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize_tuple, Deserialize_tuple)]
pub struct AuxObject {
    pub key: String,
    pub start: u64,
    pub end: u64,
}

/// A request-level error that does not mark the engine as unhealthy.
///
/// Python models this as a plain `@dataclass`, so it is serialized by msgspec
/// as a map (named fields).
///
/// Original Python definition: `RequestError` in `vllm/outputs.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error("{message}")]
pub struct RequestError {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub retryable: bool,
}

impl RequestError {
    /// `code` of an error caused by the request itself, e.g. a structured-output
    /// constraint the engine's backend cannot compile. Python raises
    /// `VLLMValidationError` for it.
    pub const VALIDATION_ERROR: &str = "validation_error";

    /// Whether the request itself is invalid, so frontends report a client
    /// error.
    pub fn is_validation_error(&self) -> bool {
        self.code == Self::VALIDATION_ERROR
    }
}

/// One verification step, serialized in the engine's (drafted, accepted, verified) order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize_tuple, Deserialize_tuple)]
pub struct SpecDecodeStep {
    pub drafted: u64,
    pub accepted: u32,
    pub verified: u64,
}

/// Compact engine wire format for speculative decoding statistics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize_tuple, Deserialize_tuple)]
pub struct SpecDecodeOutputStats {
    pub num_spec_tokens: u32,
    pub detailed: bool,
    pub steps: Vec<SpecDecodeStep>,
}

/// Raw per-sequence speculative-decoding accumulator.
///
/// Python models this as a plain `@dataclass`, so it is serialized by msgspec
/// as a map (named fields). Derived values such as acceptance rates are
/// computed by the frontend, not carried on the wire.
///
/// Original Python definition: `RequestSpecDecodeMetrics` in
/// `vllm/v1/metrics/stats.py`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestSpecDecodeMetrics {
    /// Configured `num_speculative_tokens`.
    #[serde(default)]
    pub num_spec_tokens: u64,
    /// Verify-step counts indexed by accepted draft-token count.
    #[serde(default)]
    pub histogram: Vec<u64>,
    /// Total proposed draft tokens.
    #[serde(default)]
    pub num_draft_tokens: u64,
    /// Accepted draft count per verify step; empty unless `detailed`.
    #[serde(default)]
    pub per_step_accepted: Vec<u64>,
    /// Proposed draft count per verify step; empty unless `detailed`.
    #[serde(default)]
    pub per_step_drafted: Vec<u64>,
    /// Total draft tokens the target model ran a forward pass on.
    #[serde(default)]
    pub num_verified_tokens: u64,
    /// Verified draft count per verify step; empty unless `detailed`.
    #[serde(default)]
    pub per_step_verified: Vec<u64>,
}

impl EngineCoreOutput {
    /// Returns whether this output is terminal for the request.
    pub fn finished(&self) -> bool {
        self.finish_reason.is_some()
    }

    /// Returns whether this output only reports prefill progress: it carries
    /// `remaining_prefill_tokens` and no token, pooling output, or finish.
    ///
    /// The scheduler sends such an output for a prefill step that produces
    /// nothing else.
    pub fn is_progress_only(&self) -> bool {
        self.remaining_prefill_tokens.is_some()
            && self.new_token_ids.is_empty()
            && self.pooling_output.is_none()
            && self.finish_reason.is_none()
    }

    /// Move the large arrays of wire-format fields into the ordered
    /// auxiliary-frame list, the inverse of [`Self::resolve_in_place`].
    fn extract_aux_frames(&mut self, aux_frames: &mut Vec<Bytes>, threshold: usize) {
        if let Some(value) = &mut self.new_prompt_logprobs_tensors {
            value.extract_aux_frames(aux_frames, threshold);
        }
        if let Some(value) = &mut self.new_sampling_mask {
            value.extract_aux_frames(aux_frames, threshold);
        }
        if let Some(value) = &mut self.prompt_token_id_logprobs {
            value.extract_aux_frame(aux_frames, threshold);
        }
        if let Some(value) = &mut self.routed_experts {
            value.extract_aux_frame(aux_frames, threshold);
        }
        if let Some(value) = &mut self.pooling_output {
            value.extract_aux_frame(aux_frames, threshold);
        }
    }

    /// Resolve all wire-format fields in-place by looking up aux frames and
    /// decoding raw-view payloads as needed.
    fn resolve_in_place(&mut self, frames: &[Bytes]) -> Result<()> {
        self.new_prompt_logprobs_tensors = (self.new_prompt_logprobs_tensors.take())
            .map(|value| value.resolve(frames, "new_prompt_logprobs_tensors"))
            .transpose()?;
        self.new_sampling_mask = (self.new_sampling_mask.take())
            .map(|value| value.resolve(frames, "new_sampling_mask"))
            .transpose()?;
        if let Some(value) = self.prompt_token_id_logprobs.as_mut() {
            value
                .resolve_aux_frame(frames)
                .map_err(|message| ext_value_decode!("prompt_token_id_logprobs: {message}"))?;
        }
        if let Some(value) = self.routed_experts.as_mut() {
            value
                .resolve_aux_frame(frames)
                .map_err(|message| ext_value_decode!("routed_experts: {message}"))?;
        }
        if let Some(value) = self.pooling_output.as_mut() {
            value
                .resolve_aux_frame(frames)
                .map_err(|message| ext_value_decode!("pooling_output: {message}"))?;
        }
        Ok(())
    }
}

/// Raw Python/msgpack engine-core output envelope.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L186-L214>
#[serde_as]
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple, DefaultFromSerde)]
struct WireEngineCoreOutputs {
    #[serde(default)]
    engine_index: u32,
    /// Outputs grouped for this client in the current engine tick.
    // Match msgspec's append-only schema evolution, including Omni extensions.
    #[serde_as(deserialize_as = "Vec<AllowTrailingFields>")]
    #[serde(default)]
    outputs: Vec<EngineCoreOutput>,
    #[serde(default)]
    scheduler_stats: Option<Box<SchedulerStats>>,
    #[serde(default)]
    timestamp: f64,
    #[serde(default)]
    utility_output: Option<UtilityOutput>,
    #[serde(default)]
    finished_requests: Option<BTreeSet<String>>,
    /// In DP mode, signals that the current wave finished and engines are
    /// paused.
    #[serde(default)]
    wave_complete: Option<u32>,
    /// In DP mode, signals that a request arrived for an old wave and the next
    /// wave needs to start in other engines.
    #[serde(default)]
    start_wave: Option<u32>,
    /// Label of the weights used for this step, as set by the
    /// `set_weight_version` utility; `"default"` until set.
    #[serde(default)]
    weight_version: Option<String>,
    /// The outputs' sample logprobs batched for transport: every output's rows
    /// concatenated in output order, with each output's first row in
    /// `cu_num_generated_tokens`. [`Self::resolve`] gives each output its rows
    /// back as `new_logprobs`, and [`Self::extract`] gathers them.
    #[serde(default)]
    packed_logprobs: Option<WireLogprobs>,
}

impl WireEngineCoreOutputs {
    /// Resolve the message against its frames into the semantic outputs: each
    /// output's wire-format fields, and the batched sample logprobs, which go
    /// back to their outputs as `new_logprobs`. The inverse of
    /// [`Self::extract`].
    fn resolve(mut self, frames: &[Bytes]) -> Result<EngineCoreOutputs> {
        for output in &mut self.outputs {
            output.resolve_in_place(frames)?;
        }
        if let Some(packed) = self.packed_logprobs.take() {
            let logprobs = packed.scatter(frames, self.outputs.len(), "packed_logprobs")?;
            for (output, logprobs) in self.outputs.iter_mut().zip(logprobs) {
                output.new_logprobs = logprobs.map(MaybeWireLogprobs::Direct);
            }
        }
        self.try_into()
    }

    /// Lower semantic outputs into the wire message and its auxiliary frames:
    /// the outputs' sample logprobs are gathered into one batch, and arrays of
    /// at least `threshold` bytes move into the frames. The inverse of
    /// [`Self::resolve`].
    fn extract(outputs: EngineCoreOutputs, threshold: usize) -> Result<(Self, Vec<Bytes>)> {
        let mut wire = Self::from(outputs);
        let logprobs = wire.outputs.iter_mut().map(|output| output.new_logprobs.take());
        wire.packed_logprobs = WireLogprobs::gather(logprobs).map_err(|message| Error::Encode {
            target_type: "EngineCoreOutputs",
            message: format!("packed_logprobs: {message}"),
        })?;
        let mut aux_frames = Vec::new();
        for output in &mut wire.outputs {
            output.extract_aux_frames(&mut aux_frames, threshold);
        }
        if let Some(packed) = &mut wire.packed_logprobs {
            packed.extract_aux_frames(&mut aux_frames, threshold);
        }
        Ok((wire, aux_frames))
    }
}

/// Data-parallel control notifications multiplexed through `EngineCoreOutputs`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DpControlMessage {
    WaveComplete(u32),
    StartWave(u32),
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct RequestBatchOutputs {
    pub engine_index: u32,
    pub outputs: Vec<EngineCoreOutput>,
    pub scheduler_stats: Option<Box<SchedulerStats>>,
    pub timestamp: f64,
    pub finished_requests: Option<BTreeSet<String>>,
    /// Label of the weights used for this step. It changes only while
    /// generation is paused, so it applies to every output in the batch.
    pub weight_version: Option<Arc<str>>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct UtilityCallOutput {
    pub engine_index: u32,
    pub timestamp: f64,
    pub output: UtilityOutput,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DpControlOutput {
    pub engine_index: u32,
    pub timestamp: f64,
    pub control: DpControlMessage,
}

/// Semantic engine-core output families.
///
/// Python currently uses one product-shaped wire struct. The Rust protocol
/// exposes the finite semantic families while preserving the same msgpack shape
/// for serialization.
#[derive(Debug, Clone, PartialEq, EnumAsInner)]
pub enum EngineCoreOutputs {
    RequestBatch(RequestBatchOutputs),
    Utility(UtilityCallOutput),
    DpControl(DpControlOutput),
}

impl From<RequestBatchOutputs> for EngineCoreOutputs {
    fn from(outputs: RequestBatchOutputs) -> Self {
        Self::RequestBatch(outputs)
    }
}

impl From<UtilityCallOutput> for EngineCoreOutputs {
    fn from(output: UtilityCallOutput) -> Self {
        Self::Utility(output)
    }
}

impl From<DpControlOutput> for EngineCoreOutputs {
    fn from(output: DpControlOutput) -> Self {
        Self::DpControl(output)
    }
}

/// Classify the raw wire message into a more semantic Rust enum.
impl TryFrom<WireEngineCoreOutputs> for EngineCoreOutputs {
    type Error = Error;

    fn try_from(value: WireEngineCoreOutputs) -> Result<Self> {
        let has_request_payload = !value.outputs.is_empty()
            || value.scheduler_stats.is_some()
            || value.finished_requests.is_some();

        match (
            has_request_payload,
            &value.utility_output,
            &value.wave_complete,
            &value.start_wave,
        ) {
            (true, None, None, None) => Ok(RequestBatchOutputs {
                engine_index: value.engine_index,
                outputs: value.outputs,
                scheduler_stats: value.scheduler_stats,
                timestamp: value.timestamp,
                finished_requests: value.finished_requests,
                weight_version: value.weight_version.map(Arc::from),
            }
            .into()),
            (false, Some(_), None, None) => Ok(UtilityCallOutput {
                engine_index: value.engine_index,
                timestamp: value.timestamp,
                output: value.utility_output.unwrap(),
            }
            .into()),
            (false, None, Some(_), None) => Ok(DpControlOutput {
                engine_index: value.engine_index,
                timestamp: value.timestamp,
                control: DpControlMessage::WaveComplete(value.wave_complete.unwrap()),
            }
            .into()),
            (false, None, None, Some(_)) => Ok(DpControlOutput {
                engine_index: value.engine_index,
                timestamp: value.timestamp,
                control: DpControlMessage::StartWave(value.start_wave.unwrap()),
            }
            .into()),

            _ => Err(Error::Decode {
                target_type: "EngineCoreOutputs",
                message: "invalid wire shape".to_string(),
            }),
        }
    }
}

impl From<EngineCoreOutputs> for WireEngineCoreOutputs {
    fn from(value: EngineCoreOutputs) -> Self {
        match value {
            EngineCoreOutputs::RequestBatch(batch) => Self {
                engine_index: batch.engine_index,
                outputs: batch.outputs,
                scheduler_stats: batch.scheduler_stats,
                timestamp: batch.timestamp,
                finished_requests: batch.finished_requests,
                weight_version: batch.weight_version.map(|version| version.to_string()),
                ..Default::default()
            },
            EngineCoreOutputs::Utility(utility) => Self {
                engine_index: utility.engine_index,
                timestamp: utility.timestamp,
                utility_output: Some(utility.output),
                ..Default::default()
            },
            EngineCoreOutputs::DpControl(control) => {
                let (wave_complete, start_wave) = match control.control {
                    DpControlMessage::WaveComplete(wave) => (Some(wave), None),
                    DpControlMessage::StartWave(wave) => (None, Some(wave)),
                };
                Self {
                    engine_index: control.engine_index,
                    timestamp: control.timestamp,
                    wave_complete,
                    start_wave,
                    ..Default::default()
                }
            }
        }
    }
}

/// Test-only convenience for scripted engines in tests across crates, which
/// send one frame with every array inline; not `cfg(test)` because those
/// crates use it. Clones the batch. An engine encodes by value with
/// [`EngineCoreOutputs::into_frames`]; there is no `Deserialize`, as decoding
/// needs the frames ([`EngineCoreOutputs::from_frames`]).
impl Serialize for EngineCoreOutputs {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let (wire, _) = WireEngineCoreOutputs::extract(self.clone(), usize::MAX)
            .map_err(serde::ser::Error::custom)?;
        wire.serialize(serializer)
    }
}

impl EngineCoreOutputs {
    /// Decode one ordinary or multipart engine-core output message into the strong
    /// typed public protocol shape.
    pub fn from_frames(frames: &[Bytes]) -> Result<Self> {
        let first_frame =
            frames.first().ok_or_else(|| ext_value_decode!("missing output frame"))?;

        decode_msgpack::<WireEngineCoreOutputs>(first_frame.as_ref())?.resolve(frames)
    }

    /// Encode into one ordinary or multipart message: the msgpack frame, then
    /// an auxiliary frame for each array of at least `aux_frame_threshold`
    /// bytes, as Python's `MsgpackEncoder` does. The inverse of
    /// [`Self::from_frames`].
    pub fn into_frames(self, aux_frame_threshold: usize) -> Result<Vec<Bytes>> {
        let (wire, aux_frames) = WireEngineCoreOutputs::extract(self, aux_frame_threshold)?;
        let mut frames = Vec::with_capacity(1 + aux_frames.len());
        frames.push(Bytes::from(encode_msgpack(&wire)?));
        frames.extend(aux_frames);
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::protocol::output::EngineCoreOutput;
    use crate::protocol::{decode_msgpack, encode_msgpack};

    #[test]
    fn invalid_acceptance_count_does_not_break_batch_decode() {
        let outputs = WireEngineCoreOutputs {
            outputs: vec![
                EngineCoreOutput {
                    request_id: "bad".into(),
                    spec_decode_stats: Some(Box::new(SpecDecodeOutputStats {
                        num_spec_tokens: 1,
                        detailed: false,
                        steps: vec![SpecDecodeStep {
                            drafted: 2,
                            accepted: 2,
                            verified: 2,
                        }],
                    })),
                    ..Default::default()
                },
                EngineCoreOutput {
                    request_id: "healthy".into(),
                    new_token_ids: vec![42],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let decoded: WireEngineCoreOutputs =
            decode_msgpack(&encode_msgpack(&outputs).unwrap()).unwrap();
        assert_eq!(decoded.outputs, outputs.outputs);
    }

    #[test]
    fn engine_core_outputs_roundtrip_finished_fields() {
        let outputs = WireEngineCoreOutputs {
            outputs: vec![EngineCoreOutput {
                request_id: "req-1".to_string(),
                new_token_ids: vec![42],
                finish_reason: Some(EngineCoreFinishReason::Length),
                stop_reason: Some(StopReason::Text("stop".to_string())),
                ..Default::default()
            }],
            finished_requests: Some(BTreeSet::from(["req-1".to_string()])),
            ..Default::default()
        };

        let encoded = encode_msgpack(&outputs).unwrap();
        let decoded: WireEngineCoreOutputs = decode_msgpack(&encoded).unwrap();

        assert_eq!(decoded.outputs.len(), 1);
        assert_eq!(
            decoded.outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Length)
        );
        assert_eq!(
            decoded.finished_requests,
            Some(BTreeSet::from(["req-1".to_string()]))
        );
    }

    #[test]
    fn engine_core_outputs_ignore_appended_fields() {
        let output = EngineCoreOutput {
            request_id: "req-1".into(),
            new_token_ids: vec![42],
            finish_reason: Some(EngineCoreFinishReason::Length),
            ..Default::default()
        };
        let mut fields = crate::protocol::decode_value(&encode_msgpack(&output).unwrap())
            .unwrap()
            .as_array()
            .unwrap()
            .clone();
        // Omni appends multimodal_output, is_segment_finished, and
        // new_prompt_len_snapshot. Unknown payloads may contain nested values.
        fields.extend([
            OpaqueValue::Map(vec![(
                "audio".into(),
                OpaqueValue::Array(vec![OpaqueValue::Ext(1, vec![0, 1])]),
            )]),
            false.into(),
            OpaqueValue::Nil,
        ]);
        let wire = (0, vec![OpaqueValue::Array(fields); 2]);
        let frames = [Bytes::from(encode_msgpack(&wire).unwrap())];
        let decoded = EngineCoreOutputs::from_frames(&frames).unwrap();
        // A second output also checks that the first output's tail was consumed.
        assert_eq!(decoded.as_request_batch().unwrap().outputs, vec![output; 2]);
    }

    #[test]
    fn engine_core_output_requires_valid_known_fields() {
        for fields in [
            vec![],
            vec!["req-1".into()],
            vec!["req-1".into(), OpaqueValue::Nil],
            vec!["req-1".into(), OpaqueValue::Array(vec![]), false.into()],
        ] {
            let wire = (0, vec![OpaqueValue::Array(fields)]);
            let frames = [Bytes::from(encode_msgpack(&wire).unwrap())];
            EngineCoreOutputs::from_frames(&frames).unwrap_err();
        }
        let wire = (0, vec![("req-1", vec![42_u32])]);
        let frames = [Bytes::from(encode_msgpack(&wire).unwrap())];
        let decoded = EngineCoreOutputs::from_frames(&frames).unwrap();
        assert_eq!(
            decoded.as_request_batch().unwrap().outputs,
            vec![EngineCoreOutput {
                request_id: "req-1".into(),
                new_token_ids: vec![42],
                ..Default::default()
            }]
        );
    }

    /// An input-driven model's completion report finishes with the value 5.
    #[test]
    fn engine_core_outputs_decode_input_complete_finish_reason() {
        let output = OpaqueValue::Array(vec![
            "req-1".into(),
            OpaqueValue::Array(vec![42.into()]),
            OpaqueValue::Nil,
            OpaqueValue::Nil,
            5.into(),
        ]);
        let frames = [Bytes::from(encode_msgpack(&(0, vec![output])).unwrap())];

        let decoded = EngineCoreOutputs::from_frames(&frames).unwrap();

        assert_eq!(
            decoded.as_request_batch().unwrap().outputs[0].finish_reason,
            Some(EngineCoreFinishReason::InputComplete)
        );
    }

    #[test]
    fn engine_core_outputs_roundtrip_pooling_tensor_through_aux_frame() {
        let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            outputs: vec![EngineCoreOutput {
                request_id: "embed-1".into(),
                pooling_output: Some(Box::new(
                    WireTensor::from_f32(vec![2], vec![0.25, -0.5]).unwrap(),
                )),
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            }],
            ..Default::default()
        });

        let frames = outputs.into_frames(1).unwrap();
        assert_eq!(frames.len(), 2);
        let decoded = EngineCoreOutputs::from_frames(&frames).unwrap();
        let output = &decoded.as_request_batch().unwrap().outputs[0];
        assert_eq!(
            output.pooling_output.as_ref().unwrap().to_f32_vec().unwrap(),
            vec![0.25, -0.5]
        );
    }

    #[test]
    fn engine_core_outputs_classify_request_batch() {
        let outputs = WireEngineCoreOutputs {
            outputs: vec![EngineCoreOutput {
                request_id: "req-1".to_string(),
                new_token_ids: vec![7],
                ..Default::default()
            }],
            finished_requests: Some(BTreeSet::from(["req-1".to_string()])),
            ..Default::default()
        };

        expect_test::expect![[r#"
            RequestBatch(
                RequestBatchOutputs {
                    engine_index: 0,
                    outputs: [
                        EngineCoreOutput {
                            request_id: "req-1",
                            new_token_ids: [
                                7,
                            ],
                            new_logprobs: None,
                            new_prompt_logprobs_tensors: None,
                            pooling_output: None,
                            finish_reason: None,
                            stop_reason: None,
                            events: None,
                            kv_transfer_params: None,
                            ec_transfer_params: None,
                            trace_headers: None,
                            prefill_stats: None,
                            routed_experts: None,
                            num_nans_in_logits: 0,
                            mm_cache_miss_hashes: None,
                            new_sampling_mask: None,
                            spec_decode_stats: None,
                            prompt_token_id_logprobs: None,
                            error: None,
                            watermarking: None,
                            aux_objects: None,
                            remaining_prefill_tokens: None,
                        },
                    ],
                    scheduler_stats: None,
                    timestamp: 0.0,
                    finished_requests: Some(
                        {
                            "req-1",
                        },
                    ),
                    weight_version: None,
                },
            )
        "#]]
        .assert_debug_eq(&EngineCoreOutputs::try_from(outputs).unwrap());
    }

    #[test]
    fn engine_core_outputs_classify_utility() {
        let outputs = WireEngineCoreOutputs {
            utility_output: Some(UtilityOutput {
                call_id: 42_u64.into(),
                failure_message: None,
                result: None,
            }),
            ..Default::default()
        };

        expect_test::expect![[r#"
            Utility(
                UtilityCallOutput {
                    engine_index: 0,
                    timestamp: 0.0,
                    output: UtilityOutput {
                        call_id: 42,
                        failure_message: None,
                        result: None,
                    },
                },
            )
        "#]]
        .assert_debug_eq(&EngineCoreOutputs::try_from(outputs).unwrap());
    }

    #[test]
    fn engine_core_outputs_classify_control() {
        let outputs = WireEngineCoreOutputs {
            start_wave: Some(3),
            ..Default::default()
        };

        expect_test::expect![[r#"
            DpControl(
                DpControlOutput {
                    engine_index: 0,
                    timestamp: 0.0,
                    control: StartWave(
                        3,
                    ),
                },
            )
        "#]]
        .assert_debug_eq(&EngineCoreOutputs::try_from(outputs).unwrap());
    }

    #[test]
    fn engine_core_outputs_encode_large_arrays_in_aux_frames() {
        use crate::protocol::logprobs::{Logprobs, PositionLogprobs, TokenLogprob, WireLogprobs};
        use crate::protocol::tensor::WireNdArray;

        const THRESHOLD: usize = 64;
        // One position with 16 candidates: 16 * 8 bytes of token ids go in an
        // auxiliary frame, 16 * 4 bytes of logprobs too, the rank stays inline.
        let entries: Vec<TokenLogprob> = (0..16)
            .map(|i| TokenLogprob {
                token_id: 100 + i,
                logprob: -(i as f32),
                rank: if i == 0 { 3 } else { i },
            })
            .collect();
        let wire = WireLogprobs {
            logprob_token_ids: WireNdArray::from_i64(
                vec![1, 16],
                entries.iter().map(|e| i64::from(e.token_id)).collect(),
            )
            .unwrap(),
            logprobs: WireNdArray::from_f32(
                vec![1, 16],
                entries.iter().map(|e| e.logprob).collect(),
            )
            .unwrap(),
            token_ranks: WireNdArray::from_i64(vec![1], vec![3]).unwrap(),
            cu_num_generated_tokens: None,
            cu_num_generated_tokens_tensor: None,
        };
        let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 1,
            outputs: vec![EngineCoreOutput {
                request_id: "req-1".into(),
                new_token_ids: vec![100],
                new_logprobs: Some(MaybeWireLogprobs::Wire(Box::new(wire))),
                ..Default::default()
            }],
            timestamp: 2.5,
            weight_version: Some("v1".into()),
            ..Default::default()
        });

        let frames = outputs.into_frames(THRESHOLD).unwrap();
        assert_eq!(frames.len(), 3);
        let decoded = EngineCoreOutputs::from_frames(&frames).unwrap();
        let batch = decoded.as_request_batch().unwrap();
        assert_eq!((batch.engine_index, batch.timestamp), (1, 2.5));
        assert_eq!(batch.weight_version.as_deref(), Some("v1"));
        assert_eq!(
            *batch.outputs[0].new_logprobs.as_ref().unwrap().as_direct().unwrap(),
            Logprobs {
                positions: vec![PositionLogprobs { entries }]
            }
        );
    }

    #[test]
    fn engine_core_outputs_unpack_batched_sample_logprobs() {
        use crate::protocol::logprobs::{Logprobs, PositionLogprobs, TokenLogprob};

        let position = |token_id: u32| PositionLogprobs {
            entries: vec![
                TokenLogprob {
                    token_id,
                    logprob: -0.5,
                    rank: 1,
                },
                TokenLogprob {
                    token_id: token_id + 1,
                    logprob: -1.5,
                    rank: 1,
                },
            ],
        };
        let positions: Vec<_> = (0..3).map(|i| position(10 * i)).collect();
        let packed = |starts: Vec<usize>| WireEngineCoreOutputs {
            outputs: ["a", "b", "c"]
                .map(|request_id| EngineCoreOutput {
                    request_id: request_id.into(),
                    new_token_ids: vec![1],
                    ..Default::default()
                })
                .into(),
            packed_logprobs: Some(WireLogprobs {
                cu_num_generated_tokens: Some(starts),
                ..WireLogprobs::from_direct(&Logprobs {
                    positions: positions.clone(),
                })
                .unwrap()
            }),
            ..Default::default()
        };
        let decode = |wire: &WireEngineCoreOutputs| {
            EngineCoreOutputs::from_frames(&[Bytes::from(encode_msgpack(wire).unwrap())])
        };

        let decoded = decode(&packed(vec![0, 2, 2])).unwrap();
        let unpacked: Vec<_> = decoded
            .as_request_batch()
            .unwrap()
            .outputs
            .iter()
            .map(|output| output.new_logprobs.as_ref().map(|lp| lp.positions.clone()))
            .collect();
        assert_eq!(
            unpacked,
            vec![
                Some(positions[..2].to_vec()),
                None,
                Some(positions[2..].to_vec())
            ]
        );

        // Start rows that do not split the batched rows across the outputs fail.
        for starts in [vec![1, 2, 2], vec![0, 2, 1], vec![0, 2, 4], vec![0, 2]] {
            decode(&packed(starts)).unwrap_err();
        }
    }

    #[test]
    fn engine_core_outputs_pack_sample_logprobs_on_encode() {
        use crate::protocol::logprobs::{Logprobs, PositionLogprobs, TokenLogprob};

        let logprobs = |token_ids: &[u32], width: u32| Logprobs {
            positions: token_ids
                .iter()
                .map(|&token_id| PositionLogprobs {
                    entries: (0..width)
                        .map(|i| TokenLogprob {
                            token_id: token_id + i,
                            logprob: -(i as f32),
                            rank: if i == 0 { 2 } else { i },
                        })
                        .collect(),
                })
                .collect(),
        };
        let batch = |widths: [u32; 2]| {
            EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                outputs: [
                    ("a", Some(logprobs(&[10, 20], widths[0]))),
                    ("b", None),
                    ("c", Some(logprobs(&[30], widths[1]))),
                ]
                .map(|(request_id, new_logprobs)| EngineCoreOutput {
                    request_id: request_id.into(),
                    new_token_ids: vec![1],
                    new_logprobs: new_logprobs.map(MaybeWireLogprobs::Direct),
                    ..Default::default()
                })
                .into(),
                ..Default::default()
            })
        };

        let sent = batch([3, 3]);
        for threshold in [1, usize::MAX] {
            let frames = sent.clone().into_frames(threshold).unwrap();
            assert_eq!(EngineCoreOutputs::from_frames(&frames).unwrap(), sent);
        }
        // Every output's rows go in one batch, so they must have the same width.
        batch([3, 2]).into_frames(usize::MAX).unwrap_err();

        // An engine hands over row slices of its step's arrays, in their own
        // dtypes (int32 here, as NumPy has them): they are packed as bytes, and
        // decode to the same logprobs.
        let step = logprobs(&[10, 20, 30], 3);
        let entries = || step.positions.iter().flat_map(|position| &position.entries);
        let step_token_ids = WireNdArray::from_i32(
            vec![3, 3],
            entries().map(|entry| entry.token_id as i32).collect(),
        )
        .unwrap();
        let step_logprobs =
            WireNdArray::from_f32(vec![3, 3], entries().map(|entry| entry.logprob).collect())
                .unwrap();
        let step_ranks = WireNdArray::from_i32(
            vec![3],
            step.positions.iter().map(|position| position.entries[0].rank as i32).collect(),
        )
        .unwrap();
        let rows = |array: &WireNdArray, start: usize, end: usize| {
            let data = array.data.as_raw_view().unwrap();
            let row_bytes = data.len() / array.shape[0];
            let mut shape = array.shape.clone();
            shape[0] = end - start;
            WireNdArray::from_raw_bytes(
                array.dtype,
                shape,
                data.slice(start * row_bytes..end * row_bytes),
            )
        };
        let engine_batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            outputs: [("a", Some((0, 2))), ("b", None), ("c", Some((2, 3)))]
                .map(|(request_id, step_rows)| EngineCoreOutput {
                    request_id: request_id.into(),
                    new_token_ids: vec![1],
                    new_logprobs: step_rows.map(|(start, end)| {
                        MaybeWireLogprobs::Wire(Box::new(WireLogprobs {
                            logprob_token_ids: rows(&step_token_ids, start, end),
                            logprobs: rows(&step_logprobs, start, end),
                            token_ranks: rows(&step_ranks, start, end),
                            cu_num_generated_tokens: None,
                            cu_num_generated_tokens_tensor: None,
                        }))
                    }),
                    ..Default::default()
                })
                .into(),
            ..Default::default()
        });
        let frames = engine_batch.into_frames(usize::MAX).unwrap();
        let wire: WireEngineCoreOutputs = decode_msgpack(&frames[0]).unwrap();
        let packed = wire.packed_logprobs.unwrap();
        assert_eq!(packed.logprob_token_ids.dtype, step_token_ids.dtype);
        assert_eq!(packed.token_ranks.dtype, step_ranks.dtype);
        assert_eq!(EngineCoreOutputs::from_frames(&frames).unwrap(), sent);
    }

    #[test]
    fn engine_core_outputs_encode_utility_and_control() {
        for outputs in [
            EngineCoreOutputs::Utility(UtilityCallOutput {
                engine_index: 2,
                timestamp: 1.0,
                output: UtilityOutput {
                    call_id: 7_u64.into(),
                    failure_message: Some("boom".into()),
                    result: None,
                },
            }),
            EngineCoreOutputs::DpControl(DpControlOutput {
                engine_index: 0,
                timestamp: 1.0,
                control: DpControlMessage::WaveComplete(4),
            }),
        ] {
            let frames = outputs.clone().into_frames(0).unwrap();
            assert_eq!(EngineCoreOutputs::from_frames(&frames).unwrap(), outputs);
        }
    }

    #[test]
    fn engine_core_outputs_rejects_mixed_shape() {
        let outputs = WireEngineCoreOutputs {
            outputs: vec![EngineCoreOutput {
                request_id: "req-1".to_string(),
                new_token_ids: vec![7],
                ..Default::default()
            }],
            utility_output: Some(UtilityOutput {
                call_id: 1_u64.into(),
                failure_message: None,
                result: None,
            }),
            ..Default::default()
        };

        let error = EngineCoreOutputs::try_from(outputs).unwrap_err();
        expect_test::expect![[
            r#"messagepack decode failed for EngineCoreOutputs: invalid wire shape"#
        ]]
        .assert_eq(&error.to_string());
    }
}
