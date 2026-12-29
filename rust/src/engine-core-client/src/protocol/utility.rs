// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::any::type_name;
use std::fmt;
use std::str::FromStr;

use rmpv::Value;
use serde::{Deserialize, Serialize};
use serde_default::DefaultFromSerde;
use serde_tuple::{Deserialize_tuple, Serialize_tuple};
use serde_with::{DeserializeFromStr, SerializeDisplay, serde_as};
use thiserror_ext::AsReport;

use super::{OpaqueValue, default_opaque_value_nil};
use crate::error::{Error, Result};

/// How pause/sleep utility calls handle in-flight requests.
///
/// Use display/from-str serde so MessagePack utility args stay as Python
/// literal strings instead of serde enum variant tuples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, SerializeDisplay, DeserializeFromStr)]
pub enum PauseMode {
    /// Abort all in-flight requests immediately.
    #[default]
    Abort,
    /// Wait for in-flight requests to complete.
    Wait,
    /// Freeze queued requests so they can resume later.
    Keep,
}

impl PauseMode {
    /// Return the Python literal used on the utility-call wire.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Abort => "abort",
            Self::Wait => "wait",
            Self::Keep => "keep",
        }
    }
}

impl fmt::Display for PauseMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PauseMode {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "abort" => Ok(Self::Abort),
            "wait" => Ok(Self::Wait),
            "keep" => Ok(Self::Keep),
            other => Err(format!(
                "invalid pause mode `{other}`; expected one of: abort, wait, keep"
            )),
        }
    }
}

/// Process checkpoint lifecycle of an engine, as Python's `CheckpointState`.
///
/// It serves only while `Running`, and may go through the cycle any number of
/// times. Display/from-str serde keeps the Python literal strings on the
/// MessagePack wire and in JSON responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, SerializeDisplay, DeserializeFromStr)]
pub enum CheckpointState {
    /// Serving requests.
    Running,
    /// Draining, then releasing what a checkpoint must not contain.
    Preparing,
    /// Safe to capture.
    Prepared,
    /// Bringing back what preparing released.
    Restoring,
    /// Preparing or restoring failed.
    Failed,
}

impl CheckpointState {
    /// Return the Python literal used on the utility-call wire.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Preparing => "preparing",
            Self::Prepared => "prepared",
            Self::Restoring => "restoring",
            Self::Failed => "failed",
        }
    }
}

impl fmt::Display for CheckpointState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CheckpointState {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "running" => Ok(Self::Running),
            "preparing" => Ok(Self::Preparing),
            "prepared" => Ok(Self::Prepared),
            "restoring" => Ok(Self::Restoring),
            "failed" => Ok(Self::Failed),
            other => Err(format!(
                "invalid checkpoint state `{other}`; expected one of: running, preparing, \
                 prepared, restoring, failed"
            )),
        }
    }
}

/// An engine's answer to the `check_health_generate` utility call, as
/// Python's `EngineHealthState`, sent as its literal string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, DeserializeFromStr)]
pub enum EngineHealthState {
    /// The engine was idle and ran a forward probe.
    Ok,
    /// The engine had work, so its step loop proved it can run the model.
    Busy,
    /// The engine is sleeping or paused.
    Sleeping,
}

impl FromStr for EngineHealthState {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "ok" => Ok(Self::Ok),
            "busy" => Ok(Self::Busy),
            "sleeping" => Ok(Self::Sleeping),
            other => Err(format!(
                "invalid engine health state `{other}`; expected one of: ok, busy, sleeping"
            )),
        }
    }
}

/// Level of the `sleep` utility call, sent as Python's integer level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(into = "u32", try_from = "u32")]
pub enum SleepLevel {
    /// Level 0: pause scheduling only, without changing GPU memory.
    PauseOnly,
    /// Level 1: offload model weights to CPU and discard the KV cache.
    OffloadWeights,
    /// Level 2: discard all GPU memory.
    DiscardAll,
}

impl From<SleepLevel> for u32 {
    fn from(level: SleepLevel) -> Self {
        match level {
            SleepLevel::PauseOnly => 0,
            SleepLevel::OffloadWeights => 1,
            SleepLevel::DiscardAll => 2,
        }
    }
}

impl TryFrom<u32> for SleepLevel {
    type Error = String;

    fn try_from(level: u32) -> std::result::Result<Self, Self::Error> {
        match level {
            0 => Ok(Self::PauseOnly),
            1 => Ok(Self::OffloadWeights),
            2 => Ok(Self::DiscardAll),
            other => Err(format!(
                "invalid sleep level `{other}`; expected one of: 0, 1, 2"
            )),
        }
    }
}

/// One worker's answer to the `staging_status` worker method, a `(done,
/// error)` pair: whether its last `stage_weights` has finished, and the
/// `repr` of the error that failed it.
#[derive(Debug, Deserialize_tuple)]
pub struct StagingStatus {
    pub done: bool,
    pub error: Option<String>,
}

/// Utility call id as carried on the engine-core MessagePack wire.
///
/// Python emits utility ids as MessagePack integers, including values that may
/// require unsigned 64-bit encoding. Keep MessagePack's signed/unsigned
/// integer distinction instead of flattening to `i64` or `u64` at decode time.
#[derive(Clone, Copy, PartialEq)]
pub struct UtilityCallId(rmpv::Integer);

impl UtilityCallId {
    /// Returns the integer represented as `u64` if possible, or else `None`.
    /// This is the typical case for utility calls.
    pub fn as_u64(self) -> Option<u64> {
        self.0.as_u64()
    }

    /// Returns the integer represented as `i64` if possible, or else `None`.
    pub fn as_i64(self) -> Option<i64> {
        self.0.as_i64()
    }
}

impl Default for UtilityCallId {
    fn default() -> Self {
        Self(0_u64.into())
    }
}

impl From<u64> for UtilityCallId {
    fn from(value: u64) -> Self {
        Self(value.into())
    }
}

impl TryFrom<Value> for UtilityCallId {
    type Error = String;

    fn try_from(value: Value) -> std::result::Result<Self, Self::Error> {
        match value {
            Value::Integer(value) => Ok(UtilityCallId(value)),
            other => Err(format!(
                "expected a MessagePack integer utility call id, got {other}"
            )),
        }
    }
}

impl PartialEq<u64> for UtilityCallId {
    fn eq(&self, other: &u64) -> bool {
        self.as_u64() == Some(*other)
    }
}

impl fmt::Debug for UtilityCallId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl fmt::Display for UtilityCallId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl Serialize for UtilityCallId {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        Value::Integer(self.0).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for UtilityCallId {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        match value {
            Value::Integer(value) => Ok(UtilityCallId(value)),
            other => Err(serde::de::Error::custom(format!(
                "expected a MessagePack integer utility call id, got {other}"
            ))),
        }
    }
}

/// A Python `bytes` value in utility args or results, encoded as a
/// MessagePack `bin`. A plain `Vec<u8>` would encode as an array of integers.
#[serde_as]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PyBytes(#[serde_as(as = "serde_with::Bytes")] pub Vec<u8>);

/// Engine-core utility call payload sent from frontend to engine.
///
/// Original Python payload shape:
/// `(client_index, call_id, method_name, args)`
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple)]
pub struct EngineCoreUtilityRequest {
    pub client_index: u32,
    pub call_id: UtilityCallId,
    pub method_name: String,
    pub args: OpaqueValue,
}

impl EngineCoreUtilityRequest {
    /// Create a new utility request with the given strongly typed arguments,
    /// encoding them into the expected msgpack value format.
    pub fn new<T>(
        client_index: u32,
        call_id: u64,
        method_name: impl Into<String>,
        args: T,
    ) -> Result<Self>
    where
        T: Serialize + std::fmt::Debug,
    {
        let args = rmpv::ext::to_value(&args).map_err(|error| Error::Encode {
            target_type: type_name::<T>(),
            message: format!(
                "failed to encode utility args `{args:?}`: {}",
                error.to_report_string()
            ),
        })?;
        let args = match args {
            Value::Nil => Value::Array(Vec::new()),
            other => other,
        };

        Ok(Self {
            client_index,
            call_id: UtilityCallId::from(call_id),
            method_name: method_name.into(),
            args,
        })
    }
}

/// Result of a utility call.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/f22d6e026798a74e6542a52ef776c054f2de572a/vllm/v1/engine/__init__.py#L174-L183>
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple, DefaultFromSerde)]
pub struct UtilityOutput {
    pub call_id: UtilityCallId,
    /// Non-`None` implies the call failed and `result` should be ignored.
    #[serde(default)]
    pub failure_message: Option<String>,
    #[serde(default)]
    pub result: Option<UtilityResultEnvelope>,
}

/// Python `UtilityResult` wrapper carried inside `UtilityOutput.result`.
///
/// Upstream reference:
/// <https://github.com/vllm-project/vllm/blob/bc2c0c86efb28e77677a3cfb8687e976914a313a/vllm/v1/serial_utils.py#L178-L185>
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple)]
pub struct UtilityResultEnvelope {
    /// Recursive type information encoded on Python side, serving as the hint
    /// for deserialization. We don't care it here as in Rust frontend all
    /// utility calls are strongly-typed.
    #[serde(default)]
    type_info: Option<OpaqueValue>,
    /// The actual utility result.
    #[serde(default = "default_opaque_value_nil")]
    result: OpaqueValue,
}

impl UtilityResultEnvelope {
    /// Create a utility result envelope without type information.
    pub fn without_type_info(result: OpaqueValue) -> Self {
        Self {
            type_info: None,
            result,
        }
    }
}

impl UtilityOutput {
    /// Decode the typed result of a utility call.
    pub fn into_typed_result<T>(self, method: &str) -> Result<T>
    where
        T: serde::de::DeserializeOwned,
    {
        if let Some(message) = self.failure_message {
            return Err(Error::UtilityCallFailed {
                method: method.to_string(),
                call_id: self.call_id,
                message,
            });
        }

        let result = self.result.map(|e| e.result).unwrap_or(Value::Nil);

        rmpv::ext::from_value(result).map_err(|error| Error::UtilityResultDecode {
            method: method.to_string(),
            call_id: self.call_id,
            message: error.to_report_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rmpv::Value;
    use serde::Serialize;

    use super::{
        EngineCoreUtilityRequest, PauseMode, PyBytes, UtilityOutput, UtilityResultEnvelope,
    };
    use crate::Error;
    use crate::protocol::{decode_msgpack, decode_value, encode_msgpack};

    fn utility_result_value<T>(value: T) -> UtilityResultEnvelope
    where
        T: Serialize,
    {
        UtilityResultEnvelope::without_type_info(rmpv::ext::to_value(value).unwrap())
    }

    #[test]
    fn utility_request_serializes_as_tuple_payload() {
        let request = EngineCoreUtilityRequest::new(7, 42, "is_sleeping", ()).unwrap();

        let encoded = encode_msgpack(&request).unwrap();
        let value = decode_value(&encoded).unwrap();
        let array = match value {
            Value::Array(array) => array,
            other => panic!("expected utility request array, got {other:?}"),
        };

        assert_eq!(array.len(), 4);
        assert_eq!(array[0], Value::from(7));
        assert_eq!(array[1], Value::from(42));
        assert_eq!(array[2], Value::from("is_sleeping"));
        assert_eq!(array[3], Value::Array(Vec::new()));
    }

    #[test]
    fn pause_mode_serializes_as_python_literal() {
        let request =
            EngineCoreUtilityRequest::new(7, 42, "pause_scheduler", (PauseMode::Abort, true))
                .unwrap();

        let encoded = encode_msgpack(&request).unwrap();
        let value = decode_value(&encoded).unwrap();
        let array = match value {
            Value::Array(array) => array,
            other => panic!("expected utility request array, got {other:?}"),
        };

        assert_eq!(array[2], Value::from("pause_scheduler"));
        assert_eq!(
            array[3],
            Value::Array(vec![Value::from("abort"), Value::from(true)])
        );
    }

    #[test]
    fn utility_output_decodes_typed_result() {
        let output = UtilityOutput {
            call_id: 9_u64.into(),
            failure_message: None,
            result: Some(utility_result_value(true)),
        };

        assert!(output.into_typed_result::<bool>("is_sleeping").unwrap());
    }

    #[test]
    fn utility_output_decodes_unsigned_64_bit_call_id() {
        let value = Value::Array(vec![Value::from(u64::MAX), Value::Nil, Value::Nil]);
        let mut encoded = Vec::new();
        rmpv::encode::write_value(&mut encoded, &value).unwrap();

        let output: UtilityOutput = decode_msgpack(&encoded).unwrap();

        assert_eq!(output.call_id.as_u64(), Some(u64::MAX));
    }

    #[test]
    fn utility_output_decodes_signed_negative_call_id() {
        let value = Value::Array(vec![Value::from(-1), Value::Nil, Value::Nil]);
        let mut encoded = Vec::new();
        rmpv::encode::write_value(&mut encoded, &value).unwrap();

        let output: UtilityOutput = decode_msgpack(&encoded).unwrap();

        assert_eq!(output.call_id.as_u64(), None);
    }

    #[test]
    fn utility_output_decodes_other_negative_call_id() {
        let value = Value::Array(vec![Value::from(-2), Value::Nil, Value::Nil]);
        let mut encoded = Vec::new();
        rmpv::encode::write_value(&mut encoded, &value).unwrap();

        let output: UtilityOutput = decode_msgpack(&encoded).unwrap();

        assert_eq!(output.call_id.as_u64(), None);
        assert_eq!(output.call_id.as_i64(), Some(-2));
    }

    #[test]
    fn utility_output_reports_failure_message() {
        let error = UtilityOutput {
            call_id: 9_u64.into(),
            failure_message: Some("boom".to_string()),
            result: None,
        }
        .into_typed_result::<bool>("is_sleeping")
        .unwrap_err();

        assert_matches!(
            error,
            Error::UtilityCallFailed {
                method,
                call_id,
                message
            } if method == "is_sleeping" && call_id == 9 && message == "boom"
        );
    }

    #[test]
    fn utility_output_decodes_missing_result_as_unit() {
        UtilityOutput {
            call_id: 3_u64.into(),
            failure_message: None,
            result: None,
        }
        .into_typed_result::<()>("reset_mm_cache")
        .unwrap();
    }

    #[test]
    fn utility_output_decodes_nil_result_as_unit() {
        UtilityOutput {
            call_id: 4_u64.into(),
            failure_message: None,
            result: Some(UtilityResultEnvelope::without_type_info(Value::Nil)),
        }
        .into_typed_result::<()>("sleep")
        .unwrap();
    }

    #[test]
    fn py_bytes_arg_encodes_as_msgpack_bin() {
        let request = EngineCoreUtilityRequest::new(
            7,
            42,
            "kv_connector_rpc",
            (PyBytes(b"\x00rpc".to_vec()),),
        )
        .unwrap();

        let encoded = encode_msgpack(&request).unwrap();
        let value = decode_value(&encoded).unwrap();
        let array = value.as_array().expect("utility request array");

        assert_eq!(array[2], Value::from("kv_connector_rpc"));
        assert_eq!(
            array[3],
            Value::Array(vec![Value::Binary(b"\x00rpc".to_vec())])
        );
    }

    #[test]
    fn utility_output_decodes_py_bytes_and_none_results() {
        let decode = |result: Value| {
            UtilityOutput {
                call_id: 5_u64.into(),
                failure_message: None,
                result: Some(UtilityResultEnvelope::without_type_info(result)),
            }
            .into_typed_result::<Option<PyBytes>>("kv_connector_rpc")
            .unwrap()
        };

        assert_eq!(
            decode(Value::Binary(b"reply".to_vec())),
            Some(PyBytes(b"reply".to_vec()))
        );
        assert_eq!(decode(Value::Binary(Vec::new())), Some(PyBytes(Vec::new())));
        assert_eq!(decode(Value::Nil), None);
    }
}
