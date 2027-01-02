// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Fault-tolerance messages exchanged with the engine's `EngineCoreSentinel`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Sentinel `UtilityOutput.call_id` used for unsolicited fault-tolerance
/// engine status pushes from `EngineCoreSentinel`.
///
/// Original Python definition:
/// `vllm/v1/engine/__init__.py` (`FT_STATUS_CALL_ID = -2`).
pub const FT_STATUS_CALL_ID: i64 = -2;

/// Engine-core utility method name for fault-tolerance recovery instructions.
///
/// Original Python definition:
/// `vllm/v1/fault_tolerance/engine_core_sentinel.py` (`FT_UTILITY_METHOD`).
pub const FT_UTILITY_METHOD: &str = "handle_fault_tolerance";

/// Instructions accepted from external callers.
///
/// Original Python definition:
/// `vllm/v1/fault_tolerance/utils.py` (`ALLOWED_FT_INSTRUCTIONS`).
pub const ALLOWED_FT_INSTRUCTIONS: &[&str] = &["pause", "retry", "scale_down"];

/// Return whether `instruction` is an allowed fault-tolerance instruction.
pub fn is_allowed_ft_instruction(instruction: &str) -> bool {
    ALLOWED_FT_INSTRUCTIONS.contains(&instruction)
}

/// Fault-tolerance recovery instruction sent via the `handle_fault_tolerance`
/// utility RPC.
///
/// Python's `FaultToleranceRequest` is not `array_like`, and
/// `EngineCoreSentinel.handle_command` unpacks it with
/// `FaultToleranceRequest(**ft_args)`, so it must reach the engine as a named
/// map. `rmpv::ext::to_value` encodes plain structs as arrays, hence the
/// conversion through [`Map`].
///
/// Original Python definition:
/// `vllm/v1/fault_tolerance/utils.py` (`FaultToleranceRequest`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(into = "Map<String, Value>")]
pub struct FaultToleranceRequest {
    pub instruction: String,
    #[serde(default)]
    pub params: Map<String, Value>,
    #[serde(default)]
    pub request_id: String,
}

impl From<FaultToleranceRequest> for Map<String, Value> {
    fn from(request: FaultToleranceRequest) -> Self {
        Map::from_iter([
            (
                "instruction".to_string(),
                Value::String(request.instruction),
            ),
            ("params".to_string(), Value::Object(request.params)),
            ("request_id".to_string(), Value::String(request.request_id)),
        ])
    }
}

/// Result returned by the engine's `handle_fault_tolerance` utility RPC, as
/// the `msgspec.structs.asdict` map that `EngineCoreSentinel.handle_command`
/// replies with.
///
/// Original Python definition:
/// `vllm/v1/fault_tolerance/utils.py` (`FaultToleranceResult`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct FaultToleranceResult {
    pub request_id: String,
    pub success: bool,
    #[serde(default)]
    pub reason: Option<String>,
}

#[cfg(test)]
mod tests {
    use rmpv::Value as MsgpackValue;
    use serde_json::{Map, json};

    use super::{FT_UTILITY_METHOD, FaultToleranceRequest, is_allowed_ft_instruction};
    use crate::protocol::utility::EngineCoreUtilityRequest;
    use crate::protocol::{decode_value, encode_msgpack};

    #[test]
    fn allowed_instructions_match_python() {
        assert!(is_allowed_ft_instruction("pause"));
        assert!(is_allowed_ft_instruction("retry"));
        assert!(is_allowed_ft_instruction("scale_down"));
        assert!(!is_allowed_ft_instruction("restart"));
        assert!(!is_allowed_ft_instruction(""));
    }

    #[test]
    fn fault_tolerance_request_serializes_as_named_map_inside_utility_args() {
        let ft_request = FaultToleranceRequest {
            instruction: "scale_down".to_string(),
            params: Map::from_iter([("abort".to_string(), json!(true))]),
            request_id: "ft-req-1".to_string(),
        };

        let request =
            EngineCoreUtilityRequest::new(0, 11, FT_UTILITY_METHOD, (&ft_request,)).unwrap();
        let value = decode_value(&encode_msgpack(&request).unwrap()).unwrap();

        let MsgpackValue::Array(frame) = value else {
            panic!("expected utility request array, got {value:?}");
        };
        assert_eq!(frame[2], MsgpackValue::from(FT_UTILITY_METHOD));
        let MsgpackValue::Array(args) = &frame[3] else {
            panic!("expected utility args array, got {:?}", frame[3]);
        };
        assert_eq!(
            args.as_slice(),
            [MsgpackValue::Map(vec![
                ("instruction".into(), "scale_down".into()),
                (
                    "params".into(),
                    MsgpackValue::Map(vec![("abort".into(), true.into())])
                ),
                ("request_id".into(), "ft-req-1".into()),
            ])]
        );
    }
}
