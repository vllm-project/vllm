// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::BTreeSet;

use bytes::Bytes;
use rmpv::Value;

use super::{Logprobs, PositionLogprobs, TokenLogprob, WireLogprobs};
use crate::protocol::output::{EngineCoreFinishReason, EngineCoreOutputs};
use crate::protocol::tensor::WireNdArray;

fn encode_value(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, value).unwrap();
    out
}

/// Set a logprobs payload's `cu_num_generated_tokens`, as the engine does for
/// `EngineCoreOutputs.packed_logprobs`.
fn with_starts(logprobs: Value, starts: &[usize]) -> Value {
    let Value::Array(mut fields) = logprobs else {
        panic!("logprobs payload must be an array");
    };
    fields[3] = Value::Array(starts.iter().copied().map(Value::from).collect());
    Value::Array(fields)
}

/// An `EngineCoreOutputs` message for `outputs`, with the outputs' sample
/// logprobs batched in `packed_logprobs`.
fn outputs_wire(outputs: Vec<Value>, packed_logprobs: Option<Value>) -> Value {
    Value::Array(vec![
        Value::from(0),
        Value::Array(outputs),
        Value::Nil,
        Value::from(0.0),
        Value::Nil,
        Value::Array(vec![Value::from("req-1")]),
        Value::Nil,
        Value::Nil,
        Value::Nil,
        packed_logprobs.unwrap_or(Value::Nil),
    ])
}

fn output_wire(request_id: &str, prompt_logprobs: Option<Value>) -> Value {
    Value::Array(vec![
        Value::from(request_id),
        Value::Array(vec![Value::from(7), Value::from(8)]),
        prompt_logprobs.unwrap_or(Value::Nil),
        Value::Nil,
        Value::from(EngineCoreFinishReason::Length as u8),
    ])
}

fn output_wire_with_custom_fields(
    new_logprobs: Option<Value>,
    prompt_logprobs: Option<Value>,
) -> Value {
    outputs_wire(
        vec![output_wire("req-1", prompt_logprobs)],
        new_logprobs.map(|logprobs| with_starts(logprobs, &[0])),
    )
}

fn ndarray_value(dtype: &str, shape: &[usize], data: Value) -> Value {
    Value::Array(vec![
        Value::from(dtype),
        Value::Array(shape.iter().copied().map(Value::from).collect()),
        data,
    ])
}

fn inline_logprobs_value() -> Value {
    let ids = Value::Ext(
        3,
        vec![
            1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0,
            0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
        ],
    );
    let probs = Value::Ext(
        3,
        vec![
            0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64, 0, 0, 160, 64, 0, 0, 192, 64,
        ],
    );
    let ranks = Value::Ext(3, vec![1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
    Value::Array(vec![
        ndarray_value("<i8", &[2, 3], ids),
        ndarray_value("<f4", &[2, 3], probs),
        ndarray_value("<i8", &[2], ranks),
        Value::Nil,
    ])
}

fn inline_prompt_logprobs_value() -> Value {
    let ids = Value::Ext(
        3,
        vec![
            10, 0, 0, 0, 0, 0, 0, 0, 11, 0, 0, 0, 0, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 13, 0, 0, 0,
            0, 0, 0, 0, 14, 0, 0, 0, 0, 0, 0, 0, 15, 0, 0, 0, 0, 0, 0, 0,
        ],
    );
    let probs = Value::Ext(
        3,
        vec![
            0, 0, 32, 65, 0, 0, 48, 65, 0, 0, 64, 65, 0, 0, 80, 65, 0, 0, 96, 65, 0, 0, 112, 65,
        ],
    );
    let ranks = Value::Ext(3, vec![3, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0]);
    Value::Array(vec![
        ndarray_value("int64", &[2, 3], ids),
        ndarray_value("float32", &[2, 3], probs),
        ndarray_value("int64", &[2], ranks),
        Value::Nil,
        Value::Nil,
    ])
}

fn expected_sample_logprobs() -> Logprobs {
    Logprobs {
        positions: vec![
            PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: 1,
                        logprob: 1.0,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: 2,
                        logprob: 2.0,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: 3,
                        logprob: 3.0,
                        rank: 2,
                    },
                ],
            },
            PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: 4,
                        logprob: 4.0,
                        rank: 2,
                    },
                    TokenLogprob {
                        token_id: 5,
                        logprob: 5.0,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: 6,
                        logprob: 6.0,
                        rank: 2,
                    },
                ],
            },
        ],
    }
}

fn expected_prompt_logprobs() -> Logprobs {
    Logprobs {
        positions: vec![
            PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: 10,
                        logprob: 10.0,
                        rank: 3,
                    },
                    TokenLogprob {
                        token_id: 11,
                        logprob: 11.0,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: 12,
                        logprob: 12.0,
                        rank: 2,
                    },
                ],
            },
            PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: 13,
                        logprob: 13.0,
                        rank: 4,
                    },
                    TokenLogprob {
                        token_id: 14,
                        logprob: 14.0,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: 15,
                        logprob: 15.0,
                        rank: 2,
                    },
                ],
            },
        ],
    }
}

#[test]
fn decodes_inline_new_logprobs() {
    let frames = vec![Bytes::from(encode_value(&output_wire_with_custom_fields(
        Some(inline_logprobs_value()),
        None,
    )))];
    let decoded = EngineCoreOutputs::from_frames(&frames).unwrap().into_request_batch().unwrap();

    let logprobs = decoded.outputs[0].new_logprobs.clone().unwrap().into_direct().unwrap();
    assert_eq!(logprobs, expected_sample_logprobs());
    assert_eq!(
        decoded.finished_requests,
        Some(BTreeSet::from(["req-1".to_string()]))
    );
}

#[test]
fn decodes_2d_token_ranks() {
    // Per-token ranks after sampled-token dedup: remaining top-k entries keep
    // their original 1-based positions (1, 2, 3) rather than sequential 1, 2.
    let ids = Value::Ext(
        3,
        vec![
            1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0,
        ],
    );
    let probs = Value::Ext(3, vec![0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64]);
    let ranks = Value::Ext(
        3,
        vec![
            1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0,
        ],
    );
    let frames = vec![Bytes::from(encode_value(&output_wire_with_custom_fields(
        Some(Value::Array(vec![
            ndarray_value("<i8", &[1, 3], ids),
            ndarray_value("<f4", &[1, 3], probs),
            ndarray_value("<i8", &[1, 3], ranks),
            Value::Nil,
        ])),
        None,
    )))];
    let decoded = EngineCoreOutputs::from_frames(&frames).unwrap().into_request_batch().unwrap();
    let logprobs = decoded.outputs[0].new_logprobs.clone().unwrap().into_direct().unwrap();
    assert_eq!(
        logprobs,
        Logprobs {
            positions: vec![PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: 1,
                        logprob: 1.0,
                        rank: 1,
                    },
                    TokenLogprob {
                        token_id: 2,
                        logprob: 2.0,
                        rank: 2,
                    },
                    TokenLogprob {
                        token_id: 3,
                        logprob: 3.0,
                        rank: 3,
                    },
                ],
            }],
        }
    );
}

#[test]
fn decodes_multipart_new_logprobs() {
    let frames = vec![
        Bytes::from(encode_value(&output_wire_with_custom_fields(
            Some(Value::Array(vec![
                ndarray_value("<i8", &[2, 3], Value::from(1)),
                ndarray_value("<f4", &[2, 3], Value::from(2)),
                ndarray_value("<i8", &[2], Value::from(3)),
                Value::Nil,
            ])),
            None,
        ))),
        Bytes::from_static(&[
            1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0,
            0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
        ]),
        Bytes::from_static(&[
            0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64, 0, 0, 160, 64, 0, 0, 192, 64,
        ]),
        Bytes::from_static(&[1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    ];
    let decoded = EngineCoreOutputs::from_frames(&frames).unwrap().into_request_batch().unwrap();

    let logprobs = decoded.outputs[0].new_logprobs.clone().unwrap().into_direct().unwrap();
    assert_eq!(logprobs, expected_sample_logprobs());
}

#[test]
fn decodes_inline_prompt_logprobs() {
    let frames = vec![Bytes::from(encode_value(&output_wire_with_custom_fields(
        None,
        Some(inline_prompt_logprobs_value()),
    )))];
    let decoded = EngineCoreOutputs::from_frames(&frames).unwrap().into_request_batch().unwrap();

    let logprobs = decoded.outputs[0]
        .new_prompt_logprobs_tensors
        .clone()
        .unwrap()
        .into_direct()
        .unwrap();
    assert_eq!(logprobs, expected_prompt_logprobs());
}

#[test]
fn rejects_non_none_cu_num_generated_tokens_tensor() {
    let Value::Array(mut fields) = inline_prompt_logprobs_value() else {
        panic!("inline_prompt_logprobs_value must be an array");
    };
    fields[4] = Value::from(42);

    let frames = vec![Bytes::from(encode_value(&output_wire_with_custom_fields(
        None,
        Some(Value::Array(fields)),
    )))];

    let error = EngineCoreOutputs::from_frames(&frames).unwrap_err();
    let crate::error::Error::ExtValueDecode { message } = &error else {
        panic!("expected ValueDecodeExt");
    };
    assert_eq!(
        message,
        "new_prompt_logprobs_tensors.cu_num_generated_tokens_tensor: \
         expected None for per-request engine-core logprobs payload"
    );
}

#[test]
fn decodes_big_endian_payloads() {
    let frames = vec![Bytes::from(encode_value(&output_wire_with_custom_fields(
        Some(Value::Array(vec![
            ndarray_value(">i4", &[1, 2], Value::Ext(3, vec![0, 0, 0, 1, 0, 0, 0, 2])),
            ndarray_value(
                ">f4",
                &[1, 2],
                Value::Ext(3, vec![63, 128, 0, 0, 64, 0, 0, 0]),
            ),
            ndarray_value(">i4", &[1], Value::Ext(3, vec![0, 0, 0, 3])),
            Value::Nil,
        ])),
        None,
    )))];
    let decoded = EngineCoreOutputs::from_frames(&frames).unwrap().into_request_batch().unwrap();
    let logprobs = decoded.outputs[0].new_logprobs.clone().unwrap().into_direct().unwrap();
    assert_eq!(
        logprobs,
        Logprobs {
            positions: vec![PositionLogprobs {
                entries: vec![
                    TokenLogprob {
                        token_id: 1,
                        logprob: 1.0,
                        rank: 3,
                    },
                    TokenLogprob {
                        token_id: 2,
                        logprob: 2.0,
                        rank: 1,
                    },
                ],
            }],
        }
    );
}

#[test]
fn rejects_supported_array_dtypes_in_incompatible_logprobs_fields() {
    for (ids_dtype, probs_dtype, field) in [
        ("<u4", "<f4", "logprob_token_ids"),
        ("<i4", "<i4", "logprobs"),
    ] {
        let frames = vec![Bytes::from(encode_value(&output_wire_with_custom_fields(
            Some(Value::Array(vec![
                ndarray_value(ids_dtype, &[1, 1], Value::Ext(3, vec![0; 4])),
                ndarray_value(probs_dtype, &[1, 1], Value::Ext(3, vec![0; 4])),
                ndarray_value("<i4", &[1], Value::Ext(3, vec![1, 0, 0, 0])),
                Value::Nil,
            ])),
            None,
        )))];
        let error = EngineCoreOutputs::from_frames(&frames).unwrap_err();
        let crate::error::Error::ExtValueDecode { message } = error else {
            panic!("expected ExtValueDecode");
        };
        assert!(message.starts_with(&format!("packed_logprobs.{field}: expected dtype")));
    }
}

#[test]
fn rejects_non_none_cu_num_generated_tokens() {
    let frames = vec![Bytes::from(encode_value(&output_wire_with_custom_fields(
        None,
        Some(Value::Array(vec![
            ndarray_value("<i8", &[1, 1], Value::Ext(3, vec![1, 0, 0, 0, 0, 0, 0, 0])),
            ndarray_value("<f4", &[1, 1], Value::Ext(3, vec![0, 0, 128, 63])),
            ndarray_value("<i8", &[1], Value::Ext(3, vec![1, 0, 0, 0, 0, 0, 0, 0])),
            Value::Array(vec![Value::from(0usize), Value::from(1usize)]),
        ])),
    )))];

    let error = EngineCoreOutputs::from_frames(&frames).unwrap_err();
    let crate::error::Error::ExtValueDecode { message } = &error else {
        panic!("expected ValueDecodeExt");
    };
    assert_eq!(
        message,
        "new_prompt_logprobs_tensors.cu_num_generated_tokens: expected None for per-request engine-core logprobs payload, got [0, 1]"
    );
    assert_eq!(
        error.to_string(),
        "messagepack ext value decode failed: new_prompt_logprobs_tensors.cu_num_generated_tokens: expected None for per-request engine-core logprobs payload, got [0, 1]"
    );
}

#[test]
fn decodes_zero_row_logprobs_as_empty() {
    for shape in [[0usize, 0], [0, 3]] {
        let frames = vec![Bytes::from(encode_value(&output_wire_with_custom_fields(
            None,
            Some(Value::Array(vec![
                ndarray_value("<i8", &shape, Value::Ext(3, Vec::new())),
                ndarray_value("<f4", &shape, Value::Ext(3, Vec::new())),
                ndarray_value("<i8", &[0], Value::Ext(3, Vec::new())),
                Value::Nil,
            ])),
        )))];
        let decoded =
            EngineCoreOutputs::from_frames(&frames).unwrap().into_request_batch().unwrap();
        let logprobs = decoded.outputs[0]
            .new_prompt_logprobs_tensors
            .clone()
            .unwrap()
            .into_direct()
            .unwrap();
        assert!(logprobs.is_empty());
    }
}

#[test]
fn rejects_zero_column_logprobs_with_rows() {
    let ranks = Value::Ext(3, vec![1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    let frames = vec![Bytes::from(encode_value(&output_wire_with_custom_fields(
        Some(Value::Array(vec![
            ndarray_value("<i8", &[2, 0], Value::Ext(3, Vec::new())),
            ndarray_value("<f4", &[2, 0], Value::Ext(3, Vec::new())),
            ndarray_value("<i8", &[2], ranks),
            Value::Nil,
        ])),
        None,
    )))];

    let error = EngineCoreOutputs::from_frames(&frames).unwrap_err();
    let crate::error::Error::ExtValueDecode { message } = &error else {
        panic!("expected ExtValueDecode");
    };
    assert_eq!(
        message,
        "packed_logprobs: zero-column logprobs payload with 2 rows"
    );
}

fn logprobs_value(ids: &[i64], probs: &[f32], ranks: &[i64]) -> Value {
    let rows = ranks.len();
    let cols = ids.len() / rows;
    Value::Array(vec![
        ndarray_value(
            "<i8",
            &[rows, cols],
            Value::Ext(3, ids.iter().flat_map(|v| v.to_le_bytes()).collect()),
        ),
        ndarray_value(
            "<f4",
            &[rows, cols],
            Value::Ext(3, probs.iter().flat_map(|v| v.to_le_bytes()).collect()),
        ),
        ndarray_value(
            "<i8",
            &[rows],
            Value::Ext(3, ranks.iter().flat_map(|v| v.to_le_bytes()).collect()),
        ),
        Value::Nil,
    ])
}

#[test]
fn zero_sampled_rank_does_not_fail_frame_mates() {
    // A batched EngineCoreOutputs frame where one request's row has rank 0
    // must still resolve; the other requests' logprobs stay intact.
    let frames = vec![Bytes::from(encode_value(&outputs_wire(
        vec![
            output_wire(
                "req-nan",
                Some(logprobs_value(
                    &[7, 8],
                    &[f32::NAN, f32::NEG_INFINITY],
                    &[0],
                )),
            ),
            output_wire("req-ok", None),
        ],
        Some(with_starts(
            logprobs_value(
                &[1, 2, 3, 4],
                &[f32::NAN, f32::NEG_INFINITY, -3.0, -0.5],
                &[0, 7],
            ),
            &[0, 1],
        )),
    )))];
    let decoded = EngineCoreOutputs::from_frames(&frames).unwrap().into_request_batch().unwrap();

    let bad = decoded.outputs[0].new_logprobs.as_ref().unwrap();
    let prompt = decoded.outputs[0].new_prompt_logprobs_tensors.as_ref().unwrap();
    let good = decoded.outputs[1].new_logprobs.as_ref().unwrap();
    expect_test::expect![[r#"
        (
            Logprobs {
                positions: [
                    PositionLogprobs {
                        entries: [
                            TokenLogprob {
                                token_id: 1,
                                logprob: NaN,
                                rank: 0,
                            },
                            TokenLogprob {
                                token_id: 2,
                                logprob: -inf,
                                rank: 1,
                            },
                        ],
                    },
                ],
            },
            Logprobs {
                positions: [
                    PositionLogprobs {
                        entries: [
                            TokenLogprob {
                                token_id: 7,
                                logprob: NaN,
                                rank: 0,
                            },
                            TokenLogprob {
                                token_id: 8,
                                logprob: -inf,
                                rank: 1,
                            },
                        ],
                    },
                ],
            },
            Logprobs {
                positions: [
                    PositionLogprobs {
                        entries: [
                            TokenLogprob {
                                token_id: 3,
                                logprob: -3.0,
                                rank: 7,
                            },
                            TokenLogprob {
                                token_id: 4,
                                logprob: -0.5,
                                rank: 1,
                            },
                        ],
                    },
                ],
            },
        )
    "#]]
    .assert_debug_eq(&(&**bad, &**prompt, &**good));
}

#[test]
fn wire_logprobs_encode_fits_both_python_tuples() {
    // `LogprobsLists` takes at most four elements; only a set
    // `cu_num_generated_tokens_tensor` makes a fifth.
    let mut wire = WireLogprobs {
        logprob_token_ids: WireNdArray::from_i64(vec![1, 1], vec![7]).unwrap(),
        logprobs: WireNdArray::from_f32(vec![1, 1], vec![-0.5]).unwrap(),
        token_ranks: WireNdArray::from_i64(vec![1], vec![1]).unwrap(),
        cu_num_generated_tokens: None,
        cu_num_generated_tokens_tensor: None,
    };
    let len = |wire: &WireLogprobs| {
        let bytes = rmp_serde::to_vec(wire).unwrap();
        match rmpv::decode::read_value(&mut bytes.as_slice()).unwrap() {
            Value::Array(items) => items.len(),
            other => panic!("expected an array, got {other:?}"),
        }
    };
    assert_eq!(len(&wire), 4);
    wire.cu_num_generated_tokens = Some(vec![0, 1]);
    assert_eq!(len(&wire), 4);
    wire.cu_num_generated_tokens_tensor = Some(Value::Nil);
    assert_eq!(len(&wire), 5);
}
