# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for BYOG result contracts (`tools/byog/schemas/results.py`)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from tools.byog.schemas.execution import (
    ErrorKind,
    ExecutionMode,
    ExecutionStatus,
    HardwareSpec,
    LifecyclePolicy,
    WorkloadKind,
)
from tools.byog.schemas.results import (
    ArtifactEntry,
    BundleManifest,
    EvalRenderedInputRecord,
    EvalResponseRecord,
    EvalSampleRecord,
    MeasurementRecord,
    ObservedHardware,
    RunResult,
)

SHA = "a" * 64


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "/abs/path.json",
        "trailing/",
        "../escape",
        "a/../b",
        "evals/gsm8k/./responses.jsonl",
        "./result.json",
        "a//b.json",
        "a\\b.json",
        "bad\x00path.json",
        "bad\npath.json",
    ],
)
def test_artifact_entry_rejects_unsafe_paths(bad_path: str) -> None:
    with pytest.raises(ValidationError):
        ArtifactEntry(path=bad_path, size_bytes=1, sha256=SHA)


def test_models_are_frozen_and_round_trip() -> None:
    sample = EvalSampleRecord(
        workload="gsm8k",
        dataset_id="gsm8k_test",
        dataset_revision="v1",
        sample_id="s-0",
        question="2+2?",
        reference_answer="4",
    )
    with pytest.raises(ValidationError):
        sample.question = "changed"  # type: ignore[misc]
    assert EvalSampleRecord.model_validate_json(sample.model_dump_json()) == sample

    inp = EvalRenderedInputRecord(
        workload="gsm8k",
        dataset_id="gsm8k_test",
        dataset_revision="v1",
        sample_id="s-0",
        input_hash="deadbeef1234",
        rendered_input=None,
    )
    assert EvalRenderedInputRecord.model_validate_json(inp.model_dump_json()) == inp


def test_eval_response_error_and_nan_invariants() -> None:
    ok = EvalResponseRecord(
        workload="gsm8k",
        point_id="c1",
        dataset_id="gsm8k_test",
        dataset_revision="v1",
        sample_id="s-0",
        input_hash="deadbeef1234",
        repeat=0,
        concurrency=1,
        score=1.0,
        correct=True,
        latency_s=0.25,
    )
    assert EvalResponseRecord.model_validate_json(ok.model_dump_json()) == ok

    base = ok.model_dump()
    # Errored responses must not carry score/correct and must have error_message.
    with pytest.raises(ValidationError):
        EvalResponseRecord(
            **{**base, "error_kind": ErrorKind.INFRA, "error_message": "x"}
        )
    with pytest.raises(ValidationError):
        EvalResponseRecord(
            **{
                **base,
                "error_kind": ErrorKind.INFRA,
                "score": None,
                "correct": None,
                "error_message": "   ",
            }
        )
    with pytest.raises(ValidationError):
        EvalResponseRecord(**{**base, "score": float("nan")})
    with pytest.raises(ValidationError):
        EvalResponseRecord(**{**base, "latency_s": float("inf")})

    errored = EvalResponseRecord(
        **{
            **base,
            "error_kind": ErrorKind.INFRA,
            "score": None,
            "correct": None,
            "error_message": "HTTP 500",
        }
    )
    assert errored.error_kind == ErrorKind.INFRA


def test_measurement_record_invariants() -> None:
    def _make(**kw: object) -> MeasurementRecord:
        defaults: dict[str, object] = {
            "workload": "gsm8k",
            "kind": WorkloadKind.EVAL,
            "point_id": "c1",
            "execution_mode": ExecutionMode.SERVER,
            "protocol_version": "1.0",
            "requested_lifecycle": LifecyclePolicy.RESET_CACHE,
            "actual_lifecycle": LifecyclePolicy.NONE,
            "attempted": 4,
            "completed": 3,
            "model_errors": 1,
            "infra_errors": 0,
            "scoring_denominator": 4,
            "metrics": {"accuracy": 0.75},
        }
        defaults.update(kw)
        return MeasurementRecord(**defaults)  # type: ignore[arg-type]

    assert _make().status == ExecutionStatus.COMPLETED

    # COMPLETED cannot have infra_errors > 0.
    with pytest.raises(ValidationError):
        _make(completed=2, model_errors=1, infra_errors=1, scoring_denominator=3)
    assert (
        _make(
            status=ExecutionStatus.FAILED,
            completed=2,
            model_errors=1,
            infra_errors=1,
            scoring_denominator=3,
        ).infra_errors
        == 1
    )

    # completed + model_errors + infra_errors <= attempted.
    with pytest.raises(ValidationError):
        _make(attempted=1, completed=1, model_errors=1, scoring_denominator=1)

    # Eval scoring_denominator must equal completed + model_errors.
    with pytest.raises(ValidationError):
        _make(completed=3, model_errors=1, scoring_denominator=3)

    # Reject NaN / Inf metric floats.
    with pytest.raises(ValidationError):
        _make(metrics={"accuracy": float("nan")})
    with pytest.raises(ValidationError):
        _make(metrics={"throughput": float("inf")})

    # Eval cannot use direct execution_mode.
    with pytest.raises(ValidationError):
        _make(execution_mode=ExecutionMode.DIRECT)


def test_run_result_and_manifest_invariants() -> None:
    now = datetime.now(UTC)
    m1 = MeasurementRecord(
        workload="gsm8k",
        kind=WorkloadKind.EVAL,
        point_id="c1",
        execution_mode=ExecutionMode.SERVER,
        protocol_version="1.0",
        requested_lifecycle=LifecyclePolicy.RESET_CACHE,
        actual_lifecycle=LifecyclePolicy.NONE,
    )
    base = {
        "job_id": "default",
        "attempt_id": "att-1",
        "execution_status": ExecutionStatus.COMPLETED,
        "started_at": now,
        "finished_at": now + timedelta(seconds=1),
        "duration_s": 1.0,
        "harness_version": "0.1.0-phase0",
        "requested_hardware": HardwareSpec(),
        "observed_hardware": ObservedHardware(
            platform="nvidia", gpu_id="h200", gpu_count=1
        ),
        "measurements": [m1],
    }
    res = RunResult(**base)  # type: ignore[arg-type]
    assert RunResult.model_validate_json(res.model_dump_json()) == res

    # Duplicate (workload, point_id) rejected.
    with pytest.raises(ValidationError):
        RunResult(**{**base, "measurements": [m1, m1]})  # type: ignore[arg-type]

    # COMPLETED run cannot contain a FAILED measurement, but FAILED run may have
    # all COMPLETED measurements (e.g. cleanup failed after points succeeded).
    m_fail = m1.model_copy(update={"point_id": "c4", "status": ExecutionStatus.FAILED})
    with pytest.raises(ValidationError):
        RunResult(**{**base, "measurements": [m1, m_fail]})  # type: ignore[arg-type]
    failed_run = RunResult(
        **{**base, "execution_status": ExecutionStatus.FAILED, "measurements": [m1]}  # type: ignore[arg-type]
    )
    assert failed_run.execution_status == ExecutionStatus.FAILED

    # Non-finite duration rejected.
    with pytest.raises(ValidationError):
        RunResult(**{**base, "duration_s": float("inf")})  # type: ignore[arg-type]

    # Manifest rejects duplicate paths and self-reference.
    e1 = ArtifactEntry(path="result.json", size_bytes=10, sha256=SHA)
    assert (
        len(BundleManifest(job_id="default", attempt_id="att-1", files=[e1]).files) == 1
    )
    with pytest.raises(ValidationError):
        BundleManifest(job_id="default", attempt_id="att-1", files=[e1, e1])
    with pytest.raises(ValidationError):
        BundleManifest(
            job_id="default",
            attempt_id="att-1",
            files=[ArtifactEntry(path="manifest.json", size_bytes=10, sha256=SHA)],
        )
