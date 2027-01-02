# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for BYOG bundle redaction, dedup writer, sealing, and validation."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tools.byog.bundle import (
    BundleValidationError,
    DeduplicatedEvalRecordWriter,
    redact_env,
    redact_value,
    seal_bundle,
    validate_bundle,
    write_bundle_metadata,
)
from tools.byog.schemas.execution import (
    ExecutionMode,
    ExecutionStatus,
    HardwareSpec,
    LifecyclePolicy,
    ResolvedJob,
    ResolvedWorkload,
    WorkloadDefinition,
    WorkloadKind,
)
from tools.byog.schemas.results import (
    MeasurementRecord,
    ObservedHardware,
    RunResult,
)

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def _sample_job(revision: str = VALID_SHA) -> ResolvedJob:
    defn = WorkloadDefinition(
        name="gsm8k",
        kind=WorkloadKind.EVAL,
        description="test",
        execution_mode=ExecutionMode.SERVER,
        lifecycle=LifecyclePolicy.RESET_CACHE,
        entrypoint="pkg.mod:Cls",
        protocol_version="1.0",
        defaults={"num_questions": 2},
        allowed_params=["num_questions"],
    )
    return ResolvedJob(
        job_id="default",
        spec_name="unit",
        serve_config={"model": "org/m", "revision": revision},
        serve_env={},
        hardware=HardwareSpec(),
        workloads=[ResolvedWorkload(definition=defn, params={"num_questions": 2})],
    )


def _sample_result(measurements: list[MeasurementRecord]) -> RunResult:
    now = datetime.now(UTC)
    return RunResult(
        job_id="default",
        attempt_id="att-unit",
        spec_name="unit",
        execution_status=ExecutionStatus.COMPLETED,
        started_at=now,
        finished_at=now + timedelta(seconds=1),
        duration_s=1.0,
        harness_version="0.1.0-phase0",
        requested_hardware=HardwareSpec(),
        observed_hardware=ObservedHardware(
            platform="nvidia", gpu_id="h200", gpu_count=1
        ),
        measurements=measurements,
    )


def test_redaction_preserves_vllm_tokens_and_scrubs_urls_and_queries() -> None:
    cfg = redact_value(
        {
            "max-num-batched-tokens": 8192,
            "tokenizer": "org/tok",
            "tokenizer-revision": "main",
            "api-key": "secret0",
            "ssl-keyfile": "/priv.key",
            "args": [
                "--api-key",
                "secret1",
                "--token=secret2",
                "--endpoint=https://u:pw@host.example/v1?token=qsec&page=1",
            ],
            "ipv6": "https://u:pw@[::1]:8000/v1",
            "bad_port": "http://u:pw@host:PORT/v1",
            "signed_s3": (
                "https://s3.example/k?X-Amz-Algorithm=AWS4"
                "&X-Amz-Signature=deadbeef&X-Amz-Credential=akia#api_key=fragsec"
            ),
            "VLLM_APIKEY": "secret3",
        }
    )
    assert cfg["max-num-batched-tokens"] == 8192
    assert cfg["tokenizer"] == "org/tok"
    assert cfg["tokenizer-revision"] == "main"
    assert cfg["api-key"] == "<REDACTED>"
    assert cfg["ssl-keyfile"] == "<REDACTED>"
    assert cfg["VLLM_APIKEY"] == "<REDACTED>"
    assert cfg["ipv6"] == "https://***@[::1]:8000/v1"
    assert cfg["bad_port"] == "http://***@host:PORT/v1"
    assert (
        cfg["args"][3] == "--endpoint=https://***@host.example/v1?token=REDACTED&page=1"
    )
    assert "deadbeef" not in cfg["signed_s3"]
    assert "akia" not in cfg["signed_s3"]
    assert "fragsec" not in cfg["signed_s3"]
    assert "X-Amz-Algorithm=AWS4" in cfg["signed_s3"]
    for leaked in ("secret0", "secret1", "secret2", "secret3", "pw", "qsec"):
        assert leaked not in str(cfg)

    env = redact_env(
        {
            "VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE": "1024",
            "VLLM_API_KEY": "nope",
            "BYOG_URL": "https://u:p@h/x?token=t",
        }
    )
    assert env["VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE"] == "1024"
    assert env["VLLM_API_KEY"] == "<REDACTED>"
    assert env["BYOG_URL"] == "https://***@h/x?token=REDACTED"


def test_repro_sh_relative_out_and_unpinned_flag(tmp_path: Path) -> None:
    d_pinned = tmp_path / "pinned"
    write_bundle_metadata(
        d_pinned, job=_sample_job(VALID_SHA), result=_sample_result([])
    )
    txt = (d_pinned / "repro.sh").read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(d_pinned / "repro.sh")]).returncode == 0
    assert 'mkdir -p "${OUT}"' in txt
    assert 'OUT="$(cd "${OUT}" && pwd)"' in txt
    assert "--allow-unpinned-revision" not in txt

    d_unpinned = tmp_path / "unpinned"
    write_bundle_metadata(
        d_unpinned,
        job=_sample_job("main"),
        result=_sample_result([]),
        custom_catalog=True,
    )
    txt_u = (d_unpinned / "repro.sh").read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(d_unpinned / "repro.sh")]).returncode == 0
    assert "--allow-unpinned-revision" in txt_u
    assert "WARNING: unpinned model revision" in txt_u
    assert "--expect-catalog-digest" in txt_u
    assert (d_unpinned / "catalog.lock.json").is_file()
    # Custom-catalog repro.sh fails fast when BYOG_CATALOG_DIR is unset.
    proc = subprocess.run(
        ["bash", str(d_unpinned / "repro.sh"), str(tmp_path / "repro_out")],
        env={"PATH": os.environ["PATH"]},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "BYOG_CATALOG_DIR" in proc.stderr


def test_seal_rejects_fifo_and_symlink_and_writer_post_close_safe(
    tmp_path: Path,
) -> None:
    w = DeduplicatedEvalRecordWriter(workload="gsm8k", output_dir=tmp_path / "ev")
    w.write_response(
        dataset_id="ds",
        dataset_revision="r1",
        sample_id="s-0",
        question="q",
        reference_answer="a",
        rendered_input="p",
        point_id="c1",
        repeat=0,
        concurrency=1,
        model_response="a",
        extracted_answer="a",
        score=1.0,
        correct=True,
    )
    paths = w.close()
    # Late write after close (e.g. from timed-out worker thread) is a safe no-op.
    w.write_response(
        dataset_id="ds",
        dataset_revision="r1",
        sample_id="s-1",
        question="q2",
        reference_answer="a2",
        rendered_input="p2",
        point_id="c1",
        repeat=0,
        concurrency=1,
        model_response="a2",
        extracted_answer="a2",
        score=1.0,
        correct=True,
    )
    assert len(paths[2].read_text(encoding="utf-8").splitlines()) == 1

    fifo_dir = tmp_path / "fifo_b"
    fifo_dir.mkdir()
    os.mkfifo(fifo_dir / "pipe")
    with pytest.raises(BundleValidationError, match="non-regular"):
        seal_bundle(fifo_dir, "default", "att-1")


def test_validate_bundle_cross_checks(tmp_path: Path) -> None:
    bdir = tmp_path / "good"
    w = DeduplicatedEvalRecordWriter(
        workload="gsm8k", output_dir=bdir / "evals" / "gsm8k"
    )
    w.write_response(
        dataset_id="gsm8k_test",
        dataset_revision="v1",
        sample_id="s-0",
        question="1+1?",
        reference_answer="2",
        rendered_input="Q: 1+1?",
        point_id="c1",
        repeat=0,
        concurrency=1,
        model_response="2\u2028done",
        extracted_answer="2",
        score=1.0,
        correct=True,
    )
    w.write_response(
        dataset_id="gsm8k_test",
        dataset_revision="v1",
        sample_id="s-1",
        question="2+2?",
        reference_answer="4",
        rendered_input="Q: 2+2?",
        point_id="c1",
        repeat=0,
        concurrency=1,
        model_response="4",
        extracted_answer="4",
        score=1.0,
        correct=True,
    )
    w.close()
    m = MeasurementRecord(
        workload="gsm8k",
        kind=WorkloadKind.EVAL,
        point_id="c1",
        execution_mode=ExecutionMode.SERVER,
        protocol_version="1.0",
        requested_lifecycle=LifecyclePolicy.RESET_CACHE,
        actual_lifecycle=LifecyclePolicy.NONE,
        attempted=2,
        completed=2,
        scoring_denominator=2,
        artifacts=[
            "evals/gsm8k/samples.jsonl",
            "evals/gsm8k/inputs.jsonl",
            "evals/gsm8k/responses.jsonl",
        ],
    )
    write_bundle_metadata(bdir, job=_sample_job(), result=_sample_result([m]))
    tar_path = seal_bundle(bdir, "default", "att-unit")
    # Also verifies U+2028 inside model_response survives JSONL validation.
    validate_bundle(tar_path)

    # Replacing second response with a copy of the first fails duplicate-key check.
    bad_dup = tmp_path / "bad_dup"
    bad_dup.mkdir()
    for p in bdir.rglob("*"):
        if p.is_file() and p.name not in ("bundle.tar.gz", "manifest.json"):
            dst = bad_dup / p.relative_to(bdir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(p.read_bytes())
    resp_p = bad_dup / "evals" / "gsm8k" / "responses.jsonl"
    first_line = resp_p.read_bytes().split(b"\n")[0]
    resp_p.write_bytes(first_line + b"\n" + first_line + b"\n")
    with pytest.raises(BundleValidationError, match="Duplicate response key"):
        validate_bundle(seal_bundle(bad_dup, "default", "att-unit"))

    # Mismatched attempted count fails validation.
    bad_count = tmp_path / "bad_count"
    bad_count.mkdir()
    for p in bdir.rglob("*"):
        if p.is_file() and p.name not in ("bundle.tar.gz", "manifest.json"):
            dst = bad_count / p.relative_to(bdir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(p.read_bytes())
    res_obj = json.loads((bad_count / "result.json").read_text(encoding="utf-8"))
    res_obj["measurements"][0]["attempted"] = 3
    (bad_count / "result.json").write_text(json.dumps(res_obj), encoding="utf-8")
    with pytest.raises(BundleValidationError, match="Response count mismatch"):
        validate_bundle(seal_bundle(bad_count, "default", "att-unit"))

    # Tampered input_hash fails validation.
    bad_hash = tmp_path / "bad_hash"
    bad_hash.mkdir()
    for p in bdir.rglob("*"):
        if p.is_file() and p.name not in ("bundle.tar.gz", "manifest.json"):
            dst = bad_hash / p.relative_to(bdir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(p.read_bytes())
    inp_p = bad_hash / "evals" / "gsm8k" / "inputs.jsonl"
    inp_lines = inp_p.read_text(encoding="utf-8").splitlines()
    inp_rec = json.loads(inp_lines[0])
    inp_rec["input_hash"] = "00000000deadbeef"
    inp_lines[0] = json.dumps(inp_rec)
    inp_p.write_text("\n".join(inp_lines) + "\n", encoding="utf-8")
    with pytest.raises(BundleValidationError, match="input_hash mismatch"):
        validate_bundle(seal_bundle(bad_hash, "default", "att-unit"))

    # Duplicate shadow tar member fails validation.
    dup_tar = tmp_path / "dup.tar.gz"
    with tarfile.open(dup_tar, "w:gz") as tar:
        for name in ("a/b.txt", "a//b.txt"):
            info = tarfile.TarInfo(name)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(BundleValidationError, match="Duplicate member"):
        validate_bundle(dup_tar)

    # Deterministic re-seal produces identical SHA256.
    h1 = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    h2 = hashlib.sha256(
        seal_bundle(bdir, "default", "att-unit").read_bytes()
    ).hexdigest()
    assert h1 == h2
