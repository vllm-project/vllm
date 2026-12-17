# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the example GSM8K eval plugin (`executor/evals/gsm8k.py`)."""

from __future__ import annotations

import hashlib
import http.server
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tools.byog.executor.evals.gsm8k import (
    DatasetIntegrityError,
    GSM8KEvalRunner,
    _load_jsonl,
    _load_jsonl_cached,
    extract_gsm8k_answer,
)
from tools.byog.interfaces import EvalRecordWriter, ServerRunContext
from tools.byog.schemas.execution import ErrorKind, ExecutionStatus


class _MemWriter(EvalRecordWriter):
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def write_response(self, **kwargs: Any) -> None:
        self.rows.append(kwargs)


def test_extract_gsm8k_answer_and_param_validation() -> None:
    assert extract_gsm8k_answer("Work... #### 1,234") == "1234"
    assert extract_gsm8k_answer("Therefore the answer is $42.5.") == "42.5"
    assert extract_gsm8k_answer("final value 7") == "7"
    assert extract_gsm8k_answer("no digits here") is None
    # Once #### is present, parse boxed answers in the final field and never fall
    # back to earlier numbers in the reasoning trace.
    assert extract_gsm8k_answer(r"I started with 18 apples. #### \boxed{20}") == "20"
    assert extract_gsm8k_answer("I started with 18 apples. #### unparsable") is None

    runner = GSM8KEvalRunner()
    assert [p.point_id for p in runner.points({"concurrency": [1, 4]})] == ["c1", "c4"]

    for bad in (
        {"num_questions": -1},
        {"num_questions": 0},
        {"num_questions": "abc"},
        {"num_questions": True},
        {"num_shots": -1},
        {"repeats": 0},
        {"request_timeout_s": 0},
        {"request_timeout_s": float("nan")},
        {"concurrency": [0]},
    ):
        with pytest.raises(ValueError):
            runner.points(bad)


def test_dataset_cache_and_integrity_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _load_jsonl_cached.cache_clear()
    payload = (json.dumps({"question": "1+1?", "answer": "#### 2"}) + "\n").encode()
    sha = hashlib.sha256(payload).hexdigest()

    cache_dir = tmp_path / "ds_cache"
    cache_dir.mkdir()
    (cache_dir / f"{sha}.jsonl").write_bytes(payload)
    monkeypatch.setenv("BYOG_DATASET_DIR", str(cache_dir))

    # Loads from $BYOG_DATASET_DIR/<sha256>.jsonl without touching remote URL.
    rows = _load_jsonl("https://nonexistent.invalid/test.jsonl", sha)
    assert len(rows) == 1 and rows[0]["question"] == "1+1?"

    # Corrupted file raises distinct DatasetIntegrityError.
    bad_file = tmp_path / "corrupt.jsonl"
    bad_file.write_bytes(b'{"question": "x", "answer": "#### 1"}\n')
    monkeypatch.delenv("BYOG_DATASET_DIR", raising=False)
    with pytest.raises(DatasetIntegrityError):
        _load_jsonl(str(bad_file), sha)


def test_gsm8k_overflow_and_deadline_stops_firing_requests(tmp_path: Path) -> None:
    _load_jsonl_cached.cache_clear()
    train_p = tmp_path / "train.jsonl"
    test_p = tmp_path / "test.jsonl"
    train_bytes = (json.dumps({"question": "1+1?", "answer": "#### 2"}) + "\n").encode()
    test_bytes = "".join(
        json.dumps({"question": f"Q{i}", "answer": f"#### {i}"}) + "\n"
        for i in range(6)
    ).encode()
    train_p.write_bytes(train_bytes)
    test_p.write_bytes(test_bytes)
    train_sha = hashlib.sha256(train_bytes).hexdigest()
    test_sha = hashlib.sha256(test_bytes).hexdigest()

    runner = GSM8KEvalRunner()
    base_params = {
        "train_source": str(train_p),
        "train_sha256": train_sha,
        "test_source": str(test_p),
        "test_sha256": test_sha,
        "num_shots": 1,
        "num_questions": 99,
        "concurrency": [1],
    }
    pt_over = runner.points(base_params)[0]
    with pytest.raises(ValueError, match="exceeds GSM8K test set size"):
        runner.run_point(
            pt_over,
            ServerRunContext(
                base_url="http://127.0.0.1:1",
                model="m",
                output_dir=tmp_path,
                timeout_s=5,
            ),
            _MemWriter(),
        )

    # Slow server: once deadline expires, remaining questions are NOT sent.
    hits = {"n": 0}

    class _SlowHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            hits["n"] += 1
            time.sleep(0.45)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"text": "#### 0"}]}).encode())

    srv = http.server.HTTPServer(("127.0.0.1", 0), _SlowHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        pt = runner.points(
            {**base_params, "num_questions": 6, "request_timeout_s": 5.0}
        )[0]
        writer = _MemWriter()
        res = runner.run_point(
            pt,
            ServerRunContext(
                base_url=f"http://127.0.0.1:{port}",
                model="m",
                output_dir=tmp_path,
                timeout_s=1,
            ),
            writer,
        )
        assert res.status == ExecutionStatus.TIMED_OUT
        assert hits["n"] < 6
        assert res.attempted == len(writer.rows)
        assert all(
            r["error_kind"] == ErrorKind.NONE or r["error_message"] for r in writer.rows
        )
    finally:
        srv.shutdown()
        srv.server_close()
