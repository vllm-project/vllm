# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import time

from vllm.tracing import instrument, startup_timing
from vllm.triton_utils import triton


def _flashinfer_build(seconds: float, pid: int | None = None, at: float | None = None):
    """Append a build record the way FlashInfer's JIT does."""
    record = {
        "name": "fmha",
        "seconds": seconds,
        "pid": os.getpid() if pid is None else pid,
        "time": time.time() if at is None else at,
    }
    with open(os.environ["FLASHINFER_JIT_BUILD_LOG"], "a") as f:
        f.write(json.dumps(record) + "\n")


def test_kernel_builds_attributed_to_enclosing_phases(tmp_path, monkeypatch):
    """A FlashInfer JIT build, including one from FlashInfer's compile
    subprocess, counts toward every phase around it; records left by an earlier
    process and malformed lines are ignored; the summary over a directory of
    dumps reports the slowest rank per metric; a second dump (elastic EP
    re-warmup) leaves the report alone."""
    monkeypatch.setenv("VLLM_STARTUP_TIMING_DIR", str(tmp_path))
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)

    @instrument(span_name="Warmup")
    def warmup():
        with startup_timing.phase("Autotune"):
            _flashinfer_build(2.0)
            _flashinfer_build(3.0, pid=os.getpid() + 1)

    startup_timing.start()
    _flashinfer_build(50.0, at=1.0)
    with open(os.environ["FLASHINFER_JIT_BUILD_LOG"], "a") as f:
        f.write('{"name": "trunc\n')
    warmup()
    startup_timing.dump(rank=0)
    assert startup_timing.dump(rank=0) is None

    (rank0,) = tmp_path.glob("*-rank0.json")
    rank1 = json.loads(rank0.read_text())
    for phase in rank1["phases"]:
        phase["seconds"] = 100.0
    (tmp_path / "other-1-rank1.json").write_text(json.dumps(rank1))

    summary = startup_timing.summarize(tmp_path)
    assert summary["Warmup/Autotune [flashinfer_jit]"] == 5.0
    assert summary["Warmup [flashinfer_jit]"] == 5.0
    assert summary["total [flashinfer_jit]"] == 5.0
    assert summary["Warmup"] == summary["Warmup/Autotune"] == 100.0


def test_default_recording_leaves_flashinfer_env_alone(tmp_path, monkeypatch):
    """Without a timing directory, vLLM does not make FlashInfer write a build
    log; it only reads this process's records from one the user set. Spans
    that end outside recording (e.g. a weight reload) are not recorded."""
    monkeypatch.delenv("VLLM_STARTUP_TIMING_DIR", raising=False)
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)
    startup_timing.start()
    with startup_timing.phase("torch.compile"):
        pass
    assert "FLASHINFER_JIT_BUILD_LOG" not in os.environ
    data = startup_timing.dump(rank=1)
    assert data is not None and "torch.compile" in startup_timing.summary_line(data)

    user_log = tmp_path / "builds.jsonl"
    monkeypatch.setenv("FLASHINFER_JIT_BUILD_LOG", str(user_log))
    startup_timing.start()
    with startup_timing.phase("torch.compile"):
        _flashinfer_build(58.0)
        _flashinfer_build(7.0, pid=os.getpid() + 1)
    data = startup_timing.dump(rank=1)

    assert data is not None
    assert "FlashInfer JIT 58.0s" in startup_timing.summary_line(data)
    assert os.environ["FLASHINFER_JIT_BUILD_LOG"] == str(user_log)
    assert user_log.exists()
    with startup_timing.phase("Load weights"):
        pass
    startup_timing.start()
    data = startup_timing.dump(rank=1)
    assert data is not None and data["phases"] == []


def test_summary_counts_nested_same_name_span_once():
    """A loader whose "Load model" span wraps another loader's is one load."""
    data = {
        "phases": [
            {"name": "Load model", "start": 0.0, "seconds": 2.0},
            {"name": "Load model/Load model", "start": 0.0, "seconds": 2.0},
        ],
        "events": [],
        "process_start": 0.0,
        "written_at": 2.0,
    }
    assert "load model 2.0s." in startup_timing.summary_line(data)


def test_triton_listener_chained_and_restored(monkeypatch):
    """A listener installed by someone else keeps receiving Triton compiles
    during startup, even with arguments vLLM does not know, and is put back
    afterwards."""
    monkeypatch.delenv("VLLM_STARTUP_TIMING_DIR", raising=False)
    seen = []

    def previous(**kwargs):
        seen.append(kwargs["metadata"]["name"])

    monkeypatch.setattr(triton.knobs.compilation, "listener", previous)
    times = triton.knobs.CompileTimes(
        ir_initialization=1_000, lowering_stages=[("ttir", 2_000)], store_results=0
    )
    startup_timing.start()
    with startup_timing.phase("JIT warmup"):
        triton.knobs.compilation.listener(
            src=None,
            metadata={"name": "my_kernel"},
            metadata_group={},
            times=times,
            cache_hit=False,
            added_in_a_later_triton=True,
        )
    data = startup_timing.dump(rank=1)

    assert data is not None
    assert seen == ["my_kernel"]
    assert triton.knobs.compilation.listener is previous
    assert data["events"][0]["name"] == "my_kernel"
    assert data["phases"][0]["triton_compile_seconds"] == 0.003
