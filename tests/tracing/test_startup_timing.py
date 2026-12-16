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


def test_dump_reports_flashinfer_builds_and_open_phases(tmp_path, monkeypatch):
    """With a timing directory, builds from this process and FlashInfer's
    compile subprocesses are reported; earlier records and malformed lines are
    not. A phase still open at `dump` (warmup calls it) is reported, the build
    log variable is removed, and a second dump (elastic EP) is a no-op."""
    monkeypatch.setenv("VLLM_STARTUP_TIMING_DIR", str(tmp_path))
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)

    @instrument(span_name="Warmup (GPU)")
    def warmup():
        with startup_timing.phase("FlashInfer autotune"):
            _flashinfer_build(2.0)
            _flashinfer_build(3.0, pid=os.getpid() + 1)
        return startup_timing.dump()

    startup_timing.start(rank=0)
    _flashinfer_build(50.0, at=1.0)
    with open(os.environ["FLASHINFER_JIT_BUILD_LOG"], "a") as f:
        f.write('{"name": "trunc\n')
    data = warmup()

    assert data is not None
    assert [e["seconds"] for e in data["events"]] == [2.0, 3.0]
    names = [p["name"] for p in data["phases"]]
    assert names == ["Warmup (GPU)/FlashInfer autotune", "Warmup (GPU)"]
    assert "FLASHINFER_JIT_BUILD_LOG" not in os.environ
    assert startup_timing.dump() is None
    assert len(list(tmp_path.glob("*-rank0.json"))) == 1


def test_default_recording_and_restart(tmp_path, monkeypatch):
    """Without a timing directory, vLLM does not make FlashInfer write a build
    log and says so; it only reads this process's records from one the user
    set. A start that was never dumped (failed startup) is discarded by the
    next start, and spans ending after dump (weight reloads) are not
    recorded."""
    monkeypatch.delenv("VLLM_STARTUP_TIMING_DIR", raising=False)
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)
    startup_timing.start(rank=0)
    with startup_timing.phase("Load model"):
        pass
    startup_timing.start(rank=0)
    with startup_timing.phase("torch.compile"):
        pass
    assert "FLASHINFER_JIT_BUILD_LOG" not in os.environ
    data = startup_timing.dump()
    assert data is not None
    assert [p["name"] for p in data["phases"]] == ["torch.compile"]
    assert "FlashInfer JIT not recorded" in startup_timing.summary_line(data)

    user_log = tmp_path / "builds.jsonl"
    monkeypatch.setenv("FLASHINFER_JIT_BUILD_LOG", str(user_log))
    startup_timing.start(rank=0)
    with startup_timing.phase("torch.compile"):
        _flashinfer_build(58.0)
        _flashinfer_build(7.0, pid=os.getpid() + 1)
    data = startup_timing.dump()
    assert data is not None and [e["seconds"] for e in data["events"]] == [58.0]
    assert os.environ["FLASHINFER_JIT_BUILD_LOG"] == str(user_log)

    with startup_timing.phase("Load weights"):
        pass
    startup_timing.start(rank=0)
    data = startup_timing.dump()
    assert data is not None and data["phases"] == []


def test_phase_kernel_time_is_covered_wall_time(tmp_path):
    """Overlapping compiles count once per phase and totals sum every compile;
    a "Load model" span nested in another is one load; the directory summary
    reports the slowest rank per metric."""
    compile = {"kind": "triton_compile", "name": "k"}
    data = {
        "process_start": 0.0,
        "written_at": 10.0,
        "flashinfer_log": None,
        "phases": [
            {"name": "Load model", "start": 0.0, "seconds": 2.0},
            {"name": "Load model/Load model", "start": 0.0, "seconds": 2.0},
            {"name": "JIT warmup", "start": 3.0, "seconds": 3.0},
        ],
        "events": [
            {**compile, "end": 5.5, "seconds": 2.0},
            {**compile, "end": 6.0, "seconds": 2.0},
        ],
    }
    line = startup_timing.summary_line(data)
    assert "load model 2.0s, JIT warmup 3.0s (Triton compile 2.5s)" in line
    assert "Triton compile 4.0s (2x)" in line

    (tmp_path / "a-1-rank0.json").write_text(json.dumps(data))
    data["phases"][2]["seconds"] = 5.0
    (tmp_path / "b-1-rank1.json").write_text(json.dumps(data))
    summary = startup_timing.summarize(tmp_path)
    assert summary["JIT warmup"] == 5.0
    assert summary["JIT warmup [triton_compile]"] == 2.5
    assert summary["total [triton_compile]"] == 4.0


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
    startup_timing.start(rank=0)
    triton.knobs.compilation.listener(
        src=None,
        metadata={"name": "my_kernel"},
        metadata_group={},
        times=times,
        cache_hit=False,
        added_in_a_later_triton=True,
    )
    data = startup_timing.dump()

    assert data is not None
    assert seen == ["my_kernel"]
    assert triton.knobs.compilation.listener is previous
    assert [(e["name"], e["seconds"]) for e in data["events"]] == [("my_kernel", 0.003)]
