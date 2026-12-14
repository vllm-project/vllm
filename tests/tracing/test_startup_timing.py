# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import time

from vllm.tracing import instrument, startup_timing
from vllm.triton_utils import triton


def _flashinfer_build(seconds: float) -> None:
    """Append a build record the way FlashInfer's JIT does."""
    record = {"name": "fmha", "seconds": seconds, "pid": os.getpid()}
    with open(os.environ["FLASHINFER_JIT_BUILD_LOG"], "a") as f:
        f.write(json.dumps(record | {"time": time.time()}) + "\n")


def test_kernel_builds_attributed_to_enclosing_phases(tmp_path, monkeypatch):
    """A FlashInfer JIT build counts toward every phase around it, and the
    summary over a directory of dumps reports the slowest rank per metric."""
    monkeypatch.setenv("VLLM_STARTUP_TIMING_DIR", str(tmp_path))
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)

    @instrument(span_name="Warmup")
    def warmup():
        with startup_timing.phase("Autotune"):
            _flashinfer_build(2.0)

    startup_timing.start()
    warmup()
    startup_timing.dump(rank=0)

    (rank0,) = tmp_path.glob("*-rank0.json")
    rank1 = json.loads(rank0.read_text())
    for phase in rank1["phases"]:
        phase["seconds"] = 100.0
    (tmp_path / "other-1-rank1.json").write_text(json.dumps(rank1))

    summary = startup_timing.summarize(tmp_path)
    assert summary["Warmup/Autotune [flashinfer_jit]"] == 2.0
    assert summary["Warmup [flashinfer_jit]"] == 2.0
    assert summary["total [flashinfer_jit]"] == 2.0
    assert summary["Warmup"] == summary["Warmup/Autotune"] == 100.0


def test_default_recording_leaves_flashinfer_env_alone(tmp_path, monkeypatch):
    """Without a timing directory, vLLM does not make FlashInfer write a build
    log; it only reads one the user set. Spans after `dump` (e.g. a weight
    reload) are not recorded."""
    monkeypatch.delenv("VLLM_STARTUP_TIMING_DIR", raising=False)
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)
    startup_timing.start()
    with startup_timing.phase("torch.compile"):
        pass
    assert "FLASHINFER_JIT_BUILD_LOG" not in os.environ
    assert "torch.compile" in startup_timing.summary_line(startup_timing.dump(1))

    user_log = tmp_path / "builds.jsonl"
    monkeypatch.setenv("FLASHINFER_JIT_BUILD_LOG", str(user_log))
    startup_timing.start()
    with startup_timing.phase("torch.compile"):
        _flashinfer_build(58.0)
    data = startup_timing.dump(rank=1)

    assert "FlashInfer JIT 58.0s" in startup_timing.summary_line(data)
    assert os.environ["FLASHINFER_JIT_BUILD_LOG"] == str(user_log)
    assert user_log.exists()
    with startup_timing.phase("Load weights"):
        pass
    assert startup_timing.dump(rank=1)["phases"] == []


def test_triton_listener_chained_and_restored(monkeypatch):
    """A listener installed by someone else keeps receiving Triton compiles
    during startup and is put back afterwards."""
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
        )
    data = startup_timing.dump(rank=1)

    assert seen == ["my_kernel"]
    assert triton.knobs.compilation.listener is previous
    assert data["events"][0]["name"] == "my_kernel"
    assert data["phases"][0]["triton_compile_seconds"] == 0.003
