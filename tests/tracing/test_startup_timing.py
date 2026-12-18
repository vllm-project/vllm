# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.tracing.conftest import FAKE_TRACE_SERVER_ADDRESS, FakeTraceService
from vllm.tracing import init_tracer, instrument, startup_timing
from vllm.triton_utils import triton


@pytest.fixture
def unsampled_parent(monkeypatch):
    """Keep timing-only tests untraced even with a process-wide tracer provider."""
    monkeypatch.setenv(
        "traceparent", "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00"
    )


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


def test_startup_spans_with_late_builds(monkeypatch, trace_service: FakeTraceService):
    """A build read at dump belongs to the innermost span at build time."""
    monkeypatch.delenv("VLLM_STARTUP_TIMING_DIR", raising=False)
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)
    init_tracer("test.startup", FAKE_TRACE_SERVER_ADDRESS)

    @instrument(span_name="Compile graph", record_exception=False)
    def compile_graph():
        _flashinfer_build(1.0)
        raise RuntimeError("retry compilation")

    @instrument(span_name="Worker init")
    def worker():
        startup_timing.start(rank=3)
        with startup_timing.phase("torch.compile"):
            with pytest.raises(RuntimeError, match="retry compilation"):
                compile_graph()
            build_end = time.time()
        _flashinfer_build(2.0, pid=os.getpid() + 1, at=build_end)
        return startup_timing.dump()

    data = worker()
    assert data is not None
    assert "FLASHINFER_JIT_BUILD_LOG" not in os.environ
    assert not os.path.exists(data["flashinfer_log"])
    assert trace_service.wait_for_spans(count=3)
    spans = trace_service.get_all_spans()
    assert len(spans) == 3
    by_name = {s["name"]: s for s in spans}
    worker_span = by_name["Worker init"]
    compile_span = by_name["torch.compile"]
    graph_span = by_name["Compile graph"]
    assert graph_span["parent_span_id"] == compile_span["span_id"]
    assert compile_span["parent_span_id"] == worker_span["span_id"]
    assert not worker_span["events"]
    for span in spans:
        assert span["attributes"]["vllm.worker.rank"] == 3
        assert span["attributes"]["vllm.startup.flashinfer_jit.seconds"] > 0
    for span, event in zip((graph_span, compile_span), data["events"], strict=True):
        assert span["events"] == [
            {
                "name": "flashinfer_jit",
                "attributes": {
                    "vllm.kernel.name": "fmha",
                    "vllm.kernel.duration_seconds": event["seconds"],
                },
                "time_unix_nano": int(event["end"] * 1e9),
            }
        ]
    assert graph_span["end_time_unix_nano"] <= compile_span["end_time_unix_nano"]


def test_triton_events_from_compile_thread(tmp_path, monkeypatch, trace_service):
    """Compiler threads have no current span. Attribute their work by time."""
    monkeypatch.setenv("VLLM_STARTUP_TIMING_DIR", str(tmp_path))
    init_tracer("test.startup", FAKE_TRACE_SERVER_ADDRESS)

    def kernel():
        times = triton.knobs.CompileTimes(
            ir_initialization=1_000, lowering_stages=[], store_results=0
        )
        for hit in (False, True):
            triton.knobs.compilation.listener(
                src=None, metadata={"name": "kernel"}, times=times, cache_hit=hit
            )
        triton.knobs.autotuning.listener(fn=kernel, duration=0.01, cache_hit=False)

    startup_timing.start(rank=1)
    with ThreadPoolExecutor(1) as pool, startup_timing.phase("JIT warmup"):
        pool.submit(kernel).result()
        startup_timing.dump()

    assert trace_service.wait_for_spans()
    (span,) = trace_service.get_all_spans()
    assert span["name"] == "JIT warmup"
    kinds = ["triton_compile", "triton_cache_load", "triton_autotune"]
    assert [e["name"] for e in span["events"]] == kinds
    metrics = startup_timing.summarize(tmp_path)
    for kind in kinds:
        assert (
            span["attributes"][f"vllm.startup.{kind}.seconds"]
            == metrics[f"JIT warmup [{kind}]"]
        )


def test_dump_reports_flashinfer_builds_and_open_phases(
    tmp_path, monkeypatch, unsampled_parent
):
    """Builds from this process and FlashInfer's compile subprocesses are
    reported; older records and malformed lines are not. A phase still open at
    `dump` is reported, the build log variable is removed, and a second `dump`
    is a no-op."""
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


def test_default_recording_leaves_flashinfer_unset(monkeypatch, unsampled_parent):
    """An untraced worker leaves FlashInfer's build log unset without a timing
    directory. `start` discards a recording that was not dumped."""
    monkeypatch.delenv("VLLM_STARTUP_TIMING_DIR", raising=False)
    monkeypatch.delenv("FLASHINFER_JIT_BUILD_LOG", raising=False)
    with startup_timing.phase("Load model"):
        startup_timing.start(rank=0)
        assert "FLASHINFER_JIT_BUILD_LOG" not in os.environ
    startup_timing.start(rank=0)
    with startup_timing.phase("torch.compile"):
        pass
    assert "FLASHINFER_JIT_BUILD_LOG" not in os.environ
    data = startup_timing.dump()

    assert data is not None
    assert [p["name"] for p in data["phases"]] == ["torch.compile"]
    assert "FlashInfer JIT not recorded" in startup_timing.summary_line(data)


def test_user_flashinfer_log_reads_own_builds(tmp_path, monkeypatch):
    """With a user-set build log, only this process's builds are read and the
    log is left in place; the timing directory is created if missing."""
    timing_dir = tmp_path / "timing"
    monkeypatch.setenv("VLLM_STARTUP_TIMING_DIR", str(timing_dir))
    user_log = tmp_path / "builds.jsonl"
    monkeypatch.setenv("FLASHINFER_JIT_BUILD_LOG", str(user_log))
    startup_timing.start(rank=0)
    _flashinfer_build(58.0)
    _flashinfer_build(7.0, pid=os.getpid() + 1)
    data = startup_timing.dump()

    assert data is not None and [e["seconds"] for e in data["events"]] == [58.0]
    assert os.environ["FLASHINFER_JIT_BUILD_LOG"] == str(user_log)
    assert len(list(timing_dir.glob("*-rank0.json"))) == 1


def test_phase_kernel_time_is_covered_wall_time(tmp_path):
    """Overlapping compiles count once per phase while totals sum them; a build
    spanning two phases counts in each for its part; a "Load model" span nested
    in another counts once; the directory summary takes the slowest rank per
    metric."""
    compile = {"kind": "triton_compile", "name": "k"}
    build = {"kind": "flashinfer_jit", "name": "b", "end": 3.5, "seconds": 2.0}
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
            build,
        ],
    }
    line = startup_timing.summary_line(data)
    assert "load model 2.0s (FlashInfer JIT 0.5s), JIT warmup 3.0s" in line
    assert "(FlashInfer JIT 0.5s, Triton compile 2.5s)" in line
    assert "FlashInfer JIT 2.0s (1x), Triton compile 4.0s (2x)" in line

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
