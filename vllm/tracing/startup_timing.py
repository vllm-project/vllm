# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-worker startup timeline.

Every `instrument` span and `phase` block that ends between `start` and `dump`,
or is still open at `dump`, becomes a named phase. Triton compiles, cache loads
and autotune runs, and the builds in FlashInfer's JIT build log, are recorded
as kernel events. Per phase, a kind's time is the wall time its events cover;
totals sum every event.

`dump` attaches kernel times and events to recording OpenTelemetry spans,
logs a one-line summary (the full breakdown at DEBUG) and, when
`VLLM_STARTUP_TIMING_DIR` is set, writes one JSON file per worker there.
`python -m vllm.tracing.startup_timing DIR` reduces a directory of them to the
slowest process per metric.
"""

import atexit
import contextlib
import functools
import inspect
import json
import os
import socket
import sys
import tempfile
import time
from collections.abc import Callable, Generator
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.tracing.otel import Span, otel_span

logger = init_logger(__name__)

_FLASHINFER_JIT_LOG_ENV = "FLASHINFER_JIT_BUILD_LOG"
# Phase leaf names (without a "[tag] " prefix) shown in the one-line summary.
_SUMMARY_PHASES = {
    "Load model": "load model",
    "torch.compile": "torch.compile",
    "JIT warmup": "JIT warmup",
    "FlashInfer autotune": "FlashInfer autotune",
    "CUDA graph capture": "CUDA graphs",
}
_KIND_NAMES = {
    "flashinfer_jit": "FlashInfer JIT",
    "triton_compile": "Triton compile",
    "triton_autotune": "Triton autotune (incl. compile)",
    "triton_cache_load": "Triton cache load",
}

# (path, start time, perf_counter at start, recording span), outermost first.
_open: ContextVar[tuple[tuple[str, float, float, Span | None], ...]] = ContextVar(
    "startup_open_phases", default=()
)
_phases: list[dict[str, Any]] = []
_events: list[dict[str, Any]] = []
_spans: list[tuple[dict[str, Any], Span]] = []
_recording: contextlib.ExitStack | None = None
_rank = 0
_started_at = 0.0
_owns_flashinfer_log = False


def _event(kind: str, name: str, seconds: float, end: float | None = None):
    end = time.time() if end is None else end
    _events.append({"kind": kind, "name": name, "end": end, "seconds": seconds})


def _on_triton_compile(*, src, metadata, times, cache_hit, **_) -> None:
    kind = "triton_cache_load" if cache_hit else "triton_compile"
    _event(kind, metadata.get("name") or src.name, times.total / 1e6)


def _on_triton_autotune(*, fn, duration, cache_hit, **_) -> None:
    if not cache_hit and duration is not None:
        _event("triton_autotune", fn.__name__, duration)


def _chain(ours: Callable, previous: Callable | None) -> Callable:
    def both(**kwargs):
        with contextlib.suppress(Exception):
            ours(**kwargs)
        if previous is not None:
            previous(**kwargs)

    return both


def start(rank: int) -> None:
    """Record phases and kernel events of the worker with `rank` until `dump`,
    discarding any earlier recording that was not dumped."""
    global _rank, _started_at, _recording, _owns_flashinfer_log
    _stop()
    _rank = rank
    _started_at = time.time()
    _recording = contextlib.ExitStack()
    # End pending spans before the tracer shuts down if startup fails.
    atexit.register(_recording.close)
    if _FLASHINFER_JIT_LOG_ENV not in os.environ:
        with contextlib.suppress(OSError):
            if log := _own_flashinfer_log(_recording):
                os.environ[_FLASHINFER_JIT_LOG_ENV] = log
                _owns_flashinfer_log = True
    from vllm.triton_utils import HAS_TRITON, triton

    if not HAS_TRITON or not hasattr(triton, "knobs"):
        return
    for knobs, listener in (
        (triton.knobs.compilation, _on_triton_compile),
        (triton.knobs.autotuning, _on_triton_autotune),
    ):
        previous = getattr(knobs, "listener", None)
        _recording.callback(setattr, knobs, "listener", previous)
        knobs.listener = _chain(listener, previous)


def _stop() -> None:
    global _recording, _owns_flashinfer_log
    if _owns_flashinfer_log:
        os.environ.pop(_FLASHINFER_JIT_LOG_ENV, None)
        _owns_flashinfer_log = False
    if _recording is not None:
        recording, _recording = _recording, None
        atexit.unregister(recording.close)
        with contextlib.suppress(Exception):
            recording.close()
    _spans.clear()
    _phases.clear()
    _events.clear()


def _add_phase(path: str, start: float, t0: float, span: Span | None) -> None:
    p = {"name": path, "start": start, "seconds": time.perf_counter() - t0}
    _phases.append(p)
    if span is not None:
        span.set_attribute("vllm.worker.rank", _rank)
        _spans.append((p, span))


def phase(name: str):
    """Time `name`, nested in the enclosing phase; recorded if it ends while
    recording or is still open at `dump`."""
    return _phase(name, functools.partial(otel_span, name, __name__))


@contextlib.contextmanager
def _phase(name: str, start_span: Callable) -> Generator[None, None, None]:
    outer = _open.get()
    path = f"{outer[-1][0]}/{name}" if outer else name
    span = None
    try:
        with start_span() as span:
            opened = (path, time.time(), time.perf_counter(), span)
            token = _open.set((*outer, opened))
            try:
                yield
            finally:
                _open.reset(token)
                if _recording is not None:
                    _add_phase(*opened)
    finally:
        if span is not None:
            if _recording is None:
                span.end()
            else:
                # Keep the original end time while waiting for the build log.
                _recording.callback(span.end, end_time=time.time_ns())


def wrap(func: Any, name: str, start_span: Callable) -> Callable:
    name = name or func.__qualname__
    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            with _phase(name, start_span):
                return await func(*args, **kwargs)

        return async_wrapper
    return _phase(name, start_span)(func)


def _own_flashinfer_log(recording: contextlib.ExitStack) -> str | None:
    if directory := envs.VLLM_STARTUP_TIMING_DIR:
        os.makedirs(directory, exist_ok=True)
        name = f"{socket.gethostname()}-{os.getpid()}-flashinfer_jit.jsonl"
        return os.path.join(directory, name)
    if any(span is not None for _, _, _, span in _open.get()):
        return recording.enter_context(tempfile.NamedTemporaryFile()).name
    return None


def _read_flashinfer_builds(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            with contextlib.suppress(ValueError, KeyError, TypeError):
                r = json.loads(line)
                # A log vLLM created is per process: other pids are compile
                # subprocesses.
                ours = _owns_flashinfer_log or r["pid"] == os.getpid()
                if ours and r["time"] >= _started_at:
                    _event("flashinfer_jit", r["name"], r["seconds"], r["time"])


def _process_start() -> float:
    # psutil's start time is up to 1s early (boot time in whole seconds).
    with contextlib.suppress(OSError, AttributeError, ValueError, IndexError):
        ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
        uptime = time.clock_gettime(time.CLOCK_BOOTTIME)
        return time.time() - (uptime - ticks / os.sysconf("SC_CLK_TCK"))
    import psutil

    return psutil.Process().create_time()


def dump() -> dict[str, Any] | None:
    """Stop recording and report this process's phases and kernel events.

    Logs a summary on rank 0 and writes the JSON file when
    `VLLM_STARTUP_TIMING_DIR` is set. Does nothing if not recording.
    """
    if _recording is None:
        return None
    try:
        for opened in _open.get():
            _add_phase(*opened)
        if flashinfer_log := os.environ.get(_FLASHINFER_JIT_LOG_ENV):
            _read_flashinfer_builds(flashinfer_log)
        host, pid = socket.gethostname(), os.getpid()
        out = {
            "host": host,
            "pid": pid,
            "rank": _rank,
            "process_start": _process_start(),
            "written_at": time.time(),
            "flashinfer_log": flashinfer_log,
            "phases": _phases.copy(),
            "events": _events.copy(),
        }
        if _spans and out["events"]:
            try:
                _annotate_spans(out["events"])
            except Exception:
                logger.warning("Failed to trace startup timing", exc_info=True)
        if _rank == 0:
            logger.info("%s", summary_line(out))
            logger.debug("Startup timing:\n%s", format_metrics(_metrics(out)))
        if directory := envs.VLLM_STARTUP_TIMING_DIR:
            Path(directory).mkdir(parents=True, exist_ok=True)
            path = Path(directory) / f"{host}-{pid}-rank{_rank}.json"
            path.write_text(json.dumps(out, indent=1))
        return out
    except Exception:
        logger.warning("Failed to report startup timing", exc_info=True)
        return None
    finally:
        _stop()


def _busy(phase: dict[str, Any], events: list[dict[str, Any]], kind: str) -> float:
    """Wall time within `phase` covered by `kind` events."""
    lo, hi = phase["start"], phase["start"] + phase["seconds"]
    spans = sorted(
        (max(e["end"] - e["seconds"], lo), min(e["end"], hi))
        for e in events
        if e["kind"] == kind and e["end"] - e["seconds"] < hi and e["end"] > lo
    )
    busy, reached = 0.0, lo
    for begin, end in spans:
        busy += max(0.0, end - max(begin, reached))
        reached = max(reached, end)
    return busy


def _annotate_spans(events: list[dict[str, Any]]) -> None:
    for p, span in _spans:
        for kind in _KIND_NAMES:
            if seconds := _busy(p, events, kind):
                span.set_attribute(f"vllm.startup.{kind}.seconds", seconds)

    # Count covered time in every overlapping phase, but emit each event once.
    innermost_first = sorted(_spans, key=lambda pair: pair[0]["start"], reverse=True)
    for event in events:
        for p, span in innermost_first:
            if p["start"] <= event["end"] <= p["start"] + p["seconds"]:
                span.add_event(
                    event["kind"],
                    {
                        "vllm.kernel.name": event["name"],
                        "vllm.kernel.duration_seconds": event["seconds"],
                    },
                    timestamp=int(event["end"] * 1e9),
                )
                break


def summary_line(data: dict[str, Any]) -> str:
    """Main phases with the kernel compilation inside them, then totals."""
    parts = []
    for leaf, label in _SUMMARY_PHASES.items():
        matched = []
        for p in data["phases"]:
            leaves = [s.split("] ")[-1] for s in p["name"].split("/")]
            # Skip spans nested in a same-named one (a loader wrapping another).
            if leaves[-1] == leaf and leaf not in leaves[:-1]:
                matched.append(p)
        if matched:
            inner = ", ".join(
                f"{_KIND_NAMES[kind]} {seconds:.1f}s"
                for kind in ("flashinfer_jit", "triton_compile")
                if (seconds := sum(_busy(p, data["events"], kind) for p in matched))
                >= 0.1
            )
            seconds = sum(p["seconds"] for p in matched)
            parts.append(f"{label} {seconds:.1f}s" + (f" ({inner})" if inner else ""))
    kernels = ", ".join(
        f"{_KIND_NAMES[kind]} {sum(e['seconds'] for e in events):.1f}s ({len(events)}x)"
        for kind in _KIND_NAMES
        if (events := [e for e in data["events"] if e["kind"] == kind])
    )
    if not data.get("flashinfer_log"):
        kernels += f"{', ' if kernels else ''}FlashInfer JIT not recorded"
    total = data["written_at"] - data["process_start"]
    return (
        f"Worker startup took {total:.1f}s: {', '.join(parts) or 'no phases'}. "
        f"Kernel work (summed): {kernels or 'none'}."
    )


def _metrics(data: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}

    def add(name: str, seconds: float) -> None:
        metrics[name] = metrics.get(name, 0.0) + seconds

    phases = sorted(data["phases"], key=lambda p: p["start"])
    if phases:
        add("before first phase", phases[0]["start"] - data["process_start"])
    kinds = dict.fromkeys(e["kind"] for e in data["events"])
    for p in phases:
        add(p["name"], p["seconds"])
        for kind in kinds:
            if seconds := _busy(p, data["events"], kind):
                add(f"{p['name']} [{kind}]", seconds)
    for e in data["events"]:
        add(f"total [{e['kind']}]", e["seconds"])
    return metrics


def summarize(directory: str | os.PathLike) -> dict[str, float]:
    """Slowest process per metric over every dump in `directory`."""
    summary: dict[str, float] = {}
    for path in Path(directory).glob("*-rank*.json"):
        for name, seconds in _metrics(json.loads(path.read_text())).items():
            summary[name] = max(summary.get(name, 0.0), seconds)
    return summary


def format_metrics(metrics: dict[str, float]) -> str:
    width = max(map(len, metrics), default=0)
    return "\n".join(f"  {k:<{width}}  {v:9.2f} s" for k, v in metrics.items())


if __name__ == "__main__":
    print(format_metrics(summarize(sys.argv[1])))
