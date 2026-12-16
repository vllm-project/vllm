# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-process startup timeline.

Each `instrument` span (and each `phase` block) that ends between `start` and
`dump` becomes a named phase. Kernel compilation and autotuning reported by
Triton (compilation/autotuning listeners) and FlashInfer (its build log, read
when `FLASHINFER_JIT_BUILD_LOG` or `VLLM_STARTUP_TIMING_DIR` is set) count
toward every phase whose window contains them. They are summed per kernel, so
parallel compiles can exceed the phase's wall time.

`dump` logs a one-line summary (the full tree at DEBUG) and, when
`VLLM_STARTUP_TIMING_DIR` is set, writes one JSON file per worker there.
`python -m vllm.tracing.startup_timing DIR` reduces a directory of them (any
number of hosts and ranks) to the slowest process per metric.
"""

import contextlib
import functools
import inspect
import json
import os
import socket
import sys
import time
from collections.abc import Callable, Generator
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import vllm.envs as envs
from vllm.logger import init_logger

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
    "triton_autotune": "Triton autotune",
    "triton_cache_load": "Triton cache load",
}

_parent: ContextVar[str] = ContextVar("startup_phase_parent", default="")
_phases: list[dict[str, Any]] = []
_events: list[dict[str, Any]] = []
_recording = False
_previous_triton_listeners: tuple[Any, Any] = (None, None)


def _event(kind: str, name: str, seconds: float, end: float | None = None):
    _events.append(
        {"kind": kind, "name": name, "end": end or time.time(), "seconds": seconds}
    )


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


def _set_recording(enable: bool) -> None:
    global _recording, _previous_triton_listeners
    if _recording == enable:
        return
    _recording = enable
    if enable and (log := _own_flashinfer_log()):
        os.makedirs(os.path.dirname(log), exist_ok=True)
        os.environ.setdefault(_FLASHINFER_JIT_LOG_ENV, log)
    from vllm.triton_utils import HAS_TRITON, triton

    if not HAS_TRITON or not hasattr(triton, "knobs"):
        return
    knobs = triton.knobs
    if enable:
        _previous_triton_listeners = (
            getattr(knobs.compilation, "listener", None),
            getattr(knobs.autotuning, "listener", None),
        )
        knobs.compilation.listener = _chain(
            _on_triton_compile, _previous_triton_listeners[0]
        )
        knobs.autotuning.listener = _chain(
            _on_triton_autotune, _previous_triton_listeners[1]
        )
    else:
        knobs.compilation.listener, knobs.autotuning.listener = (
            _previous_triton_listeners
        )


def start() -> None:
    """Record phases and kernel compile/tune events until `dump`."""
    _set_recording(True)


@contextlib.contextmanager
def phase(name: str) -> Generator[None, None, None]:
    """Time `name`, nested in the enclosing phase; recorded if it ends while
    recording."""
    path = f"{_parent.get()}/{name}" if _parent.get() else name
    token = _parent.set(path)
    start, t0 = time.time(), time.perf_counter()
    try:
        yield
    finally:
        _parent.reset(token)
        if _recording:
            seconds = time.perf_counter() - t0
            _phases.append({"name": path, "start": start, "seconds": seconds})


def wrap(func: Any, name: str) -> Callable:
    name = name or func.__qualname__
    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            with phase(name):
                return await func(*args, **kwargs)

        return async_wrapper
    return phase(name)(func)


def _own_flashinfer_log() -> str | None:
    if directory := envs.VLLM_STARTUP_TIMING_DIR:
        name = f"{socket.gethostname()}-{os.getpid()}-flashinfer_jit.jsonl"
        return os.path.join(directory, name)
    return None


def _read_flashinfer_builds(since: float) -> None:
    path = os.environ.get(_FLASHINFER_JIT_LOG_ENV)
    if not path or not os.path.exists(path):
        return
    # Our own log also holds builds from FlashInfer's compile subprocesses.
    own = path == _own_flashinfer_log()
    with open(path) as f:
        for line in f:
            with contextlib.suppress(ValueError, KeyError, TypeError):
                r = json.loads(line)
                if r["time"] >= since and (own or r["pid"] == os.getpid()):
                    _event("flashinfer_jit", r["name"], r["seconds"], r["time"])


def dump(rank: int) -> dict[str, Any] | None:
    """Stop recording and report this process's phases and kernel events.

    Logs a summary on rank 0 and writes the JSON file when
    `VLLM_STARTUP_TIMING_DIR` is set. Does nothing if not recording.
    """
    import psutil

    if not _recording:
        return None
    _set_recording(False)
    try:
        process_start = psutil.Process().create_time()
        _read_flashinfer_builds(process_start)
        for p in _phases:
            for e in _events:
                if p["start"] <= e["end"] <= p["start"] + p["seconds"]:
                    key = f"{e['kind']}_seconds"
                    p[key] = p.get(key, 0.0) + e["seconds"]
        host, pid = socket.gethostname(), os.getpid()
        out = {
            "host": host,
            "pid": pid,
            "rank": rank,
            "process_start": process_start,
            "written_at": time.time(),
            "phases": _phases.copy(),
            "events": _events.copy(),
        }
        if directory := envs.VLLM_STARTUP_TIMING_DIR:
            path = Path(directory) / f"{host}-{pid}-rank{rank}.json"
            path.write_text(json.dumps(out, indent=1))
        if rank == 0:
            logger.info("%s", summary_line(out))
            logger.debug("Startup timing:\n%s", format_summary(_metrics(out)))
        return out
    except Exception:
        logger.warning("Failed to report startup timing", exc_info=True)
        return None
    finally:
        _phases.clear()
        _events.clear()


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
                if (seconds := sum(p.get(f"{kind}_seconds", 0) for p in matched)) >= 0.1
            )
            seconds = sum(p["seconds"] for p in matched)
            parts.append(f"{label} {seconds:.1f}s" + (f" ({inner})" if inner else ""))
    kernels = ", ".join(
        f"{_KIND_NAMES[kind]} {sum(e['seconds'] for e in events):.1f}s ({len(events)}x)"
        for kind in _KIND_NAMES
        if (events := [e for e in data["events"] if e["kind"] == kind])
    )
    total = data["written_at"] - data["process_start"]
    return (
        f"Worker startup took {total:.1f}s: {', '.join(parts) or 'no phases'}. "
        f"Kernel work: {kernels or 'none'}."
    )


def _metrics(data: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}

    def add(name: str, seconds: float) -> None:
        metrics[name] = metrics.get(name, 0.0) + seconds

    phases = sorted(data["phases"], key=lambda p: p["start"])
    if phases:
        add("before first phase", phases[0]["start"] - data["process_start"])
    for p in phases:
        add(p["name"], p["seconds"])
        for key, seconds in p.items():
            if key.endswith("_seconds"):
                add(f"{p['name']} [{key.removesuffix('_seconds')}]", seconds)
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


def format_summary(metrics: dict[str, float]) -> str:
    width = max(map(len, metrics), default=0)
    return "\n".join(f"  {k:<{width}}  {v:9.2f} s" for k, v in metrics.items())


if __name__ == "__main__":
    print(format_summary(summarize(sys.argv[1])))
