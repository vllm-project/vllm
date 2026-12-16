# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-process startup timeline.

Each `instrument` span (and each `phase` block) that ends between `start` and
`dump`, or is still open at `dump`, becomes a named phase. Kernel events come
from Triton (compiles, cache loads and `@triton.autotune` runs, which include
their compiles) and from FlashInfer's build log (read when
`FLASHINFER_JIT_BUILD_LOG` or `VLLM_STARTUP_TIMING_DIR` is set; it covers the
builds FlashInfer logs, not cache loads, direct `cute.compile` calls or its
autotuner). Per phase, a kind's time is the wall time its events cover, so it
never exceeds the phase; totals sum every event.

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
    "triton_autotune": "Triton autotune (incl. compile)",
    "triton_cache_load": "Triton cache load",
}

# (path, start time, perf_counter at start) of each open phase, outermost first.
_open: ContextVar[tuple[tuple[str, float, float], ...]] = ContextVar(
    "startup_open_phases", default=()
)
_phases: list[dict[str, Any]] = []
_events: list[dict[str, Any]] = []
_recording = False
_rank = 0
_started_at = 0.0
_owns_flashinfer_log = False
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
    global _recording, _owns_flashinfer_log, _previous_triton_listeners
    if _recording == enable:
        return
    _recording = enable
    log = _own_flashinfer_log()
    if enable and log and _FLASHINFER_JIT_LOG_ENV not in os.environ:
        with contextlib.suppress(OSError):
            os.makedirs(os.path.dirname(log), exist_ok=True)
            os.environ[_FLASHINFER_JIT_LOG_ENV] = log
            _owns_flashinfer_log = True
    elif not enable and _owns_flashinfer_log:
        os.environ.pop(_FLASHINFER_JIT_LOG_ENV, None)
        _owns_flashinfer_log = False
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


def start(rank: int) -> None:
    """Record phases and kernel compile/tune events of the worker with `rank`
    until `dump`, dropping a previous recording that was never dumped (e.g. a
    failed startup)."""
    global _rank, _started_at
    _set_recording(False)
    _rank = rank
    _phases.clear()
    _events.clear()
    _started_at = time.time()
    _set_recording(True)


def _add_phase(path: str, start: float, t0: float) -> None:
    _phases.append({"name": path, "start": start, "seconds": time.perf_counter() - t0})


@contextlib.contextmanager
def phase(name: str) -> Generator[None, None, None]:
    """Time `name`, nested in the enclosing phase; recorded if it ends while
    recording or is still open at `dump`."""
    outer = _open.get()
    path = f"{outer[-1][0]}/{name}" if outer else name
    opened = (path, time.time(), time.perf_counter())
    token = _open.set((*outer, opened))
    try:
        yield
    finally:
        _open.reset(token)
        if _recording:
            _add_phase(*opened)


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


def _read_flashinfer_builds() -> str | None:
    path = os.environ.get(_FLASHINFER_JIT_LOG_ENV)
    if not path or not os.path.exists(path):
        return path
    with open(path) as f:
        for line in f:
            with contextlib.suppress(ValueError, KeyError, TypeError):
                r = json.loads(line)
                # Our own log also holds FlashInfer's compile subprocesses' builds.
                ours = _owns_flashinfer_log or r["pid"] == os.getpid()
                if ours and r["time"] >= _started_at:
                    _event("flashinfer_jit", r["name"], r["seconds"], r["time"])
    return path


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
    if not _recording:
        return None
    try:
        for opened in _open.get():
            _add_phase(*opened)
        flashinfer_log = _read_flashinfer_builds()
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
        if directory := envs.VLLM_STARTUP_TIMING_DIR:
            path = Path(directory) / f"{host}-{pid}-rank{_rank}.json"
            path.write_text(json.dumps(out, indent=1))
        if _rank == 0:
            logger.info("%s", summary_line(out))
            logger.debug("Startup timing:\n%s", format_summary(_metrics(out)))
        return out
    except Exception:
        logger.warning("Failed to report startup timing", exc_info=True)
        return None
    finally:
        _set_recording(False)
        _phases.clear()
        _events.clear()


def _busy(phase: dict[str, Any], events: list[dict[str, Any]], kind: str) -> float:
    """Wall time within `phase` covered by the `kind` events that end in it."""
    lo, hi = phase["start"], phase["start"] + phase["seconds"]
    spans = sorted(
        (max(e["end"] - e["seconds"], lo), e["end"])
        for e in events
        if e["kind"] == kind and lo <= e["end"] <= hi
    )
    busy, reached = 0.0, lo
    for begin, end in spans:
        busy += max(0.0, end - max(begin, reached))
        reached = max(reached, end)
    return busy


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


def format_summary(metrics: dict[str, float]) -> str:
    width = max(map(len, metrics), default=0)
    return "\n".join(f"  {k:<{width}}  {v:9.2f} s" for k, v in metrics.items())


if __name__ == "__main__":
    print(format_summary(summarize(sys.argv[1])))
