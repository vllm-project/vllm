# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
import gc
import json
import threading
import time
from collections import Counter
from collections.abc import Iterable
from contextlib import contextmanager, suppress
from typing import Any, TypeVar

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


class GCDebugConfig:
    """Config for GC Debugger.
    - 0: disable GC debugger
    - 1: enable GC debugger with gc.collect elapsed times
    - '{"top_objects":5}': enable GC debugger with top 5 collected objects
    """

    def __init__(self, gc_debug_conf: str | None = None) -> None:
        self.enabled: bool = False
        self.top_objects: int = -1

        if not gc_debug_conf or gc_debug_conf == "0":
            pass
        elif gc_debug_conf == "1":
            self.enabled = True
        else:
            try:
                json_conf = json.loads(gc_debug_conf)
                self.enabled = True
                self.top_objects = json_conf.get("top_objects", -1)
            except Exception:
                self.enabled = False
                logger.error("Failed to parse VLLM_GC_DEBUG(%s)", envs.VLLM_GC_DEBUG)
        logger.debug("GC Debug Config. %s", str(self))

    def __repr__(self) -> str:
        return f"enabled:{self.enabled},top_objects:{self.top_objects}"


class GCDebugger:
    """Debugger for GC which logs helpful information for GC understanding.
    To enable, you should call maybe_attach_gc_debug_callback in the process.
    """

    def __init__(self, config: GCDebugConfig) -> None:
        self.config = config
        # Start time in micro second of this GC cycle
        self.start_time_ns: int = time.monotonic_ns()
        self.num_objects: int = 0
        # If config.top_objects is positive,
        # compute top collected objects by object types
        self.gc_top_collected_objects: str = ""

    def handle(self, phase: str, info: dict[str, int]) -> None:
        """Handles a GC event (e.g. GC start or GC finish)."""
        generation = info.get("generation")
        if generation is None:
            return
        if phase == "start":
            # Before GC started, record GC start time
            # and top collected objects
            self.start_time_ns = time.monotonic_ns()
            objects = gc.get_objects(generation)
            self.num_objects = len(objects)
            self.gc_top_collected_objects = _compute_top_gc_collected_objects(
                objects, self.config.top_objects
            )
        elif phase == "stop":
            # After GC finished, Record GC elapsed time and
            # optionally top collected objects
            elapsed_ms = (time.monotonic_ns() - self.start_time_ns) / 1e6
            logger.info(
                "GC took %.3fms to complete. "
                "Collected %s objects (out of %d) in GC generation %d.%s",
                elapsed_ms,
                str(info.get("collected", "?")),
                self.num_objects,
                generation,
                (
                    f" Top collected objects: \n{self.gc_top_collected_objects}"
                    if self.gc_top_collected_objects
                    else ""
                ),
            )


@contextmanager
def freeze_gc_for_cudagraph_capture():
    """Freeze and disable gc for the duration of bulk CUDA graph capture.

    A gc cycle during stream capture can invalidate the captured graph, e.g.
    a finalized Triton kernel unloads its module. Opt out with
    VLLM_ENABLE_CUDAGRAPH_GC=1.
    """
    gc_was_enabled = gc.isenabled()
    gc.collect()
    should_freeze = not envs.VLLM_ENABLE_CUDAGRAPH_GC
    if should_freeze:
        gc.freeze()
        gc.disable()
    try:
        yield
    finally:
        if should_freeze:
            try:
                gc.unfreeze()
                gc.collect()
            finally:
                if gc_was_enabled:
                    gc.enable()
                else:
                    gc.disable()


def freeze_gc_heap() -> None:
    """Collect garbage, then freeze all GC-tracked objects so that later
    collections skip them. Used during startup to make init-time collections
    cheaper, and after init / warmup to keep static objects out of serving-time
    GC scans.
    """
    # Garbage collect all generations, then run a fast collection on gen 0
    # only in case the initial collection created more cyclic garbage.
    gc.collect()
    gc.collect(0)
    # Freeze all GC tracked objects
    gc.freeze()


_T = TypeVar("_T")

# PyDLL call: holds the GIL. CPython never re-tracks an untracked list.
_PyObject_GC_UnTrack = ctypes.pythonapi.PyObject_GC_UnTrack
_PyObject_GC_UnTrack.argtypes = [ctypes.py_object]
_PyObject_GC_UnTrack.restype = None


def gc_untrack(obj: _T) -> _T:
    """Hide a container from the cyclic GC, so that collections skip its
    elements. Reference counting still frees it.

    Only for containers that can never be part of a reference cycle (e.g. a
    list of atomic values, or of objects that never refer back to it): a cycle
    through an untracked container is never collected. Dicts re-track
    themselves when a tracked value is inserted, so this suits lists.
    A no-op for objects the GC does not track (e.g. arrays, empty tuples).
    """
    if gc.is_tracked(obj):
        _PyObject_GC_UnTrack(obj)
    return obj


def untracked_list() -> list:
    """An empty list that the cyclic GC never traverses (see `gc_untrack`)."""
    return gc_untrack([])


def untrack_long_lists(lists: Iterable[list | None], min_len: int = 256) -> None:
    """`gc_untrack` the lists with at least `min_len` elements, skipping None.

    For short-lived lists, which a young GC pass would scan at most once or
    twice: untracking costs ~0.2us per call against ~20ns per element scanned,
    so it only pays off for long ones.
    """
    for lst in lists:
        if lst is not None and len(lst) >= min_len:
            gc_untrack(lst)


def maybe_attach_gc_debug_callback() -> None:
    """Attached a callback for GC debug when VLLM_GC_DEBUG is enabled."""
    config = GCDebugConfig(envs.VLLM_GC_DEBUG)
    if config.enabled:
        debugger: GCDebugger = GCDebugger(config)

        def gc_callback(phase: str, info: dict[str, int]) -> None:
            debugger.handle(phase, info)

        gc.callbacks.append(gc_callback)


_gc_at_waits_enabled: bool | None = None


def enable_gc_at_waits(enabled: bool = True) -> None:
    """Enable or disable young-generation GC scheduling at wait boundaries."""
    global _gc_at_waits_enabled
    _gc_at_waits_enabled = enabled


def is_gc_at_waits_enabled() -> bool:
    """Return whether wait-boundary young-generation GC scheduling is enabled."""
    if _gc_at_waits_enabled is not None:
        return _gc_at_waits_enabled
    return envs.VLLM_GC_AT_WAITS


def collect_due_at_wait() -> None:
    """Run the next due young-generation GC pass on the main thread.

    Called from host wait boundaries (such as ``SpinCondition.wait`` and
    ``FutureWrapper.wait_briefly``) when ``is_gc_at_waits_enabled()`` is true.
    When generation 2 is already due (``t2 > 0 and c2 >= t2``), this defers
    to CPython's automatic trigger so resetting ``c0`` cannot starve gen-2
    collections.
    """
    if not is_gc_at_waits_enabled() or not gc.isenabled():
        return
    t0, t1, t2 = gc.get_threshold()
    c0, c1, c2 = gc.get_count()
    if (
        t0 == 0
        or c0 < t0 // 2
        or (t2 > 0 and c2 >= t2)
        or threading.current_thread() is not threading.main_thread()
    ):
        return
    generation = 1 if t1 > 0 and c1 + 1 >= t1 else 0
    gc.collect(generation)


def _compute_detailed_type(o: Any) -> str:
    """Detailed object type.

    TODO(Jialin): Further enhance the detailed type with element types for
    easier debugging. We tried but occasionally it would run into signals
    which kills the engine.
    """
    size_str: str = ""
    # Object doesn't support len() - this can happen with type objects
    # or other objects that don't implement __len__ properly
    with suppress(Exception):
        size_str = f"(size:{len(o)})"
    return f"{str(type(o))}{size_str}"


def _compute_top_gc_collected_objects(objects: list[Any], top: int) -> str:
    """Group collected objects by types."""
    if top <= 0:
        return ""
    object_types = [_compute_detailed_type(o) for o in objects]
    return "\n".join(
        f"{count:>5}:{object_type}"
        for object_type, count in Counter(object_types).most_common(top)
    )
