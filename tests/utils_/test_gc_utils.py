# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import threading
from array import array
from dataclasses import dataclass
from typing import Any

from vllm.utils.gc_utils import (
    GCDebugConfig,
    _compute_detailed_type,
    _compute_top_gc_collected_objects,
    collect_due_at_wait,
    enable_gc_at_waits,
    gc_untrack,
    untracked_list,
)


@dataclass(slots=True)
class Normal:
    v: int


@dataclass(slots=True)
class ListWrapper:
    vs: list[int]

    def __len__(self) -> int:
        return len(self.vs)


def test_compute_detailed_type():
    assert (
        _compute_detailed_type(Normal(v=8))
        == "<class 'tests.utils_.test_gc_utils.Normal'>"
    )

    assert _compute_detailed_type([1, 2, 3]) == "<class 'list'>(size:3)"
    assert _compute_detailed_type({4, 5}) == "<class 'set'>(size:2)"
    assert _compute_detailed_type({6: 7}) == "<class 'dict'>(size:1)"
    assert (
        _compute_detailed_type(ListWrapper(vs=[]))
        == "<class 'tests.utils_.test_gc_utils.ListWrapper'>(size:0)"
    )


def test_compute_top_gc_collected_objects():
    objects: list[Any] = [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
        [10, 11, 12],
        {13, 14},
        {15: 16, 17: 18},
        Normal(v=19),
        Normal(v=20),
        Normal(v=21),
    ]
    assert _compute_top_gc_collected_objects(objects, top=-1) == ""
    assert _compute_top_gc_collected_objects(objects, top=0) == ""
    assert (
        _compute_top_gc_collected_objects(objects, top=1)
        == "    4:<class 'list'>(size:3)"
    )
    assert _compute_top_gc_collected_objects(objects, top=2) == "\n".join(
        [
            "    4:<class 'list'>(size:3)",
            "    3:<class 'tests.utils_.test_gc_utils.Normal'>",
        ]
    )
    assert _compute_top_gc_collected_objects(objects, top=3) == "\n".join(
        [
            "    4:<class 'list'>(size:3)",
            "    3:<class 'tests.utils_.test_gc_utils.Normal'>",
            "    1:<class 'set'>(size:2)",
        ]
    )


def test_gc_debug_config():
    assert not GCDebugConfig(None).enabled
    assert not GCDebugConfig("").enabled
    assert not GCDebugConfig("0").enabled

    config = GCDebugConfig("1")
    assert config.enabled
    assert config.top_objects == -1

    config = GCDebugConfig('{"top_objects":5}')
    assert config.enabled
    assert config.top_objects == 5


def test_untracked_list_stays_untracked():
    blocks = untracked_list()
    blocks.extend(Normal(i) for i in range(4))
    blocks.append(Normal(4))
    blocks[0] = Normal(5)
    del blocks[-2:]
    assert not gc.is_tracked(blocks)


def test_gc_untrack_ignores_untracked_objects():
    ids = array("i", range(4))
    assert gc_untrack(ids) is ids and gc_untrack(None) is None


def test_collect_due_at_wait(monkeypatch):
    import vllm.utils.gc_utils as gc_utils

    calls: list[int] = []
    monkeypatch.setattr(gc_utils.gc, "collect", lambda g: calls.append(g) or 0)
    monkeypatch.setattr(gc_utils.gc, "get_threshold", lambda: (700, 10, 10))
    monkeypatch.setattr(gc_utils.gc, "isenabled", lambda: True)

    saved_enabled = gc_utils._gc_at_waits_enabled
    try:
        # Falls back to envs.VLLM_GC_AT_WAITS when not explicitly overridden.
        gc_utils._gc_at_waits_enabled = None
        monkeypatch.setattr(gc_utils.envs, "VLLM_GC_AT_WAITS", False)
        monkeypatch.setattr(gc_utils.gc, "get_count", lambda: (500, 9, 0))
        collect_due_at_wait()
        assert calls == []

        monkeypatch.setattr(gc_utils.envs, "VLLM_GC_AT_WAITS", True)
        collect_due_at_wait()
        assert calls == [1]

        calls.clear()
        enable_gc_at_waits(False)
        monkeypatch.setattr(gc_utils.gc, "get_count", lambda: (500, 9, 0))
        collect_due_at_wait()
        assert calls == []

        enable_gc_at_waits(True)
        monkeypatch.setattr(gc_utils.gc, "get_count", lambda: (349, 0, 0))
        collect_due_at_wait()
        assert calls == []

        monkeypatch.setattr(gc_utils.gc, "get_count", lambda: (350, 8, 0))
        collect_due_at_wait()
        assert calls == [0]

        monkeypatch.setattr(gc_utils.gc, "get_count", lambda: (350, 9, 0))
        collect_due_at_wait()
        assert calls == [0, 1]

        # When t1 == 0 (gen-1/2 disabled), collect gen 0 rather than gen 1.
        monkeypatch.setattr(gc_utils.gc, "get_threshold", lambda: (700, 0, 0))
        monkeypatch.setattr(gc_utils.gc, "get_count", lambda: (350, 0, 0))
        collect_due_at_wait()
        assert calls == [0, 1, 0]

        # When gen 2 is due (t2 > 0 and c2 >= t2), skip so CPython triggers
        # automatic gen-2 collection instead of starving it.
        monkeypatch.setattr(gc_utils.gc, "get_threshold", lambda: (700, 10, 10))
        monkeypatch.setattr(gc_utils.gc, "get_count", lambda: (500, 9, 10))
        collect_due_at_wait()
        assert calls == [0, 1, 0]

        # When t2 == 0 (gen-2 disabled), young-gen collection continues normally.
        monkeypatch.setattr(gc_utils.gc, "get_threshold", lambda: (700, 10, 0))
        monkeypatch.setattr(gc_utils.gc, "get_count", lambda: (500, 9, 10))
        collect_due_at_wait()
        assert calls == [0, 1, 0, 1]

        # Respects gc.disable()
        monkeypatch.setattr(gc_utils.gc, "get_threshold", lambda: (700, 10, 10))
        monkeypatch.setattr(gc_utils.gc, "get_count", lambda: (500, 9, 0))
        monkeypatch.setattr(gc_utils.gc, "isenabled", lambda: False)
        collect_due_at_wait()
        assert calls == [0, 1, 0, 1]

        # Non-main threads never collect
        monkeypatch.setattr(gc_utils.gc, "isenabled", lambda: True)
        t = threading.Thread(target=collect_due_at_wait)
        t.start()
        t.join()
        assert calls == [0, 1, 0, 1]
    finally:
        gc_utils._gc_at_waits_enabled = saved_enabled


def test_collect_due_at_wait_does_not_starve_gen2():
    import vllm.utils.gc_utils as gc_utils

    saved_enabled = gc_utils._gc_at_waits_enabled
    saved_threshold = gc.get_threshold()
    was_enabled = gc.isenabled()
    gen2_runs = 0

    def _on_gc(phase: str, info: dict[str, int]) -> None:
        nonlocal gen2_runs
        if phase == "start" and info.get("generation") == 2:
            gen2_runs += 1

    gc.collect()
    gc.freeze()
    gc.collect()
    gc.enable()
    gc.set_threshold(100, 2, 2)
    gc.callbacks.append(_on_gc)
    try:
        enable_gc_at_waits(True)
        live: list[list[list[int]]] = []
        for _ in range(40):
            # Advance c0 past t0 // 2 (50) without exceeding t0 (100) in one step.
            live.append([[] for _ in range(60)])
            collect_due_at_wait()
        assert gen2_runs > 0
    finally:
        gc.callbacks.remove(_on_gc)
        gc.unfreeze()
        gc.set_threshold(*saved_threshold)
        if not was_enabled:
            gc.disable()
        gc_utils._gc_at_waits_enabled = saved_enabled


def test_future_wrapper_wait_briefly_guards_gc(monkeypatch):
    from collections import deque

    import vllm.v1.executor.multiproc_executor as me

    gc_calls = 0
    wait_calls = 0

    def _fake_collect() -> None:
        nonlocal gc_calls
        gc_calls += 1

    def _fake_wait(pending, deadline) -> None:
        nonlocal wait_calls
        wait_calls += 1

    monkeypatch.setattr(me, "collect_due_at_wait", _fake_collect)
    q: deque[me.FutureWrapper] = deque()
    fut = me.FutureWrapper(q, get_response=lambda: None, wait_for_response=_fake_wait)

    # Skips GC when pending work is already present.
    fut.wait_briefly([1], me.time.monotonic() + 5.0)
    assert gc_calls == 0 and wait_calls == 1

    # Skips GC when deadline has already passed.
    fut.wait_briefly([], me.time.monotonic() - 1.0)
    assert gc_calls == 0 and wait_calls == 2

    # Runs GC when idle and before deadline.
    fut.wait_briefly([], me.time.monotonic() + 5.0)
    assert gc_calls == 1 and wait_calls == 3
