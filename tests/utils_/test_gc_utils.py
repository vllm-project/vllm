# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import gc
import subprocess
import sys
from array import array
from dataclasses import dataclass
from textwrap import dedent
from typing import Any

from vllm.utils.gc_utils import (
    GCDebugConfig,
    _compute_detailed_type,
    _compute_top_gc_collected_objects,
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


def test_freeze_gc_heap_unfreezes_once_at_exit():
    script = dedent("""
        import atexit
        import gc

        from vllm.utils.gc_utils import freeze_gc_heap

        def report(stage):
            print(f"{stage}: {gc.get_freeze_count() > 0}")

        class Cycle:
            def __del__(self):
                print("cycle collected")

        cycle = Cycle()
        cycle.link = cycle
        atexit.register(report, "after cleanup")
        freeze_gc_heap()
        del cycle
        atexit.register(report, "before cleanup")
        freeze_gc_heap()
        report("during runtime")
        """)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-4:] == [
        "during runtime: True",
        "before cleanup: True",
        "after cleanup: False",
        "cycle collected",
    ]


def test_unfreeze_gc_heap_cancels_exit_hook():
    script = dedent("""
        import atexit
        import gc

        from vllm.utils.gc_utils import freeze_gc_heap, unfreeze_gc_heap

        def report(stage):
            print(f"{stage}: {gc.get_freeze_count() > 0}")

        atexit.register(report, "at exit")
        freeze_gc_heap()
        unfreeze_gc_heap()
        report("after unfreeze")
        gc.freeze()
        report("after refreeze")
        """)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-3:] == [
        "after unfreeze: False",
        "after refreeze: True",
        "at exit: True",
    ]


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
