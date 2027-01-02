# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rules that KV hints keep on every manager: they never fail a request or a store.

A tier that starts to read hints gets an entry in MANAGERS.
"""

import mmap
import os
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.v1.kv_offload.conftest import make_offloading_config, positions_for
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    LookupResult,
    OffloadingManager,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.tiering import spec as tiering_spec

pytestmark = pytest.mark.skip_global_cleanup

NUM_CHUNKS = 4
CPU_TIER = {"cpu_bytes_to_use": NUM_CHUNKS * mmap.PAGESIZE}
# Spec name and options of each manager. A None root_dir becomes a new folder.
MANAGERS: dict[str, tuple[str, dict[str, Any]]] = {
    "cpu_lru": ("CPUOffloadingSpec", CPU_TIER),
    "cpu_arc": ("CPUOffloadingSpec", CPU_TIER | {"eviction_policy": "arc"}),
    "tiering": ("TieringOffloadingSpec", CPU_TIER),
    "tiering_fs": (
        "TieringOffloadingSpec",
        CPU_TIER | {"secondary_tiers": [{"type": "fs", "root_dir": None}]},
    ),
    "fs": ("FSOffloadingSpec", {"root_dir": None}),
}

# Type, version and payload of actions that no manager can apply, with the
# outcome that the CPU tier counts for its own.
UNUSABLE_ACTIONS: list[tuple[str, str, dict[str, Any], str | None]] = [
    ("cpu.retain", "1.0", {}, "rejected"),
    ("cpu.retain", "1.0", {"lease_id": 7}, "rejected"),
    ("cpu.retain", "1.0", {"lease_id": "a", "ttl_s": "soon"}, "rejected"),
    ("cpu.release", "1.0", {"lease_id": ""}, "rejected"),
    ("cpu.invalidate", "1.0", {"scope": "everything"}, "rejected"),
    ("cpu.invalidate", "2.0", {"lease_id": "a"}, "ignored"),
    ("cpu.unheard_of", "1.0", {"chunks": -1}, "ignored"),
    ("fs.store", "one", {"scope": []}, None),
    ("", "", {}, None),
]


@pytest.fixture
def build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[str, str], OffloadingManager]]:
    """Build a manager by its name in MANAGERS, with files and memory of its own."""
    # No worker maps the CPU tier here, so the scheduler creates the region.
    monkeypatch.setattr(
        tiering_spec,
        "SharedOffloadRegion",
        lambda **kwargs: SharedOffloadRegion(**kwargs | {"join_only": False}),
    )
    managers: list[OffloadingManager] = []

    def _build(name: str, label: str) -> OffloadingManager:
        spec_name, options = MANAGERS[name]
        options = options.copy()
        folder = {"root_dir": str(tmp_path / label)}
        if "root_dir" in options:
            options |= folder
        if tiers := options.get("secondary_tiers"):
            if not os.path.isdir("/dev/shm"):
                pytest.skip("requires /dev/shm")
            options["secondary_tiers"] = [tier | folder for tier in tiers]
        config = make_offloading_config(
            spec_name=spec_name,
            engine_id=f"hints-{os.getpid()}-{label}",
            cpu_bytes_to_use=None,
            worker_kv_bytes_per_block=mmap.PAGESIZE,
            extra_config=options,
        )
        managers.append(OffloadingSpecFactory.create_spec(config).get_manager(None))
        return managers[-1]

    yield _build
    for manager in managers:
        manager.shutdown()


def _serve(
    manager: OffloadingManager,
    req_id: str,
    keys: list[OffloadKey],
    actions: Sequence[KvHintAction] = (),
) -> tuple[Any, Counter[tuple[str, ...]]]:
    """Run a request that looks its keys up and stores what is missing. Return what
    the manager did for it, and the hint outcomes it counted."""
    hints = KvHintsEnvelope("0.1", req_id, list(actions)) if actions else None
    ctx = ReqContext(req_id, kv_hints=hints)
    step = ScheduleEndContext((), (), ())
    deadline = time.monotonic() + 10
    positions = positions_for(keys)
    manager.on_new_request(ctx)
    while LookupResult.RETRY in (found := manager.lookup(keys, ctx)):
        assert time.monotonic() < deadline
        manager.on_schedule_end(step)
        time.sleep(0.001)

    trigger = StoreTrigger.ON_COMPUTE
    output = manager.prepare_store(keys, positions, ctx, trigger=trigger)
    assert output is not None
    stored = list(output.keys_to_store)
    ends = [positions[keys.index(key)] for key in stored]
    result = manager.on_step_end(
        StepEndContext([CompletedTransfer(stored, ends, ctx, trigger)])
    )
    manager.on_request_finished(ctx)

    outcomes: Counter[tuple[str, ...]] = Counter()
    while True:
        if result.stats is not None:
            counts = result.stats.data["data"].get(CPUOffloadingMetrics.HINT_ACTIONS)
            outcomes.update(counts or {})
        # A copy to a secondary tier pins its chunks until it is done.
        if not manager.on_schedule_end(step) and not result.pending:
            return (list(found), stored, list(output.evicted_keys)), outcomes
        assert time.monotonic() < deadline
        time.sleep(0.001)
        result = manager.on_step_end(StepEndContext())


def _keys(*ids: int) -> list[OffloadKey]:
    return [make_offload_key(f"k{i}".encode(), 0) for i in ids]


@pytest.mark.parametrize("name", MANAGERS)
def test_unusable_hints_change_nothing(
    build: Callable[[str, str], OffloadingManager], name: str
) -> None:
    plain, hinted = build(name, "plain"), build(name, "hinted")
    actions = [
        KvHintAction(f"a{i}", kind, version, payload)
        for i, (kind, version, payload, _) in enumerate(UNUSABLE_ACTIONS)
    ]
    counted: Counter[tuple[str, ...]] = Counter()
    # A store, a hit, and a store that has to evict.
    for i, keys in enumerate((_keys(0, 1, 2), _keys(0, 1, 2), _keys(3, 4))):
        did, outcomes = _serve(hinted, f"r{i}", keys, actions)
        assert did == _serve(plain, f"r{i}", keys)[0]
        counted += outcomes

    # The CPU tier counts each of its actions once per request.
    known = ("cpu.retain", "cpu.release", "cpu.invalidate")
    expected = Counter(
        (kind if kind in known else "cpu.unknown", outcome)
        for kind, _, _, outcome in UNUSABLE_ACTIONS * 3
        if outcome is not None and "cpu_bytes_to_use" in MANAGERS[name][1]
    )
    assert counted == expected


@pytest.mark.parametrize("name", MANAGERS)
def test_retained_chunks_make_room_for_stores(
    build: Callable[[str, str], OffloadingManager], name: str
) -> None:
    plain, hinted = build(name, "plain"), build(name, "hinted")
    for i in range(3 * NUM_CHUNKS):
        # Every request asks to keep its chunks.
        retain = KvHintAction("a", "cpu.retain", "1.0", {"lease_id": str(i)})
        keys = _keys(2 * i, 2 * i + 1)
        did, _ = _serve(hinted, f"r{i}", keys, [retain])
        assert did == _serve(plain, f"r{i}", keys)[0]
        assert did[1] == keys
