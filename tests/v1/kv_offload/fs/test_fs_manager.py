# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FSOffloadingManager's index, in-flight store tracking and disk
lookups."""

import os
import time
from collections.abc import Iterator

import pytest

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    make_dcp_fs_spec,
)
from vllm.v1.kv_offload.base import (
    CommittedHits,
    CompletedTransfer,
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    SupportsChunkSelection,
    make_offload_key,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.lookup import FsAsyncLookupManager
from vllm.v1.kv_offload.fs.manager import FSOffloadingManager
from vllm.v1.metrics.cache_hit_source import CacheHitSource

_CTX = ReqContext(req_id="r1")
_STEP_END = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)
_TRIGGER = StoreTrigger.ON_COMPUTE


def _key(i: int) -> OffloadKey:
    return make_offload_key(f"block-{i}".encode(), 0)


def _file_mapper(
    root_dir: str,
    tp_size: int = 1,
    pp_size: int = 1,
    pcp_size: int = 1,
    rank: int = 0,
    mapper_cls: type[FileMapper] = FileMapper,
) -> FileMapper:
    return mapper_cls(
        root_dir=root_dir,
        model_name="test",
        tokens_per_hash=16,
        blocks_per_file=1,
        tp_size=tp_size,
        pp_size=pp_size,
        pcp_size=pcp_size,
        dcp_size=1,
        rank=rank,
        dtype="float16",
        kv_cache_layout="LBNHC",
    )


@pytest.fixture
def mapper(tmp_path) -> FileMapper:
    return _file_mapper(str(tmp_path))


@pytest.fixture
def manager(mapper) -> Iterator[FSOffloadingManager]:
    mgr = FSOffloadingManager(mapper, index_size=2)
    yield mgr
    mgr.shutdown()


def _write_file(mapper: FileMapper, key: OffloadKey) -> None:
    path = mapper.get_file_name(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"kv")


def _store(manager: FSOffloadingManager, key: OffloadKey, success=True) -> None:
    manager.prepare_store([key], [16], _CTX, trigger=_TRIGGER)
    manager.complete_store([key], _CTX, trigger=_TRIGGER, success=success)


def _resolve(
    manager: FSOffloadingManager,
    key: OffloadKey,
    ctx: ReqContext = _CTX,
    timeout: float = 10.0,
) -> LookupResult:
    """Drive scheduler steps until the async disk probe for key resolves."""
    deadline = time.monotonic() + timeout
    while (result := manager.lookup([key], ctx)[0]) is LookupResult.RETRY:
        assert time.monotonic() < deadline, "disk lookup did not resolve"
        manager.on_schedule_end(_STEP_END)
        time.sleep(0.01)
    return result


def test_lookup_probes_disk(manager, mapper):
    """Unknown keys are probed on disk asynchronously: RETRY until the probe
    lands, then HIT for files another instance wrote, MISS otherwise."""
    on_disk, absent = _key(1), _key(2)
    _write_file(mapper, on_disk)

    assert manager.lookup([on_disk], _CTX)[0] is LookupResult.RETRY
    assert _resolve(manager, on_disk) is LookupResult.HIT
    assert _resolve(manager, absent) is LookupResult.MISS


def test_lookup_answers_a_batch(manager, mapper):
    """One probe answers every key in the slice, in order."""
    on_disk, absent = _key(1), _key(2)
    _write_file(mapper, on_disk)

    assert list(manager.lookup([on_disk, absent], _CTX)) == [
        LookupResult.RETRY,
        LookupResult.RETRY,
    ]
    deadline = time.monotonic() + 10.0
    while any(
        result is LookupResult.RETRY
        for result in manager.lookup([on_disk, absent], _CTX)
    ):
        assert time.monotonic() < deadline, "disk lookup did not resolve"
        manager.on_schedule_end(_STEP_END)
        time.sleep(0.01)

    assert list(manager.lookup([on_disk, absent], _CTX)) == [
        LookupResult.HIT,
        LookupResult.MISS,
    ]


def test_disk_hit_is_remembered(manager, mapper):
    """A key found on disk is indexed, so later lookups hit without probing,
    even after its file is removed."""
    key = _key(1)
    _write_file(mapper, key)
    assert _resolve(manager, key) is LookupResult.HIT

    os.remove(mapper.get_file_name(key))
    manager.on_request_finished(_CTX)
    assert manager.lookup([key], _CTX)[0] is LookupResult.HIT


def test_in_flight_store_is_pending_and_not_restored(manager):
    """A key whose store is in flight looks up as HIT_PENDING and is not
    handed out to a second store job."""
    key = _key(1)
    first = manager.prepare_store([key], [16], _CTX, trigger=_TRIGGER)
    assert first is not None and first.keys_to_store == [key]

    assert manager.lookup([key], _CTX)[0] is LookupResult.HIT_PENDING
    second = manager.prepare_store([key], [16], _CTX, trigger=_TRIGGER)
    assert second is not None and second.keys_to_store == []


def test_successful_store_hits_and_is_not_restored(manager):
    """A completed store is a HIT without a disk probe (no file exists here)
    and is skipped by later stores."""
    key = _key(1)
    _store(manager, key)

    assert manager.lookup([key], _CTX)[0] is LookupResult.HIT
    output = manager.prepare_store([key], [16], _CTX, trigger=_TRIGGER)
    assert output is not None and output.keys_to_store == []


def test_failed_store_is_forgotten(manager):
    """A failed store is neither pending nor indexed: lookups go back to disk
    and the key can be stored again."""
    key = _key(1)
    _store(manager, key, success=False)

    assert _resolve(manager, key) is LookupResult.MISS
    output = manager.prepare_store([key], [16], _CTX, trigger=_TRIGGER)
    assert output is not None and output.keys_to_store == [key]


def test_index_evicts_least_recently_used(manager):
    """The index is a bounded LRU: a lookup refreshes a key, and the oldest
    key is dropped once index_size is exceeded."""
    k1, k2, k3 = _key(1), _key(2), _key(3)
    _store(manager, k1)
    _store(manager, k2)
    assert manager.lookup([k1], _CTX)[0] is LookupResult.HIT  # k2 is now oldest

    _store(manager, k3)

    assert manager.lookup([k1], _CTX)[0] is LookupResult.HIT
    assert manager.lookup([k3], _CTX)[0] is LookupResult.HIT
    assert _resolve(manager, k2) is LookupResult.MISS


def test_commit_accepts_keys_the_index_dropped(manager, mapper):
    """A request with more keys than the index holds evicts its own earliest
    keys during the lookup; the commit must still accept the whole load."""
    keys = [_key(i) for i in range(3)]
    for key in keys:
        _write_file(mapper, key)
        assert _resolve(manager, key) is LookupResult.HIT

    committed = manager.commit_hits(keys, [16, 32, 48], _CTX)

    assert committed == CommittedHits(
        dict.fromkeys(keys, CacheHitSource.DISK), readable=True
    )


def test_commit_is_not_readable_while_a_key_is_being_stored(manager):
    key = _key(0)
    assert manager.prepare_store([key], [16], _CTX, trigger=_TRIGGER)

    committed = manager.commit_hits([key], [16], _CTX)

    assert committed is not None and not committed.readable


def test_reset_cache_drops_index_and_in_flight_stores(manager):
    """After reset_cache, neither indexed nor in-flight keys are remembered,
    so both can be stored again."""
    stored, in_flight = _key(1), _key(2)
    _store(manager, stored)
    manager.prepare_store([in_flight], [16], _CTX, trigger=_TRIGGER)

    manager.reset_cache()

    output = manager.prepare_store(
        [stored, in_flight], [16, 32], _CTX, trigger=_TRIGGER
    )
    assert output is not None
    assert output.keys_to_store == [stored, in_flight]


@pytest.mark.parametrize("initially_present", [True, False], ids=["removed", "added"])
def test_reset_cache_reprobes_disk_for_active_request(
    manager, mapper, initially_present
):
    """A request spanning a reset must see changes to the shared directory."""
    key = _key(1)
    if initially_present:
        _write_file(mapper, key)
    before = LookupResult.HIT if initially_present else LookupResult.MISS
    assert _resolve(manager, key) is before

    if initially_present:
        os.remove(mapper.get_file_name(key))
    else:
        _write_file(mapper, key)
    manager.reset_cache()

    after = LookupResult.MISS if initially_present else LookupResult.HIT
    assert _resolve(manager, key) is after


def test_on_step_end_completes_stores_and_ignores_successful_loads(manager):
    stored, failed, loaded = _key(1), _key(2), _key(3)
    manager.prepare_store([stored, failed], [16, 32], _CTX, trigger=_TRIGGER)

    result = manager.on_step_end(
        StepEndContext(
            transfers=[
                CompletedTransfer([loaded], [16], _CTX, trigger=None),
                CompletedTransfer([stored], [16], _CTX, trigger=_TRIGGER, success=True),
                CompletedTransfer(
                    [failed], [32], _CTX, trigger=_TRIGGER, success=False
                ),
            ]
        )
    )

    assert result == StepResult()
    assert manager.lookup([stored], _CTX)[0] is LookupResult.HIT
    assert _resolve(manager, failed) is LookupResult.MISS


def test_failed_load_is_forgotten(manager, mapper):
    """A key whose load failed (its file is gone) must not stay a HIT for
    later requests, and must be stored again instead."""
    key, other = _key(1), ReqContext(req_id="r2")
    _write_file(mapper, key)
    assert _resolve(manager, key) is LookupResult.HIT
    os.remove(mapper.get_file_name(key))

    manager.on_step_end(
        StepEndContext(
            transfers=[
                CompletedTransfer([key], [16], _CTX, trigger=None, success=False)
            ]
        )
    )

    assert _resolve(manager, key, other) is LookupResult.MISS
    output = manager.prepare_store([key], [16], other, trigger=_TRIGGER)
    assert output is not None and output.keys_to_store == [key]


@pytest.mark.parametrize(
    "tp_size,pp_size,pcp_size", [(2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 1)]
)
def test_disk_hit_requires_every_rank_file(tmp_path, tp_size, pp_size, pcp_size):
    """Each worker loads its own file, so the scheduler (rank 0) reports a disk
    HIT only once every rank's file exists, e.g. not after one rank's store
    failed or a crash between ranks' writes."""
    root, key = str(tmp_path), _key(1)
    num_ranks = tp_size * pp_size * pcp_size
    rank_mappers = [
        _file_mapper(root, tp_size, pp_size, pcp_size, rank)
        for rank in range(num_ranks)
    ]
    for rank_mapper in rank_mappers[:-1]:
        _write_file(rank_mapper, key)

    for complete in (False, True):
        if complete:
            _write_file(rank_mappers[-1], key)
        manager = FSOffloadingManager(rank_mappers[0])
        try:
            expected = LookupResult.HIT if complete else LookupResult.MISS
            assert _resolve(manager, key) is expected
        finally:
            manager.shutdown()


def test_disk_hit_requires_matching_dcp_interleave(tmp_path):
    """Write rank 1 first in the new layout to expose false hits from stale rank 0."""
    root, key = str(tmp_path), _key(1)
    _write_file(make_dcp_fs_spec(root, rank=0, interleave=1).file_mapper, key)
    _write_file(make_dcp_fs_spec(root, rank=1, interleave=64).file_mapper, key)

    reader = make_dcp_fs_spec(root, rank=0, interleave=64).file_mapper
    manager = FSOffloadingManager(reader)
    try:
        assert _resolve(manager, key) is LookupResult.MISS
        _write_file(reader, key)
        manager.on_request_finished(_CTX)
        assert _resolve(manager, key) is LookupResult.HIT
    finally:
        manager.shutdown()


def test_single_rank_lookup_ignores_other_ranks(tmp_path):
    """Tiers that write one rank-0 file per chunk (the tiering FS tier) must
    still hit at TP=2, as no other rank's file is ever written."""
    mapper, key = _file_mapper(str(tmp_path), tp_size=2), _key(1)
    _write_file(mapper, key)
    lookup = FsAsyncLookupManager(mapper, tier_type="fs")
    try:
        assert list(lookup.batch_lookup([key])) == [True]
    finally:
        lookup.shutdown()


def test_all_ranks_lookup_answers_each_key_alone(tmp_path):
    """In one batch, each key hits only on its own complete set of files, here
    at TP=2 with one key missing _r0 and another missing _r1."""
    root = str(tmp_path)
    mapped = []

    class RecordingFileMapper(FileMapper):
        def get_file_names(self, keys, rank):
            keys = list(keys)
            mapped.extend((key, rank) for key in keys)
            return super().get_file_names(keys, rank)

    r0 = _file_mapper(root, tp_size=2, mapper_cls=RecordingFileMapper)
    r1 = _file_mapper(root, tp_size=2, rank=1)
    only_r1, only_r0, both = _key(1), _key(2), _key(3)
    for mapper, key in [(r1, only_r1), (r0, only_r0), (r0, both), (r1, both)]:
        _write_file(mapper, key)
    lookup = FsAsyncLookupManager(r0, tier_type="fs", all_ranks=True)
    try:
        keys = [only_r1, only_r0, both]
        assert list(lookup.batch_lookup(keys)) == [False, False, True]
        assert (only_r1, 1) not in mapped
    finally:
        lookup.shutdown()


def test_disk_hit_checks_this_engines_ranks(tmp_path):
    """With external_launcher and DP=2 at TP=2, the second replica owns ranks 2
    and 3, so the first replica's files must not make it hit."""
    root, key = str(tmp_path), _key(1)
    for rank in (0, 1):
        _write_file(_file_mapper(root, tp_size=2, rank=rank), key)
    manager = FSOffloadingManager(_file_mapper(root, tp_size=2, rank=2))
    try:
        assert _resolve(manager, key) is LookupResult.MISS
    finally:
        manager.shutdown()


@pytest.mark.parametrize(
    "trigger,stored",
    [
        (StoreTrigger.ON_HIT, False),
        (StoreTrigger.ON_COMPUTE, True),
        (StoreTrigger.ON_PREEMPTION, True),
    ],
)
def test_hit_chunks_are_not_rewritten(manager, trigger, stored):
    """The bounded index forgets files, so a miss there is no reason to write
    a hit's chunks again."""
    output = manager.prepare_store([_key(1)], [16], _CTX, trigger=trigger)
    assert output is not None
    assert output.keys_to_store == ([_key(1)] if stored else [])
    assert not output.keys_to_retry


def test_prepare_store_deduplicates_keys_and_supports_chunk_selection(manager):
    k1, k2 = _key(1), _key(2)
    output = manager.prepare_store(
        [k1, k2, k1], [16, 32, 48], _CTX, trigger=StoreTrigger.ON_PREEMPTION
    )
    assert output is not None
    assert output.keys_to_store == [k1, k2]
    assert isinstance(output.store_spec, FSLoadStoreSpec)
    assert isinstance(output.store_spec, SupportsChunkSelection)
    assert output.store_spec.keys == [k1, k2]
    selected = output.store_spec.select_chunks([1])
    assert isinstance(selected, FSLoadStoreSpec)
    assert selected.keys == [k2]
