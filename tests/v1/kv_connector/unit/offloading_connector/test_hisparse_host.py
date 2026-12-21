# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The HiSparse host pool as the primary tier of its source group."""

import threading
from collections.abc import Iterable
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.core.test_prefix_caching import (
    make_hisparse_kv_cache_manager,
    make_request,
)
from tests.v1.core.utils import create_scheduler
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.hisparse_host import (
    HiSparseHostPrimary,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import init_none_hash, maybe_convert_block_hash
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    OffloadPolicy,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    SecondaryTierManager,
    SecondaryTierRequestContext,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

BLOCK_SIZE = 16
SOURCE_GROUP = 0
INDEXER_GROUP = 1
NUM_PRIMARY_CHUNKS = 4
NUM_HOST_BLOCKS = 6
PRIMARY_ROW_BYTES = 16
HOST_PAGE_BYTES = 8


@pytest.fixture(autouse=True)
def _none_hash():
    init_none_hash(sha256)


class ScriptedTier(SecondaryTierManager):
    """Holds a fixed key set; jobs finish when the test says so. Polled by
    `poll_tiers`, as a tier serving peers off the scheduler thread is."""

    tolerates_off_thread_polling = True

    def __init__(self, *args, request_level: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.keys: set[OffloadKey] = set()
        self.request_level = request_level
        self.loads: list[TransferJob] = []
        self.stores: list[TransferJob] = []
        self.finished: list[JobResult] = []

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        return LookupResult.HIT if key in self.keys else LookupResult.MISS

    def submit_store(self, job_metadata: TransferJob) -> None:
        self.stores.append(job_metadata)

    def submit_load(self, job_metadata: TransferJob) -> None:
        assert job_metadata.materialize()
        self.loads.append(job_metadata)

    def finish(
        self,
        job: TransferJob,
        success: bool = True,
        deferred_release: threading.Event | None = None,
    ) -> None:
        self.finished.append(
            JobResult(
                job_id=job.job_id, success=success, deferred_release=deferred_release
            )
        )

    def get_finished_jobs(self) -> Iterable[JobResult]:
        finished, self.finished = self.finished, []
        return finished

    def drain_jobs(self) -> None:
        return

    def on_new_request(self, req_context: ReqContext) -> SecondaryTierRequestContext:
        if self.request_level:
            return SecondaryTierRequestContext(policy=OffloadPolicy.REQUEST_LEVEL)
        return SecondaryTierRequestContext()


class Setup:
    def __init__(
        self,
        request_level: bool = False,
        poll: bool = False,
        pool: BlockPool | None = None,
    ) -> None:
        region = MagicMock()
        primary_view = memoryview(
            torch.zeros(
                (NUM_PRIMARY_CHUNKS, PRIMARY_ROW_BYTES), dtype=torch.int8
            ).numpy()
        )
        region.create_kv_memoryview.return_value = primary_view
        primary = CPUPrimaryTierOffloadingManager(
            num_chunks=NUM_PRIMARY_CHUNKS, mmap_region=region
        )
        lock = threading.Lock()
        self.tier = ScriptedTier(
            offloading_spec=SimpleNamespace(),
            parent_ctx=ParentContext(lock=lock, kv_view=primary_view),
            tier_type="scripted",
            request_level=request_level,
        )
        self.manager = TieringOffloadingManager(
            lock=lock,
            primary_tier=primary,
            secondary_tiers=[self.tier],
            tier_poll_interval_s=0.001 if poll else 0,
            host_block_bytes=2 * HOST_PAGE_BYTES,
        )
        self.pool = pool or BlockPool(
            NUM_HOST_BLOCKS,
            enable_caching=True,
            hash_block_size=BLOCK_SIZE,
            enable_kv_cache_events=True,
            medium="CPU",
        )
        self.requests = {}
        self.host = HiSparseHostPrimary(
            self.pool, SOURCE_GROUP, BLOCK_SIZE, request_of=self.requests.get
        )
        self.manager.attach_host_pool(self.host)

        self.request = make_request(
            "req", list(range(4 * BLOCK_SIZE)), BLOCK_SIZE, sha256
        )
        self.requests[self.request.request_id] = self.request
        self.positions: dict[OffloadKey, int] = {}
        self.manager.on_new_request(self.req_context())

    def req_context(self, req_id: str = "req") -> ReqContext:
        return ReqContext(req_id=req_id, _offload_key_positions=self.positions)

    def source_key(self, block_idx: int) -> OffloadKey:
        (key,) = self.host.keys_of(self.request, block_idx, block_idx + 1)
        self.positions[key] = (block_idx + 1) * BLOCK_SIZE
        return key

    def commit(self, keys):
        return self.manager.commit_hits(
            keys, [self.positions[key] for key in keys], self.req_context()
        )

    def end_step(self, live: Iterable[str] = ()) -> None:
        self.manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=set(live)
            )
        )

    def cached(self, block_idx: int):
        blocks = self.pool.get_cached_block(
            self.request.block_hashes[block_idx], [SOURCE_GROUP]
        )
        return None if blocks is None else blocks[0]

    def publish(self, num_blocks: int, first_new: int = 0):
        blocks = self.pool.get_new_blocks(num_blocks)
        self.pool.cache_full_blocks(
            self.request, blocks, 0, num_blocks, BLOCK_SIZE, SOURCE_GROUP
        )
        self.store_published(blocks, first_new)
        return blocks

    def store_published(self, blocks, first_new: int) -> None:
        keys, positions, num_present = self.host.take_new_published(
            self.request, blocks, first_new
        )
        if keys:
            self.manager.complete_host_store(
                keys, positions, self.req_context(), num_present=num_present
            )


def test_commit_restores_host_keys_and_publishes_them_between_steps():
    """A restore allocates and publishes its host blocks at the end of a step,
    so the KV cache manager's prefix lookup never sees the pool change
    mid-step, and keeps them for the next step's lookup."""
    s = Setup()
    keys = [s.source_key(0), s.source_key(1)]
    s.tier.keys.update(keys)
    num_free = s.pool.get_num_free_blocks()

    assert [s.manager.lookup(key, s.req_context()) for key in keys] == [
        LookupResult.HIT_PENDING
    ] * 2
    assert s.commit(keys) is not None
    assert s.pool.get_num_free_blocks() == num_free

    s.end_step()
    (job,) = s.tier.loads
    assert job.is_promotion
    host_rows = job.chunk_ids.tolist()
    assert all(row >= NUM_PRIMARY_CHUNKS for row in host_rows)
    assert s.pool.get_num_free_blocks() == num_free - 2

    s.tier.finish(job)
    assert s.manager.lookup(keys[0], s.req_context()) is LookupResult.HIT_PENDING
    assert s.cached(0) is None

    s.end_step()
    assert [s.cached(i).block_id + NUM_PRIMARY_CHUNKS for i in (0, 1)] == host_rows
    assert s.manager.lookup(keys[0], s.req_context()) is LookupResult.HIT
    assert s.pool.get_num_free_blocks() == num_free - 2
    (stored,) = [e for e in s.pool.take_events() if isinstance(e, BlockStored)]
    assert stored.group_idx == SOURCE_GROUP
    assert stored.token_ids == s.request.all_token_ids[: 2 * BLOCK_SIZE]

    s.commit(())
    s.end_step()
    assert s.pool.get_num_free_blocks() == num_free - 2, "held until computed"

    s.request.num_computed_tokens = 2 * BLOCK_SIZE
    s.end_step()
    assert s.pool.get_num_free_blocks() == num_free
    assert s.cached(1) is not None


def test_restored_blocks_are_released_when_their_request_is_removed():
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)
    num_free = s.pool.get_num_free_blocks()
    s.commit([key])
    s.end_step()
    s.tier.finish(s.tier.loads[0])
    s.end_step()
    s.end_step()
    assert s.pool.get_num_free_blocks() == num_free - 1

    s.host.on_request_removed(s.request.request_id)
    assert s.pool.get_num_free_blocks() == num_free


def test_commit_is_refused_when_the_host_pool_cannot_hold_every_restore():
    s = Setup()
    pinned = s.pool.get_new_blocks(s.pool.get_num_free_blocks() - 1)
    keys = [s.source_key(0), s.source_key(1)]
    s.tier.keys.update(keys)

    assert s.commit(keys) is None
    s.end_step()
    assert not s.tier.loads
    s.pool.free_blocks(pinned)


def test_restore_whose_blocks_are_taken_before_the_step_ends_is_dropped():
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)

    assert s.commit([key]) is not None
    pinned = s.pool.get_new_blocks(s.pool.get_num_free_blocks())
    s.end_step()

    assert not s.tier.loads
    assert s.manager.lookup(key, s.req_context()) is LookupResult.MISS
    s.pool.free_blocks(pinned)


def test_peers_cannot_restore_host_keys():
    """A peer has no request to publish restored blocks with."""
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)
    peer = s.req_context("peer")
    s.manager.on_new_request(peer)

    assert s.manager.lookup(key, peer) is LookupResult.MISS


def test_published_host_blocks_cascade_pinned_until_stored():
    s = Setup()
    blocks = s.publish(3, first_new=1)
    s.pool.free_blocks(blocks)

    (job,) = s.tier.stores
    assert list(job.keys) == [OffloadKey(b.block_hash) for b in blocks[1:]]
    assert job.chunk_ids.tolist() == [
        NUM_PRIMARY_CHUNKS + b.block_id for b in blocks[1:]
    ]
    assert [job.positions[key] for key in job.keys] == [2 * BLOCK_SIZE, 3 * BLOCK_SIZE]
    assert [b.ref_cnt for b in blocks] == [0, 1, 1]

    s.tier.finish(job)
    s.end_step()
    assert [b.ref_cnt for b in blocks] == [0, 0, 0]
    assert s.cached(2) is blocks[2]


def test_request_level_tiers_also_get_published_prefix_hits():
    s = Setup(request_level=True)
    blocks = s.pool.get_new_blocks(3)
    s.pool.cache_full_blocks(s.request, blocks, 0, 3, BLOCK_SIZE, SOURCE_GROUP)

    s.store_published(blocks[:2], first_new=2)
    s.end_step()
    s.store_published(blocks, first_new=2)
    s.end_step()

    assert [list(job.keys) for job in s.tier.stores] == [
        [OffloadKey(b.block_hash) for b in blocks[:2]],
        [OffloadKey(blocks[2].block_hash)],
    ]


def test_claim_mixing_host_and_primary_keys_keeps_key_order():
    s = Setup()
    (host_block,) = s.publish(1)
    s.end_step()
    s.tier.stores.clear()
    primary_key = make_offload_key(b"indexer", INDEXER_GROUP)
    ctx = s.req_context()
    s.manager.prepare_store(
        [primary_key], [BLOCK_SIZE], ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    s.manager.complete_store(
        [primary_key], [BLOCK_SIZE], ctx, trigger=StoreTrigger.ON_COMPUTE
    )
    s.tier.stores.clear()

    parent = s.manager._tier_parents[s.tier]
    host_key = OffloadKey(host_block.block_hash)
    job = parent.claim_hits([host_key, primary_key], ctx, promote=False).job

    host_row, primary_row = job.chunk_ids.tolist()
    assert host_row == NUM_PRIMARY_CHUNKS + host_block.block_id
    assert primary_row < NUM_PRIMARY_CHUNKS


def test_off_thread_calls_never_touch_the_host_pool():
    """The KV cache manager uses the pool without the manager lock: other
    threads see published blocks as pending and their releases wait for the
    scheduler thread."""
    s = Setup()
    (block,) = s.publish(1)
    s.pool.free_blocks([block])
    s.end_step()
    (job,) = s.tier.stores
    key = OffloadKey(block.block_hash)
    parent = s.manager._tier_parents[s.tier]
    peer = s.req_context("peer")
    parent.on_new_request(peer)
    results = {}

    def off_thread():
        results["lookup"] = parent.lookup(key, peer)
        results["claim"] = parent.claim_hits([key], peer)
        s.tier.finish(job)
        s.manager.poll_tiers()

    thread = threading.Thread(target=off_thread)
    thread.start()
    thread.join()

    assert results["lookup"] is LookupResult.HIT_PENDING
    assert results["claim"].job is None and results["claim"].pending_keys == [key]
    assert block.ref_cnt == 1
    s.end_step()
    assert block.ref_cnt == 0
    assert parent.lookup(key, peer) is LookupResult.HIT


@pytest.mark.parametrize("success", [True, False])
def test_host_row_bytes_are_counted_by_their_own_size(success):
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)
    s.commit([key])
    s.end_step()
    s.tier.finish(s.tier.loads[0], success=success)
    s.end_step()

    reduced = s.manager.get_stats().reduce()
    read_bytes = [v for k, v in reduced.items() if "read_bytes" in k]
    assert read_bytes == ([2 * HOST_PAGE_BYTES] if success else [])


def test_restored_blocks_with_a_gap_publish_separately_chained_events():
    s = Setup()
    keys = [s.source_key(0), s.source_key(2)]
    s.tier.keys.update(keys)
    s.commit(keys)
    s.end_step()
    s.tier.finish(s.tier.loads[0])
    s.end_step()

    events = [e for e in s.pool.take_events() if isinstance(e, BlockStored)]
    assert [(e.parent_block_hash, e.token_ids) for e in events] == [
        (None, s.request.all_token_ids[:BLOCK_SIZE]),
        (
            maybe_convert_block_hash(s.request.block_hashes[1]),
            s.request.all_token_ids[2 * BLOCK_SIZE : 3 * BLOCK_SIZE],
        ),
    ]
    assert s.cached(1) is None


@pytest.mark.parametrize("with_promotion", [False, True])
@pytest.mark.parametrize(
    "success,deferred", [(True, False), (False, False), (False, True)]
)
def test_restore_job_outcome(with_promotion, success, deferred):
    """A peer serves a request's loads as one round (a P/D prefiller has only
    one), so host restores and primary promotions from a tier are one job. A
    failed restore publishes nothing, is not retried, and keeps its block
    until the tier can no longer write it."""
    s = Setup()
    keys = [s.source_key(0)]
    if with_promotion:
        keys.append(make_offload_key(s.request.block_hashes[0], INDEXER_GROUP))
        s.positions[keys[1]] = BLOCK_SIZE
    s.tier.keys.update(keys)
    num_free = s.pool.get_num_free_blocks()

    assert s.commit(keys)
    s.end_step()

    (job,) = s.tier.loads
    rows = dict(zip(job.keys, job.chunk_ids.tolist()))
    assert rows[keys[0]] >= NUM_PRIMARY_CHUNKS
    assert all(rows[key] < NUM_PRIMARY_CHUNKS for key in keys[1:])
    release = threading.Event() if deferred else None
    s.tier.finish(job, success=success, deferred_release=release)
    s.end_step()
    if release is not None:
        assert s.pool.get_num_free_blocks() == num_free - 1
        release.set()
        s.end_step()
    assert s.pool.get_num_free_blocks() == num_free - success
    hit = LookupResult.HIT if success else LookupResult.MISS
    assert [s.manager.lookup(key, s.req_context()) for key in keys] == [hit] * len(keys)
    assert (s.cached(0) is not None) is success


@pytest.mark.parametrize("released", [False, True])
def test_reset_frees_a_failed_restore_only_once_its_writes_stop(released):
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)
    num_free = s.pool.get_num_free_blocks()
    s.commit([key])
    s.end_step()
    release = threading.Event()
    s.tier.finish(s.tier.loads[0], success=False, deferred_release=release)
    s.manager.poll_tiers()
    if released:
        release.set()

    s.host.reset()
    assert s.pool.get_num_free_blocks() == num_free - (not released)
    release.set()
    s.end_step()
    assert s.pool.get_num_free_blocks() == num_free


def test_prefix_cache_reset_drains_and_releases_host_blocks():
    """The host pool belongs to the scheduler's KV cache manager, so its
    connector-held blocks are released before the prefix cache resets."""
    kv_cache_manager = make_hisparse_kv_cache_manager(
        16, NUM_HOST_BLOCKS, enable_caching=True
    )
    s = Setup(pool=get_hisparse_coordinator(kv_cache_manager).get_host_block_pool())
    blocks = s.publish(2)
    s.pool.free_blocks(blocks)
    (store,) = s.tier.stores
    key = s.source_key(2)
    s.tier.keys.add(key)
    s.commit([key])
    s.end_step()
    s.tier.finish(s.tier.loads[0])
    s.end_step()
    s.commit(())
    s.end_step()
    assert s.cached(2).ref_cnt == 1
    in_flight = [store]

    def drain_jobs():
        while in_flight:
            s.tier.finish(in_flight.pop())

    s.tier.drain_jobs = drain_jobs

    def reset_cache():
        s.manager.reset_cache()
        return True

    scheduler = create_scheduler(enable_prefix_caching=True)
    scheduler.kv_cache_manager = kv_cache_manager
    scheduler.collect_stats = False
    scheduler.connector = SimpleNamespace(
        prepare_prefix_cache_reset=s.manager.release_scheduler_blocks,
        reset_cache=reset_cache,
    )

    assert scheduler.reset_prefix_cache(
        reset_running_requests=True, reset_connector=True
    )
    assert s.pool.get_num_free_blocks() == NUM_HOST_BLOCKS - 1


def test_off_thread_lookup_of_a_cached_key_asks_for_a_step():
    s = Setup(poll=True)
    try:
        (block,) = s.publish(1)
        s.pool.free_blocks([block])
        s.end_step()
        s.tier.finish(s.tier.stores[0])
        s.end_step()
        assert not s.manager.has_pending_work()
        woken = threading.Event()
        s.manager.set_wakeup_callback(woken.set)
        parent = s.manager._tier_parents[s.tier]
        peer = s.req_context("peer")
        parent.on_new_request(peer)

        thread = threading.Thread(
            target=lambda: parent.lookup(OffloadKey(block.block_hash), peer)
        )
        thread.start()
        thread.join()
        assert woken.wait(5)
        assert s.manager.has_pending_work()
        s.end_step()
        assert not s.manager.has_pending_work()
    finally:
        s.manager.shutdown()


def test_cancel_before_submission_releases_host_reservation():
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)
    assert s.commit([key])
    s.manager.on_request_finished(s.req_context())
    s.end_step()
    assert not s.tier.loads
    assert s.host.lookup(key) is LookupResult.MISS


def test_recommit_without_a_queued_restore_releases_its_reservation():
    s = Setup()
    keys = [s.source_key(0), s.source_key(1)]
    s.tier.keys.update(keys)
    assert s.commit(keys)
    assert s.commit(keys[:1])
    assert s.host.lookup(keys[1]) is LookupResult.MISS

    s.end_step()
    (job,) = s.tier.loads
    assert list(job.keys) == keys[:1]


def test_queued_restores_take_no_primary_room():
    """Host blocks are not primary chunks, so queued restores must not make
    the primary tier refuse a promotion it can hold."""
    s = Setup()
    host_keys = [s.source_key(i) for i in range(4)]
    primary_keys = [
        make_offload_key(block_hash, INDEXER_GROUP)
        for block_hash in s.request.block_hashes[:NUM_PRIMARY_CHUNKS]
    ]
    s.positions.update(
        (key, (i + 1) * BLOCK_SIZE) for i, key in enumerate(primary_keys)
    )
    s.tier.keys.update(host_keys + primary_keys)
    assert s.commit(host_keys)
    assert s.commit(host_keys + primary_keys)


def test_failed_restore_submission_frees_its_host_blocks():
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)
    num_free = s.pool.get_num_free_blocks()
    s.tier.submit_load = MagicMock(side_effect=RuntimeError("submit"))
    assert s.commit([key])
    with pytest.raises(RuntimeError, match="submit"):
        s.end_step()

    s.end_step()
    assert s.pool.get_num_free_blocks() == num_free
    assert s.manager.lookup(key, s.req_context()) is LookupResult.MISS


def test_deferred_lookups_refresh_only_on_the_scheduler_thread():
    """A refresh can restore into the pool, so the tier-poll thread leaves it
    to the step."""
    s = Setup()
    refreshed_on = []
    s.manager._offloading_parent = SimpleNamespace(
        refresh_request=lambda req_id: refreshed_on.append(threading.get_ident())
    )
    s.manager._tier_parents[s.tier].refresh_request("req")

    thread = threading.Thread(target=s.manager.poll_tiers)
    thread.start()
    thread.join()
    assert refreshed_on == []
    s.end_step()
    assert refreshed_on == [threading.get_ident()]
