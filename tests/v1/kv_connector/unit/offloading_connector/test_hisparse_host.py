# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The HiSparse host pool as the primary tier of its source group."""

import threading
from collections.abc import Iterable
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.core.test_prefix_caching import make_request
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.hisparse_host import (
    HiSparseHostPrimary,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import init_none_hash, maybe_convert_block_hash
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    OffloadPolicy,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.region import KVRegion, RowSegment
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
    def __init__(self, request_level: bool = False, poll: bool = False) -> None:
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
        # Two layer slabs, each holding one page per host block.
        self.host_bytes = np.zeros(2 * NUM_HOST_BLOCKS * HOST_PAGE_BYTES, np.uint8)
        host_region = KVRegion(
            memoryview(self.host_bytes),
            NUM_HOST_BLOCKS,
            (
                RowSegment(0, HOST_PAGE_BYTES, HOST_PAGE_BYTES),
                RowSegment(
                    NUM_HOST_BLOCKS * HOST_PAGE_BYTES, HOST_PAGE_BYTES, HOST_PAGE_BYTES
                ),
            ),
        )
        lock = threading.Lock()
        self.tier = ScriptedTier(
            offloading_spec=SimpleNamespace(extra_kv_regions=(host_region,)),
            parent_ctx=ParentContext(lock=lock, kv_view=primary_view),
            tier_type="scripted",
            request_level=request_level,
        )
        self.manager = TieringOffloadingManager(
            lock=lock,
            primary_tier=primary,
            secondary_tiers=[self.tier],
            tier_poll_interval_s=0.001 if poll else 0,
        )
        self.pool = BlockPool(
            NUM_HOST_BLOCKS,
            enable_caching=True,
            hash_block_size=BLOCK_SIZE,
            enable_kv_cache_events=True,
            medium="CPU",
        )
        self.requests = {}
        self.pending_publications: set[str] = set()
        self.host = HiSparseHostPrimary(
            self.pool,
            SOURCE_GROUP,
            BLOCK_SIZE,
            first_row=self.tier.kv_rows.first_row[1],
            request_of=self.requests.get,
            publication_pending=self.pending_publications.__contains__,
        )
        self.manager.attach_region_primary(self.host)

        self.request = make_request(
            "req", list(range(4 * BLOCK_SIZE)), BLOCK_SIZE, sha256
        )
        self.requests[self.request.request_id] = self.request
        self.positions: dict[OffloadKey, int] = {}
        self.manager.on_new_request(self.req_context())

    def req_context(self, req_id: str = "req") -> ReqContext:
        return ReqContext(req_id=req_id, _offload_key_positions=self.positions)

    def source_key(self, block_idx: int) -> OffloadKey:
        key = self.host.key_of(self.request, block_idx)
        self.positions[key] = (block_idx + 1) * BLOCK_SIZE
        return key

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
        self.host.on_published(self.request, blocks, first_new)
        return blocks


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
    assert s.manager.commit_hits(keys, s.req_context()) is not None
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

    s.manager.commit_hits((), s.req_context())
    s.end_step()
    assert s.pool.get_num_free_blocks() == num_free


@pytest.mark.parametrize("deferred", [False, True])
def test_failed_restore_publishes_nothing_and_is_not_retried(deferred):
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)
    num_free = s.pool.get_num_free_blocks()
    s.manager.commit_hits([key], s.req_context())
    s.end_step()

    release = threading.Event() if deferred else None
    s.tier.finish(s.tier.loads[0], success=False, deferred_release=release)
    s.end_step()

    assert s.cached(0) is None
    assert s.manager.lookup(key, s.req_context()) is LookupResult.MISS
    if deferred:
        # The tier may still write the failed block.
        assert s.pool.get_num_free_blocks() == num_free - 1
        release.set()
        s.end_step()
    assert s.pool.get_num_free_blocks() == num_free


def test_commit_is_refused_when_the_host_pool_cannot_hold_every_restore():
    s = Setup()
    pinned = s.pool.get_new_blocks(s.pool.get_num_free_blocks() - 1)
    keys = [s.source_key(0), s.source_key(1)]
    s.tier.keys.update(keys)

    assert s.manager.commit_hits(keys, s.req_context()) is None
    s.end_step()
    assert not s.tier.loads
    s.pool.free_blocks(pinned)


def test_restore_whose_blocks_are_taken_before_the_step_ends_is_dropped():
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)

    assert s.manager.commit_hits([key], s.req_context()) is not None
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
    assert [b.ref_cnt for b in blocks] == [1, 1, 1]

    s.end_step()
    (job,) = s.tier.stores
    assert list(job.keys) == [OffloadKey(b.block_hash) for b in blocks[1:]]
    assert job.chunk_ids.tolist() == [
        NUM_PRIMARY_CHUNKS + b.block_id for b in blocks[1:]
    ]
    assert [b.ref_cnt for b in blocks] == [0, 1, 1]

    s.tier.finish(job)
    s.end_step()
    assert [b.ref_cnt for b in blocks] == [0, 0, 0]
    assert s.cached(2) is blocks[2]


def test_request_level_tiers_also_get_published_prefix_hits():
    s = Setup(request_level=True)
    blocks = s.pool.get_new_blocks(3)
    s.pool.cache_full_blocks(s.request, blocks, 0, 3, BLOCK_SIZE, SOURCE_GROUP)

    s.host.on_published(s.request, blocks[:2], first_new=2)
    s.end_step()
    s.host.on_published(s.request, blocks, first_new=2)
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
    s.manager.prepare_store([primary_key], ctx, trigger=StoreTrigger.ON_COMPUTE)
    s.manager.complete_store([primary_key], ctx, trigger=StoreTrigger.ON_COMPUTE)
    s.tier.stores.clear()

    parent = s.manager._tier_parents[s.tier]
    host_key = OffloadKey(host_block.block_hash)
    job = parent.claim_hits([host_key, primary_key], ctx, promote=False).job

    host_row, primary_row = job.chunk_ids.tolist()
    assert host_row == NUM_PRIMARY_CHUNKS + host_block.block_id
    assert primary_row < NUM_PRIMARY_CHUNKS


def test_finished_request_waits_for_its_host_publication():
    """A P/D producer's tiers keep the request until its last host pages are
    published and stored."""
    s = Setup()
    s.tier.on_request_finished = MagicMock()
    s.pending_publications.add(s.request.request_id)

    s.manager.on_request_finished(s.req_context())
    s.end_step()
    s.tier.on_request_finished.assert_not_called()
    assert s.manager.has_pending_work()

    s.pending_publications.clear()
    s.publish(1)
    s.end_step()
    assert len(s.tier.stores) == 1
    s.tier.on_request_finished.assert_called_once()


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
    s.manager.commit_hits([key], s.req_context())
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
    s.manager.commit_hits(keys, s.req_context())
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


def test_host_pool_keeps_an_idle_engine_stepping_for_peers():
    """Peers are served host pages only on the scheduler thread, so a polled
    tier must keep the engine stepping or an idle source never serves them."""
    s = Setup(poll=True)
    try:
        assert s.manager._tier_poll_thread is not None
        assert s.manager.has_pending_work()
    finally:
        s.manager.shutdown()


@pytest.mark.parametrize("success", [True, False])
def test_restores_and_promotions_of_a_request_share_one_job(success):
    """A peer serves a request's loads as one round (a P/D prefiller has only
    one), so host restores and primary promotions from a tier are one job."""
    s = Setup()
    host_key = s.source_key(0)
    indexer_key = make_offload_key(s.request.block_hashes[0], INDEXER_GROUP)
    s.positions[indexer_key] = BLOCK_SIZE
    s.tier.keys.update((host_key, indexer_key))

    assert s.manager.commit_hits([host_key, indexer_key], s.req_context())
    s.end_step()

    (job,) = s.tier.loads
    rows = dict(zip(job.keys, job.chunk_ids.tolist()))
    assert rows[indexer_key] < NUM_PRIMARY_CHUNKS <= rows[host_key]
    s.tier.finish(job, success=success)
    s.end_step()
    hit = LookupResult.HIT if success else LookupResult.MISS
    assert s.manager.lookup(host_key, s.req_context()) is hit
    assert s.manager.lookup(indexer_key, s.req_context()) is hit
    assert (s.cached(0) is not None) is success
