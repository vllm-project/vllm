# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The HiSparse host pool as the primary tier of its source group."""

from collections.abc import Iterable
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.core.test_prefix_caching import make_request
from vllm.distributed.kv_events import BlockStored
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import init_none_hash, maybe_convert_block_hash
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    OffloadPolicy,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    make_offload_key,
)
from vllm.v1.kv_offload.region import KVRegion, RowSegment
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.hisparse_host import HiSparseHostPrimary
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
    """Holds a fixed key set; jobs finish when the test says so."""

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
        self.loads.append(job_metadata)

    def finish(self, job: TransferJob, success: bool = True) -> None:
        self.finished.append(JobResult(job_id=job.job_id, success=success))

    def get_finished_jobs(self) -> Iterable[JobResult]:
        finished, self.finished = self.finished, []
        return finished

    def drain_jobs(self) -> None:
        return

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        if self.request_level:
            return RequestOffloadingContext(policy=OffloadPolicy.REQUEST_LEVEL)
        return RequestOffloadingContext()


class Setup:
    def __init__(self, request_level: bool = False) -> None:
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
        spec = SimpleNamespace(extra_kv_regions=(host_region,))
        self.tier = ScriptedTier(
            offloading_spec=spec,
            primary_kv_view=primary_view,
            tier_type="scripted",
            request_level=request_level,
        )
        self.manager = TieringOffloadingManager(primary, [self.tier])
        self.pool = BlockPool(
            NUM_HOST_BLOCKS,
            enable_caching=True,
            hash_block_size=BLOCK_SIZE,
            enable_kv_cache_events=True,
            medium="CPU",
        )
        self.host = HiSparseHostPrimary(
            self.pool,
            SOURCE_GROUP,
            BLOCK_SIZE,
            first_row=self.tier.kv_rows.first_row[1],
        )
        self.pending_publications: set[str] = set()
        self.manager.attach_hisparse_host(
            self.host, self.pending_publications.__contains__
        )

        self.request = make_request(
            "req", list(range(4 * BLOCK_SIZE)), BLOCK_SIZE, sha256
        )
        self.req_context = ReqContext(req_id=self.request.request_id)
        self.req_context.set_state(self.request)
        self.manager.on_new_request(self.req_context)

    def source_key(self, block_idx: int) -> OffloadKey:
        key = make_offload_key(self.request.block_hashes[block_idx], SOURCE_GROUP)
        self.req_context.set_offload_key_position(key, (block_idx + 1) * BLOCK_SIZE)
        return key

    def end_step(self) -> None:
        self.manager.on_schedule_end(
            ScheduleEndContext(new_req_ids=(), preempted_req_ids=())
        )

    def cached(self, block_idx: int):
        blocks = self.pool.get_cached_block(
            self.request.block_hashes[block_idx], [SOURCE_GROUP]
        )
        return None if blocks is None else blocks[0]


def test_restore_publishes_host_blocks_only_after_the_step():
    """A restore allocates and publishes its host block between steps, so the
    KV cache manager's prefix lookup never sees the pool change mid-step."""
    s = Setup()
    keys = [s.source_key(0), s.source_key(1)]
    s.tier.keys.update(keys)
    num_free = s.pool.get_num_free_blocks()

    assert [s.manager.lookup(key, s.req_context) for key in keys] == [
        LookupResult.HIT_PENDING
    ] * 2
    assert s.pool.get_num_free_blocks() == num_free

    s.end_step()
    (job,) = s.tier.loads
    assert job.is_promotion
    host_rows = job.chunk_ids.tolist()
    assert all(row >= NUM_PRIMARY_CHUNKS for row in host_rows)
    assert s.pool.get_num_free_blocks() == num_free - 2

    s.tier.finish(job)
    assert s.manager.lookup(keys[0], s.req_context) is LookupResult.HIT_PENDING
    assert s.cached(0) is None

    s.end_step()
    assert [s.cached(i).block_id + NUM_PRIMARY_CHUNKS for i in (0, 1)] == host_rows
    assert s.manager.lookup(keys[0], s.req_context) is LookupResult.HIT
    assert s.pool.get_num_free_blocks() == num_free
    (stored,) = [e for e in s.pool.take_events() if isinstance(e, BlockStored)]
    assert stored.group_idx == SOURCE_GROUP
    assert stored.token_ids == s.request.all_token_ids[: 2 * BLOCK_SIZE]
    assert stored.parent_block_hash is None


def test_failed_restore_publishes_nothing():
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)
    num_free = s.pool.get_num_free_blocks()
    s.manager.lookup(key, s.req_context)
    s.end_step()

    s.tier.finish(s.tier.loads[0], success=False)
    s.end_step()

    assert s.cached(0) is None
    assert s.pool.get_num_free_blocks() == num_free
    s.tier.keys.clear()
    assert s.manager.lookup(key, s.req_context) is LookupResult.MISS


def test_restore_is_refused_when_the_host_pool_is_full():
    s = Setup()
    pinned = s.pool.get_new_blocks(s.pool.get_num_free_blocks() - 1)
    keys = [s.source_key(0), s.source_key(1)]
    s.tier.keys.update(keys)

    assert [s.manager.lookup(key, s.req_context) for key in keys] == [
        LookupResult.HIT_PENDING,
        LookupResult.MISS,
    ]
    s.end_step()
    assert [len(job.keys) for job in s.tier.loads] == [1]
    s.pool.free_blocks(pinned)


def test_restore_whose_blocks_are_taken_before_the_step_ends_is_dropped():
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)

    assert s.manager.lookup(key, s.req_context) is LookupResult.HIT_PENDING
    pinned = s.pool.get_new_blocks(s.pool.get_num_free_blocks())
    s.end_step()

    assert not s.tier.loads
    assert s.manager.lookup(key, s.req_context) is LookupResult.MISS
    s.pool.free_blocks(pinned)


def test_restore_needs_a_request_to_publish_with():
    """Lookups made for a peer carry no request, so they cannot restore."""
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)
    peer_context = ReqContext(req_id="peer")
    s.manager.on_new_request(peer_context)

    assert s.manager.lookup(key, peer_context) is LookupResult.MISS


def _publish(s: Setup, num_blocks: int):
    blocks = s.pool.get_new_blocks(num_blocks)
    s.pool.cache_full_blocks(s.request, blocks, 0, num_blocks, BLOCK_SIZE, SOURCE_GROUP)
    return blocks


def test_published_host_blocks_cascade_pinned_until_stored():
    s = Setup()
    blocks = _publish(s, 3)
    s.pool.free_blocks(blocks)

    s.manager.cascade_host_blocks(s.request, blocks, first_new=1)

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
    blocks = _publish(s, 3)

    s.manager.cascade_host_blocks(s.request, blocks[:2], first_new=2)
    s.manager.cascade_host_blocks(s.request, blocks, first_new=2)

    assert [list(job.keys) for job in s.tier.stores] == [
        [OffloadKey(b.block_hash) for b in blocks[:2]],
        [OffloadKey(blocks[2].block_hash)],
    ]


def test_store_job_mixing_host_and_primary_keys_keeps_key_order():
    s = Setup()
    (host_block,) = _publish(s, 1)
    primary_key = make_offload_key(b"indexer", INDEXER_GROUP)
    s.manager.prepare_store([primary_key], s.req_context)
    s.manager.complete_store([primary_key], s.req_context)
    s.tier.stores.clear()

    host_key = OffloadKey(host_block.block_hash)
    job = s.manager.create_store_job([host_key, primary_key], s.req_context)

    host_row, primary_row = job.chunk_ids.tolist()
    assert host_row == NUM_PRIMARY_CHUNKS + host_block.block_id
    assert primary_row < NUM_PRIMARY_CHUNKS


def test_finished_request_waits_for_its_host_publication():
    """The P/D producer's tiers keep the request until its last host pages
    are published and stored."""
    s = Setup()
    s.tier.on_request_finished = MagicMock()
    s.pending_publications.add(s.request.request_id)

    s.manager.on_request_finished(s.req_context)
    s.end_step()
    s.tier.on_request_finished.assert_not_called()
    assert s.manager.has_pending_work()

    s.pending_publications.clear()
    s.end_step()
    s.tier.on_request_finished.assert_called_once()


@pytest.mark.parametrize("success", [True, False])
def test_host_row_bytes_are_counted_by_their_own_size(success):
    s = Setup()
    key = s.source_key(0)
    s.tier.keys.add(key)
    s.manager.lookup(key, s.req_context)
    s.end_step()
    s.tier.finish(s.tier.loads[0], success=success)
    s.end_step()

    reduced = s.manager.get_stats().reduce()
    read_bytes = [v for k, v in reduced.items() if "read_bytes" in k]
    assert read_bytes == ([2 * HOST_PAGE_BYTES] if success else [])


def test_peers_are_served_published_host_blocks():
    """Symmetric P2P serves a peer through the tiering manager: published
    host blocks are hits, read from their host rows."""
    s = Setup()
    (block,) = _publish(s, 1)
    parent = s.manager._tier_parents[s.tier]
    peer_context = ReqContext(req_id="peer")
    parent.on_new_request(peer_context)
    key = OffloadKey(block.block_hash)

    assert parent.lookup(key, peer_context) is LookupResult.HIT
    job = parent.create_store_job([key], peer_context)
    assert job.chunk_ids.tolist() == [NUM_PRIMARY_CHUNKS + block.block_id]


def test_restored_blocks_with_a_gap_publish_separately_chained_events():
    s = Setup()
    keys = [s.source_key(0), s.source_key(2)]
    s.tier.keys.update(keys)
    for key in keys:
        s.manager.lookup(key, s.req_context)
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
