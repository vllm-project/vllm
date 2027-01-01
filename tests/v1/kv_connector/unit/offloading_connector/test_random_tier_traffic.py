# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The random traffic of `test_random_traffic.py` with one or two storage tiers behind
the CPU tier. A tier answers late, loses transfers, goes on writing into the CPU chunks
of a failed load, and forgets old chunks. Each request still has to find the KV of its
own prefix, and at the end no CPU chunk may stay pinned."""

import threading
from collections import OrderedDict
from dataclasses import dataclass

import pytest

from tests.v1.kv_connector.unit.offloading_connector.test_random_traffic import (
    BLOCK_SIZE,
    Setup,
    Slots,
    Traffic,
    make_configs,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    create_worker_offload_region,
)
from vllm.v1.kv_offload.base import LookupResult, Medium, OffloadKey
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

TIER_CHUNKS = 200


@dataclass
class TierJob:
    job: TransferJob
    is_store: bool
    due: int  # the step that reports it
    fails: bool
    # Whether the tier claimed its CPU chunks, or None before it tried.
    claimed: bool | None = None


@dataclass
class LateWrites:
    """The I/O of a failed load, which can still write into its CPU chunks."""

    chunk_ids: list[int]
    due: int
    released: threading.Event


class RandomTier(SecondaryTierManager):
    medium = Medium.STORAGE
    traffic: "TierTraffic"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chunks: OrderedDict[OffloadKey, list[Slots]] = OrderedDict()
        self.jobs: list[TierJob] = []
        self.results: list[JobResult] = []
        self.late_writes: list[LateWrites] = []
        self.asked: set[tuple[str, OffloadKey]] = set()

    def lookup(self, keys, req_context):
        return [self._lookup_key(key, req_context.req_id) for key in keys]

    def _lookup_key(self, key: OffloadKey, req_id: str) -> LookupResult:
        if (req_id, key) not in self.asked and self.traffic.rng.random() < 0.3:
            self.asked.add((req_id, key))
            return LookupResult.RETRY
        if key in self.chunks:
            return LookupResult.HIT
        for item in self.jobs:
            if item.is_store and item.claimed and key in item.job.keys:
                return LookupResult.HIT_PENDING
        return LookupResult.MISS

    def submit_store(self, job_metadata):
        self._submit(job_metadata, is_store=True)

    def submit_load(self, job_metadata):
        self._submit(job_metadata, is_store=False)

    def _submit(self, job: TransferJob, is_store: bool) -> None:
        rng = self.traffic.rng
        due = self.traffic.now + rng.choice([0, 1, 1, 2, 5])
        item = TierJob(job, is_store, due, fails=rng.random() < 0.1)
        if rng.random() < 0.7:
            self._claim(item)
        self.jobs.append(item)

    def _claim(self, item: TierJob) -> None:
        item.claimed = item.job.materialize()
        if item.claimed and not item.is_store:
            # From now on the I/O may have written any part of the chunks.
            self.traffic.scramble(item.job.chunk_ids)

    def get_finished_jobs(self):
        now = self.traffic.now
        for writes in list(self.late_writes):
            self.traffic.scramble(writes.chunk_ids)
            if writes.due <= now:
                writes.released.set()
                self.late_writes.remove(writes)
        finished = [item for item in self.jobs if item.due <= now]
        self.jobs = [item for item in self.jobs if item.due > now]
        self.results += [self._finish(item) for item in finished]
        results, self.results = self.results, []
        return results

    def _finish(self, item: TierJob) -> JobResult:
        job, seen = item.job, self.traffic.seen
        if item.claimed is None:
            self._claim(item)
        if not item.claimed or not job.keys:
            return JobResult(job.job_id, success=True)
        if item.fails:
            seen["tier failures"] += 1
            return JobResult(
                job.job_id, success=False, deferred_release=self._late_release(item)
            )
        done = []
        for key, chunk_id in zip(job.keys, job.chunk_ids):
            if item.is_store:
                self.chunks[key] = self.traffic.read_chunk(key, int(chunk_id))
                self.chunks.move_to_end(key)
                done.append(key)
            elif key in self.chunks:
                self.traffic.write_chunk(int(chunk_id), self.chunks[key])
                done.append(key)
        seen["tier stores" if item.is_store else "tier loads"] += len(done)
        while len(self.chunks) > TIER_CHUNKS:
            self.chunks.popitem(last=False)
        if len(done) == len(job.keys):
            return JobResult(job.job_id, success=True)
        return JobResult(job.job_id, success=False, successful_keys=done)

    def _late_release(self, item: TierJob) -> threading.Event | None:
        rng = self.traffic.rng
        if item.is_store or rng.random() < 0.4:
            return None
        due = self.traffic.now + rng.choice([0, 1, 2, 4])
        writes = LateWrites(list(item.job.chunk_ids), due, threading.Event())
        self.late_writes.append(writes)
        return writes.released

    def has_pending_work(self):
        return bool(self.jobs or self.results or self.late_writes)

    def drain_jobs(self):
        self.results += [self._finish(item) for item in self.jobs]
        self.jobs.clear()
        for writes in self.late_writes:
            self.traffic.scramble(writes.chunk_ids)
            writes.released.set()
        self.late_writes.clear()


class TierTraffic(Traffic):
    def __init__(self, setup: Setup):
        self.now = 0
        self.first_copy: dict[OffloadKey, list[Slots]] = {}
        super().__init__(setup)
        assert isinstance(self.manager, TieringOffloadingManager)
        self.tiers = self.manager.secondary_tiers
        for tier in self.tiers:
            assert isinstance(tier, RandomTier)
            tier.traffic = self

    def make_configs(self):
        tier = {"type": "RandomTier", "module_path": __name__}
        config, caches = make_configs(
            self.setup,
            self.rng,
            spec_name="TieringOffloadingSpec",
            secondary_tiers=[tier] * self.rng.choice([1, 2]),
        )
        self.region = create_worker_offload_region(config, caches)
        return config, caches

    def close(self) -> None:
        self.scheduler.shutdown()
        self.region.cleanup()

    def _places(self, chunk_id: int) -> list[tuple[int, int]]:
        return [(chunk_id, i) for i in range(self.setup.blocks_per_chunk)]

    def scramble(self, chunk_ids) -> None:
        for chunk_id in chunk_ids:
            for place in self._places(int(chunk_id)):
                self.kv.cpu[place] = [None] * BLOCK_SIZE

    def write_chunk(self, chunk_id: int, blocks: list[Slots]) -> None:
        for place, slots in zip(self._places(chunk_id), blocks):
            self.kv.cpu[place] = list(slots)

    def read_chunk(self, key: OffloadKey, chunk_id: int) -> list[Slots]:
        nothing = [None] * BLOCK_SIZE
        blocks = [list(self.kv.cpu.get(p, nothing)) for p in self._places(chunk_id)]
        # A chunk can begin in front of the window, so it may hold only its last block.
        if not (self.setup.window and self.setup.blocks_per_chunk > 1):
            assert None not in sum(blocks, []), f"chunk {chunk_id} is read too early"
            first = self.first_copy.setdefault(key, blocks)
            assert blocks == first, f"chunk {chunk_id} holds the KV of another key"
        return blocks

    def step(self, now: int) -> None:
        self.now = now
        super().step(now)

    def is_idle(self) -> bool:
        if any(tier.has_pending_work() for tier in self.tiers):
            return False
        return super().is_idle()

    @property
    def cpu_tier(self):
        assert isinstance(self.manager, TieringOffloadingManager)
        return self.manager.primary_tier


@pytest.mark.cpu_test
@pytest.mark.parametrize("blocks_per_chunk", [1, 2])
@pytest.mark.parametrize("cpu_chunks", [16, 32])
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("window", [False, True], ids=["full", "window"])
@pytest.mark.parametrize("store_trigger", ["on_compute", "on_preemption"])
def test_requests_read_their_own_kv_through_storage_tiers(
    store_trigger, window, async_scheduling, policy, cpu_chunks, blocks_per_chunk
):
    traffic = TierTraffic(
        Setup(
            store_trigger,
            window,
            async_scheduling,
            policy,
            cpu_chunks,
            blocks_per_chunk,
        )
    )
    try:
        traffic.run()
        traffic.check_nothing_is_pinned()
    finally:
        traffic.close()
    expected = ["loads", "tier stores"]
    if store_trigger == "on_compute":
        expected += ["tier loads", "tier failures"]
    for event in expected:
        assert traffic.seen[event], traffic.seen
