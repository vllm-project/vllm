# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The lazy staging pipeline thread against a real TieringOffloadingManager.

The device copies are replaced by a worker that finishes each one at once, and
the secondary tier completes every fetch (or fails chosen keys) as soon as it
is submitted. Everything else is real: the thread, the manager and its lock,
the tier-poll thread, and the CUDA events the store copies wait for.
"""

import threading
import time
from typing import ClassVar

import pytest
import torch

from tests.v1.kv_offload.tiering.test_tiering_offloading import (
    _MOCK_OFFLOADING_SPEC,
    MetricsSecondaryTierManager,
    _mock_mmap_region,
    to_keys,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.lazy_pipeline import (
    LazyPipeline,
    LazyPipelineConfig,
    LockedWorker,
)
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    LookupResult,
    ReqContext,
    StoreTrigger,
    TransferResult,
)
from vllm.v1.kv_offload.tiering.base import JobResult, ParentContext
from vllm.v1.kv_offload.tiering.lazy import LazyLoadSpec
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="the store copies wait on CUDA events"
)

PRIMARY_CHUNKS = 4
NUM_KEYS = 6
PAGE = 128


class _InstantCopyWorker:
    """Stands in for the device copy: every submitted copy finishes at once."""

    def __init__(self) -> None:
        self.stores: list[int] = []
        self.loads: list[list[int]] = []
        self._finished: list[TransferResult] = []

    def submit_store(self, job_id, device_ptrs, dst_spec) -> bool:
        self.stores.append(len(dst_spec.chunk_ids))
        self._finished.append(TransferResult(job_id=job_id, success=True))
        return True

    def submit_load(self, job_id, src_spec, device_ptrs, expedited=False) -> bool:
        self.loads.append(list(src_spec.chunk_ids))
        self._finished.append(TransferResult(job_id=job_id, success=True))
        return True

    def get_finished(self) -> list[TransferResult]:
        out, self._finished = self._finished, []
        return out


class _FetchingTier(MetricsSecondaryTierManager):
    """Holds every key, and finishes a store or a fetch as soon as it is submitted."""

    tolerates_off_thread_polling: ClassVar[bool] = True
    fail_keys: set = set()

    def lookup(self, key, req_context):
        return LookupResult.HIT

    def submit_store(self, job_metadata) -> None:
        self.finished_jobs.append(JobResult(job_metadata.job_id, success=True))

    def submit_load(self, job_metadata) -> None:
        assert job_metadata.materialize()
        ok = not (set(job_metadata.keys) & self.fail_keys)
        self.finished_jobs.append(JobResult(job_metadata.job_id, success=ok))


def _ctx(req_id: str) -> ReqContext:
    ctx = ReqContext(req_id)
    for i, key in enumerate(to_keys(range(NUM_KEYS))):
        ctx._offload_key_positions[key] = (i + 1) * 64
    return ctx


def _kv_caches() -> CanonicalKVCaches:
    tensor = torch.zeros(NUM_KEYS, PAGE, dtype=torch.int8, device="cuda")
    return CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=tensor, page_size_bytes=PAGE)],
        group_data_refs=[[CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=PAGE)]],
    )


@pytest.fixture
def staging():
    lock = threading.Lock()
    primary = CPUPrimaryTierOffloadingManager(
        PRIMARY_CHUNKS, _mock_mmap_region(PRIMARY_CHUNKS)
    )
    tier = _FetchingTier(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        parent_ctx=ParentContext(lock, primary.get_kv_memoryview()),
        tier_type="test",
    )
    manager = TieringOffloadingManager(
        lock, primary, [tier], lazy_store=True, lazy_load=True
    )
    worker = _InstantCopyWorker()
    pipeline = LazyPipeline(
        LockedWorker(worker),
        _kv_caches(),
        manager.lazy,
        LazyPipelineConfig(
            lazy_load_max_slots=2, lazy_load_copy_batch=2, lazy_load_retries=1
        ),
    )
    try:
        yield manager, tier, worker, pipeline
    finally:
        pipeline.shutdown()
        manager.shutdown()


def _result(pipeline: LazyPipeline, job_id: int, timeout: float = 10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        for r in pipeline.drain():
            if r.job_id == job_id:
                return r
        time.sleep(0.002)
    raise TimeoutError(f"job {job_id} did not finish")


def _gpu_blocks(n: int) -> GPULoadStoreSpec:
    return GPULoadStoreSpec(list(range(n)), group_sizes=(n,), block_indices=(0,))


def test_store_of_more_chunks_than_the_primary_tier_recycles_it(staging):
    manager, _, worker, pipeline = staging
    ctx = _ctx("r")
    manager.on_new_request(ctx)
    keys = to_keys(range(NUM_KEYS))
    out = manager.prepare_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert out is not None and out.keys_to_store == keys

    pipeline.add_store(1, _gpu_blocks(NUM_KEYS), out.store_spec)
    assert _result(pipeline, 1).success
    # The primary tier holds four chunks: the job went out in pieces.
    assert len(worker.stores) >= 2 and sum(worker.stores) == NUM_KEYS

    with manager.lock:
        manager.complete_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
        # The newest chunks are resident, and nothing is still held.
        assert manager.lookup(keys[-1], ctx) is LookupResult.HIT
        assert not manager.lazy._inflight and not manager.lazy._parents


def test_load_fetches_in_waves_through_few_slots(staging):
    manager, _, worker, pipeline = staging
    ctx = _ctx("r")
    manager.on_new_request(ctx)
    keys = to_keys(range(NUM_KEYS))  # more than the primary tier holds
    with manager.lock:
        assert manager.commit_hits(keys, ctx) is not None
        spec = manager.prepare_load(keys, ctx)
    assert isinstance(spec, LazyLoadSpec)

    pipeline.add_load(2, spec, _gpu_blocks(NUM_KEYS))
    assert _result(pipeline, 2).success
    assert not pipeline.take_load_errors()
    assert all(len(batch) <= 2 for batch in worker.loads)
    assert sum(len(batch) for batch in worker.loads) == NUM_KEYS
    with manager.lock:
        manager.complete_load(keys, ctx)
        assert not manager.lazy._want and not manager.lazy._ready


def test_load_reports_a_block_it_cannot_fetch_and_still_finishes(staging):
    manager, tier, _, pipeline = staging
    ctx = _ctx("r")
    manager.on_new_request(ctx)
    keys = to_keys(range(NUM_KEYS))
    tier.fail_keys = {keys[3]}
    with manager.lock:
        assert manager.commit_hits(keys, ctx) is not None
        spec = manager.prepare_load(keys, ctx)

    pipeline.add_load(3, spec, _gpu_blocks(NUM_KEYS))
    assert _result(pipeline, 3).success
    # The core keeps blocks 0..2 and recomputes from block 3 on.
    assert pipeline.take_load_errors() == {3}
    with manager.lock:
        manager.complete_load(keys, ctx)
