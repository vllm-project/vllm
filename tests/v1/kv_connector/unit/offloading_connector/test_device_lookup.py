# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serving a peer from the GPU prefix cache: lookup and claim."""

import threading
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_kv_cache_config,
    _make_vllm_config,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockLoadStoreSpec,
    MockOffloadingSpec,
    make_kv_cache_group,
    mamba_layer,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import as_single_stage
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LookupResult,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.outputs import KVConnectorOutput

_BLOCK_HASH = BlockHash(b"h" * 32)


def _make_scheduler(
    *,
    blocks_per_chunk: int = 1,
    access_mode: str | None = None,
    kv_cache_config: KVCacheConfig | None = None,
) -> OffloadingConnectorScheduler:
    extra_config: dict[str, object] = {}
    if blocks_per_chunk != 1:
        extra_config["blocks_per_chunk"] = blocks_per_chunk
    if access_mode is not None:
        extra_config["access_mode"] = access_mode
    vllm_config = _make_vllm_config(extra_config=extra_config)
    if kv_cache_config is None:
        kv_cache_config = _make_kv_cache_config()
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    return OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)


def _manager(scheduler: OffloadingConnectorScheduler) -> MagicMock:
    return cast(MagicMock, scheduler.manager)


def _pool(scheduler: OffloadingConnectorScheduler) -> BlockPool:
    pool = scheduler._gpu_block_pool
    assert pool is not None
    return pool


def _bind_pool(
    scheduler: OffloadingConnectorScheduler, *, computed_now: bool = False
) -> int:
    """Bind a pool caching `_BLOCK_HASH`'s block; return the block id."""
    pool = BlockPool(16, enable_caching=True, hash_block_size=16)
    block = pool.blocks[1]
    pool.cached_block_hash_to_block.insert(
        make_block_hash_with_group_id(_BLOCK_HASH, 0), block
    )
    if computed_now:
        # No public setter; the pool marks blocks cached this step internally.
        pool._unmaterialized_block_ids.add(block.block_id)
    scheduler.bind_gpu_block_pool(pool)
    return block.block_id


def _step(
    scheduler: OffloadingConnectorScheduler,
    *,
    zeroed_block_ids: list[int] | None = None,
) -> OffloadingConnectorMetadata:
    output = SchedulerOutput.make_empty()
    output.new_block_ids_to_zero = zeroed_block_ids
    meta = scheduler.build_connector_meta(output)
    assert isinstance(meta, OffloadingConnectorMetadata)
    return meta


def _accept_key(scheduler: OffloadingConnectorScheduler, key: OffloadKey) -> None:
    _manager(scheduler).prepare_store.return_value = PrepareStoreOutput(
        keys_to_store=[key],
        store_spec=MockLoadStoreSpec([key]),
        evicted_keys=[],
    )


def test_lookup_hit_and_miss():
    scheduler = _make_scheduler()
    key = make_offload_key(_BLOCK_HASH, 0)
    other = make_offload_key(BlockHash(b"m" * 32), 0)
    ctx = ReqContext(req_id="peer")

    # An unbound scheduler has no device source.
    assert scheduler.lookup([key, other], ctx) == [LookupResult.MISS] * 2

    _bind_pool(scheduler)
    # One result per key, in order.
    assert scheduler.lookup([key, other], ctx) == [LookupResult.HIT, LookupResult.MISS]


def test_lookup_hits_a_block_computed_this_step():
    """The copy goes out after that block's forward, so it is a HIT now."""
    scheduler = _make_scheduler()
    _bind_pool(scheduler, computed_now=True)
    key = make_offload_key(_BLOCK_HASH, 0)
    assert scheduler.lookup([key], ReqContext(req_id="peer")) == [LookupResult.HIT]


@pytest.mark.parametrize("access_mode", ["read", "write"])
def test_a_one_way_connector_serves_no_device_key(access_mode: str):
    """Serving a peer needs both a device read and a local store."""
    scheduler = _make_scheduler(access_mode=access_mode)
    _bind_pool(scheduler)
    key = make_offload_key(_BLOCK_HASH, 0)
    assert scheduler.lookup([key], ReqContext(req_id="peer")) == [LookupResult.MISS]


def test_lookup_reads_while_blocks_are_evicted():
    """The read is advisory and safe from another thread mid-eviction.

    Racy by construction: it proves no exception and a well-shaped answer,
    not that every interleaving was explored.
    """
    scheduler = _make_scheduler()
    pool = BlockPool(16, enable_caching=True, hash_block_size=16)
    hashes = [BlockHash(bytes([i]) * 32) for i in range(8)]
    for idx, block_hash in enumerate(hashes):
        pool.cached_block_hash_to_block.insert(
            make_block_hash_with_group_id(block_hash, 0), pool.blocks[idx + 1]
        )
    # Cache the first hash with a second block as well: the map's
    # duplicated-entry path is a different read path under eviction.
    pool.cached_block_hash_to_block.insert(
        make_block_hash_with_group_id(hashes[0], 0), pool.blocks[9]
    )
    scheduler.bind_gpu_block_pool(pool)
    keys = [make_offload_key(block_hash, 0) for block_hash in hashes]
    ctx = ReqContext(req_id="peer")
    stop = threading.Event()
    read_once = threading.Event()
    # A thread's own exceptions do not fail the test, so collect them.
    errors: list[BaseException] = []

    def read() -> None:
        try:
            while not stop.is_set():
                results = scheduler.lookup(keys, ctx)
                if len(results) != len(keys):
                    raise AssertionError(f"{len(results)} results for {len(keys)} keys")
                if not set(results) <= {LookupResult.HIT, LookupResult.MISS}:
                    raise AssertionError(f"unexpected results: {results}")
                read_once.set()
        except BaseException as exc:  # noqa: BLE001 - reported after join
            errors.append(exc)

    reader = threading.Thread(target=read)
    reader.start()
    try:
        assert read_once.wait(5), "the reader never completed a lookup"
        for idx, block_hash in enumerate(hashes):
            pool.cached_block_hash_to_block.pop(
                make_block_hash_with_group_id(block_hash, 0), idx + 1
            )
        pool.cached_block_hash_to_block.pop(
            make_block_hash_with_group_id(hashes[0], 0), 9
        )
    finally:
        stop.set()
        reader.join(timeout=10)
    assert not reader.is_alive(), "the reader did not stop"

    assert not errors, errors
    assert scheduler.lookup(keys, ctx) == [LookupResult.MISS] * len(keys)


def test_unsupported_layout_holds_nothing():
    """A chunk larger than one GPU block cannot be named by a key."""
    scheduler = _make_scheduler(blocks_per_chunk=4)
    _bind_pool(scheduler)
    key = make_offload_key(_BLOCK_HASH, 0)
    ctx = ReqContext(req_id="peer")

    assert scheduler.lookup([key], ctx) == [LookupResult.MISS]
    with pytest.raises(ValueError, match="does not cache"):
        scheduler.claim_hits([key], ctx)


def _make_two_group_config(second_group: str) -> KVCacheConfig:
    spec = dict(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
    if second_group == "sliding_window":
        other = make_kv_cache_group(
            ["swa_layer"], sliding_window_layer(sliding_window=64, **spec)
        )
    else:
        other = make_kv_cache_group(
            ["mamba_layer"],
            mamba_layer(
                block_size=16,
                shapes=((1, 1),),
                dtypes=(torch.float32,),
                enable_prefix_caching=True,
            ),
        )
    return as_single_stage(
        KVCacheConfig(
            num_blocks=16,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(["full_layer"], AttentionSpec(**spec)),
                other,
            ],
        )
    )


@pytest.mark.parametrize("second_group", ["sliding_window", "recurrent"])
def test_a_windowed_or_recurrent_group_is_not_served(second_group: str):
    """Only whole prefix-cache blocks of a full-attention group are served."""
    scheduler = _make_scheduler(kv_cache_config=_make_two_group_config(second_group))
    pool = BlockPool(16, enable_caching=True, hash_block_size=16)
    for block_id, group_idx in ((1, 0), (2, 1)):
        pool.cached_block_hash_to_block.insert(
            make_block_hash_with_group_id(_BLOCK_HASH, group_idx), pool.blocks[block_id]
        )
    scheduler.bind_gpu_block_pool(pool)
    ctx = ReqContext(req_id="peer")

    assert scheduler.lookup(
        [make_offload_key(_BLOCK_HASH, 0), make_offload_key(_BLOCK_HASH, 1)], ctx
    ) == [LookupResult.HIT, LookupResult.MISS]


def test_claim_rejects_a_key_the_device_does_not_cache():
    scheduler = _make_scheduler()
    _bind_pool(scheduler)
    missing = make_offload_key(BlockHash(b"m" * 32), 0)

    with pytest.raises(ValueError, match="does not cache"):
        scheduler.claim_hits([missing], ReqContext(req_id="peer"))


def test_a_claim_is_dropped_when_its_block_is_evicted():
    """A block evicted after the claim never stores another key's bytes."""
    scheduler = _make_scheduler()
    key = make_offload_key(_BLOCK_HASH, 0)
    _bind_pool(scheduler)
    _accept_key(scheduler, key)
    scheduler.claim_hits([key], ReqContext(req_id="peer"))

    _pool(scheduler).cached_block_hash_to_block.pop(
        make_block_hash_with_group_id(_BLOCK_HASH, 0), 1
    )

    assert not _step(scheduler).store_jobs
    _manager(scheduler).prepare_store.assert_not_called()
    assert not scheduler.has_pending_push_work()


def test_claim_waits_for_the_forward_that_writes_its_block():
    """A block cached this step is copied only after the step's forward."""
    scheduler = _make_scheduler()
    key = make_offload_key(_BLOCK_HASH, 0)
    block_id = _bind_pool(scheduler, computed_now=True)
    _accept_key(scheduler, key)
    scheduler.claim_hits([key], ReqContext(req_id="peer"))

    # Its bytes belong to a forward that has not run: no job this step.
    assert not _step(scheduler).store_jobs
    assert scheduler.has_pending_push_work()

    _pool(scheduler).new_step_starts()
    (_, job) = next(iter(_step(scheduler).store_jobs.items()))
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [block_id]


def test_claim_stores_the_device_copy():
    scheduler = _make_scheduler()
    manager = _manager(scheduler)
    key = make_offload_key(_BLOCK_HASH, 0)
    block_id = _bind_pool(scheduler)
    ctx = ReqContext(req_id="peer")
    _accept_key(scheduler, key)

    scheduler.claim_hits([key], ctx)
    assert scheduler.has_pending_push_work()

    meta = _step(scheduler)
    manager.prepare_store.assert_called_once_with(
        [key], ctx, trigger=StoreTrigger.ON_DEMAND
    )
    (job_id, job) = next(iter(meta.store_jobs.items()))
    assert job.req_id == "device:peer"
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [block_id]
    assert job.src_spec.group_sizes == [1]
    assert job.src_spec.block_indices == [0]
    assert not meta.jobs_to_flush
    assert not scheduler.has_pending_push_work()

    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 1}
            )
        )
    )
    manager.complete_store.assert_called_once_with(
        (key,), ctx, trigger=StoreTrigger.ON_DEMAND, success=True
    )


def test_a_reused_source_block_flushes_the_copy():
    """A source block reused by a later step flushes the copy first."""
    scheduler = _make_scheduler()
    key = make_offload_key(_BLOCK_HASH, 0)
    block_id = _bind_pool(scheduler)
    _accept_key(scheduler, key)
    scheduler.claim_hits([key], ReqContext(req_id="peer"))

    first = _step(scheduler)
    (job_id,) = first.store_jobs
    assert not first.jobs_to_flush

    # The copy is in flight and its block is reallocated this step.
    second = _step(scheduler, zeroed_block_ids=[block_id])
    assert job_id in (second.jobs_to_flush or ())


def test_reset_drops_staged_claims():
    scheduler = _make_scheduler()
    key = make_offload_key(_BLOCK_HASH, 0)
    _bind_pool(scheduler)
    scheduler.claim_hits([key], ReqContext(req_id="peer"))
    assert scheduler.has_pending_push_work()

    scheduler.reset_cache()

    assert not scheduler.has_pending_push_work()
