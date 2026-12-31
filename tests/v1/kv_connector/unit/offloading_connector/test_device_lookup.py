# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serving a peer from the GPU prefix cache: lookup and store requests."""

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
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    _ConnectorMetricName,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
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
from vllm.v1.request import Request

_BLOCK_HASH = BlockHash(b"h" * 32)


class _FakeCache:
    """The connector's cached-block lookups over a dict."""

    def __init__(self) -> None:
        self.block_ids: dict[tuple[BlockHash, int], int] = {}
        # A block's own hash; reaching it through another hash is an alias.
        self.primary_hashes: dict[int, BlockHash] = {}
        self.positions: dict[int, int] = {}

    def cached_block_ids(
        self, block_hash: BlockHash, group_ids: list[int]
    ) -> list[int] | None:
        ids: list[int] = []
        for group_id in group_ids:
            block_id = self.block_ids.get((block_hash, group_id))
            if block_id is None:
                return None
            ids.append(block_id)
        return ids

    def cached_block_position(
        self, block_hash: BlockHash, group_id: int, block_id: int
    ) -> int | None:
        if self.block_ids.get((block_hash, group_id)) != block_id:
            return None
        if self.primary_hashes.get(block_id, block_hash) != block_hash:
            return None
        return self.positions.get(block_id)

    def bind(self, scheduler: OffloadingConnectorScheduler) -> None:
        scheduler.bind_cached_block_ids(self.cached_block_ids)
        scheduler.bind_cached_block_position(self.cached_block_position)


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


def _bind_cache(
    scheduler: OffloadingConnectorScheduler,
    *,
    block_id: int = 1,
    position: int = 16,
) -> _FakeCache:
    cache = _FakeCache()
    cache.block_ids[(_BLOCK_HASH, 0)] = block_id
    cache.positions[block_id] = position
    cache.bind(scheduler)
    return cache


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


def _accept_keys(
    scheduler: OffloadingConnectorScheduler, keys: list[OffloadKey]
) -> None:
    _manager(scheduler).prepare_store.return_value = PrepareStoreOutput(
        keys_to_store=keys,
        store_spec=MockLoadStoreSpec(keys),
        evicted_keys=[],
    )


def _accept_key(scheduler: OffloadingConnectorScheduler, key: OffloadKey) -> None:
    _accept_keys(scheduler, [key])


def test_lookup_hit_and_miss():
    scheduler = _make_scheduler()
    key = make_offload_key(_BLOCK_HASH, 0)
    other = make_offload_key(BlockHash(b"m" * 32), 0)
    ctx = ReqContext(req_id="peer")

    # An unbound scheduler has no device source.
    assert scheduler.lookup([key, other], ctx) == [LookupResult.MISS] * 2

    _bind_cache(scheduler)
    # One result per key, in order.
    assert scheduler.lookup([key, other], ctx) == [LookupResult.HIT, LookupResult.MISS]


@pytest.mark.parametrize("access_mode", ["read", "write"])
def test_a_one_way_connector_serves_no_device_key(access_mode: str):
    """Serving a peer needs both a device read and a local store."""
    scheduler = _make_scheduler(access_mode=access_mode)
    _bind_cache(scheduler)
    key = make_offload_key(_BLOCK_HASH, 0)
    assert scheduler.lookup([key], ReqContext(req_id="peer")) == [LookupResult.MISS]


def test_unsupported_layout_holds_nothing():
    """A chunk larger than one GPU block cannot be named by a key."""
    scheduler = _make_scheduler(blocks_per_chunk=4)
    _bind_cache(scheduler)
    key = make_offload_key(_BLOCK_HASH, 0)
    ctx = ReqContext(req_id="peer")

    assert scheduler.lookup([key], ctx) == [LookupResult.MISS]
    scheduler.request_store([key], ctx)
    assert not _step(scheduler).store_jobs
    _manager(scheduler).prepare_store.assert_not_called()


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
    cache = _FakeCache()
    for block_id, group_idx in ((1, 0), (2, 1)):
        cache.block_ids[(_BLOCK_HASH, group_idx)] = block_id
        cache.positions[block_id] = 16
    cache.bind(scheduler)
    ctx = ReqContext(req_id="peer")

    assert scheduler.lookup(
        [make_offload_key(_BLOCK_HASH, 0), make_offload_key(_BLOCK_HASH, 1)], ctx
    ) == [LookupResult.HIT, LookupResult.MISS]


def test_a_key_the_device_does_not_hold_is_dropped():
    """One missing key is skipped; another key of the same request stores."""
    scheduler = _make_scheduler()
    manager = _manager(scheduler)
    key = make_offload_key(_BLOCK_HASH, 0)
    missing = make_offload_key(BlockHash(b"m" * 32), 0)
    _bind_cache(scheduler)
    _accept_key(scheduler, key)
    ctx = ReqContext(req_id="peer")

    scheduler.request_store([missing, key], ctx)
    meta = _step(scheduler)

    manager.prepare_store.assert_called_once_with(
        [key], [16], ctx, trigger=StoreTrigger.ON_DEMAND
    )
    (_, job) = next(iter(meta.store_jobs.items()))
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [1]


def test_a_key_reached_through_an_alias_hash_is_dropped():
    """A block's own hash must be the key's: an alias yields no position.

    The check lives in the connector's cached_block_position closure, which
    the scheduler-level fake mirrors: the block is cached under the key's hash
    lookup but records another hash as its own.
    """
    scheduler = _make_scheduler()
    manager = _manager(scheduler)
    key = make_offload_key(_BLOCK_HASH, 0)
    cache = _bind_cache(scheduler)
    cache.primary_hashes[1] = BlockHash(b"a" * 32)

    scheduler.request_store([key], ReqContext(req_id="peer"))

    assert not _step(scheduler).store_jobs
    manager.prepare_store.assert_not_called()
    assert not scheduler.has_pending_push_work()


_BLOCK_TOKENS = 16


def _make_cache_request(request_id: str, token_ids: list[int]) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=token_ids,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(_BLOCK_TOKENS, sha256),
    )


def _make_real_device_scheduler() -> tuple[
    OffloadingConnectorScheduler, KVCacheManager, Request
]:
    """A scheduler bound to a real KVCacheManager that cached one block this step."""
    init_none_hash(sha256)
    kv_cache_config = _make_kv_cache_config()
    vllm_config = _make_vllm_config(
        extra_config={
            "spec_name": "MockOffloadingSpec",
            "spec_module_path": MockOffloadingSpec.__module__,
        }
    )
    cache = KVCacheManager(
        kv_cache_config,
        max_model_len=4096,
        scheduler_block_size=_BLOCK_TOKENS,
        hash_block_size=_BLOCK_TOKENS,
        enable_caching=True,
    )
    connector = OffloadingConnector(
        vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
    )
    connector.bind_kv_cache_manager(cache)
    request = _make_cache_request("primary", list(range(_BLOCK_TOKENS)))
    assert cache.allocate_slots(request, _BLOCK_TOKENS) is not None
    scheduler = connector.connector_scheduler
    assert scheduler is not None
    return scheduler, cache, request


def test_an_unmaterialized_block_is_a_miss_until_the_next_step():
    """A block cached this step holds no KV data before the forward pass."""
    scheduler, cache, request = _make_real_device_scheduler()
    key = make_offload_key(request.block_hashes[0], 0)
    ctx = ReqContext(req_id="peer")
    assert cache.get_cached_block_id(request.block_hashes[0], 0) is not None

    assert scheduler.lookup([key], ctx) == [LookupResult.MISS]
    cache.new_step_starts()
    assert scheduler.lookup([key], ctx) == [LookupResult.HIT]


def test_real_cached_block_position_yields_its_token_count():
    """The connector's real position lookup serves a block's primary hash."""
    scheduler, cache, request = _make_real_device_scheduler()
    cache.new_step_starts()
    key = make_offload_key(request.block_hashes[0], 0)
    block_id = cache.get_cached_block_id(request.block_hashes[0], 0)
    assert block_id is not None
    _accept_key(scheduler, key)
    ctx = ReqContext(req_id="peer")

    scheduler.request_store([key], ctx)
    meta = _step(scheduler)

    _manager(scheduler).prepare_store.assert_called_once_with(
        [key], [16], ctx, trigger=StoreTrigger.ON_DEMAND
    )
    (_, job) = next(iter(meta.store_jobs.items()))
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [block_id]


def test_real_cached_block_position_rejects_an_alias_hash():
    """A block reached through a secondary hash yields no position."""
    scheduler, cache, primary = _make_real_device_scheduler()
    cache.new_step_starts()
    alias_request = _make_cache_request(
        "alias", list(range(_BLOCK_TOKENS, 2 * _BLOCK_TOKENS))
    )
    alias_hash = alias_request.block_hashes[0]
    assert alias_hash != primary.block_hashes[0]
    block = cache.get_blocks(primary.request_id).blocks[0][0]
    assert cache.block_pool.cache_partial_block(
        request=alias_request,
        block=block,
        num_tokens=_BLOCK_TOKENS,
        kv_cache_group_id=0,
        block_size=_BLOCK_TOKENS,
    ) == make_block_hash_with_group_id(alias_hash, 0)
    assert cache.get_cached_block_id(alias_hash, 0) == block.block_id
    key = make_offload_key(alias_hash, 0)

    scheduler.request_store([key], ReqContext(req_id="peer"))

    assert not _step(scheduler).store_jobs
    _manager(scheduler).prepare_store.assert_not_called()
    assert not scheduler.has_pending_push_work()


def test_a_declined_device_store_counts_an_allocation_failure():
    scheduler = _make_scheduler()
    manager = _manager(scheduler)
    key = make_offload_key(_BLOCK_HASH, 0)
    _bind_cache(scheduler)
    manager.prepare_store.return_value = None

    scheduler.request_store([key], ReqContext(req_id="peer"))
    assert not _step(scheduler).store_jobs

    stats = scheduler.get_stats()
    assert stats.reduce()[_ConnectorMetricName.ALLOCATION_FAILURE] == 1


def test_a_partly_declined_device_store_counts_an_allocation_failure():
    scheduler = _make_scheduler()
    manager = _manager(scheduler)
    hashes = [BlockHash(bytes([i]) * 32) for i in range(2)]
    keys = [make_offload_key(block_hash, 0) for block_hash in hashes]
    cache = _FakeCache()
    for idx, block_hash in enumerate(hashes):
        cache.block_ids[(block_hash, 0)] = idx + 1
        cache.positions[idx + 1] = (idx + 1) * 16
    cache.bind(scheduler)
    manager.prepare_store.return_value = PrepareStoreOutput(
        keys_to_store=[keys[0]],
        store_spec=MockLoadStoreSpec([keys[0]]),
        evicted_keys=[],
        keys_to_retry=[keys[1]],
    )

    scheduler.request_store(keys, ReqContext(req_id="peer"))
    assert len(_step(scheduler).store_jobs) == 1

    stats = scheduler.get_stats()
    assert stats.reduce()[_ConnectorMetricName.ALLOCATION_FAILURE] == 1


def test_a_store_request_is_dropped_when_its_block_is_gone_at_submit():
    """A block evicted after the request never stores another key's bytes."""
    scheduler = _make_scheduler()
    key = make_offload_key(_BLOCK_HASH, 0)
    cache = _bind_cache(scheduler)
    _accept_key(scheduler, key)
    scheduler.request_store([key], ReqContext(req_id="peer"))

    cache.block_ids.pop((_BLOCK_HASH, 0))

    assert not _step(scheduler).store_jobs
    _manager(scheduler).prepare_store.assert_not_called()
    assert not scheduler.has_pending_push_work()


def test_a_store_request_drops_a_key_whose_position_the_device_cannot_tell():
    """A key without a recorded position is dropped; its request's others store."""
    scheduler = _make_scheduler()
    manager = _manager(scheduler)
    hashes = [BlockHash(bytes([i]) * 32) for i in range(2)]
    keys = [make_offload_key(block_hash, 0) for block_hash in hashes]
    cache = _FakeCache()
    for idx, block_hash in enumerate(hashes):
        cache.block_ids[(block_hash, 0)] = idx + 1
        cache.positions[idx + 1] = (idx + 1) * 16
    cache.bind(scheduler)
    _accept_keys(scheduler, [keys[1]])
    ctx = ReqContext(req_id="peer")
    cache.positions.pop(1)

    scheduler.request_store(keys, ctx)
    meta = _step(scheduler)
    manager.prepare_store.assert_called_once_with(
        [keys[1]], [32], ctx, trigger=StoreTrigger.ON_DEMAND
    )
    (_, job) = next(iter(meta.store_jobs.items()))
    assert job.req_id == "peer"
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [2]


def test_lookup_never_reads_block_positions():
    """Lookup answers from the cached-block ids alone."""
    scheduler = _make_scheduler()
    key = make_offload_key(_BLOCK_HASH, 0)
    cache = _FakeCache()
    cache.block_ids[(_BLOCK_HASH, 0)] = 1
    scheduler.bind_cached_block_ids(cache.cached_block_ids)

    def cached_block_position(
        block_hash: BlockHash, group_id: int, block_id: int
    ) -> int | None:
        raise AssertionError("lookup must not read block positions")

    scheduler.bind_cached_block_position(cached_block_position)
    assert scheduler.lookup([key], ReqContext(req_id="peer")) == [LookupResult.HIT]


def test_a_store_request_uses_the_block_holding_the_key_at_submit():
    """A key re-cached elsewhere between request and submit uses the new block."""
    scheduler = _make_scheduler()
    key = make_offload_key(_BLOCK_HASH, 0)
    cache = _bind_cache(scheduler)
    _accept_key(scheduler, key)
    scheduler.request_store([key], ReqContext(req_id="peer"))

    cache.block_ids[(_BLOCK_HASH, 0)] = 7
    cache.positions[7] = 16

    (_, job) = next(iter(_step(scheduler).store_jobs.items()))
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [7]


def test_a_store_request_stores_the_device_copy():
    scheduler = _make_scheduler()
    manager = _manager(scheduler)
    key = make_offload_key(_BLOCK_HASH, 0)
    cache = _bind_cache(scheduler)
    ctx = ReqContext(req_id="peer")
    _accept_key(scheduler, key)

    # Pending work is assumed until the manager's first step reports none.
    _step(scheduler)
    assert not scheduler.has_pending_push_work()
    scheduler.request_store([key], ctx)
    assert scheduler.has_pending_push_work()

    meta = _step(scheduler)
    manager.prepare_store.assert_called_once_with(
        [key], [16], ctx, trigger=StoreTrigger.ON_DEMAND
    )
    (job_id, job) = next(iter(meta.store_jobs.items()))
    assert job.req_id == "peer"
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [cache.block_ids[(_BLOCK_HASH, 0)]]
    assert job.src_spec.group_sizes == [1]
    assert job.src_spec.block_indices == [0]
    assert not meta.jobs_to_flush
    assert scheduler.has_pending_push_work()

    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 1}
            )
        )
    )
    manager.complete_store.assert_called_once_with(
        (key,), (16,), ctx, trigger=StoreTrigger.ON_DEMAND, success=True
    )
    assert not scheduler.has_pending_push_work()


def test_a_store_request_passes_each_keys_position_to_prepare_store_and_job():
    scheduler = _make_scheduler()
    manager = _manager(scheduler)
    hashes = [BlockHash(bytes([i]) * 32) for i in range(2)]
    keys = [make_offload_key(block_hash, 0) for block_hash in hashes]
    cache = _FakeCache()
    for idx, block_hash in enumerate(hashes):
        cache.block_ids[(block_hash, 0)] = idx + 1
        cache.positions[idx + 1] = (idx + 1) * 32
    cache.bind(scheduler)
    _accept_keys(scheduler, keys)
    ctx = ReqContext(req_id="peer")

    scheduler.request_store(keys, ctx)
    meta = _step(scheduler)
    manager.prepare_store.assert_called_once_with(
        keys, [32, 64], ctx, trigger=StoreTrigger.ON_DEMAND
    )
    (job_id,) = meta.store_jobs
    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 1}
            )
        )
    )
    manager.complete_store.assert_called_once_with(
        tuple(keys), (32, 64), ctx, trigger=StoreTrigger.ON_DEMAND, success=True
    )


def test_a_reused_source_block_flushes_the_copy():
    """A source block reused by a later step flushes the copy first."""
    scheduler = _make_scheduler()
    key = make_offload_key(_BLOCK_HASH, 0)
    block_id = _bind_cache(scheduler).block_ids[(_BLOCK_HASH, 0)]
    _accept_key(scheduler, key)
    scheduler.request_store([key], ReqContext(req_id="peer"))

    first = _step(scheduler)
    (job_id,) = first.store_jobs
    assert not first.jobs_to_flush

    # The copy is in flight and its block is reallocated this step.
    second = _step(scheduler, zeroed_block_ids=[block_id])
    assert job_id in (second.jobs_to_flush or ())


def test_reset_drops_staged_store_requests():
    scheduler = _make_scheduler()
    key = make_offload_key(_BLOCK_HASH, 0)
    _bind_cache(scheduler)
    scheduler.request_store([key], ReqContext(req_id="peer"))
    assert scheduler.has_pending_push_work()

    scheduler.reset_cache()

    assert not scheduler.has_pending_push_work()
