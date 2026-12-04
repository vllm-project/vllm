# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SimpleCPUOffloadScheduler."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from unittest.mock import Mock

import pytest
import torch

from tests.v1.kv_connector.unit.utils import create_scheduler, set_mtp_config
from tests.v1.spec_decode.utils import attach_speculator_config
from vllm import SamplingParams
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.config.cache import MambaCacheMode
from vllm.config.kv_events import KVEventsConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_lookup import CacheHitBlock, JointCacheHit, JointCacheLookup
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.output import (
    CachedRequestData,
    KVConnectorBlockState,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    register_all_kvcache_specs,
)
from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
    SimpleCPUOffloadWorkerMetadata,
)
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
    MultiModuleMTPSpeculatorConfig,
)

pytestmark = pytest.mark.skip_global_cleanup


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BLOCK_SIZE = 16
HEAD_SIZE = 16
NUM_KV_HEADS = 1
DTYPE = torch.float16
# bytes per block per tensor:
# block_size * num_kv_heads * head_size * 2 (K+V) * element_size
_BYTES_PER_BLOCK = BLOCK_SIZE * NUM_KV_HEADS * HEAD_SIZE * 2 * DTYPE.itemsize

# Ensure none_hash is initialized once
init_none_hash(sha256)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_kv_cache_config(
    num_blocks: int,
    num_groups: int = 1,
) -> KVCacheConfig:
    """Build a KVCacheConfig with non-empty kv_cache_tensors."""
    groups = []
    tensors = []
    register_all_kvcache_specs(
        vllm_config=None
    )  # Ensure specs are registered for tests
    total_size = _BYTES_PER_BLOCK * num_blocks * num_groups
    byte_offset = 0
    for g in range(num_groups):
        layer_names = [f"layer_{g}"]
        spec = (
            FullAttentionSpec(
                block_size=BLOCK_SIZE,
                num_kv_heads=NUM_KV_HEADS,
                head_size=HEAD_SIZE,
                dtype=DTYPE,
            )
            if g == 0
            else SlidingWindowSpec(
                block_size=BLOCK_SIZE,
                num_kv_heads=NUM_KV_HEADS,
                head_size=HEAD_SIZE,
                dtype=DTYPE,
                sliding_window=BLOCK_SIZE * 4,
            )
        )
        groups.append(
            KVCacheGroupSpec(
                layer_names,
                spec,
            )
        )
        tensors.append(
            KVCacheTensor(
                size=total_size,
                layers=layer_names,
                layer_stride=_BYTES_PER_BLOCK * num_blocks,
                block_stride=_BYTES_PER_BLOCK,
                offset=byte_offset,
            )
        )
        byte_offset += _BYTES_PER_BLOCK * num_blocks
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
    )


def _make_scratch_kv_cache_config(
    num_blocks: int, scratch_block_size: int = 4
) -> KVCacheConfig:
    """FullAttention group plus a non-prefix-cacheable scratch group.

    Mirrors GLM-5.3-Flash, whose kpool-tail group holds one per-request
    scratch block of ``index_kpool`` tokens: it is excluded from prefix
    caching, so its block size neither divides nor is divided by the
    hash block size in general.
    """
    register_all_kvcache_specs(vllm_config=None)
    fa_config = _make_kv_cache_config(num_blocks, num_groups=1)
    scratch_layers = ["layer_scratch"]
    scratch_spec = CircularBufferSpec(
        block_size=scratch_block_size,
        num_kv_heads=2,
        head_size=HEAD_SIZE,
        head_size_v=0,
        dtype=DTYPE,
    )
    assert not scratch_spec.prefix_cacheable
    scratch_bytes = scratch_spec.page_size_bytes * num_blocks
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=fa_config.kv_cache_tensors
        + [
            KVCacheTensor(
                size=scratch_bytes,
                layers=scratch_layers,
                layer_stride=scratch_bytes,
                block_stride=scratch_spec.page_size_bytes,
            )
        ],
        kv_cache_groups=fa_config.kv_cache_groups
        + [KVCacheGroupSpec(scratch_layers, scratch_spec)],
    )


def _make_vllm_config(block_size: int = BLOCK_SIZE) -> VllmConfig:
    """Minimal VllmConfig for scheduler tests (no GPU)."""
    model_config = ModelConfig(
        model="facebook/opt-125m",
        trust_remote_code=True,
        dtype="float16",
        seed=42,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=16,
        max_num_batched_tokens=64,
        max_model_len=10000,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
    )
    kv_transfer_config = KVTransferConfig(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
    )
    return VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        kv_transfer_config=kv_transfer_config,
        device_config=DeviceConfig("cpu"),
    )


@dataclass
class SchedulerFixture:
    """Bundle returned by make_scheduler for convenient access."""

    scheduler: SimpleCPUOffloadScheduler
    gpu_block_pool: BlockPool
    vllm_config: VllmConfig
    kv_cache_config: KVCacheConfig
    num_groups: int = 1


def _make_lookahead_config(num_lookahead: int) -> VllmConfig:
    config = _make_vllm_config()
    set_mtp_config(
        config, max(1, num_lookahead), disable_lookahead_block_hashes=num_lookahead == 0
    )
    return config


@pytest.mark.cpu_test
@pytest.mark.parametrize("finish", [False, True])
def test_lookahead_store_retries_block_when_hash_becomes_available(finish):
    """An unkeyed block must not advance the cursor, including at finish."""
    fix = make_scheduler(vllm_config=_make_lookahead_config(1))
    sched, pool = fix.scheduler, fix.gpu_block_pool
    req = make_request(extra_tokens=0, num_lookahead=1)
    blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(req, blocks, 0, 1, BLOCK_SIZE, 0)
    req.num_computed_tokens = 32
    kv_blocks = KVCacheBlocks((blocks,))
    sched.update_state_after_alloc(req, kv_blocks, 0)
    meta = sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: 1}, new_reqs={req.request_id: kv_blocks.get_block_ids()}
        )
    )
    assert meta.store_gpu_blocks == [blocks[0].block_id]
    assert sched._reqs_to_store[req.request_id].num_stored_blocks == [1]
    simulate_store_completion(sched, meta.store_event)

    req.append_output_token_ids(99)
    pool.cache_full_blocks(req, blocks, 1, 2, BLOCK_SIZE, 0)
    if finish:
        sched.request_finished_all_groups(req, kv_blocks.get_block_ids())
        pool.free_blocks(blocks)
        output = make_scheduler_output({})
    else:
        output = make_scheduler_output(
            {req.request_id: 1}, cached_req_new_blocks={req.request_id: None}
        )
    meta = sched.build_connector_meta(output)
    assert meta.store_gpu_blocks == [blocks[1].block_id]
    query = Request(
        "reload",
        list(req.all_token_ids),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=req._block_hasher,
    )
    assert sched.get_num_new_matched_tokens(query, 0) == (16, True)
    simulate_store_completion(sched, meta.store_event)
    assert sched.get_num_new_matched_tokens(query, 0) == (32, True)
    changed = list(req.all_token_ids)
    changed[-1] = 100
    divergent = Request(
        "divergent",
        changed,
        SamplingParams(max_tokens=1),
        None,
        block_hasher=req._block_hasher,
    )
    assert sched.get_num_new_matched_tokens(divergent, 0) == (16, True)
    assert [b.ref_cnt for b in blocks] == ([0, 0] if finish else [1, 1])


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "num_lookahead, prompt_len, boundary",
    [(1, 44, 40), (5, 43, 36), (5, 44, 32)],
)
def test_lookahead_mamba_partial_tail_survives_finish(
    num_lookahead, prompt_len, boundary
):
    """Core's checkpoint and partial FA block must remain reusable from CPU."""
    config = _make_lookahead_config(num_lookahead)
    config.scheduler_config.async_scheduling = False
    config.cache_config.prefix_match_unit = 4
    config.cache_config.mamba_cache_mode = "align"
    config.cache_config.prefix_cache_retention_interval = 0
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.kv_connector_extra_config = {"num_cpu_blocks": 32}
    kv_config = _make_kv_cache_config(32)
    mamba = MambaSpec(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        num_speculative_blocks=1,
        num_prefill_checkpoint_blocks=1,
    )
    kv_config.kv_cache_groups[0].is_eagle_group = True
    kv_config.kv_cache_groups.append(KVCacheGroupSpec(["mamba"], mamba))
    kv_config.kv_cache_tensors.append(
        KVCacheTensor(
            size=mamba.page_size_bytes * 32,
            layers=["mamba"],
            layer_stride=mamba.page_size_bytes * 32,
            block_stride=mamba.page_size_bytes,
        )
    )
    kv_config.cache_hit_alignment_tokens = 4
    kv_config.prefix_cache_retention_interval = 0
    engine = create_scheduler(
        config, num_blocks=32, kv_cache_config=kv_config, hash_block_size=4
    )
    assert engine.num_hash_lookahead_tokens == num_lookahead
    assert isinstance(engine.connector, SimpleCPUOffloadConnector)
    sched = engine.connector.scheduler_manager
    assert sched is not None
    req = Request(
        "partial",
        list(range(prompt_len)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(4, sha256, num_lookahead),
    )
    engine.add_request(req)
    for _ in range(4):
        step = engine.schedule()
        is_final = req.num_computed_tokens == req.num_tokens
        engine.update_from_output(
            step,
            ModelRunnerOutput(
                req_ids=[req.request_id],
                sampled_token_ids=[[99] if is_final else []],
            ),
        )
        assert isinstance(step.kv_connector_metadata, SimpleCPUOffloadMetadata)
        if step.kv_connector_metadata.store_event >= 0:
            simulate_store_completion(sched, step.kv_connector_metadata.store_event)
        if req.is_finished():
            break
    assert req.is_finished()
    final = engine.schedule().kv_connector_metadata
    assert isinstance(final, SimpleCPUOffloadMetadata)
    assert final.store_event >= 0
    simulate_store_completion(sched, final.store_event)
    assert all(b.ref_cnt == 0 for b in engine.kv_cache_manager.block_pool.blocks)
    query = Request(
        "partial-reload",
        list(range(prompt_len)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=req._block_hasher,
    )
    assert engine.kv_cache_manager.get_computed_blocks(query)[1] == boundary
    assert sched.get_num_new_matched_tokens(query, 0) == (boundary, True)
    changed = list(range(prompt_len))
    changed[boundary] = 100
    divergent = Request(
        "partial-diverged",
        changed,
        SamplingParams(max_tokens=1),
        None,
        block_hasher=req._block_hasher,
    )
    assert sched.get_num_new_matched_tokens(divergent, 0)[0] < boundary


@pytest.mark.parametrize(
    ("backend", "source"),
    [("cpu", CacheHitSource.HOST), ("disk", CacheHitSource.DISK)],
)
def test_connector_reports_configured_cache_source(
    tmp_path, backend: str, source: CacheHitSource
):
    kv_cache_config = _make_kv_cache_config(num_blocks=4)
    vllm_config = _make_vllm_config()
    extra_config = {
        "cpu_bytes_to_use_per_rank": _BYTES_PER_BLOCK * 4,
        "kv_offload_backend": backend,
    }
    if backend == "disk":
        extra_config.update(
            disk_path=str(tmp_path / "kv-offload.bin"),
            disk_capacity_bytes=_BYTES_PER_BLOCK * 4,
        )
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_connector_extra_config = extra_config

    connector = SimpleCPUOffloadConnector(
        vllm_config,
        KVConnectorRole.SCHEDULER,
        kv_cache_config,
    )

    assert connector.get_external_cache_hit_sources(None, 32) == {source: 32}  # type: ignore[arg-type]
    assert connector.get_external_cache_hit_sources(None, 0) == {}  # type: ignore[arg-type]


@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("backend", ["cpu", "disk"])
def test_connector_explicit_cpu_blocks_align_uneven_stages(
    tmp_path, num_layers: int, backend: str
):
    """The same configured pool size must fit lighter and heavier PP stages."""
    config = _make_kv_cache_config(num_blocks=16)
    names = [f"layer_{i}" for i in range(num_layers)]
    config.kv_cache_groups[0].layer_names = names
    config.kv_cache_tensors[0].layers = names
    config.kv_cache_tensors[0].size *= num_layers
    vllm_config = _make_vllm_config()
    extra = {
        "cpu_bytes_to_use_per_rank": _BYTES_PER_BLOCK * 8,
        "num_cpu_blocks": 4,
        "kv_offload_backend": backend,
    }
    if backend == "disk":
        extra.update(
            disk_path=str(tmp_path / "offload.bin"),
            disk_capacity_bytes=_BYTES_PER_BLOCK * 8,
        )
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_connector_extra_config = extra
    connector = SimpleCPUOffloadConnector(
        vllm_config, KVConnectorRole.SCHEDULER, config
    )
    assert connector.scheduler_manager is not None
    assert connector.scheduler_manager.num_cpu_blocks == 4
    assert len(connector.scheduler_manager.cpu_block_pool.blocks) == 4


@pytest.mark.parametrize(
    "count, capacity_bytes",
    [(count, _BYTES_PER_BLOCK * 8) for count in [0, -1, True, 1.5, "4", 9]]
    + [(1, _BYTES_PER_BLOCK // 2)],
)
def test_connector_rejects_invalid_explicit_cpu_blocks(count, capacity_bytes):
    config = _make_kv_cache_config(num_blocks=16)
    vllm_config = _make_vllm_config()
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "cpu_bytes_to_use_per_rank": capacity_bytes,
        "num_cpu_blocks": count,
    }
    with pytest.raises(ValueError, match="num_cpu_blocks"):
        SimpleCPUOffloadConnector(vllm_config, KVConnectorRole.SCHEDULER, config)


def make_scheduler(
    num_cpu_blocks: int = 8,
    num_gpu_blocks: int = 16,
    num_groups: int = 1,
    lazy: bool = False,
    kv_cache_config: KVCacheConfig | None = None,
    vllm_config: VllmConfig | None = None,
) -> SchedulerFixture:
    """Build a SimpleCPUOffloadScheduler with small block pools."""
    if kv_cache_config is None:
        kv_cache_config = _make_kv_cache_config(num_gpu_blocks, num_groups)
    else:
        num_groups = len(kv_cache_config.kv_cache_groups)
    vllm_config = vllm_config or _make_vllm_config()
    cpu_capacity_bytes = _BYTES_PER_BLOCK * num_cpu_blocks * num_groups

    sched = SimpleCPUOffloadScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        cpu_capacity_bytes=cpu_capacity_bytes,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        lazy_offload=lazy,
    )

    # Build a real GPU block pool and bind it
    gpu_block_pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=True,
        hash_block_size=BLOCK_SIZE,
        num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
    )
    sched.bind_gpu_block_pool(gpu_block_pool)

    return SchedulerFixture(
        scheduler=sched,
        gpu_block_pool=gpu_block_pool,
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        num_groups=num_groups,
    )


_req_counter = 0


def make_request(
    num_blocks: int = 2,
    request_id: str | None = None,
    extra_tokens: int = 1,
    num_lookahead: int = 0,
) -> Request:
    """Create a Request with deterministic block hashes."""
    global _req_counter
    _req_counter += 1
    if request_id is None:
        request_id = f"req-{_req_counter}"

    num_tokens = num_blocks * BLOCK_SIZE + extra_tokens
    start = _req_counter * 10000
    prompt_token_ids = list(range(start, start + num_tokens))
    sampling_params = SamplingParams(max_tokens=1)

    req = Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        sampling_params=sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256, num_lookahead),
    )
    return req


def make_scheduler_output(
    req_id_to_num_tokens: dict[str, int],
    *,
    new_reqs: dict[str, tuple[list[int], ...]] | None = None,
    cached_req_new_blocks: dict[str, tuple[list[int], ...] | None] | None = None,
) -> SchedulerOutput:
    """Build a minimal SchedulerOutput with num_scheduled_tokens.

    Args:
        new_reqs: For first-time requests, maps req_id -> block_ids tuple.
            These are placed into ``scheduled_new_reqs`` as ``NewRequestData``.
        cached_req_new_blocks: For returning (cached) requests, maps
            req_id -> new_block_ids (incremental) or None.
            These are placed into ``scheduled_cached_reqs``.

    """
    scheduled_new_reqs: list[NewRequestData] = []
    if new_reqs:
        for req_id, block_ids in new_reqs.items():
            scheduled_new_reqs.append(
                NewRequestData(
                    req_id=req_id,
                    prompt_token_ids=None,
                    mm_features=[],
                    sampling_params=None,
                    pooling_params=None,
                    block_ids=block_ids,
                    num_computed_tokens=0,
                    lora_request=None,
                    prefill_token_ids=[],
                )
            )

    if cached_req_new_blocks:
        cached_req_ids = list(cached_req_new_blocks.keys())
        cached_new_block_ids = [cached_req_new_blocks[rid] for rid in cached_req_ids]
        cached_reqs = CachedRequestData(
            req_ids=cached_req_ids,
            new_token_ids=[[] for _ in cached_req_ids],
            new_block_ids=cached_new_block_ids,
            num_computed_tokens=[0] * len(cached_req_ids),
            num_output_tokens=[0] * len(cached_req_ids),
        )
    else:
        cached_reqs = CachedRequestData.make_empty()

    return SchedulerOutput(
        scheduled_new_reqs=scheduled_new_reqs,
        scheduled_cached_reqs=cached_reqs,
        num_scheduled_tokens=req_id_to_num_tokens,
        total_num_scheduled_tokens=sum(req_id_to_num_tokens.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        preempted_req_ids=set(),
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def simulate_store_completion(
    scheduler: SimpleCPUOffloadScheduler,
    event_idx: int,
) -> None:
    """Simulate worker reporting a store event completion."""
    output = KVConnectorOutput(
        finished_recving=set(),
        kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(
            completed_store_events={event_idx: scheduler._expected_worker_count},
        ),
    )
    scheduler.update_connector_output(output)


def simulate_load_completion(
    scheduler: SimpleCPUOffloadScheduler,
    req_ids: set[str],
) -> None:
    """Simulate worker reporting load completions for requests."""
    output = KVConnectorOutput(
        finished_sending=set(),
        finished_recving=req_ids,
    )
    scheduler.update_connector_output(output)


def get_cpu_free_blocks(scheduler: SimpleCPUOffloadScheduler) -> int:
    """Return number of free CPU blocks."""
    return scheduler.cpu_block_pool.get_num_free_blocks()


def _allocate_gpu_blocks(
    gpu_block_pool: BlockPool,
    request: Request,
    num_blocks: int,
    group_id: int = 0,
) -> list:
    """Allocate GPU blocks, cache them with hashes, return block list.

    Mimics what KVCacheManager does: allocate blocks from pool, then
    register them in the prefix cache via cache_full_blocks so that
    re-allocation properly evicts stale hashes.
    """
    blocks = gpu_block_pool.get_new_blocks(num_blocks)
    num_full = min(num_blocks, len(request.block_hashes))
    if num_full > 0:
        gpu_block_pool.cache_full_blocks(
            request=request,
            blocks=blocks,
            num_cached_blocks=0,
            num_full_blocks=num_full,
            block_size=BLOCK_SIZE,
            kv_cache_group_id=group_id,
        )
    return blocks


def _alloc_and_register(
    fix: SchedulerFixture,
    request: Request,
    num_blocks: int,
    *,
    confirmed: bool = True,
    group_id: int = 0,
) -> KVCacheBlocks:
    """Allocate GPU blocks and return KVCacheBlocks.

    Block IDs are no longer registered in a mock KVCacheManager; instead
    tests pass them through ``make_scheduler_output`` so that
    ``yield_req_data`` can pick them up.

    If ``confirmed`` is True, advance ``request.num_computed_tokens`` to simulate
    the scheduler's ``_update_after_schedule`` from a prior step.
    """
    gpu_blocks = _allocate_gpu_blocks(
        fix.gpu_block_pool, request, num_blocks, group_id=group_id
    )
    kv_blocks = KVCacheBlocks(blocks=(gpu_blocks,))
    if confirmed:
        request.num_computed_tokens = num_blocks * BLOCK_SIZE
    return kv_blocks


# ---------------------------------------------------------------------------
# Test 1a: Eager store-and-load roundtrip
# ---------------------------------------------------------------------------
def test_eager_store_and_load_roundtrip() -> None:
    """Eager mode: store blocks on compute, complete store, verify cache hit."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    num_blocks = 2
    req = make_request(num_blocks=num_blocks)

    kv_blocks = _alloc_and_register(fix, req, num_blocks)
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    block_ids = kv_blocks.get_block_ids()
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: block_ids},
    )

    meta = sched.build_connector_meta(sched_out)
    assert meta.store_event >= 0, "Expected a store event to be scheduled"
    assert len(meta.store_gpu_blocks) > 0
    assert len(meta.store_cpu_blocks) == len(meta.store_gpu_blocks)
    simulate_store_completion(sched, meta.store_event)

    # New request with same tokens should get CPU cache hit
    req2 = Request(
        request_id="req-eager-load",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    # make_request pads num_tokens by +1 beyond the last full block, so the
    # manager's max_hit_len = num_tokens - 1 cap leaves all full blocks intact.
    assert hit_tokens == num_blocks * BLOCK_SIZE
    assert is_async is True

    gpu_blocks2 = fix.gpu_block_pool.get_new_blocks(num_blocks)
    kv_blocks2 = KVCacheBlocks(blocks=(gpu_blocks2,))
    sched.update_state_after_alloc(req2, kv_blocks2, num_external_tokens=hit_tokens)

    block_ids2 = kv_blocks2.get_block_ids()
    sched_out2 = make_scheduler_output(
        {req2.request_id: 1},
        new_reqs={req2.request_id: block_ids2},
    )
    meta2 = sched.build_connector_meta(sched_out2)
    assert meta2.load_event >= 0, "Expected a load event to be assigned"
    assert len(meta2.load_gpu_blocks) > 0
    assert len(meta2.load_cpu_blocks) == len(meta2.load_gpu_blocks)


def test_prompt_logprobs_skip_cpu_cache_lookup() -> None:
    """Prompt logprobs require every prompt token to be recomputed."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    num_blocks = 2
    req = make_request(num_blocks=num_blocks)
    kv_blocks = _alloc_and_register(fix, req, num_blocks)
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: kv_blocks.get_block_ids()},
    )
    meta = sched.build_connector_meta(sched_out)
    simulate_store_completion(sched, meta.store_event)

    retry_request_id = "req-prompt-logprobs"
    cached_request = Request(
        request_id=retry_request_id,
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    assert sched.get_num_new_matched_tokens(cached_request, num_computed_tokens=0) == (
        num_blocks * BLOCK_SIZE,
        True,
    )
    pending_hit = sched._pending_cpu_hits[retry_request_id]
    pinned_blocks = [
        block for group in pending_hit[0] for block in group if not block.is_null
    ]
    assert pinned_blocks
    assert all(block.ref_cnt == 1 for block in pinned_blocks)

    prompt_logprobs_request = Request(
        request_id=retry_request_id,
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=SamplingParams(max_tokens=1, prompt_logprobs=1),
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    assert prompt_logprobs_request.skip_reading_external_kv

    assert sched.get_num_new_matched_tokens(
        prompt_logprobs_request, num_computed_tokens=0
    ) == (0, False)
    assert retry_request_id not in sched._pending_cpu_hits
    assert all(block.ref_cnt == 0 for block in pinned_blocks)


def test_eager_store_preserves_secondary_block_hashes() -> None:
    """CPU copies retain fine-grained hashes owned by the GPU block."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler
    req = make_request(num_blocks=1)
    kv_blocks = _alloc_and_register(fix, req, num_blocks=1)
    gpu_block = kv_blocks.blocks[0][0]
    primary_hash = gpu_block.block_hash
    primary_num_tokens = gpu_block.block_hash_num_tokens
    assert primary_hash is not None

    fine_grained_req = Request(
        request_id="req-fine-grained-hash",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE // 2, sha256),
    )
    secondary_hash = make_block_hash_with_group_id(fine_grained_req.block_hashes[0], 0)
    fix.gpu_block_pool._insert_block_hash(
        secondary_hash, gpu_block, num_tokens=BLOCK_SIZE // 2
    )
    assert (
        secondary_hash
        in fix.gpu_block_pool.cached_block_hashes_by_block[gpu_block.block_id]
    )

    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    block_ids = kv_blocks.get_block_ids()
    meta = sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: BLOCK_SIZE},
            new_reqs={req.request_id: block_ids},
        )
    )
    simulate_store_completion(sched, meta.store_event)

    cpu_block = sched.cpu_block_pool.cached_block_hash_to_block.get_one_block(
        secondary_hash
    )
    assert cpu_block is not None
    assert cpu_block.block_hash == primary_hash
    assert cpu_block.block_hash_num_tokens == primary_num_tokens
    assert (
        secondary_hash
        in sched.cpu_block_pool.cached_block_hashes_by_block[cpu_block.block_id]
    )


# ---------------------------------------------------------------------------
# Test 1b: Finished eager stores
# ---------------------------------------------------------------------------
def test_finished_eager_stores_are_batched() -> None:
    """Finished requests in one step retain, complete, and cache every store."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    requests = [make_request(num_blocks=2) for _ in range(2)]
    block_ids = []
    for request in requests:
        kv_blocks = _alloc_and_register(fix, request, num_blocks=2)
        sched.update_state_after_alloc(request, kv_blocks, num_external_tokens=0)
        block_ids.append(kv_blocks.get_block_ids())

    for request, request_block_ids in zip(requests, block_ids):
        sched.request_finished_all_groups(request, request_block_ids)

    meta = sched.build_connector_meta(make_scheduler_output({}))
    assert len(meta.store_gpu_blocks) == 4
    assert len(meta.store_cpu_blocks) == 4
    simulate_store_completion(sched, meta.store_event)

    for request in requests:
        for block_hash in request.block_hashes[:2]:
            cached = sched.cpu_block_pool.cached_block_hash_to_block.get_one_block(
                make_block_hash_with_group_id(block_hash, 0)
            )
            assert cached is not None

    request = requests[0]
    cached_request = Request(
        request_id="req-finished-eager-load",
        prompt_token_ids=request.prompt_token_ids,
        sampling_params=request.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=request._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(
        cached_request, num_computed_tokens=0
    )
    assert hit_tokens == 2 * BLOCK_SIZE
    assert is_async is True

    cached_gpu_blocks = fix.gpu_block_pool.get_new_blocks(2)
    sched.update_state_after_alloc(
        cached_request,
        KVCacheBlocks(blocks=(cached_gpu_blocks,)),
        num_external_tokens=hit_tokens,
    )
    load_meta = sched.build_connector_meta(
        make_scheduler_output(
            {cached_request.request_id: 1},
            new_reqs={
                cached_request.request_id: (
                    [block.block_id for block in cached_gpu_blocks],
                )
            },
        )
    )
    assert load_meta.load_event >= 0
    assert len(load_meta.load_gpu_blocks) == 2
    assert len(load_meta.load_cpu_blocks) == 2


def test_finished_eager_store_skips_existing_cpu_cache_entries() -> None:
    """A final flush must not consume CPU capacity for an existing hash."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    first = make_request(num_blocks=2)
    first_blocks = _alloc_and_register(fix, first, num_blocks=2)
    sched.update_state_after_alloc(first, first_blocks, num_external_tokens=0)
    sched.request_finished_all_groups(first, first_blocks.get_block_ids())
    first_meta = sched.build_connector_meta(make_scheduler_output({}))
    simulate_store_completion(sched, first_meta.store_event)
    free_blocks = get_cpu_free_blocks(sched)

    duplicate = Request(
        request_id="req-finished-eager-duplicate",
        prompt_token_ids=first.prompt_token_ids,
        sampling_params=first.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=first._block_hasher,
    )
    duplicate_blocks = _alloc_and_register(fix, duplicate, num_blocks=2)
    sched.update_state_after_alloc(duplicate, duplicate_blocks, num_external_tokens=0)
    sched.request_finished_all_groups(duplicate, duplicate_blocks.get_block_ids())

    duplicate_meta = sched.build_connector_meta(make_scheduler_output({}))
    assert duplicate_meta.store_event == -1
    assert get_cpu_free_blocks(sched) == free_blocks


def test_finished_eager_store_is_reported_pending_before_metadata_build() -> None:
    """Queued finished stores must keep the connector pending until submitted."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler
    request = make_request(num_blocks=2)
    kv_blocks = _alloc_and_register(fix, request, num_blocks=2)
    connector = SimpleCPUOffloadConnector.__new__(SimpleCPUOffloadConnector)
    connector.scheduler_manager = sched
    sched.update_state_after_alloc(request, kv_blocks, num_external_tokens=0)

    sched.request_finished_all_groups(request, kv_blocks.get_block_ids())

    assert sched.has_pending_stores()
    assert connector.has_pending_push_work()
    meta = sched.build_connector_meta(make_scheduler_output({}))
    assert meta.store_event >= 0
    assert not sched._pending_finished_stores
    assert connector.has_pending_push_work()
    simulate_store_completion(sched, meta.store_event)
    assert not sched.has_pending_stores()
    assert not connector.has_pending_push_work()


def test_finished_eager_store_caches_all_groups() -> None:
    """The final flush retains completed blocks from every KV cache group."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, num_groups=2, lazy=False)
    sched = fix.scheduler
    request = make_request(num_blocks=2)
    group_blocks = tuple(
        _allocate_gpu_blocks(fix.gpu_block_pool, request, 2, group_id=group_id)
        for group_id in range(2)
    )
    request.num_computed_tokens = 2 * BLOCK_SIZE
    kv_blocks = KVCacheBlocks(blocks=group_blocks)
    sched.update_state_after_alloc(request, kv_blocks, num_external_tokens=0)

    sched.request_finished_all_groups(request, kv_blocks.get_block_ids())
    meta = sched.build_connector_meta(make_scheduler_output({}))
    assert len(meta.store_gpu_blocks) == 4
    simulate_store_completion(sched, meta.store_event)

    for group_id in range(2):
        for block_hash in request.block_hashes[:2]:
            cached = sched.cpu_block_pool.cached_block_hash_to_block.get_one_block(
                make_block_hash_with_group_id(block_hash, group_id)
            )
            assert cached is not None


def test_finished_eager_store_respects_cpu_capacity() -> None:
    """A finished request skips excess blocks when the CPU cache is full."""
    fix = make_scheduler(num_cpu_blocks=3, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler
    request = make_request(num_blocks=3)
    kv_blocks = _alloc_and_register(fix, request, num_blocks=3)
    sched.update_state_after_alloc(request, kv_blocks, num_external_tokens=0)
    available = get_cpu_free_blocks(sched)

    sched.request_finished_all_groups(request, kv_blocks.get_block_ids())
    meta = sched.build_connector_meta(make_scheduler_output({}))

    assert len(meta.store_gpu_blocks) == available
    assert len(meta.store_cpu_blocks) == available


def test_reset_releases_unsubmitted_finished_stores() -> None:
    """Reset releases finished-store refs that were not sent to a worker."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler
    request = make_request(num_blocks=2)
    kv_blocks = _alloc_and_register(fix, request, num_blocks=2)
    sched.update_state_after_alloc(request, kv_blocks, num_external_tokens=0)

    sched.request_finished_all_groups(request, kv_blocks.get_block_ids())

    assert sched.reset()


# ---------------------------------------------------------------------------
# Test 1b: Boundary — max_hit_len cap drops the last full block when the
# prompt is an exact multiple of BLOCK_SIZE.
# ---------------------------------------------------------------------------
def test_max_hit_len_cap_drops_last_full_block() -> None:
    """When num_tokens is an exact multiple of BLOCK_SIZE, the manager's
    ``max_hit_len = num_tokens - 1`` cap forces ``find_longest_cache_hit`` to
    drop the final block (since ``max_length // block_size`` rounds down).
    """
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    num_blocks = 2
    req = make_request(num_blocks=num_blocks, extra_tokens=0)
    assert req.num_tokens == num_blocks * BLOCK_SIZE

    kv_blocks = _alloc_and_register(fix, req, num_blocks)
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: kv_blocks.get_block_ids()},
    )
    meta = sched.build_connector_meta(sched_out)
    simulate_store_completion(sched, meta.store_event)

    req2 = Request(
        request_id="req-cap-boundary",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    hit_tokens, _ = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert hit_tokens == (num_blocks - 1) * BLOCK_SIZE


# ---------------------------------------------------------------------------
# Test 1c: Lazy store-and-load roundtrip
# ---------------------------------------------------------------------------
def _flush_old_blocks_to_lru_head(
    gpu_pool: BlockPool,
    num_filler_blocks: int,
) -> list:
    """Allocate filler blocks so that previously-freed (hashed) blocks migrate
    to the LRU head of the free queue.  Returns the filler blocks (caller must
    free them later to restore pool capacity).

    In a real engine the same thing happens naturally: after one request
    finishes and frees its blocks, subsequent requests allocate from the LRU
    head, consuming the unhashed blocks and leaving the old hashed blocks at
    the front of the queue.
    """
    fillers = gpu_pool.get_new_blocks(num_filler_blocks)
    return fillers


@pytest.mark.cpu_test
@pytest.mark.parametrize("num_lookahead", [0, 1, 5])
def test_lazy_store_and_load_roundtrip(num_lookahead) -> None:
    """Lazy mode: schedule a request, finish it so its hashed blocks are freed,
    then schedule new requests so the old blocks migrate to the LRU head.
    The lazy scanner offloads them to CPU.  Re-scheduling the old request
    triggers a CPU cache hit + load.

    GPU pool: 8 blocks (7 usable).  _target_free = ceil(64/16) = 4.
    """
    fix = make_scheduler(
        num_cpu_blocks=8,
        num_gpu_blocks=8,
        lazy=True,
        vllm_config=(
            _make_lookahead_config(num_lookahead)
            if num_lookahead
            else _make_vllm_config()
        ),
    )
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool

    num_blocks = 2

    # --- Step 1: Schedule req_old, compute, and finish ---
    req_old = make_request(
        num_blocks=num_blocks,
        extra_tokens=max(1, num_lookahead),
        num_lookahead=num_lookahead,
    )
    gpu_blocks_old = _allocate_gpu_blocks(gpu_pool, req_old, num_blocks, group_id=0)
    gpu_pool.free_blocks(gpu_blocks_old)

    # Allocate filler blocks so req_old's hashed blocks move to LRU head.
    # 7 usable - 2 (req_old freed) = 5 other free blocks to consume.
    fillers = _flush_old_blocks_to_lru_head(gpu_pool, num_filler_blocks=5)

    # --- Step 2: Lazy scanner should offload req_old's blocks ---
    sched_out = make_scheduler_output({})
    meta = sched.build_connector_meta(sched_out)
    assert meta.store_event >= 0, "Expected lazy store to offload old blocks"
    assert len(meta.store_gpu_blocks) == num_blocks
    simulate_store_completion(sched, meta.store_event)

    # Free fillers to restore pool capacity.
    gpu_pool.free_blocks(fillers)

    # --- Step 3: Re-schedule req_old — should get CPU cache hit ---
    req_old2 = Request(
        request_id="req-old-reload",
        prompt_token_ids=req_old.prompt_token_ids,
        sampling_params=req_old.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req_old._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(
        req_old2, num_computed_tokens=0
    )
    # make_request pads num_tokens by +1 beyond the last full block, so the
    # manager's max_hit_len = num_tokens - 1 cap leaves all full blocks intact.
    expected_hit = num_blocks * BLOCK_SIZE
    assert hit_tokens == expected_hit, (
        f"Expected {expected_hit} hit tokens, got {hit_tokens}"
    )
    assert is_async is True

    # Allocate fresh GPU blocks for the load.
    gpu_blocks_load = gpu_pool.get_new_blocks(num_blocks)
    kv_blocks_load = KVCacheBlocks(blocks=(gpu_blocks_load,))
    sched.update_state_after_alloc(
        req_old2, kv_blocks_load, num_external_tokens=hit_tokens
    )

    sched_out2 = make_scheduler_output({req_old2.request_id: 1})
    meta2 = sched.build_connector_meta(sched_out2)
    assert meta2.load_event >= 0, "Expected a load event to be assigned"
    assert len(meta2.load_gpu_blocks) > 0


# ---------------------------------------------------------------------------
# Test 2a: Eager duplicate store is skipped
# ---------------------------------------------------------------------------
def test_eager_duplicate_store_skipped() -> None:
    """Eager: storing the same block hashes twice should not allocate new CPU blocks."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    num_blocks = 2
    req = make_request(num_blocks=num_blocks)

    kv_blocks = _alloc_and_register(fix, req, num_blocks)
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    block_ids = kv_blocks.get_block_ids()
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: block_ids},
    )

    meta1 = sched.build_connector_meta(sched_out)
    assert meta1.store_event >= 0
    simulate_store_completion(sched, meta1.store_event)
    cpu_free_after_first = get_cpu_free_blocks(sched)

    # Second request with identical hashes — should skip store
    req2 = Request(
        request_id="req-dup-eager",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    kv_blocks2 = _alloc_and_register(fix, req2, num_blocks)
    sched.update_state_after_alloc(req2, kv_blocks2, num_external_tokens=0)
    block_ids2 = kv_blocks2.get_block_ids()
    sched_out2 = make_scheduler_output(
        {req2.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req2.request_id: block_ids2},
    )

    meta2 = sched.build_connector_meta(sched_out2)
    if meta2.store_event >= 0:
        assert len(meta2.store_cpu_blocks) == 0, (
            "Expected no new CPU blocks for duplicate hashes"
        )
    assert get_cpu_free_blocks(sched) == cpu_free_after_first


# ---------------------------------------------------------------------------
# Test 2b: Eager dedup of in-flight stores across consecutive steps
# ---------------------------------------------------------------------------
def test_eager_in_flight_store_dedup_across_steps() -> None:
    """Eager: a second request sharing a prefix with an in-flight store
    must not re-offload the same GPU blocks before completion lands.

    Simulates a GPU prefix-cache hit by reusing the first request's
    GPU block IDs in the second scheduler step, which is the path the
    real scheduler takes when two requests share a prefix.
    """
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    num_blocks = 2
    req = make_request(num_blocks=num_blocks)

    kv_blocks = _alloc_and_register(fix, req, num_blocks)
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    block_ids = kv_blocks.get_block_ids()
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: block_ids},
    )

    meta1 = sched.build_connector_meta(sched_out)
    assert meta1.store_event >= 0
    assert len(meta1.store_cpu_blocks) == num_blocks
    # In-flight set tracks the scheduled GPU blocks until completion.
    assert sched._in_flight_store_gpu_blocks == set(meta1.store_gpu_blocks)
    cpu_free_after_first = get_cpu_free_blocks(sched)

    # Second request shares the prefix and reuses the same GPU block IDs
    # (the real scheduler path: GPU prefix cache returns the same blocks).
    # Do NOT simulate completion — the first store is still in-flight.
    req2 = Request(
        request_id="req-dup-eager-inflight",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    req2.num_computed_tokens = num_blocks * BLOCK_SIZE
    sched.update_state_after_alloc(req2, kv_blocks, num_external_tokens=0)
    sched_out2 = make_scheduler_output(
        {req2.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req2.request_id: block_ids},
    )

    meta2 = sched.build_connector_meta(sched_out2)
    if meta2.store_event >= 0:
        assert len(meta2.store_cpu_blocks) == 0, (
            "Expected no new CPU blocks for in-flight duplicate hashes"
        )
    assert get_cpu_free_blocks(sched) == cpu_free_after_first, (
        "Second request should not consume CPU blocks while the first "
        "store is still in-flight"
    )

    # After completion, the in-flight set is cleared.
    simulate_store_completion(sched, meta1.store_event)
    assert sched._in_flight_store_gpu_blocks == set()


# ---------------------------------------------------------------------------
# Test 2c: Lazy duplicate store is skipped
# ---------------------------------------------------------------------------
def test_lazy_duplicate_store_skipped() -> None:
    """Lazy: blocks already offloaded to CPU should not be offloaded again.

    Same pattern as the lazy roundtrip: flush old blocks to LRU head, offload,
    then repeat with the same hashes and verify no new CPU allocation.
    """
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=8, lazy=True)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool

    num_blocks = 2
    req = make_request(num_blocks=num_blocks)

    # Schedule + finish → hashed blocks in free queue
    gpu_blocks = _allocate_gpu_blocks(gpu_pool, req, num_blocks, group_id=0)
    gpu_pool.free_blocks(gpu_blocks)

    # Flush old blocks to LRU head, then trigger lazy offload.
    fillers = _flush_old_blocks_to_lru_head(gpu_pool, num_filler_blocks=5)
    meta1 = sched.build_connector_meta(make_scheduler_output({}))
    assert meta1.store_event >= 0
    simulate_store_completion(sched, meta1.store_event)
    gpu_pool.free_blocks(fillers)
    cpu_free_after_first = get_cpu_free_blocks(sched)

    # Allocate blocks with the same hashes and free them again.
    # The scanner should see they are already in CPU cache and skip them.
    req2 = Request(
        request_id="req-dup-lazy",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    gpu_blocks2 = _allocate_gpu_blocks(gpu_pool, req2, num_blocks, group_id=0)
    gpu_pool.free_blocks(gpu_blocks2)

    # Flush again so the hashed blocks are at LRU head for the scanner.
    fillers2 = _flush_old_blocks_to_lru_head(gpu_pool, num_filler_blocks=5)
    meta2 = sched.build_connector_meta(make_scheduler_output({}))
    gpu_pool.free_blocks(fillers2)

    # Either no store event, or zero new CPU blocks (already cached).
    if meta2.store_event >= 0:
        assert len(meta2.store_cpu_blocks) == 0, (
            "Expected no new CPU blocks for duplicate hashes"
        )
    assert get_cpu_free_blocks(sched) == cpu_free_after_first


# ---------------------------------------------------------------------------
# Test 2d: Lazy walk covers bounded-replay SWA allocations
# ---------------------------------------------------------------------------
def test_lazy_walk_covers_bounded_replay_swa_groups() -> None:
    """Lazy: the walk covers what every group, offloaded or not, takes per step."""
    config = _make_kv_cache_config(num_blocks=32, num_groups=3)
    for group in config.kv_cache_groups[1:]:
        group.kv_cache_spec = SlidingWindowMLASpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=1,
            head_size=HEAD_SIZE,
            dtype=DTYPE,
            sliding_window=BLOCK_SIZE * 4,
            bounded_replay=True,
        )
    fix = make_scheduler(
        num_cpu_blocks=32, num_gpu_blocks=32, lazy=True, kv_cache_config=config
    )
    gpu_pool = fix.gpu_block_pool

    # One step takes cdiv(64, 16) blocks per group.
    num_blocks = 3 * 4
    blocks = _allocate_gpu_blocks(gpu_pool, make_request(num_blocks), num_blocks)
    _flush_old_blocks_to_lru_head(gpu_pool, gpu_pool.get_num_free_blocks())
    gpu_pool.free_blocks(blocks)

    meta = fix.scheduler.build_connector_meta(make_scheduler_output({}))
    assert sorted(meta.store_gpu_blocks) == [b.block_id for b in blocks]


# ---------------------------------------------------------------------------
# Test 2e: Lazy stores return offloaded blocks to the eviction end
# ---------------------------------------------------------------------------
def test_lazy_store_returns_blocks_to_eviction_end() -> None:
    """Lazy: the allocator evicts offloaded blocks before newer cached ones."""
    fix = make_scheduler(num_cpu_blocks=32, num_gpu_blocks=32, lazy=True)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    target = sched._target_free

    for _ in range(2):
        req = make_request(num_blocks=target)
        gpu_pool.free_blocks(_allocate_gpu_blocks(gpu_pool, req, target))
    fillers = _flush_old_blocks_to_lru_head(
        gpu_pool, num_filler_blocks=gpu_pool.get_num_free_blocks() - 2 * target
    )

    # The scan offloads the older request's blocks.
    meta = sched.build_connector_meta(make_scheduler_output({}))
    assert len(meta.store_gpu_blocks) == target
    simulate_store_completion(sched, meta.store_event)

    evicted = gpu_pool.get_new_blocks(target)
    assert [b.block_id for b in evicted] == list(meta.store_gpu_blocks)
    gpu_pool.free_blocks(fillers + evicted)


# ---------------------------------------------------------------------------
# Test 2f: Lazy walk stays idle while unhashed blocks cover target_free
# ---------------------------------------------------------------------------
def test_lazy_walk_skips_offload_when_unhashed_blocks_cover_target() -> None:
    """Lazy: cached blocks are not offloaded while >= target_free unhashed
    blocks sit at the head of the free queue."""
    fix = make_scheduler(num_cpu_blocks=32, num_gpu_blocks=32, lazy=True)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    target = sched._target_free

    req = make_request(num_blocks=target)
    gpu_pool.free_blocks(_allocate_gpu_blocks(gpu_pool, req, target))
    assert gpu_pool.free_block_queue.num_unhashed >= target

    for _ in range(4):
        meta = sched.build_connector_meta(make_scheduler_output({}))
        assert not meta.store_gpu_blocks


# ---------------------------------------------------------------------------
# Test 2g: Lazy evict_first preserves FIFO order across store batches
# ---------------------------------------------------------------------------
def test_lazy_evict_first_preserves_fifo_across_store_batches() -> None:
    """Lazy: an older offloaded batch must be evicted before a newer one."""
    fix = make_scheduler(num_cpu_blocks=32, num_gpu_blocks=32, lazy=True)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    target = sched._target_free
    half = target // 2

    reqs = [make_request(num_blocks=target) for _ in range(2)]
    for req in reqs:
        gpu_pool.free_blocks(_allocate_gpu_blocks(gpu_pool, req, target))
    fillers = _flush_old_blocks_to_lru_head(
        gpu_pool, num_filler_blocks=gpu_pool.get_num_free_blocks() - 2 * target
    )

    # First store offloads req 0's blocks -> completes into tier 2.
    meta1 = sched.build_connector_meta(make_scheduler_output({}))
    assert len(meta1.store_gpu_blocks) == target
    simulate_store_completion(sched, meta1.store_event)

    # Consume half of batch 1; next scan tops up tier 2 from req 1.
    evicted1 = gpu_pool.get_new_blocks(half)
    assert [b.block_id for b in evicted1] == meta1.store_gpu_blocks[:half]

    meta2 = sched.build_connector_meta(make_scheduler_output({}))
    assert len(meta2.store_gpu_blocks) == half
    simulate_store_completion(sched, meta2.store_event)

    # Remaining blocks of batch 1 must still evict BEFORE batch 2 (FIFO, not LIFO).
    evicted2 = gpu_pool.get_new_blocks(target)
    assert [b.block_id for b in evicted2] == (
        meta1.store_gpu_blocks[half:] + list(meta2.store_gpu_blocks)
    )
    gpu_pool.free_blocks(fillers + evicted1 + evicted2)


# ---------------------------------------------------------------------------
# Test 2h: Already-on-CPU GPU blocks (duplicates & CPU reloads) evict in LRU
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scenario", ["duplicate_hash", "cpu_reload"])
def test_lazy_already_on_cpu_blocks_do_not_starve_on_gpu(scenario: str) -> None:
    """Lazy: GPU blocks whose hash already exists on CPU (duplicate physical
    blocks or blocks reloaded from CPU) must still evict in LRU order instead
    of being jumped over by newer evict_first stores."""
    fix = make_scheduler(num_cpu_blocks=400, num_gpu_blocks=200, lazy=True)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool

    in_flight: list[int] = []

    def run_fillers(n_fillers: int) -> None:
        for _ in range(n_fillers):
            freq = make_request(num_blocks=18)
            f_blocks = []
            for _ in range(9):
                while in_flight:
                    simulate_store_completion(sched, in_flight.pop(0))
                f_blocks.extend(gpu_pool.get_new_blocks(2))
                meta = sched.build_connector_meta(make_scheduler_output({}))
                if meta.store_event >= 0:
                    in_flight.append(meta.store_event)
            gpu_pool.cache_full_blocks(freq, f_blocks, 0, 18, BLOCK_SIZE, 0)
            gpu_pool.free_blocks(reversed(f_blocks))
            meta = sched.build_connector_meta(make_scheduler_output({}))
            if meta.store_event >= 0:
                in_flight.append(meta.store_event)
        while in_flight:
            simulate_store_completion(sched, in_flight.pop(0))

    doc = make_request(num_blocks=20)
    gpu_pool.free_blocks(reversed(_allocate_gpu_blocks(gpu_pool, doc, 20, group_id=0)))

    if scenario == "duplicate_hash":
        # Second physical GPU copy with identical hashes (e.g. cold SWA junction).
        doc2 = Request(
            "doc-dup",
            doc.prompt_token_ids,
            doc.sampling_params,
            None,
            block_hasher=doc._block_hasher,
        )
        gpu_pool.free_blocks(
            reversed(_allocate_gpu_blocks(gpu_pool, doc2, 20, group_id=0))
        )
    else:
        # Evict doc to CPU, then reload it back to GPU while CPU keeps its copy.
        run_fillers(14)
        doc2 = Request(
            "doc-reload",
            doc.prompt_token_ids,
            doc.sampling_params,
            None,
            block_hasher=doc._block_hasher,
        )
        gpu_pool.free_blocks(
            reversed(_allocate_gpu_blocks(gpu_pool, doc2, 20, group_id=0))
        )

    # 14 fillers * 18 blocks = 252 blocks (1.26x GPU pool) must evict all 20
    # blocks of doc from GPU while keeping all 20 in the 400-block CPU tier.
    run_fillers(14)
    on_gpu = sum(
        1
        for h in doc.block_hashes[:20]
        if gpu_pool.cached_block_hash_to_block.get_one_block(
            make_block_hash_with_group_id(h, 0)
        )
        is not None
    )
    on_cpu = sum(
        1
        for h in doc.block_hashes[:20]
        if sched.cpu_block_pool.cached_block_hash_to_block.get_one_block(
            make_block_hash_with_group_id(h, 0)
        )
        is not None
    )
    assert on_gpu == 0, f"Expected all blocks evicted from GPU, {on_gpu}/20 remained"
    assert on_cpu == 20, f"Expected all blocks retained on CPU, {on_cpu}/20 found"


# ---------------------------------------------------------------------------
# Test 2i: Prefix-cacheable SWA groups scale target_free by step budget
# ---------------------------------------------------------------------------
def test_lazy_target_blocks_covers_prefix_cacheable_swa_groups() -> None:
    """Prefix-cacheable SWA groups allocate cdiv(max_num_batched_tokens, bs)
    blocks per step just like full-attention groups."""
    config = _make_kv_cache_config(num_blocks=64, num_groups=3)
    # 1 FullAttention + 2 SlidingWindowSpec(sliding_window=64, block_size=16).
    # With max_num_batched_tokens=256 (16 blocks/group > sliding_window 4 blocks),
    # all 3 groups contribute 16 blocks each -> 2 * 3 * 16 = 96.
    target = SimpleCPUOffloadScheduler._estimate_lazy_target_blocks(
        config, max_num_batched_tokens=256
    )
    assert target == 2 * 3 * (256 // BLOCK_SIZE)


# ---------------------------------------------------------------------------
# Test 2j: reset_prefix_cache restores unhashed tier accounting
# ---------------------------------------------------------------------------
def test_lazy_reset_prefix_cache_restores_unhashed_tier() -> None:
    """After GPU prefix-cache reset, all free blocks return to tier 1."""
    fix = make_scheduler(num_cpu_blocks=32, num_gpu_blocks=32, lazy=True)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    target = sched._target_free

    req = make_request(num_blocks=target)
    gpu_pool.free_blocks(_allocate_gpu_blocks(gpu_pool, req, target))
    assert gpu_pool.free_block_queue.num_unhashed < gpu_pool.get_num_free_blocks()

    assert gpu_pool.reset_prefix_cache() is True
    assert gpu_pool.free_block_queue.num_unhashed == gpu_pool.get_num_free_blocks()
    assert gpu_pool.free_block_queue.num_evict_first == 0
    assert list(gpu_pool.free_block_queue.iter_unprotected_cached_blocks()) == []

    # Subsequent lazy scan sees all unhashed blocks and schedules no store.
    meta = sched.build_connector_meta(make_scheduler_output({}))
    assert not meta.store_gpu_blocks


# ---------------------------------------------------------------------------
# Test 3: LRU eviction order
# ---------------------------------------------------------------------------
def test_lru_eviction_order() -> None:
    """With limited CPU space, oldest blocks should be evicted first.

    CPU block pool: num_cpu_blocks=5 -> 4 free usable blocks (1 taken by null_block).
    After storing 4 blocks (2 req_a + 2 req_b), all free slots are occupied by
    cached blocks (ref_cnt=0, in hash map).  When 2 more are stored (req_c),
    2 LRU blocks from req_a get evicted from the cache to make room.
    """
    # 5 total = 4 usable (null_block takes 1), filling exactly with 4 blocks
    fix = make_scheduler(num_cpu_blocks=5, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    # Fill CPU with 4 blocks: 2 requests x 2 blocks (in LRU insertion order)
    req_a = make_request(num_blocks=2)
    req_b = make_request(num_blocks=2)

    kv_a = _alloc_and_register(fix, req_a, 2)
    kv_b = _alloc_and_register(fix, req_b, 2)
    sched.update_state_after_alloc(req_a, kv_a, num_external_tokens=0)
    sched.update_state_after_alloc(req_b, kv_b, num_external_tokens=0)

    ids_a = kv_a.get_block_ids()
    ids_b = kv_b.get_block_ids()
    sched_out = make_scheduler_output(
        {
            req_a.request_id: 2 * BLOCK_SIZE,
            req_b.request_id: 2 * BLOCK_SIZE,
        },
        new_reqs={
            req_a.request_id: ids_a,
            req_b.request_id: ids_b,
        },
    )
    meta = sched.build_connector_meta(sched_out)
    assert meta.store_event >= 0
    simulate_store_completion(sched, meta.store_event)

    # Verify all 4 blocks are cached in CPU hash map
    for i, bhash in enumerate(req_a.block_hashes[:2]):
        bhash_with_group = make_block_hash_with_group_id(bhash, 0)
        assert (
            sched.cpu_block_pool.cached_block_hash_to_block.get_one_block(
                bhash_with_group
            )
            is not None
        ), f"req_a block {i} should be cached after store"
    for i, bhash in enumerate(req_b.block_hashes[:2]):
        bhash_with_group = make_block_hash_with_group_id(bhash, 0)
        assert (
            sched.cpu_block_pool.cached_block_hash_to_block.get_one_block(
                bhash_with_group
            )
            is not None
        ), f"req_b block {i} should be cached after store"

    # Store 2 more blocks from a new request - must evict 2 LRU blocks (req_a)
    req_c = make_request(num_blocks=2)
    kv_c = _alloc_and_register(fix, req_c, 2)
    sched.update_state_after_alloc(req_c, kv_c, num_external_tokens=0)

    ids_c = kv_c.get_block_ids()
    sched_out2 = make_scheduler_output(
        {req_c.request_id: 2 * BLOCK_SIZE},
        new_reqs={req_c.request_id: ids_c},
    )
    meta2 = sched.build_connector_meta(sched_out2)
    assert meta2.store_event >= 0
    simulate_store_completion(sched, meta2.store_event)

    # req_a hashes should be evicted from CPU (they were LRU)
    for i, bhash in enumerate(req_a.block_hashes[:2]):
        bhash_with_group = make_block_hash_with_group_id(bhash, 0)
        cache_map = sched.cpu_block_pool.cached_block_hash_to_block
        cached = cache_map.get_one_block(bhash_with_group)
        assert cached is None, f"req_a block {i} should have been evicted"

    # req_b and req_c hashes should be present
    for i, bhash in enumerate(req_b.block_hashes[:2]):
        bhash_with_group = make_block_hash_with_group_id(bhash, 0)
        cache_map = sched.cpu_block_pool.cached_block_hash_to_block
        cached = cache_map.get_one_block(bhash_with_group)
        assert cached is not None, f"req_b block {i} should still be cached"

    for i, bhash in enumerate(req_c.block_hashes[:2]):
        bhash_with_group = make_block_hash_with_group_id(bhash, 0)
        cache_map = sched.cpu_block_pool.cached_block_hash_to_block
        cached = cache_map.get_one_block(bhash_with_group)
        assert cached is not None, f"req_c block {i} should still be cached"


# ---------------------------------------------------------------------------
# Test 4: Touched blocks survive eviction
# ---------------------------------------------------------------------------
def test_touched_blocks_survive_eviction() -> None:
    """Touching CPU blocks updates their LRU position, protecting them from eviction."""
    # 5 total = 4 usable (null_block takes 1)
    fix = make_scheduler(num_cpu_blocks=5, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    # Fill CPU with 4 blocks (req_a: 2, req_b: 2) in LRU order
    req_a = make_request(num_blocks=2)
    req_b = make_request(num_blocks=2)

    kv_a = _alloc_and_register(fix, req_a, 2)
    kv_b = _alloc_and_register(fix, req_b, 2)
    sched.update_state_after_alloc(req_a, kv_a, num_external_tokens=0)
    sched.update_state_after_alloc(req_b, kv_b, num_external_tokens=0)

    ids_a = kv_a.get_block_ids()
    ids_b = kv_b.get_block_ids()
    sched_out = make_scheduler_output(
        {
            req_a.request_id: 2 * BLOCK_SIZE,
            req_b.request_id: 2 * BLOCK_SIZE,
        },
        new_reqs={
            req_a.request_id: ids_a,
            req_b.request_id: ids_b,
        },
    )
    meta = sched.build_connector_meta(sched_out)
    simulate_store_completion(sched, meta.store_event)

    # Touch req_a's CPU blocks to make them most-recently-used
    cpu_pool = sched.cpu_block_pool
    for bhash in req_a.block_hashes[:2]:
        bhash_with_group = make_block_hash_with_group_id(bhash, 0)
        cached_blk = cpu_pool.cached_block_hash_to_block.get_one_block(bhash_with_group)
        assert cached_blk is not None
        cpu_pool.touch([cached_blk])
        # Undo touch to return ref_cnt to 0
        # (so it's a free candidate but at MRU position)
        cpu_pool.free_blocks([cached_blk])

    # Now store 2 more blocks; req_b (LRU front) should be evicted, not req_a
    req_c = make_request(num_blocks=2)
    kv_c = _alloc_and_register(fix, req_c, 2)
    sched.update_state_after_alloc(req_c, kv_c, num_external_tokens=0)

    ids_c = kv_c.get_block_ids()
    sched_out2 = make_scheduler_output(
        {req_c.request_id: 2 * BLOCK_SIZE},
        new_reqs={req_c.request_id: ids_c},
    )
    meta2 = sched.build_connector_meta(sched_out2)
    simulate_store_completion(sched, meta2.store_event)

    # req_b should be evicted (LRU), req_a and req_c should survive
    for i, bhash in enumerate(req_b.block_hashes[:2]):
        bhash_with_group = make_block_hash_with_group_id(bhash, 0)
        cached = cpu_pool.cached_block_hash_to_block.get_one_block(bhash_with_group)
        assert cached is None, f"req_b block {i} should have been evicted (it was LRU)"

    for i, bhash in enumerate(req_a.block_hashes[:2]):
        bhash_with_group = make_block_hash_with_group_id(bhash, 0)
        cached = cpu_pool.cached_block_hash_to_block.get_one_block(bhash_with_group)
        assert cached is not None, f"req_a block {i} should survive (was touched/MRU)"


@pytest.mark.parametrize("joint_lookup", [False, True])
def test_gpu_prefix_hit_refreshes_cpu_lru(joint_lookup: bool) -> None:
    """Eager mode: a prefix that hits on GPU keeps its CPU copy at the MRU end."""
    fix = make_scheduler(num_cpu_blocks=5, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler
    manager = KVCacheManager(fix.kv_cache_config, 10000, BLOCK_SIZE, BLOCK_SIZE)
    if joint_lookup:
        fix.gpu_block_pool = manager.block_pool
        sched.bind_gpu_block_pool(manager.block_pool)

    # Fill all 4 usable CPU blocks: req_a is LRU, req_b is MRU.
    req_a = make_request(num_blocks=2)
    req_b = make_request(num_blocks=2)
    kv_a = _alloc_and_register(fix, req_a, 2)
    kv_b = _alloc_and_register(fix, req_b, 2)
    sched.update_state_after_alloc(req_a, kv_a, num_external_tokens=0)
    sched.update_state_after_alloc(req_b, kv_b, num_external_tokens=0)
    meta = sched.build_connector_meta(
        make_scheduler_output(
            {req_a.request_id: 2 * BLOCK_SIZE, req_b.request_id: 2 * BLOCK_SIZE},
            new_reqs={
                req_a.request_id: kv_a.get_block_ids(),
                req_b.request_id: kv_b.get_block_ids(),
            },
        )
    )
    simulate_store_completion(sched, meta.store_event)

    # req_a's prefix is reused and hits entirely on GPU.
    req_a2 = Request(
        request_id="req-a2",
        prompt_token_ids=req_a.prompt_token_ids,
        sampling_params=req_a.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )
    if joint_lookup:
        hit = sched.get_joint_cache_hit(req_a2, manager.coordinator)
        assert hit.num_computed_tokens == 2 * BLOCK_SIZE
        assert not hit.needs_load
    else:
        assert sched.get_num_new_matched_tokens(req_a2, 2 * BLOCK_SIZE) == (0, False)
    sched.update_state_after_alloc(
        req_a2, KVCacheBlocks(blocks=([],)), num_external_tokens=0
    )

    # Storing 2 new blocks evicts the 2 LRU blocks, which are now req_b's.
    req_c = make_request(num_blocks=2)
    kv_c = _alloc_and_register(fix, req_c, 2)
    sched.update_state_after_alloc(req_c, kv_c, num_external_tokens=0)
    meta2 = sched.build_connector_meta(
        make_scheduler_output(
            {req_c.request_id: 2 * BLOCK_SIZE},
            new_reqs={req_c.request_id: kv_c.get_block_ids()},
        )
    )
    simulate_store_completion(sched, meta2.store_event)

    cache_map = sched.cpu_block_pool.cached_block_hash_to_block

    def cpu_cached(req: Request) -> list[bool]:
        return [
            cache_map.get_one_block(make_block_hash_with_group_id(h, 0)) is not None
            for h in req.block_hashes[:2]
        ]

    assert cpu_cached(req_a) == [True, True]
    assert cpu_cached(req_b) == [False, False]
    assert cpu_cached(req_c) == [True, True]


# ---------------------------------------------------------------------------
# Test 5: Preemption no CPU block leak
# ---------------------------------------------------------------------------
def test_preemption_no_cpu_block_leak() -> None:
    """request_finished during in-flight load defers cleanup;
    completes after load done."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    num_blocks = 2

    # First: store blocks to CPU
    req = make_request(num_blocks=num_blocks)
    kv_blocks = _alloc_and_register(fix, req, num_blocks)
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    block_ids = kv_blocks.get_block_ids()
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: block_ids},
    )
    meta = sched.build_connector_meta(sched_out)
    simulate_store_completion(sched, meta.store_event)

    # Create new request with same tokens, check hit
    req2 = Request(
        request_id="req-preempt-load",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert hit_tokens is not None and hit_tokens > 0

    gpu_blocks2 = fix.gpu_block_pool.get_new_blocks(num_blocks)
    kv_blocks2 = KVCacheBlocks(blocks=(gpu_blocks2,))
    sched.update_state_after_alloc(req2, kv_blocks2, num_external_tokens=hit_tokens)

    # Assign load_event via build_connector_meta
    block_ids2 = kv_blocks2.get_block_ids()
    sched_out2 = make_scheduler_output(
        {req2.request_id: 1},
        new_reqs={req2.request_id: block_ids2},
    )
    meta2 = sched.build_connector_meta(sched_out2)
    assert meta2.load_event >= 0

    # Request finishes BEFORE load completes -> deferred
    sched.request_finished(req2, block_ids=[])
    assert req2.request_id in sched._reqs_to_load
    assert sched._reqs_to_load[req2.request_id].finished is True

    # Now simulate load completion -> cleanup fires
    simulate_load_completion(sched, {req2.request_id})
    assert req2.request_id not in sched._reqs_to_load


# ---------------------------------------------------------------------------
# Test 6: Eager store preemption cleanup
# ---------------------------------------------------------------------------
def test_eager_store_preemption_cleanup() -> None:
    """In eager mode, finishing a request during in-flight store defers cleanup."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    num_blocks = 2
    req = make_request(num_blocks=num_blocks)
    kv_blocks = _alloc_and_register(fix, req, num_blocks)
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)

    block_ids = kv_blocks.get_block_ids()
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: block_ids},
    )
    meta = sched.build_connector_meta(sched_out)
    store_event = meta.store_event
    assert store_event >= 0

    # The request gets store_events populated
    assert req.request_id in sched._reqs_to_store
    store_state = sched._reqs_to_store[req.request_id]
    assert store_event in store_state.store_events

    # Finish request while store still in-flight -> deferred
    sched.request_finished(req, block_ids=[])
    assert req.request_id in sched._reqs_to_store
    assert sched._reqs_to_store[req.request_id].finished is True

    # Simulate store completion -> deferred cleanup fires
    simulate_store_completion(sched, store_event)
    assert req.request_id not in sched._reqs_to_store


# ---------------------------------------------------------------------------
# Test 7: In-flight finish deferred cleanup (load variant)
# ---------------------------------------------------------------------------
def test_inflight_finish_deferred_cleanup() -> None:
    """Store, then start a load, request_finished defers,
    load completion fires cleanup."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    num_blocks = 2

    # Store
    req = make_request(num_blocks=num_blocks)
    kv_blocks = _alloc_and_register(fix, req, num_blocks)
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    block_ids = kv_blocks.get_block_ids()
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: block_ids},
    )
    meta = sched.build_connector_meta(sched_out)
    simulate_store_completion(sched, meta.store_event)

    # Load
    req2 = Request(
        request_id="req-inflight-load",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    hit_tokens, _ = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert hit_tokens is not None and hit_tokens > 0

    gpu_blocks2 = fix.gpu_block_pool.get_new_blocks(num_blocks)
    kv_blocks2 = KVCacheBlocks(blocks=(gpu_blocks2,))
    sched.update_state_after_alloc(req2, kv_blocks2, num_external_tokens=hit_tokens)

    block_ids2 = kv_blocks2.get_block_ids()
    sched_out2 = make_scheduler_output(
        {req2.request_id: 1},
        new_reqs={req2.request_id: block_ids2},
    )
    meta2 = sched.build_connector_meta(sched_out2)
    assert meta2.load_event >= 0

    # Finish before load completes
    sched.request_finished(req2, block_ids=[])
    assert req2.request_id in sched._reqs_to_load

    # Simulate load completion -> request removed
    simulate_load_completion(sched, {req2.request_id})
    assert req2.request_id not in sched._reqs_to_load


# ---------------------------------------------------------------------------
# Test 8: Null GPU blocks are skipped in store and load transfer pairs
# ---------------------------------------------------------------------------
def test_multi_group_null_blocks_skipped() -> None:
    """The null block id never appears in store or load pairs.

    A null block-table slot whose hash is still cached on the GPU is stored
    from the cached block instead; the null block itself is never copied.
    """
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, num_groups=1, lazy=False)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool

    num_blocks = 2
    req = make_request(num_blocks=num_blocks)

    # Allocate real blocks (with hashes) and use the null_block as a placeholder
    gpu_blocks = _allocate_gpu_blocks(gpu_pool, req, num_blocks, group_id=0)
    null_block = gpu_pool.null_block

    # Mix: [real_block, null_block] — null_block has no hash, should be skipped
    mixed_blocks = [gpu_blocks[0], null_block]
    kv_blocks = KVCacheBlocks(blocks=(mixed_blocks,))
    req.num_computed_tokens = num_blocks * BLOCK_SIZE
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)

    block_ids = kv_blocks.get_block_ids()
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: block_ids},
    )
    meta = sched.build_connector_meta(sched_out)

    # Null block's ID should NOT appear in store_gpu_blocks
    null_block_id = null_block.block_id
    assert null_block_id not in meta.store_gpu_blocks, (
        f"Null block id {null_block_id} should not appear in store transfer pairs"
    )

    # The nulled slot's hash is still cached on the GPU, so that block is
    # recovered from the pool and stored alongside the real one.
    assert len(meta.store_gpu_blocks) == 2
    assert gpu_blocks[0].block_id in meta.store_gpu_blocks
    assert gpu_blocks[1].block_id in meta.store_gpu_blocks

    # Complete the store
    assert meta.store_event >= 0
    simulate_store_completion(sched, meta.store_event)

    # Create matching request and get load hit
    req2 = Request(
        request_id="req-null-load",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert hit_tokens == 2 * BLOCK_SIZE
    assert is_async is True

    # Allocate new GPU blocks for the load
    gpu_blocks2 = gpu_pool.get_new_blocks(2)
    kv_blocks2 = KVCacheBlocks(blocks=(gpu_blocks2,))
    sched.update_state_after_alloc(req2, kv_blocks2, num_external_tokens=hit_tokens)

    sched_out2 = make_scheduler_output({req2.request_id: 1})
    meta2 = sched.build_connector_meta(sched_out2)

    # Null block's ID should NOT appear in load_gpu_blocks
    assert null_block_id not in meta2.load_gpu_blocks, (
        f"Null block id {null_block_id} should not appear in load transfer pairs"
    )


# ---------------------------------------------------------------------------
# Test 8b: Non-prefix-cacheable scratch groups take no part in store or load
# ---------------------------------------------------------------------------
def test_scratch_group_excluded_from_store_and_load() -> None:
    """A scratch group (GLM-5.3-Flash kpool tail) is never stored or loaded.

    Its single per-request block carries no hash, so the store must offload
    only the attention blocks and the load must pair only attention blocks.
    """
    fix = make_scheduler(
        num_cpu_blocks=8,
        num_gpu_blocks=16,
        kv_cache_config=_make_scratch_kv_cache_config(16),
    )
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    num_blocks = 2

    req = make_request(num_blocks=num_blocks)
    fa_blocks = _allocate_gpu_blocks(gpu_pool, req, num_blocks, group_id=0)
    scratch_block = gpu_pool.get_new_blocks(1)
    kv_blocks = KVCacheBlocks(blocks=(fa_blocks, scratch_block))
    req.num_computed_tokens = num_blocks * BLOCK_SIZE
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: kv_blocks.get_block_ids()},
    )
    meta = sched.build_connector_meta(sched_out)
    assert sorted(meta.store_gpu_blocks) == sorted(b.block_id for b in fa_blocks)
    simulate_store_completion(sched, meta.store_event)

    req2 = Request(
        request_id="req-scratch-load",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert hit_tokens == num_blocks * BLOCK_SIZE
    assert is_async is True

    fa_blocks2 = gpu_pool.get_new_blocks(num_blocks)
    scratch_block2 = gpu_pool.get_new_blocks(1)
    kv_blocks2 = KVCacheBlocks(blocks=(fa_blocks2, scratch_block2))
    sched.update_state_after_alloc(req2, kv_blocks2, num_external_tokens=hit_tokens)
    sched_out2 = make_scheduler_output(
        {req2.request_id: 1},
        new_reqs={req2.request_id: kv_blocks2.get_block_ids()},
    )
    meta2 = sched.build_connector_meta(sched_out2)
    assert sorted(meta2.load_gpu_blocks) == sorted(b.block_id for b in fa_blocks2)
    assert len(meta2.load_cpu_blocks) == num_blocks


# ---------------------------------------------------------------------------
# Test 9: Chunked prefill accumulates block_ids across steps
# ---------------------------------------------------------------------------
def test_chunked_prefill_reads_live_block_ids() -> None:
    """With chunked prefill, block IDs accumulate across scheduler steps.
    _prepare_eager_store_specs reads block IDs from scheduler_output via
    yield_req_data, so the store should reflect the updated (larger) block
    list, not a stale snapshot."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    num_blocks = 4
    req = make_request(num_blocks=num_blocks)

    # First chunk: allocate 2 blocks
    kv_blocks_first = _alloc_and_register(fix, req, 2)
    sched.update_state_after_alloc(req, kv_blocks_first, num_external_tokens=0)

    assert req.request_id in sched._reqs_to_store
    # Should still be exactly 1 entry in _reqs_to_store
    assert list(sched._reqs_to_store.keys()).count(req.request_id) == 1

    # Build connector meta with 2 blocks — stores the first 2
    ids_first = kv_blocks_first.get_block_ids()
    sched_out1 = make_scheduler_output(
        {req.request_id: 2 * BLOCK_SIZE},
        new_reqs={req.request_id: ids_first},
    )
    meta1 = sched.build_connector_meta(sched_out1)
    assert meta1.store_event >= 0
    assert len(meta1.store_gpu_blocks) == 2
    simulate_store_completion(sched, meta1.store_event)

    # Second chunk: allocate 4 blocks total (2 new ones)
    kv_blocks_second = _alloc_and_register(fix, req, num_blocks)
    # update_state_after_alloc is idempotent for store registration
    sched.update_state_after_alloc(req, kv_blocks_second, num_external_tokens=0)

    # Still exactly 1 entry
    assert list(sched._reqs_to_store.keys()).count(req.request_id) == 1

    # The second chunk's NEW block IDs (positions 2,3) are passed as
    # cached_req_new_blocks. The full block_ids include both old and new,
    # but yield_req_data only appends the new_block_ids for cached reqs.
    ids_second_full = kv_blocks_second.get_block_ids()
    # New blocks are those beyond the first chunk
    new_block_ids = tuple(ids_second_full[g][2:] for g in range(len(ids_second_full)))
    sched_out2 = make_scheduler_output(
        {req.request_id: 2 * BLOCK_SIZE},
        cached_req_new_blocks={req.request_id: new_block_ids},
    )
    meta2 = sched.build_connector_meta(sched_out2)
    assert meta2.store_event >= 0
    # Only the 2 NEW blocks should be stored (first 2 already done)
    assert len(meta2.store_gpu_blocks) == 2


@pytest.mark.parametrize("same_output", [False, True])
def test_eager_store_resets_block_cursor_after_preemption(same_output: bool) -> None:
    """A resumed request stores its confirmed tail after preemption."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=8, lazy=False)
    sched = fix.scheduler
    req = make_request(num_blocks=3)

    initial_blocks = _alloc_and_register(fix, req, num_blocks=2)
    sched.update_state_after_alloc(req, initial_blocks, num_external_tokens=0)
    initial_output = make_scheduler_output(
        {req.request_id: 2 * BLOCK_SIZE},
        new_reqs={req.request_id: initial_blocks.get_block_ids()},
    )
    initial_meta = sched.build_connector_meta(initial_output)
    assert len(initial_meta.store_gpu_blocks) == 2
    simulate_store_completion(sched, initial_meta.store_event)

    if not same_output:
        preemption_output = make_scheduler_output({})
        preemption_output.preempted_req_ids = {req.request_id}
        sched.build_connector_meta(preemption_output)
    fix.gpu_block_pool.free_blocks(initial_blocks.blocks[0])

    resumed_blocks = _alloc_and_register(fix, req, num_blocks=3)
    sched.update_state_after_alloc(req, resumed_blocks, num_external_tokens=0)
    resumed_output = make_scheduler_output(
        {req.request_id: 3 * BLOCK_SIZE},
        new_reqs={req.request_id: resumed_blocks.get_block_ids()},
    )
    if same_output:
        resumed_output.preempted_req_ids = {req.request_id}

    resumed_meta = sched.build_connector_meta(resumed_output)
    assert resumed_meta.store_gpu_blocks == [resumed_blocks.blocks[0][2].block_id]


def test_eager_store_streaming_session_stores_new_chunks() -> None:
    """A resumed streaming session is rescheduled as a new request carrying
    its full block table without being preempted. The accumulated block IDs
    must be replaced, not extended, so the new chunk's blocks get stored."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=8, lazy=False)
    sched = fix.scheduler
    req = make_request(num_blocks=4)

    gpu_blocks = fix.gpu_block_pool.get_new_blocks(2)
    fix.gpu_block_pool.cache_full_blocks(req, gpu_blocks, 0, 2, BLOCK_SIZE, 0)
    req.num_computed_tokens = 2 * BLOCK_SIZE
    first_turn = KVCacheBlocks(blocks=(gpu_blocks,))
    sched.update_state_after_alloc(req, first_turn, num_external_tokens=0)
    first_meta = sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: 2 * BLOCK_SIZE},
            new_reqs={req.request_id: first_turn.get_block_ids()},
        )
    )
    assert len(first_meta.store_gpu_blocks) == 2
    simulate_store_completion(sched, first_meta.store_event)

    # The paused session keeps its blocks and grows by a new chunk.
    gpu_blocks = gpu_blocks + fix.gpu_block_pool.get_new_blocks(2)
    fix.gpu_block_pool.cache_full_blocks(req, gpu_blocks, 2, 4, BLOCK_SIZE, 0)
    req.num_computed_tokens = 4 * BLOCK_SIZE
    second_turn = KVCacheBlocks(blocks=(gpu_blocks,))
    sched.update_state_after_alloc(req, second_turn, num_external_tokens=0)
    second_meta = sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: 2 * BLOCK_SIZE},
            new_reqs={req.request_id: second_turn.get_block_ids()},
        )
    )
    assert second_meta.store_gpu_blocks == [b.block_id for b in gpu_blocks[2:]]


# ---------------------------------------------------------------------------
# Test 10: Partial GPU prefix hit + CPU load + new compute blocks
# ---------------------------------------------------------------------------
def test_partial_gpu_prefix_plus_cpu_load() -> None:
    """When GPU has a prefix cache hit for the first N blocks, CPU has a
    hit for the next M blocks, and there are P new blocks needing fresh
    compute, the block layout is:

        | comp (N) | ext_comp (M) | new (P) |

    External blocks sit in the middle — not at the beginning or end.
    The load path must target hashes at positions [N, N+M).

    Request: 6 blocks (0..5).
    - Store all 6 to CPU.
    - New request: GPU prefix cache hits blocks 0,1 (hashed).
      CPU hits blocks 2,3. Blocks 4,5 are new (need compute).
    - update_state_after_alloc receives 6 GPU blocks:
      [0,1] hashed (comp), [2,3] unhashed (ext_comp), [4,5] unhashed (new).
    - Load must target hash positions 2,3.
    """
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool

    num_blocks = 6
    req = make_request(num_blocks=num_blocks)

    # Store all 6 blocks to CPU via eager store.
    kv_blocks = _alloc_and_register(fix, req, num_blocks)
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    block_ids = kv_blocks.get_block_ids()
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: block_ids},
    )
    meta = sched.build_connector_meta(sched_out)
    assert meta.store_event >= 0
    simulate_store_completion(sched, meta.store_event)

    # New request with same tokens — but only partial GPU prefix hit.
    req2 = Request(
        request_id="req-partial-gpu",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )

    # GPU prefix cache hits the first 2 blocks.
    gpu_local_computed = 2 * BLOCK_SIZE
    hit_tokens, is_async = sched.get_num_new_matched_tokens(
        req2, num_computed_tokens=gpu_local_computed
    )
    # CPU has all 6 blocks stored. make_request pads num_tokens by +1, so
    # the manager's num_tokens - 1 cap leaves all full blocks intact:
    # remaining hashable range = 6 - 2 = 4 blocks, all hit.
    num_cpu_hit_blocks = 4
    assert hit_tokens == num_cpu_hit_blocks * BLOCK_SIZE, (
        f"Expected {num_cpu_hit_blocks * BLOCK_SIZE} CPU hit tokens, got {hit_tokens}"
    )
    assert is_async is True

    # Simulate what the real scheduler does: only accept 2 of the 4 CPU hit
    # blocks as external (e.g. due to budget constraints), leaving 2 new
    # blocks for fresh compute.
    num_ext_blocks = 2
    num_new_blocks = 2
    external_tokens = num_ext_blocks * BLOCK_SIZE

    # Build block list matching real layout: | comp(2) | ext_comp(2) | new(2) |
    # comp: GPU prefix cache hit — blocks with hashes
    gpu_comp = _allocate_gpu_blocks(gpu_pool, req2, 2, group_id=0)
    # ext_comp + new: freshly allocated, no hashes
    gpu_ext_and_new = gpu_pool.get_new_blocks(num_ext_blocks + num_new_blocks)
    all_gpu_blocks = gpu_comp + gpu_ext_and_new
    kv_blocks2 = KVCacheBlocks(blocks=(all_gpu_blocks,))

    # Critical call: with 2 hashed comp blocks and 2 external tokens worth
    # of blocks, the manager must derive skipped=2 and load hashes [2,3].
    sched.update_state_after_alloc(
        req2, kv_blocks2, num_external_tokens=external_tokens
    )

    block_ids2 = kv_blocks2.get_block_ids()
    sched_out2 = make_scheduler_output(
        {req2.request_id: num_new_blocks * BLOCK_SIZE},
        new_reqs={req2.request_id: block_ids2},
    )
    meta2 = sched.build_connector_meta(sched_out2)
    assert meta2.load_event >= 0, "Expected a load event for partial GPU + CPU hit"
    assert len(meta2.load_gpu_blocks) == num_ext_blocks
    assert len(meta2.load_cpu_blocks) == num_ext_blocks

    # Verify the load targets the ext_comp GPU blocks (positions 2,3),
    # not the comp blocks (0,1) or new blocks (4,5).
    ext_block_ids = [b.block_id for b in gpu_ext_and_new[:num_ext_blocks]]
    for bid in meta2.load_gpu_blocks:
        assert bid in ext_block_ids, (
            f"Load GPU block {bid} should be an ext_comp block, not a comp or new block"
        )


@pytest.mark.parametrize(
    "local_tokens,cached_chunk_blocks,expected_external_tokens",
    [(0, 4, 64), (0, 5, 80), (16, 4, 0), (16, 5, 0), (64, 4, 0), (64, 5, 16)],
)
def test_chunked_local_cpu_lookup_requires_chunk_aligned_prefix(
    local_tokens: int, cached_chunk_blocks: int, expected_external_tokens: int
) -> None:
    """Recompute suffixes whose relative and absolute chunk boundaries differ."""
    config = _make_kv_cache_config(num_blocks=32, num_groups=2)
    config.kv_cache_groups[1].kv_cache_spec = ChunkedLocalAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
        attention_chunk_size=64,
    )
    fix = make_scheduler(num_cpu_blocks=32, kv_cache_config=config)
    scheduler = fix.scheduler
    request = make_request(num_blocks=5)
    pool = scheduler.cpu_block_pool
    cached = _allocate_gpu_blocks(pool, request, 5, group_id=0)
    cached += _allocate_gpu_blocks(pool, request, cached_chunk_blocks, group_id=1)
    pool.free_blocks(cached)
    free_before_lookup = pool.get_num_free_blocks()

    assert scheduler.get_num_new_matched_tokens(request, local_tokens) == (
        expected_external_tokens,
        expected_external_tokens > 0,
    )

    scheduler.request_finished(request, [])
    assert pool.get_num_free_blocks() == free_before_lookup


# ---------------------------------------------------------------------------
# Test 11: TOCTOU between Phase A and Phase B (regression for #39702)
# ---------------------------------------------------------------------------
def test_toctou_cpu_hit_evicted_between_phases_no_crash() -> None:
    """Regression for vllm-project/vllm#39702.

    When ``get_num_new_matched_tokens`` (Phase A) reports a CPU cache hit
    of ``N`` tokens but ``update_state_after_alloc`` (Phase B) runs after
    other requests have caused LRU eviction of those exact blocks, the
    second ``find_longest_cache_hit`` call returns 0 while
    ``num_external_tokens`` is still ``N``, triggering
    ``AssertionError: Expected N hit tokens, got 0``.

    Setup: ``num_cpu_blocks=5`` (4 usable; null_block takes 1).
        1. Store req_a's 2 blocks to CPU. CPU: [a0, a1, _, _].
        2. Phase A on req_b (same prompt as req_a) reports a 2-block hit.
           Without the fix this does NOT pin a0/a1 — they remain at LRU front.
        3. Store req_c (2) + req_d (2) — 4 more blocks into 4 slots. With
           a0/a1 unpinned and at LRU front, they get evicted. CPU: [c0, c1,
           d0, d1].
        4. Phase B on req_b: re-searches the CPU coordinator, finds 0
           cached hashes, asserts.

    After the fix, Phase A pins the hit blocks so step 3 evicts req_c's
    blocks instead, and Phase B reads the cached ``(cpu_hit_blocks,
    hit_length)`` tuple without re-searching.
    """
    # 5 total = 4 usable (null_block takes 1)
    fix = make_scheduler(num_cpu_blocks=5, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler

    # --- Step 1: Store req_a's 2 blocks to CPU cache ---
    req_a = make_request(num_blocks=2)
    kv_a = _alloc_and_register(fix, req_a, 2)
    sched.update_state_after_alloc(req_a, kv_a, num_external_tokens=0)
    sched_out_a = make_scheduler_output(
        {req_a.request_id: 2 * BLOCK_SIZE},
        new_reqs={req_a.request_id: kv_a.get_block_ids()},
    )
    meta_a = sched.build_connector_meta(sched_out_a)
    assert meta_a.store_event >= 0
    simulate_store_completion(sched, meta_a.store_event)

    # --- Step 2: Phase A — req_b (same prompt as req_a) reports a CPU hit ---
    req_b = Request(
        request_id="req-b-toctou",
        prompt_token_ids=req_a.prompt_token_ids,
        sampling_params=req_a.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req_a._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(
        req_b, num_computed_tokens=0
    )
    assert hit_tokens == 2 * BLOCK_SIZE, (
        f"Phase A should report 2 blocks of CPU hit, got {hit_tokens}"
    )
    assert is_async is True

    # --- Step 3: TOCTOU window — fill CPU cache so LRU evicts req_a's blocks
    # (in production this corresponds to other concurrent requests landing
    # between Phase A and Phase B for req_b). 4 usable slots, req_a occupies 2;
    # req_c (2) + req_d (2) require evicting 2 LRU blocks. ---
    req_c = make_request(num_blocks=2)
    req_d = make_request(num_blocks=2)
    kv_c = _alloc_and_register(fix, req_c, 2)
    kv_d = _alloc_and_register(fix, req_d, 2)
    sched.update_state_after_alloc(req_c, kv_c, num_external_tokens=0)
    sched.update_state_after_alloc(req_d, kv_d, num_external_tokens=0)
    sched_out_pressure = make_scheduler_output(
        {
            req_c.request_id: 2 * BLOCK_SIZE,
            req_d.request_id: 2 * BLOCK_SIZE,
        },
        new_reqs={
            req_c.request_id: kv_c.get_block_ids(),
            req_d.request_id: kv_d.get_block_ids(),
        },
    )
    meta_pressure = sched.build_connector_meta(sched_out_pressure)
    assert meta_pressure.store_event >= 0
    simulate_store_completion(sched, meta_pressure.store_event)

    # --- Step 4: Phase B — must not crash ---
    # Before fix: AssertionError: Expected 32 hit tokens, got 0
    # After fix: Phase A pinned the hits → Step 3 evicted req_c instead,
    # Phase B consumes the cached (cpu_hit_blocks, hit_length) tuple.
    gpu_blocks_b = fix.gpu_block_pool.get_new_blocks(2)
    kv_blocks_b = KVCacheBlocks(blocks=(gpu_blocks_b,))
    sched.update_state_after_alloc(req_b, kv_blocks_b, num_external_tokens=hit_tokens)

    # --- Step 5: with the fix, the load is queued correctly ---
    sched_out_b = make_scheduler_output(
        {req_b.request_id: 1},
        new_reqs={req_b.request_id: kv_blocks_b.get_block_ids()},
    )
    meta_b = sched.build_connector_meta(sched_out_b)
    assert meta_b.load_event >= 0, (
        "Phase B should queue a load event using the pinned CPU hit blocks"
    )
    assert len(meta_b.load_gpu_blocks) == 2
    assert len(meta_b.load_cpu_blocks) == 2


# ---------------------------------------------------------------------------
# Test 12: Reset with pending eager stores waits for completion
# ---------------------------------------------------------------------------
def test_reset_pending_eager_stores() -> None:
    """Eager mode: reset() abandons in-flight stores until they complete."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool

    num_blocks = 2
    req = make_request(num_blocks=num_blocks)

    kv_blocks = _alloc_and_register(fix, req, num_blocks)
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    block_ids = kv_blocks.get_block_ids()
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: block_ids},
    )

    meta = sched.build_connector_meta(sched_out)
    assert meta.store_event >= 0
    assert len(sched._store_event_to_blocks) > 0

    # GPU blocks should have elevated ref_cnt from touch()
    for bid in meta.store_gpu_blocks:
        assert gpu_pool.blocks[bid].ref_cnt > 0

    # Free the request's own block refs (simulates preemption)
    gpu_pool.free_blocks(gpu_pool.blocks[bid] for bid in block_ids[0])

    # Reset should keep DMA refs pinned until the worker reports completion.
    assert sched.reset() is False
    assert len(sched._store_event_to_blocks) == 0
    assert len(sched._abandoned_store_event_to_blocks) == 1
    assert len(sched._reqs_to_store) == 0
    assert len(sched._store_event_to_reqs) == 0

    num_used = gpu_pool.num_gpu_blocks - gpu_pool.get_num_free_blocks()
    assert num_used > 1

    simulate_store_completion(sched, meta.store_event)
    assert len(sched._abandoned_store_event_to_blocks) == 0

    # All GPU blocks should now be free (ref_cnt == 0) except null block
    num_used = gpu_pool.num_gpu_blocks - gpu_pool.get_num_free_blocks()
    assert num_used == 1, f"Expected only null block in use, got {num_used}"

    # GPU prefix cache reset should now succeed
    assert gpu_pool.reset_prefix_cache() is True
    assert sched.reset() is True


# ---------------------------------------------------------------------------
# Test 13: Reset with pending lazy stores waits for completion
# ---------------------------------------------------------------------------
def test_reset_pending_lazy_stores() -> None:
    """Lazy mode: reset() abandons in-flight stores until they complete."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=8, lazy=True)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool

    num_blocks = 2
    req = make_request(num_blocks=num_blocks)

    # Allocate, hash, and free — blocks move to free queue with hashes
    gpu_blocks = _allocate_gpu_blocks(gpu_pool, req, num_blocks, group_id=0)
    gpu_pool.free_blocks(gpu_blocks)

    # Push hashed blocks to LRU head
    fillers = _flush_old_blocks_to_lru_head(gpu_pool, num_filler_blocks=5)

    # Lazy scanner offloads old hashed blocks
    sched_out = make_scheduler_output({})
    meta = sched.build_connector_meta(sched_out)
    assert meta.store_event >= 0
    assert len(sched._store_event_to_blocks) > 0

    gpu_pool.free_blocks(fillers)

    # Reset should keep DMA refs pinned until the worker reports completion.
    assert sched.reset() is False
    assert len(sched._store_event_to_blocks) == 0
    assert len(sched._abandoned_store_event_to_blocks) == 1

    simulate_store_completion(sched, meta.store_event)
    assert len(sched._abandoned_store_event_to_blocks) == 0
    assert sched.reset() is True

    # No CPU cache hits after reset
    req2 = Request(
        request_id="req-after-lazy-reset",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    hit_tokens, _ = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert hit_tokens == 0, "CPU cache should be empty after reset"


@pytest.mark.parametrize("num_groups", [1, 2])
@pytest.mark.parametrize("lazy", [False, True])
def test_reset_releases_pending_cpu_hits(num_groups: int, lazy: bool) -> None:
    """A lookup awaiting GPU allocation must not prevent a cache reset."""
    fix = make_scheduler(num_groups=num_groups, lazy=lazy)
    sched = fix.scheduler
    req = make_request(num_blocks=2)
    cpu_blocks = []
    for group_id in range(num_groups):
        cpu_blocks.extend(
            _allocate_gpu_blocks(sched.cpu_block_pool, req, 2, group_id=group_id)
        )
    sched.cpu_block_pool.free_blocks(cpu_blocks)

    assert sched.get_num_new_matched_tokens(req, 0) == (2 * BLOCK_SIZE, True)
    assert all(block.ref_cnt == 1 for block in cpu_blocks)
    assert not sched._reqs_to_load

    assert sched.reset()
    assert all(block.ref_cnt == 0 for block in cpu_blocks)
    assert not sched._pending_cpu_hits
    assert sched.get_num_new_matched_tokens(req, 0) == (0, False)
    assert sched.reset()


# ---------------------------------------------------------------------------
# Test 14: Reset with pending loads waits for completion
# ---------------------------------------------------------------------------
def test_reset_pending_loads() -> None:
    """reset() abandons in-flight loads until they complete."""
    fix = make_scheduler(num_cpu_blocks=8, num_gpu_blocks=16, lazy=False)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool

    num_blocks = 2

    # First store blocks to CPU
    req = make_request(num_blocks=num_blocks)
    kv_blocks = _alloc_and_register(fix, req, num_blocks)
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    block_ids = kv_blocks.get_block_ids()
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: block_ids},
    )
    meta = sched.build_connector_meta(sched_out)
    simulate_store_completion(sched, meta.store_event)

    # Start a load — CPU cache hit
    req2 = Request(
        request_id="req-load-reset",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert hit_tokens is not None and hit_tokens > 0

    gpu_blocks2 = gpu_pool.get_new_blocks(num_blocks)
    kv_blocks2 = KVCacheBlocks(blocks=(gpu_blocks2,))
    sched.update_state_after_alloc(req2, kv_blocks2, num_external_tokens=hit_tokens)

    block_ids2 = kv_blocks2.get_block_ids()
    sched_out2 = make_scheduler_output(
        {req2.request_id: 1},
        new_reqs={req2.request_id: block_ids2},
    )
    meta2 = sched.build_connector_meta(sched_out2)
    assert meta2.load_event >= 0
    assert req2.request_id in sched._reqs_to_load

    # Free request block refs (simulates preemption)
    gpu_pool.free_blocks(gpu_pool.blocks[bid] for bid in block_ids[0])
    gpu_pool.free_blocks(gpu_pool.blocks[bid] for bid in block_ids2[0])

    # Reset should keep load touch refs until the worker reports completion.
    assert sched.reset() is False
    assert len(sched._reqs_to_load) == 0
    assert len(sched._abandoned_reqs_to_load) == 1
    assert len(sched._load_event_to_reqs) == 1

    num_used = gpu_pool.num_gpu_blocks - gpu_pool.get_num_free_blocks()
    assert num_used > 1

    simulate_load_completion(sched, {req2.request_id})
    assert len(sched._abandoned_reqs_to_load) == 0
    assert len(sched._load_event_to_reqs) == 0
    assert sched.reset() is True

    # All GPU blocks free
    num_used = gpu_pool.num_gpu_blocks - gpu_pool.get_num_free_blocks()
    assert num_used == 1, f"Expected only null block in use, got {num_used}"


def _make_cp_vllm_config(
    dcp_world_size: int = 1,
    pcp_world_size: int = 1,
) -> VllmConfig:
    """VllmConfig with context-parallel sizes set for scheduler-only tests."""
    cfg = _make_vllm_config()

    cfg.parallel_config.decode_context_parallel_size = dcp_world_size
    cfg.parallel_config.prefill_context_parallel_size = pcp_world_size
    return cfg


def _make_cp_scheduler(
    *,
    dcp_world_size: int = 1,
    pcp_world_size: int = 1,
    num_cpu_blocks: int = 8,
    num_gpu_blocks: int = 16,
    lazy: bool = False,
) -> SchedulerFixture:
    """Build a SimpleCPUOffloadScheduler with DCP-scaled block size."""
    virtual_block_size = BLOCK_SIZE * dcp_world_size

    kv_cache_config = _make_kv_cache_config(num_gpu_blocks)
    vllm_config = _make_cp_vllm_config(dcp_world_size, pcp_world_size)
    cpu_capacity_bytes = _BYTES_PER_BLOCK * num_cpu_blocks

    sched = SimpleCPUOffloadScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        cpu_capacity_bytes=cpu_capacity_bytes,
        scheduler_block_size=virtual_block_size,
        hash_block_size=virtual_block_size,
        lazy_offload=lazy,
    )

    gpu_block_pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=True,
        hash_block_size=virtual_block_size,
    )
    sched.bind_gpu_block_pool(gpu_block_pool)

    return SchedulerFixture(
        scheduler=sched,
        gpu_block_pool=gpu_block_pool,
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
    )


def _make_cp_request(
    num_blocks: int,
    virtual_block_size: int,
    request_id: str | None = None,
) -> Request:
    """Create a request whose block hashes are computed at the virtual
    (CP-scaled) block size, matching what the real scheduler does.
    """
    global _req_counter
    _req_counter += 1
    if request_id is None:
        request_id = f"req-cp-{_req_counter}"

    num_tokens = num_blocks * virtual_block_size + 1
    start = _req_counter * 10000
    prompt_token_ids = list(range(start, start + num_tokens))
    sampling_params = SamplingParams(max_tokens=1)

    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        sampling_params=sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(virtual_block_size, sha256),
    )


def _allocate_cp_gpu_blocks(
    gpu_block_pool: BlockPool,
    request: Request,
    num_blocks: int,
    virtual_block_size: int,
    group_id: int = 0,
) -> list:
    """Allocate GPU blocks and cache them using the CP-scaled block size."""
    blocks = gpu_block_pool.get_new_blocks(num_blocks)
    num_full = min(num_blocks, len(request.block_hashes))
    if num_full > 0:
        gpu_block_pool.cache_full_blocks(
            request=request,
            blocks=blocks,
            num_cached_blocks=0,
            num_full_blocks=num_full,
            block_size=virtual_block_size,
            kv_cache_group_id=group_id,
        )
    return blocks


# ---------------------------------------------------------------------------
# Test 15: CP block size scaling is correct
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "dcp_world_size, pcp_world_size",
    [
        (2, 1),  # DCP only
        (1, 2),  # PCP only
        (2, 2),  # DCP + PCP
    ],
)
def test_cp_block_size_scaling(dcp_world_size: int, pcp_world_size: int) -> None:
    """Verify block size scaling follows DCP ownership."""
    fix = _make_cp_scheduler(
        dcp_world_size=dcp_world_size, pcp_world_size=pcp_world_size
    )
    sched = fix.scheduler

    assert sched.cp_world_size == dcp_world_size
    assert sched.block_size == BLOCK_SIZE * dcp_world_size


# ---------------------------------------------------------------------------
# Test 16: CP eager store-and-load roundtrip
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "dcp_world_size, pcp_world_size",
    [
        (2, 1),
        (1, 2),
    ],
)
def test_cp_eager_store_and_load_roundtrip(
    dcp_world_size: int, pcp_world_size: int
) -> None:
    """With CP enabled, store blocks to CPU and reload them for a new request
    with matching tokens.  Verifies that hash matching and transfer-pair
    construction work with the virtual block size."""
    fix = _make_cp_scheduler(
        dcp_world_size=dcp_world_size,
        pcp_world_size=pcp_world_size,
        num_cpu_blocks=8,
        num_gpu_blocks=16,
        lazy=False,
    )
    sched = fix.scheduler
    vbs = BLOCK_SIZE * dcp_world_size

    num_blocks = 2
    req = _make_cp_request(num_blocks, vbs)

    # Allocate GPU blocks and register hashes
    gpu_blocks = _allocate_cp_gpu_blocks(fix.gpu_block_pool, req, num_blocks, vbs)
    kv_blocks = KVCacheBlocks(blocks=(gpu_blocks,))
    req.num_computed_tokens = num_blocks * vbs
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)

    block_ids = kv_blocks.get_block_ids()
    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * vbs},
        new_reqs={req.request_id: block_ids},
    )

    meta = sched.build_connector_meta(sched_out)
    assert meta.store_event >= 0, "Expected a store event"
    assert len(meta.store_gpu_blocks) == num_blocks
    assert len(meta.store_cpu_blocks) == num_blocks
    simulate_store_completion(sched, meta.store_event)

    # New request with same tokens — should get a full CPU cache hit.
    req2 = Request(
        request_id="req-cp-load",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )

    hit_tokens, is_async = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert hit_tokens == num_blocks * vbs
    assert is_async is True

    # Allocate fresh GPU blocks for the load.
    gpu_blocks2 = fix.gpu_block_pool.get_new_blocks(num_blocks)
    kv_blocks2 = KVCacheBlocks(blocks=(gpu_blocks2,))
    sched.update_state_after_alloc(req2, kv_blocks2, num_external_tokens=hit_tokens)

    sched_out2 = make_scheduler_output(
        {req2.request_id: 1},
        new_reqs={req2.request_id: kv_blocks2.get_block_ids()},
    )
    meta2 = sched.build_connector_meta(sched_out2)
    assert meta2.load_event >= 0, "Expected a load event"
    assert len(meta2.load_gpu_blocks) == num_blocks
    assert len(meta2.load_cpu_blocks) == num_blocks


# ---------------------------------------------------------------------------
# Test 18: CP store and load use effective block size
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "dcp_world_size, pcp_world_size",
    [
        (2, 1),
        (1, 2),
        (2, 2),
    ],
)
def test_cp_effective_block_size_store_and_load(
    dcp_world_size: int, pcp_world_size: int
) -> None:
    """Verify store/load physical block counts scale with DCP, not PCP."""
    fix = _make_cp_scheduler(
        dcp_world_size=dcp_world_size, pcp_world_size=pcp_world_size
    )
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    vbs = BLOCK_SIZE * dcp_world_size
    expected_blocks = 1

    # Store one DCP-scaled logical block worth of tokens.
    req = _make_cp_request(num_blocks=2, virtual_block_size=vbs)
    gpu_blocks = _allocate_cp_gpu_blocks(gpu_pool, req, 2, vbs)
    kv = KVCacheBlocks(blocks=(gpu_blocks,))
    req.num_computed_tokens = vbs
    sched.update_state_after_alloc(req, kv, num_external_tokens=0)
    m1 = sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: vbs},
            new_reqs={req.request_id: kv.get_block_ids()},
        )
    )
    assert len(m1.store_gpu_blocks) == expected_blocks
    assert len(m1.store_cpu_blocks) == expected_blocks
    simulate_store_completion(sched, m1.store_event)

    # Load one DCP-scaled logical block from a two-block CPU hit.
    req2 = _make_cp_request(num_blocks=2, virtual_block_size=vbs)
    kv2 = KVCacheBlocks(blocks=(_allocate_cp_gpu_blocks(gpu_pool, req2, 2, vbs),))
    req2.num_computed_tokens = 2 * vbs
    sched.update_state_after_alloc(req2, kv2, num_external_tokens=0)
    m2 = sched.build_connector_meta(
        make_scheduler_output(
            {req2.request_id: 2 * vbs},
            new_reqs={req2.request_id: kv2.get_block_ids()},
        )
    )
    simulate_store_completion(sched, m2.store_event)

    req3 = Request(
        request_id="req-cp-partial-load",
        prompt_token_ids=req2.prompt_token_ids,
        sampling_params=req2.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req2._block_hasher,
    )
    hit, _ = sched.get_num_new_matched_tokens(req3, num_computed_tokens=0)
    assert hit == 2 * vbs

    kv3 = KVCacheBlocks(blocks=(gpu_pool.get_new_blocks(expected_blocks),))
    sched.update_state_after_alloc(req3, kv3, num_external_tokens=vbs)
    m3 = sched.build_connector_meta(
        make_scheduler_output(
            {req3.request_id: vbs},
            new_reqs={req3.request_id: kv3.get_block_ids()},
        )
    )
    assert m3.load_event >= 0
    assert len(m3.load_gpu_blocks) == expected_blocks
    assert len(m3.load_cpu_blocks) == expected_blocks
    assert m3.load_gpu_blocks == [kv3.get_block_ids()[0][0]]


# ---------------------------------------------------------------------------
# Test 17: CP lazy target blocks are scaled correctly
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cp_world_size", [1, 2, 4])
def test_cp_lazy_target_blocks_scaling(cp_world_size: int) -> None:
    """_estimate_lazy_target_blocks returns fewer blocks when cp_world_size > 1
    because each virtual block covers more tokens."""
    kv_cache_config = _make_kv_cache_config(num_blocks=16)
    max_batched = 64

    target_base = SimpleCPUOffloadScheduler._estimate_lazy_target_blocks(
        kv_cache_config, max_batched, cp_world_size=1
    )
    target_cp = SimpleCPUOffloadScheduler._estimate_lazy_target_blocks(
        kv_cache_config, max_batched, cp_world_size=cp_world_size
    )

    if cp_world_size == 1:
        assert target_cp == target_base
    else:
        assert target_cp < target_base, (
            f"cp_world_size={cp_world_size}: target_cp={target_cp} should be "
            f"less than target_base={target_base}"
        )


# ---------------------------------------------------------------------------
# Test 18: PP / spec-decode sizing alignment
# ---------------------------------------------------------------------------
def test_scheduler_uses_worker_aligned_num_cpu_blocks() -> None:
    """Authoritative worker-aligned sizing overrides config-only estimates."""
    num_gpu_blocks = 16
    cpu_capacity = 4 * _BYTES_PER_BLOCK
    light = _make_kv_cache_config(num_gpu_blocks, num_groups=1)

    sched = SimpleCPUOffloadScheduler(
        vllm_config=_make_vllm_config(),
        kv_cache_config=light,
        cpu_capacity_bytes=cpu_capacity,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        aligned_num_cpu_blocks=1,
    )
    assert sched.num_cpu_blocks == 1


def _make_hybrid_attention_mamba_scheduler(
    *,
    num_cpu_blocks: int = 8,
    num_gpu_blocks: int = 16,
    attention_block_size: int = BLOCK_SIZE,
    block_size: int = 4 * BLOCK_SIZE,
    scheduler_block_size: int | None = None,
    hash_block_size: int | None = None,
    dcp_world_size: int = 4,
    lazy: bool = False,
    mamba_cache_mode: MambaCacheMode = "align",
    enable_kv_cache_events: bool = False,
) -> SchedulerFixture:
    """Build a scheduler for one attention group plus one Mamba group."""
    attention_spec = FullAttentionSpec(
        block_size=attention_block_size,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode=mamba_cache_mode,
    )
    return _make_two_group_scheduler(
        attention_spec,
        ("mamba", mamba_spec),
        num_cpu_blocks=num_cpu_blocks,
        num_gpu_blocks=num_gpu_blocks,
        scheduler_block_size=scheduler_block_size or block_size,
        hash_block_size=hash_block_size or block_size,
        dcp_world_size=dcp_world_size,
        lazy=lazy,
        mamba_cache_mode=mamba_cache_mode,
        enable_kv_cache_events=enable_kv_cache_events,
    )


def _make_two_group_scheduler(
    attention_spec: FullAttentionSpec,
    second_group: tuple[str, KVCacheSpec],
    *,
    num_cpu_blocks: int,
    num_gpu_blocks: int,
    scheduler_block_size: int,
    hash_block_size: int,
    dcp_world_size: int,
    lazy: bool = False,
    mamba_cache_mode: MambaCacheMode = "align",
    enable_kv_cache_events: bool = False,
) -> SchedulerFixture:
    """Build a scheduler for one attention group plus one named second group."""
    second_name, second_spec = second_group
    groups = [
        KVCacheGroupSpec(["attention"], attention_spec),
        KVCacheGroupSpec([second_name], second_spec),
    ]
    tensors = [
        KVCacheTensor(
            size=spec.page_size_bytes * num_gpu_blocks,
            layers=group.layer_names,
            layer_stride=spec.page_size_bytes * num_gpu_blocks,
            block_stride=spec.page_size_bytes,
        )
        for group, spec in zip(groups, (attention_spec, second_spec))
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=num_gpu_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
    )
    vllm_config = _make_cp_vllm_config(dcp_world_size=dcp_world_size)
    vllm_config.cache_config.prefix_cache_retention_interval = 0
    vllm_config.cache_config.mamba_cache_mode = mamba_cache_mode
    if enable_kv_cache_events:
        vllm_config.kv_events_config = KVEventsConfig(enable_kv_cache_events=True)
    # _derive_cpu_config() scales the requested capacity against
    # kv_cache_tensors[0].size, so express it as a multiple of that tensor's
    # per-block size to get exactly num_cpu_blocks.
    cpu_capacity_bytes = tensors[0].size // num_gpu_blocks * num_cpu_blocks
    sched = SimpleCPUOffloadScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        cpu_capacity_bytes=cpu_capacity_bytes,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        lazy_offload=lazy,
    )
    gpu_block_pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    sched.bind_gpu_block_pool(gpu_block_pool)
    return SchedulerFixture(
        scheduler=sched,
        gpu_block_pool=gpu_block_pool,
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
    )


def test_hybrid_store_uses_resolved_group_block_sizes() -> None:
    """Replicated groups must not be scaled by the DCP world size.

    The spec's ``dcp_sharded`` flag controls its effective block size.
    Reconstructing a group's geometry as
    ``spec.block_size * cp_world_size`` over-scales the replicated groups, so
    the eager store scan believes far fewer of their blocks are ready and
    silently offloads only a fraction of them.
    """
    attention_block_size = BLOCK_SIZE
    replicated_block_size = 4 * BLOCK_SIZE
    dcp_world_size = 2
    fix = _make_two_group_scheduler(
        FullAttentionSpec(
            block_size=attention_block_size,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
            dtype=DTYPE,
        ),
        (
            "replicated_attention",
            FullAttentionSpec(
                block_size=replicated_block_size,
                num_kv_heads=NUM_KV_HEADS,
                head_size=HEAD_SIZE,
                dtype=DTYPE,
                dcp_sharded=False,
            ),
        ),
        num_cpu_blocks=32,
        num_gpu_blocks=32,
        scheduler_block_size=replicated_block_size,
        # Every prefix-cacheable group's resolved block size must be a multiple
        # of the hash block, so it cannot exceed the smallest of them.
        hash_block_size=BLOCK_SIZE,
        dcp_world_size=dcp_world_size,
    )
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    attention_size, replicated_size = sched.group_block_sizes
    assert attention_size == attention_block_size * dcp_world_size
    assert replicated_size == replicated_block_size

    confirmed = 2 * sched.block_size
    req = _make_cp_request(num_blocks=8, virtual_block_size=BLOCK_SIZE)
    attention_blocks = _allocate_cp_gpu_blocks(
        gpu_pool, req, confirmed // attention_size, attention_size, group_id=0
    )
    replicated_blocks = _allocate_cp_gpu_blocks(
        gpu_pool, req, confirmed // replicated_size, replicated_size, group_id=1
    )
    kv_blocks = KVCacheBlocks(blocks=(attention_blocks, replicated_blocks))
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: confirmed},
            new_reqs={req.request_id: kv_blocks.get_block_ids()},
        )
    )
    req.num_computed_tokens = confirmed
    meta = sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: 1},
            cached_req_new_blocks={req.request_id: None},
        )
    )

    # Both groups are positionally stable here, so every confirmed block of
    # both must be offloaded. Over-scaling the replicated group halves its
    # count.
    assert sched._reqs_to_store[req.request_id].num_stored_blocks == [
        confirmed // attention_size,
        confirmed // replicated_size,
    ]
    assert set(meta.store_gpu_blocks) == {
        *(b.block_id for b in attention_blocks),
        *(b.block_id for b in replicated_blocks),
    }


def test_dcp_mixed_cache_loads_fine_grained_external_hit() -> None:
    """Map a fine-grained external suffix after a nonzero local prefix."""
    hash_block_size = BLOCK_SIZE
    mamba_block_size = 4 * BLOCK_SIZE
    local_tokens = 4 * BLOCK_SIZE
    # Span two Mamba blocks and end partially in the second one. This exercises
    # both cdiv(external_tokens, mamba_block_size) > 1 and the partial tail.
    external_tokens = 6 * BLOCK_SIZE
    total_cached_tokens = local_tokens + external_tokens
    fix = _make_hybrid_attention_mamba_scheduler(
        num_cpu_blocks=32,
        num_gpu_blocks=32,
        block_size=mamba_block_size,
        hash_block_size=hash_block_size,
        dcp_world_size=2,
    )
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool

    assert external_tokens % mamba_block_size != 0
    assert sched.cpu_coordinator.enable_partial_hash_hits

    producer = _make_cp_request(num_blocks=10, virtual_block_size=hash_block_size)
    attention_blocks = _allocate_cp_gpu_blocks(
        gpu_pool,
        producer,
        num_blocks=5,
        virtual_block_size=2 * BLOCK_SIZE,
        group_id=0,
    )
    mamba_blocks = gpu_pool.get_new_blocks(3)
    gpu_pool.cache_full_blocks(
        request=producer,
        blocks=mamba_blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=mamba_block_size,
        kv_cache_group_id=1,
    )
    gpu_pool.cache_partial_block(
        request=producer,
        block=mamba_blocks[2],
        num_tokens=total_cached_tokens,
        kv_cache_group_id=1,
        block_size=mamba_block_size,
    )
    producer_blocks = KVCacheBlocks(blocks=(attention_blocks, mamba_blocks))
    sched.update_state_after_alloc(producer, producer_blocks, num_external_tokens=0)

    # Positional scanning stores append-only FA blocks. Mamba align blocks use
    # exact handoffs for every retained boundary, including the partial tail.
    store_output = make_scheduler_output(
        {producer.request_id: total_cached_tokens},
        new_reqs={producer.request_id: producer_blocks.get_block_ids()},
    )
    store_output.kv_connector_block_state = KVConnectorBlockState(
        req_ids=set(),
        resolve_block_ids=lambda _: (),
        boundary_state_offloads={
            producer.request_id: [
                (1, mamba_blocks[0].block_id, mamba_block_size),
                (1, mamba_blocks[1].block_id, 2 * mamba_block_size),
                (1, mamba_blocks[2].block_id, total_cached_tokens),
            ]
        },
    )
    store_meta = sched.build_connector_meta(store_output)
    # The exact handoffs land in the step they arrive; the append-only FA scan
    # picks its blocks up once the scheduler has committed the tokens.
    assert set(store_meta.store_gpu_blocks) == {
        block.block_id for block in mamba_blocks
    }
    simulate_store_completion(sched, store_meta.store_event)
    producer.num_computed_tokens = total_cached_tokens
    fa_meta = sched.build_connector_meta(
        make_scheduler_output(
            {producer.request_id: 1},
            cached_req_new_blocks={producer.request_id: None},
        )
    )
    assert set(fa_meta.store_gpu_blocks) == {
        block.block_id for block in attention_blocks
    }
    simulate_store_completion(sched, fa_meta.store_event)

    consumer = Request(
        request_id="req-dcp-mixed-fine-load",
        prompt_token_ids=producer.prompt_token_ids,
        sampling_params=producer.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=producer._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(
        consumer, num_computed_tokens=local_tokens
    )
    assert hit_tokens == external_tokens
    assert is_async is True
    pending_blocks, pending_tokens, _ = sched._pending_cpu_hits[consumer.request_id]
    assert pending_tokens == external_tokens
    assert len(pending_blocks[1]) == 2
    assert pending_blocks[1][0].is_null
    assert not pending_blocks[1][1].is_null

    local_attention = attention_blocks[:2]
    local_mamba = mamba_blocks[:1]
    load_blocks = KVCacheBlocks(
        blocks=(
            local_attention + gpu_pool.get_new_blocks(3),
            local_mamba + gpu_pool.get_new_blocks(2),
        )
    )
    sched.update_state_after_alloc(
        consumer,
        load_blocks,
        num_external_tokens=hit_tokens,
    )
    load_meta = sched.build_connector_meta(
        make_scheduler_output(
            {consumer.request_id: 1},
            new_reqs={consumer.request_id: load_blocks.get_block_ids()},
        )
    )
    assert load_meta.load_gpu_blocks == [
        *(block.block_id for block in load_blocks.blocks[0][2:5]),
        load_blocks.blocks[1][2].block_id,
    ]
    assert len(load_meta.load_cpu_blocks) == 4


def test_finished_eager_store_caches_fa_partial_tail_for_hybrid_hit() -> None:
    """A finished non-LCM prompt needs the FA partial tail in CPU too."""
    hash_block_size = BLOCK_SIZE
    mamba_block_size = BLOCK_SIZE
    attention_block_size = 4 * BLOCK_SIZE
    dcp_world_size = 2
    scheduler_block_size = attention_block_size * dcp_world_size
    total_cached_tokens = 5 * hash_block_size
    fix = _make_hybrid_attention_mamba_scheduler(
        num_cpu_blocks=32,
        num_gpu_blocks=32,
        attention_block_size=attention_block_size,
        block_size=mamba_block_size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        dcp_world_size=dcp_world_size,
    )
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    assert sched.fa_block_size == scheduler_block_size
    assert total_cached_tokens % sched.fa_block_size != 0

    producer = _make_cp_request(num_blocks=5, virtual_block_size=hash_block_size)
    attention_blocks = gpu_pool.get_new_blocks(1)
    gpu_pool.cache_partial_block(
        request=producer,
        block=attention_blocks[0],
        num_tokens=total_cached_tokens,
        kv_cache_group_id=0,
        block_size=scheduler_block_size,
    )
    mamba_blocks = gpu_pool.get_new_blocks(5)
    gpu_pool.cache_full_blocks(
        request=producer,
        blocks=mamba_blocks,
        num_cached_blocks=0,
        num_full_blocks=5,
        kv_cache_group_id=1,
        block_size=mamba_block_size,
    )
    producer_blocks = KVCacheBlocks(blocks=(attention_blocks, mamba_blocks))
    sched.update_state_after_alloc(producer, producer_blocks, num_external_tokens=0)

    store_output = make_scheduler_output(
        {producer.request_id: total_cached_tokens},
        new_reqs={producer.request_id: producer_blocks.get_block_ids()},
    )
    store_output.kv_connector_block_state = KVConnectorBlockState(
        req_ids=set(),
        resolve_block_ids=lambda _: (),
        boundary_state_offloads={
            producer.request_id: [
                (1, mamba_blocks[4].block_id, total_cached_tokens),
            ]
        },
    )
    store_meta = sched.build_connector_meta(store_output)
    simulate_store_completion(sched, store_meta.store_event)

    producer.num_computed_tokens = total_cached_tokens
    sched.request_finished_all_groups(producer, producer_blocks.get_block_ids())
    finish_meta = sched.build_connector_meta(make_scheduler_output({}))
    assert attention_blocks[0].block_id in finish_meta.store_gpu_blocks
    simulate_store_completion(sched, finish_meta.store_event)

    consumer = Request(
        request_id="req-finished-partial-tail-load",
        prompt_token_ids=producer.prompt_token_ids,
        sampling_params=producer.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=producer._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(
        consumer, num_computed_tokens=0
    )
    assert hit_tokens == total_cached_tokens
    assert is_async is True


def test_finished_eager_store_does_not_duplicate_completed_partial_tail() -> None:
    """Decode can fill the boundary block; the scan then already covers it."""
    hash_block_size = BLOCK_SIZE
    mamba_block_size = BLOCK_SIZE
    attention_block_size = 4 * BLOCK_SIZE
    dcp_world_size = 2
    scheduler_block_size = attention_block_size * dcp_world_size
    prompt_tokens = 5 * hash_block_size
    fix = _make_hybrid_attention_mamba_scheduler(
        num_cpu_blocks=32,
        num_gpu_blocks=32,
        attention_block_size=attention_block_size,
        block_size=mamba_block_size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        dcp_world_size=dcp_world_size,
    )
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    assert prompt_tokens % sched.fa_block_size != 0

    producer = _make_cp_request(num_blocks=5, virtual_block_size=hash_block_size)
    attention_blocks = gpu_pool.get_new_blocks(1)
    gpu_pool.cache_partial_block(
        request=producer,
        block=attention_blocks[0],
        num_tokens=prompt_tokens,
        kv_cache_group_id=0,
        block_size=scheduler_block_size,
    )
    mamba_blocks = gpu_pool.get_new_blocks(5)
    gpu_pool.cache_full_blocks(
        request=producer,
        blocks=mamba_blocks,
        num_cached_blocks=0,
        num_full_blocks=5,
        kv_cache_group_id=1,
        block_size=mamba_block_size,
    )
    producer_blocks = KVCacheBlocks(blocks=(attention_blocks, mamba_blocks))
    sched.update_state_after_alloc(producer, producer_blocks, num_external_tokens=0)

    # Decode carries the request past the physical attention block boundary, so
    # the positional scan now considers the same block the partial tail names.
    producer.num_computed_tokens = sched.fa_block_size
    sched.request_finished_all_groups(producer, producer_blocks.get_block_ids())
    finish_meta = sched.build_connector_meta(make_scheduler_output({}))

    stored = finish_meta.store_gpu_blocks
    assert attention_blocks[0].block_id in stored
    assert len(stored) == len(set(stored))
    assert len(finish_meta.store_cpu_blocks) == len(stored)


def test_gpu_prefix_hit_refreshes_cpu_mamba_boundary() -> None:
    """A hybrid GPU prefix hit refreshes the CPU attention blocks and the Mamba
    state at the hit boundary, not older Mamba states, once admitted."""
    block_size = 4 * BLOCK_SIZE
    fix = _make_hybrid_attention_mamba_scheduler(block_size=block_size)
    sched = fix.scheduler
    cpu_pool = sched.cpu_block_pool
    req = _make_cp_request(num_blocks=2, virtual_block_size=block_size)
    other = _make_cp_request(num_blocks=2, virtual_block_size=block_size)

    def cache_on_cpu(request: Request, group_id: int) -> list[KVCacheBlock]:
        blocks = cpu_pool.get_new_blocks(2)
        cpu_pool.cache_full_blocks(
            request=request,
            blocks=blocks,
            num_cached_blocks=0,
            num_full_blocks=2,
            block_size=sched.group_block_sizes[group_id],
            kv_cache_group_id=group_id,
        )
        return blocks

    attention, mamba = cache_on_cpu(req, 0), cache_on_cpu(req, 1)
    newer = cache_on_cpu(other, 0)
    cpu_pool.free_blocks([*attention, *mamba])
    cpu_pool.free_blocks(newer)

    lru_before = cpu_pool.free_block_queue.get_all_free_blocks()
    assert sched.get_num_new_matched_tokens(req, 2 * block_size) == (0, False)
    assert cpu_pool.free_block_queue.get_all_free_blocks() == lru_before
    sched.update_state_after_alloc(
        req, KVCacheBlocks(blocks=([], [])), num_external_tokens=0
    )

    lru_order = cpu_pool.free_block_queue.get_all_free_blocks()
    assert lru_order[-3:] == [mamba[1], attention[1], attention[0]]
    assert lru_order.index(mamba[0]) < lru_order.index(newer[0])


def test_external_lookup_rejects_misaligned_local_prefix(caplog_vllm) -> None:
    scheduler_block_size = 4 * BLOCK_SIZE
    fix = _make_hybrid_attention_mamba_scheduler(block_size=scheduler_block_size)

    request = _make_cp_request(num_blocks=2, virtual_block_size=scheduler_block_size)
    # The ``vllm`` logger sets propagate=False, so plain ``caplog`` can observe
    # nothing; ``caplog_vllm`` re-enables propagation for the duration.
    with caplog_vllm.at_level(logging.WARNING):
        hit_tokens, is_async = fix.scheduler.get_num_new_matched_tokens(
            request, num_computed_tokens=BLOCK_SIZE
        )

    assert (hit_tokens, is_async) == (0, False)
    assert "requires scheduler-block-aligned local tokens" in caplog_vllm.text


def test_fine_grained_external_hits_require_eager_offload() -> None:
    hash_block_size = BLOCK_SIZE
    scheduler_block_size = 4 * BLOCK_SIZE

    eager = _make_hybrid_attention_mamba_scheduler(
        block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
    )
    lazy = _make_hybrid_attention_mamba_scheduler(
        block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        lazy=True,
    )

    assert eager.scheduler.cpu_coordinator.enable_partial_hash_hits
    assert not lazy.scheduler.cpu_coordinator.enable_partial_hash_hits


def test_eager_store_does_not_scan_mamba_blocks_positionally() -> None:
    """Mamba stores must use exact handoffs, not historical block positions."""
    block_size = 4 * BLOCK_SIZE
    fix = _make_hybrid_attention_mamba_scheduler(
        num_cpu_blocks=16, num_gpu_blocks=24, block_size=block_size
    )
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    attention_manager, mamba_manager = sched.cpu_coordinator.single_type_managers
    assert attention_manager.has_positionally_stable_blocks
    assert not mamba_manager.has_positionally_stable_blocks

    req = _make_cp_request(num_blocks=2, virtual_block_size=block_size)
    attn_blocks = _allocate_cp_gpu_blocks(
        gpu_pool, req, 2, virtual_block_size=block_size, group_id=0
    )
    gpu_blocks = gpu_pool.get_new_blocks(2)
    gpu_blocks[1].set_block_hash(make_block_hash_with_group_id(req.block_hashes[1], 1))
    kv_blocks = KVCacheBlocks(blocks=(attn_blocks, gpu_blocks))
    req.num_computed_tokens = 0
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)

    output = make_scheduler_output(
        {req.request_id: 2 * block_size},
        new_reqs={req.request_id: kv_blocks.get_block_ids()},
    )
    output.kv_connector_block_state = KVConnectorBlockState(
        req_ids=set(),
        resolve_block_ids=lambda _: (),
        boundary_state_offloads={
            req.request_id: [(1, gpu_blocks[1].block_id, 2 * block_size)]
        },
    )
    meta1 = sched.build_connector_meta(output)
    assert meta1.store_event >= 0
    # Only the exact handoff lands this step. build_connector_meta runs before
    # the scheduler commits this step's tokens, so the positional scan has
    # nothing confirmed yet.
    assert set(meta1.store_gpu_blocks) == {gpu_blocks[1].block_id}
    assert sched._reqs_to_store[req.request_id].num_stored_blocks == [0, 0]
    simulate_store_completion(sched, meta1.store_event)

    # Next step the attention blocks are confirmed and scanned positionally. A
    # later hash update still must not make the mamba align snapshot a valid
    # source; the explicit boundary-handoff tests cover the supported path.
    gpu_blocks[0].set_block_hash(make_block_hash_with_group_id(req.block_hashes[0], 1))
    req.num_computed_tokens = 2 * block_size
    meta2 = sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: 1},
            cached_req_new_blocks={req.request_id: None},
        )
    )
    assert set(meta2.store_gpu_blocks) == {block.block_id for block in attn_blocks}
    assert sched._reqs_to_store[req.request_id].num_stored_blocks == [2, 0]
    simulate_store_completion(sched, meta2.store_event)

    # Nothing further: mamba align is never picked up positionally.
    meta3 = sched.build_connector_meta(
        make_scheduler_output(
            {req.request_id: 1},
            cached_req_new_blocks={req.request_id: None},
        )
    )
    assert meta3.store_event == -1
    assert meta3.store_gpu_blocks == []
    assert sched._reqs_to_store[req.request_id].num_stored_blocks == [2, 0]


@pytest.mark.parametrize("gone_via", ["preempted", "finished", "unregistered"])
def test_boundary_handoff_dropped_for_departing_request(gone_via: str) -> None:
    """Handoffs for a request leaving this step must not be read.

    The scheduler drains boundary handoffs without filtering by request
    liveness, so a preempted or finished request can still offer block IDs.
    Those blocks are being released and may already back another request, so
    copying them would publish unrelated KV under a valid hash.
    """
    block_size = 4 * BLOCK_SIZE
    fix = _make_hybrid_attention_mamba_scheduler(
        num_cpu_blocks=16, num_gpu_blocks=24, block_size=block_size
    )
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool

    req = _make_cp_request(num_blocks=2, virtual_block_size=block_size)
    attn_blocks = _allocate_cp_gpu_blocks(
        gpu_pool, req, 2, virtual_block_size=block_size, group_id=0
    )
    mamba_blocks = gpu_pool.get_new_blocks(2)
    mamba_blocks[1].set_block_hash(
        make_block_hash_with_group_id(req.block_hashes[1], 1)
    )
    kv_blocks = KVCacheBlocks(blocks=(attn_blocks, mamba_blocks))
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)

    output = make_scheduler_output(
        {req.request_id: 2 * block_size},
        new_reqs={req.request_id: kv_blocks.get_block_ids()},
    )
    output.kv_connector_block_state = KVConnectorBlockState(
        req_ids=set(),
        resolve_block_ids=lambda _: (),
        boundary_state_offloads={
            req.request_id: [(1, mamba_blocks[1].block_id, 2 * block_size)]
        },
    )
    if gone_via == "preempted":
        output.preempted_req_ids = {req.request_id}
    elif gone_via == "finished":
        output.finished_req_ids = {req.request_id}
    else:
        sched._reqs_to_store.pop(req.request_id)

    meta = sched.build_connector_meta(output)

    # The exact-handoff block is never a store source for a departing request.
    assert mamba_blocks[1].block_id not in meta.store_gpu_blocks
    stats = sched.get_boundary_store_stats()
    assert stats.dropped_request_gone == 1
    assert stats.stored == 0


def test_boundary_handoff_keeps_block_meta_index_parallel() -> None:
    """Boundary stores must extend block_meta alongside the block ids.

    ``_process_store_completion`` indexes ``block_meta`` by position, so a
    boundary handoff that appends only block ids shortens the list, trips its
    length assertion and shifts every following entry's metadata.
    """
    block_size = 4 * BLOCK_SIZE
    fix = _make_hybrid_attention_mamba_scheduler(
        num_cpu_blocks=16,
        num_gpu_blocks=24,
        block_size=block_size,
        enable_kv_cache_events=True,
    )
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    assert sched.enable_kv_cache_events

    req = _make_cp_request(num_blocks=2, virtual_block_size=block_size)
    attn_blocks = _allocate_cp_gpu_blocks(
        gpu_pool, req, 2, virtual_block_size=block_size, group_id=0
    )
    mamba_blocks = gpu_pool.get_new_blocks(2)
    mamba_blocks[1].set_block_hash(
        make_block_hash_with_group_id(req.block_hashes[1], 1)
    )
    kv_blocks = KVCacheBlocks(blocks=(attn_blocks, mamba_blocks))
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)
    # Make the FA blocks positionally eligible in the same event as the
    # explicit Mamba boundary handoff.
    req.num_computed_tokens = 2 * block_size

    output = make_scheduler_output(
        {req.request_id: 2 * block_size},
        new_reqs={req.request_id: kv_blocks.get_block_ids()},
    )
    output.kv_connector_block_state = KVConnectorBlockState(
        req_ids=set(),
        resolve_block_ids=lambda _: (),
        boundary_state_offloads={
            req.request_id: [(1, mamba_blocks[1].block_id, 2 * block_size)]
        },
    )

    gpu_ids, cpu_ids, req_ids, block_meta = sched.prepare_store_specs(output)
    assert mamba_blocks[1].block_id in gpu_ids
    assert set(gpu_ids) == {
        *(block.block_id for block in attn_blocks),
        mamba_blocks[1].block_id,
    }
    assert req_ids == [req.request_id]
    assert block_meta is not None
    assert len(block_meta) == len(gpu_ids) == len(cpu_ids)


def test_finished_eager_store_recovers_nulled_window_tail() -> None:
    """A sliding-window group nulls pages that left the window before the
    connector sees the finished request's block table, while the GPU keeps
    them hashed in its free queue. The eager store must copy those pages, or
    the CPU lookup (which needs the whole window) misses every time."""
    fix = make_scheduler(num_cpu_blocks=16, num_gpu_blocks=32, num_groups=2, lazy=False)
    sched = fix.scheduler
    gpu_pool = fix.gpu_block_pool
    null_block = gpu_pool.null_block

    num_blocks = 4  # == sliding window of the test SWA group
    req = make_request(num_blocks=num_blocks)
    fa_blocks = _allocate_gpu_blocks(gpu_pool, req, num_blocks, group_id=0)
    swa_blocks = _allocate_gpu_blocks(gpu_pool, req, num_blocks, group_id=1)
    # remove_skipped_blocks() ran: the two oldest window pages are freed (still
    # hashed) and their slots hold the null block.
    gpu_pool.free_blocks(swa_blocks[:2])
    swa_table = [null_block, null_block, *swa_blocks[2:]]
    kv_blocks = KVCacheBlocks(blocks=(fa_blocks, swa_table))
    req.num_computed_tokens = num_blocks * BLOCK_SIZE
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)

    block_ids = kv_blocks.get_block_ids()
    sched.request_finished_all_groups(req, block_ids)
    meta = sched.build_connector_meta(make_scheduler_output({}))

    assert null_block.block_id not in meta.store_gpu_blocks
    assert set(meta.store_gpu_blocks) == {b.block_id for b in (*fa_blocks, *swa_blocks)}
    assert meta.store_event >= 0
    simulate_store_completion(sched, meta.store_event)

    req2 = Request(
        request_id="req-window-tail-load",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert hit_tokens == num_blocks * BLOCK_SIZE
    assert is_async is True


QSA_RING_BLOCK_SIZE = 4


def _make_qsa_hybrid_kv_cache_config(num_blocks: int) -> KVCacheConfig:
    register_all_kvcache_specs(vllm_config=None)
    full_spec = FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    ring_spec = CircularBufferSpec(
        block_size=QSA_RING_BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        head_size_v=0,
        dtype=DTYPE,
    )
    groups = [
        KVCacheGroupSpec(["layer_0"], full_spec),
        KVCacheGroupSpec(["qsa_ring"], ring_spec),
    ]
    tensors = [
        KVCacheTensor(
            size=group.kv_cache_spec.page_size_bytes * num_blocks,
            layers=list(group.layer_names),
            layer_stride=group.kv_cache_spec.page_size_bytes * num_blocks,
            block_stride=group.kv_cache_spec.page_size_bytes,
        )
        for group in groups
    ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
    )


def _make_qsa_scheduler(
    lazy: bool = False,
) -> tuple[SimpleCPUOffloadScheduler, BlockPool]:
    kv_cache_config = _make_qsa_hybrid_kv_cache_config(num_blocks=16)
    sched = SimpleCPUOffloadScheduler(
        vllm_config=_make_vllm_config(),
        kv_cache_config=kv_cache_config,
        cpu_capacity_bytes=_BYTES_PER_BLOCK * 8 * 2,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        lazy_offload=lazy,
    )
    gpu_pool = BlockPool(
        num_gpu_blocks=16, enable_caching=True, hash_block_size=BLOCK_SIZE
    )
    sched.bind_gpu_block_pool(gpu_pool)
    return sched, gpu_pool


def test_qsa_ring_group_is_never_stored_or_loaded() -> None:
    sched, gpu_pool = _make_qsa_scheduler()
    assert sched.prefix_cacheable_group_ids == (0,)

    num_blocks = 2
    req = make_request(num_blocks=num_blocks)
    fa_blocks = _allocate_gpu_blocks(gpu_pool, req, num_blocks, group_id=0)
    ring_block = gpu_pool.get_new_blocks(1)[0]
    kv_blocks = KVCacheBlocks(blocks=(fa_blocks, [ring_block]))
    req.num_computed_tokens = num_blocks * BLOCK_SIZE
    sched.update_state_after_alloc(req, kv_blocks, num_external_tokens=0)

    sched_out = make_scheduler_output(
        {req.request_id: num_blocks * BLOCK_SIZE},
        new_reqs={req.request_id: kv_blocks.get_block_ids()},
    )
    meta = sched.build_connector_meta(sched_out)
    assert set(meta.store_gpu_blocks) == {block.block_id for block in fa_blocks}
    assert ring_block.block_id not in meta.store_gpu_blocks
    assert meta.store_event >= 0
    simulate_store_completion(sched, meta.store_event)

    req2 = Request(
        request_id="req-qsa-load",
        prompt_token_ids=req.prompt_token_ids,
        sampling_params=req.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=req._block_hasher,
    )
    hit_tokens, is_async = sched.get_num_new_matched_tokens(req2, num_computed_tokens=0)
    assert hit_tokens == num_blocks * BLOCK_SIZE
    assert is_async is True

    fa_blocks2 = gpu_pool.get_new_blocks(num_blocks)
    ring_block2 = gpu_pool.get_new_blocks(1)[0]
    kv_blocks2 = KVCacheBlocks(blocks=(fa_blocks2, [ring_block2]))
    sched.update_state_after_alloc(req2, kv_blocks2, num_external_tokens=hit_tokens)

    meta2 = sched.build_connector_meta(make_scheduler_output({req2.request_id: 1}))
    assert set(meta2.load_gpu_blocks) == {block.block_id for block in fa_blocks2}
    assert ring_block2.block_id not in meta2.load_gpu_blocks
    assert len(meta2.load_cpu_blocks) == num_blocks


def test_lazy_target_blocks_ignore_non_prefix_cacheable_groups() -> None:
    with_ring = _make_qsa_hybrid_kv_cache_config(num_blocks=16)
    without_ring = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=with_ring.kv_cache_tensors[:1],
        kv_cache_groups=with_ring.kv_cache_groups[:1],
    )
    max_batched = 64
    target_with = SimpleCPUOffloadScheduler._estimate_lazy_target_blocks(
        with_ring, max_batched
    )
    target_without = SimpleCPUOffloadScheduler._estimate_lazy_target_blocks(
        without_ring, max_batched
    )
    assert target_with == target_without


def _make_joint_prefix_case(
    locations,
    *,
    num_gpu_blocks=16,
    enable_events=False,
    request=None,
    needs_kv_cache_zeroing=False,
):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    fix = make_scheduler(
        num_cpu_blocks=16, num_gpu_blocks=num_gpu_blocks, num_groups=len(locations)
    )
    fix.kv_cache_config.needs_kv_cache_zeroing = needs_kv_cache_zeroing
    manager = KVCacheManager(
        fix.kv_cache_config,
        1024,
        BLOCK_SIZE,
        BLOCK_SIZE,
        enable_kv_cache_events=enable_events,
    )
    fix.scheduler.bind_gpu_block_pool(manager.block_pool)
    if request is None:
        request = make_request(num_blocks=4)
    if enable_events:
        request.kv_cache_report_mode = "full"
    sources = {}
    for group, layout in enumerate(locations):
        for index, location in enumerate(layout):
            for device, pool in (
                ("g", manager.block_pool),
                ("c", fix.scheduler.cpu_block_pool),
            ):
                if location == device or location == "b":
                    block = pool.get_new_blocks(1)[0]
                    pool._insert_block_hash(
                        make_block_hash_with_group_id(
                            request.block_hashes[index], group
                        ),
                        block,
                        num_tokens=(index + 1) * BLOCK_SIZE,
                    )
                    pool.free_blocks([block])
                    sources[group, index, device] = block
    return fix.scheduler, manager, request, sources


@pytest.mark.parametrize(
    ("locations", "needs_kv_cache_zeroing"),
    [
        (("gggg",), True),
        (("cccc",), True),
        (("gcgg",), False),
        (("cgcg",), False),
        (("gbcg",), False),
        (("gmgg",), False),
        (("cgcg", "gcgc"), True),
        (("gmgg", "cmcc"), False),
    ],
)
def test_joint_prefix_reuses_gpu_and_loads_only_cpu(locations, needs_kv_cache_zeroing):
    """Residency determines source selection and exact transfer positions."""
    offload, manager, request, sources = _make_joint_prefix_case(
        locations, needs_kv_cache_zeroing=needs_kv_cache_zeroing
    )
    hit = offload.get_joint_cache_hit(request, manager.coordinator)
    expected_length = min(
        layout.index("m") if "m" in layout else 4 for layout in locations
    )
    cpu_positions = []
    assert hit.num_computed_tokens == expected_length * BLOCK_SIZE
    assert [len(group) for group in hit.blocks] == [expected_length] * len(locations)
    for group in range(len(locations)):
        for index in range(expected_length):
            device = "g" if (group, index, "g") in sources else "c"
            assert hit.blocks[group][index].block is sources[group, index, device]
            assert hit.blocks[group][index].is_cpu == (device == "c")
            if device == "c":
                cpu_positions.append((group, index))
    needs_load = bool(cpu_positions)
    assert hit.needs_load == needs_load
    external = hit.num_computed_tokens - hit.num_gpu_prefix_tokens
    assert (
        manager.allocate_slots(
            request,
            0 if needs_load else 1,
            num_new_computed_tokens=hit.num_gpu_prefix_tokens,
            num_external_computed_tokens=external,
            delay_cache_blocks=needs_load,
            joint_cache_hit=hit,
        )
        is not None
    )
    blocks = manager.get_blocks(request.request_id)
    zeroed = manager.take_new_block_ids()
    # Loads overwrite their destinations asynchronously; only newly computed
    # blocks may be zeroed, never CPU load targets or reused GPU blocks.
    assert zeroed == (
        [group[-1].block_id for group in blocks.blocks]
        if needs_kv_cache_zeroing and not needs_load
        else []
    )
    for group in range(len(locations)):
        for index in range(expected_length):
            target = blocks.blocks[group][index]
            if (group, index) in cpu_positions:
                assert target.block_hash is None
            else:
                assert target is sources[group, index, "g"]
    offload.update_state_after_alloc(request, blocks, external)
    assert not hit.pinned
    metadata = offload.build_connector_meta(make_scheduler_output({}))
    assert list(zip(metadata.load_gpu_blocks, metadata.load_cpu_blocks)) == [
        (blocks.blocks[group][index].block_id, sources[group, index, "c"].block_id)
        for group, index in cpu_positions
    ]
    if needs_load:
        offload.update_connector_output(
            KVConnectorOutput(finished_recving={request.request_id})
        )
        manager.cache_blocks(request, hit.num_computed_tokens)
        for group, index in cpu_positions:
            assert manager.block_pool.get_cached_block(
                request.block_hashes[index], [group]
            ) == [blocks.blocks[group][index]]
    offload.request_finished(request, [])
    manager.free(request)
    for pool in (manager.block_pool, offload.cpu_block_pool):
        assert all(block.ref_cnt == 0 for block in pool.blocks if not block.is_null)


def test_joint_lookup_memoizes_hits_and_misses(monkeypatch):
    """Each pool/hash/group is probed at most once, including negative results."""
    from collections import Counter

    from vllm.v1.core.kv_cache_lookup import JointCacheLookup
    from vllm.v1.core.kv_cache_utils import BlockHash

    request = make_request()
    gpu = BlockPool(4, True, BLOCK_SIZE)
    cpu = BlockPool(4, True, BLOCK_SIZE)
    block = cpu.get_new_blocks(1)[0]
    cpu._insert_block_hash(
        make_block_hash_with_group_id(request.block_hashes[0], 0),
        block,
        num_tokens=BLOCK_SIZE,
    )
    cpu.free_blocks([block])
    calls: Counter[tuple[str, BlockHash, int]] = Counter()
    for name, pool in (("gpu", gpu), ("cpu", cpu)):
        original = pool.get_cached_block

        def counted(block_hash, groups, original=original, name=name):
            calls.update((name, block_hash, group) for group in groups)
            return original(block_hash, groups)

        monkeypatch.setattr(pool, "get_cached_block", counted)
    lookup = JointCacheLookup(gpu, cpu)
    for _ in range(3):
        assert lookup.get_cached_block(request.block_hashes[0], [0]) == [block]
        assert lookup.get_cached_block(request.block_hashes[1], [0]) is None
    assert calls == {
        (name, request.block_hashes[index], 0): 1
        for name in ("gpu", "cpu")
        for index in (0, 1)
    }


@pytest.mark.parametrize("attention", ["swa", "mamba", "mixed_sizes"])
def test_joint_sparse_prefix_allocates_reachable_states(attention):
    """Sparse groups load reachable states without materializing null padding."""
    from vllm.distributed.kv_events import BlockStored
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash
    from vllm.v1.kv_cache_interface import MambaSpec

    num_blocks = 4
    config = _make_kv_cache_config(48, 2)
    if attention == "mamba":
        spec: KVCacheSpec = MambaSpec(
            block_size=BLOCK_SIZE,
            shapes=((1, 1),),
            dtypes=(DTYPE,),
            mamba_cache_mode="align",
        )
    else:
        spec = SlidingWindowSpec(
            block_size=BLOCK_SIZE * (2 if attention == "mixed_sizes" else 1),
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
            dtype=DTYPE,
            sliding_window=BLOCK_SIZE * 2,
        )
    config.kv_cache_groups[1] = KVCacheGroupSpec(["layer_1"], spec)
    block_size = BLOCK_SIZE * (2 if attention == "mixed_sizes" else 1)
    offload = SimpleCPUOffloadScheduler(
        _make_vllm_config(),
        config,
        _BYTES_PER_BLOCK * 48,
        block_size,
        BLOCK_SIZE,
    )
    manager = KVCacheManager(
        config, 1024, block_size, BLOCK_SIZE, enable_kv_cache_events=True
    )
    offload.bind_gpu_block_pool(manager.block_pool)
    request = make_request(num_blocks=num_blocks)
    for group_idx, group in enumerate(config.kv_cache_groups):
        group_size = group.kv_cache_spec.block_size
        for end in range(group_size, num_blocks * BLOCK_SIZE + 1, group_size):
            # The final state is on CPU; earlier states alternate pools.
            pool = (
                offload.cpu_block_pool
                if end % (2 * group_size) == 0
                else manager.block_pool
            )
            block = pool.get_new_blocks(1)[0]
            pool._insert_block_hash(
                make_block_hash_with_group_id(
                    request.block_hashes[end // BLOCK_SIZE - 1], group_idx
                ),
                block,
                num_tokens=end,
            )
            pool.free_blocks([block])
    hit = offload.get_joint_cache_hit(request, manager.coordinator)
    assert hit.num_computed_tokens == num_blocks * BLOCK_SIZE
    retained = {id(source.block) for group in hit.blocks for source in group}
    for pool in (manager.block_pool, offload.cpu_block_pool):
        for block in pool.blocks:
            if not block.is_null:
                assert block.ref_cnt == int(id(block) in retained)
    assert hit.blocks[1][-1].block.block_hash == make_block_hash_with_group_id(
        request.block_hashes[num_blocks - 1], 1
    )
    external = hit.num_computed_tokens - hit.num_gpu_prefix_tokens
    assert (
        manager.allocate_slots(
            request,
            0,
            num_new_computed_tokens=hit.num_gpu_prefix_tokens,
            num_external_computed_tokens=external,
            delay_cache_blocks=True,
            joint_cache_hit=hit,
        )
        is not None
    )
    offload.update_state_after_alloc(
        request, manager.get_blocks(request.request_id), external
    )
    offload.update_connector_output(
        KVConnectorOutput(finished_recving={request.request_id})
    )
    manager.cache_blocks(request, hit.num_computed_tokens)
    events = manager.block_pool.take_events()
    assert events
    for event in events:
        assert isinstance(event, BlockStored)
        assert len(event.token_ids) == len(event.block_hashes) * event.block_size
        start = request.all_token_ids.index(event.token_ids[0])
        assert (
            event.token_ids
            == request.all_token_ids[start : start + len(event.token_ids)]
        )
        assert event.block_hashes == [
            maybe_convert_block_hash(
                request.block_hashes[
                    (start + (i + 1) * event.block_size) // BLOCK_SIZE - 1
                ]
            )
            for i in range(len(event.block_hashes))
        ]
    offload.request_finished(request, [])
    manager.free(request)
    assert all(b.ref_cnt == 0 for b in manager.block_pool.blocks if not b.is_null)
    assert all(b.ref_cnt == 0 for b in offload.cpu_block_pool.blocks if not b.is_null)


@pytest.mark.parametrize("cleanup", ["cancel", "reset", "retry"])
def test_joint_prefix_allocation_failure_preserves_caches(cleanup):
    """Insufficient capacity does not materialize any CPU holes or lose GPU hits."""
    offload, manager, request, _ = _make_joint_prefix_case(
        ("gcgc",), num_gpu_blocks=4, enable_events=True
    )
    hit = offload.get_joint_cache_hit(request, manager.coordinator)
    free_before = manager.block_pool.get_num_free_blocks()
    assert (
        manager.allocate_slots(
            request,
            0,
            num_new_computed_tokens=hit.num_gpu_prefix_tokens,
            num_external_computed_tokens=hit.num_computed_tokens
            - hit.num_gpu_prefix_tokens,
            delay_cache_blocks=True,
            joint_cache_hit=hit,
        )
        is None
    )
    assert manager.block_pool.take_events() == []
    assert manager.block_pool.get_num_free_blocks() == free_before
    assert not manager.get_blocks(request.request_id).blocks[0]
    if cleanup == "cancel":
        offload.request_finished(request, [])
    elif cleanup == "reset":
        assert offload.reset()
    else:
        retry = offload.get_joint_cache_hit(request, manager.coordinator)
        assert not hit.pinned and retry.pinned
        assert all(
            source.block.ref_cnt == 1 for group in retry.blocks for source in group
        )
        offload.build_connector_meta(make_scheduler_output({}))
        assert not retry.pinned
    assert not hit.pinned
    assert manager.block_pool.get_num_free_blocks() == 3
    assert all(
        block.ref_cnt == 0
        for block in offload.cpu_block_pool.blocks
        if not block.is_null
    )


@pytest.mark.parametrize(
    "num_gpu_blocks, num_spec_tokens, admitted",
    [(4, 0, False), (32, 0, True), (5, 1, False), (6, 1, True)],
)
def test_scheduler_uses_joint_lookup_without_legacy_scans(
    monkeypatch, num_gpu_blocks, num_spec_tokens, admitted
):
    """The scheduler admits a whole joint match or defers it without partial loads."""
    from tests.v1.core.utils import create_scheduler
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.request import RequestStatus

    scheduler = create_scheduler(
        enable_prefix_caching=True,
        num_blocks=num_gpu_blocks,
        num_speculative_tokens=num_spec_tokens or None,
    )
    scheduler.kv_cache_config.kv_cache_tensors = _make_kv_cache_config(
        num_gpu_blocks
    ).kv_cache_tensors
    config = scheduler.vllm_config
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 20},
    )
    connector = SimpleCPUOffloadConnector(
        config, KVConnectorRole.SCHEDULER, scheduler.kv_cache_config
    )
    scheduler.connector = connector
    connector.bind_gpu_block_pool(scheduler.kv_cache_manager.block_pool)
    offload = connector.scheduler_manager
    assert offload is not None
    request = make_request(num_blocks=4)
    for index in range(4):
        pool = (
            offload.cpu_block_pool
            if index == 1
            else scheduler.kv_cache_manager.block_pool
        )
        block = pool.get_new_blocks(1)[0]
        pool._insert_block_hash(
            make_block_hash_with_group_id(request.block_hashes[index], 0),
            block,
            num_tokens=(index + 1) * BLOCK_SIZE,
        )
        pool.free_blocks([block])

    def forbidden(*args, **kwargs):
        pytest.fail("legacy prefix scan was called")

    monkeypatch.setattr(scheduler.kv_cache_manager, "get_computed_blocks", forbidden)
    monkeypatch.setattr(connector, "get_num_new_matched_tokens", forbidden)
    scheduler.add_request(request)
    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, SimpleCPUOffloadMetadata)
    if not admitted:
        assert request.status == RequestStatus.WAITING
        assert request.num_computed_tokens == 0
        assert not metadata.load_gpu_blocks
        assert not scheduler.kv_cache_manager.get_blocks(request.request_id).blocks[0]
        assert not offload._pending_joint_hits
        for pool in (scheduler.kv_cache_manager.block_pool, offload.cpu_block_pool):
            assert all(block.ref_cnt == 0 for block in pool.blocks if not block.is_null)
        return
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.num_computed_tokens == 4 * BLOCK_SIZE
    assert len(metadata.load_gpu_blocks) == 1
    assert request.prefill_stats is not None
    assert request.prefill_stats.num_local_cached_tokens == 3 * BLOCK_SIZE
    assert request.prefill_stats.num_external_cached_tokens == BLOCK_SIZE


@pytest.mark.parametrize("locations", ["gc", "gcgg"])
def test_joint_prefix_respects_bounded_replay(locations):
    """Discard short hits without retaining pins; replay longer hits after loading."""
    from tests.v1.core.test_prefix_replay import WINDOW, _replay_scheduler
    from tests.v1.kv_connector.unit.utils import create_model_runner_output
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.request import RequestStatus

    scheduler = _replay_scheduler()
    kv_config = scheduler.kv_cache_config
    total_bytes = (
        sum(group.kv_cache_spec.page_size_bytes for group in kv_config.kv_cache_groups)
        * kv_config.num_blocks
    )
    kv_config.kv_cache_tensors = [
        KVCacheTensor(
            size=total_bytes,
            layers=list(group.layer_names),
            layer_stride=group.kv_cache_spec.page_size_bytes * kv_config.num_blocks,
            block_stride=group.kv_cache_spec.page_size_bytes,
        )
        for group in kv_config.kv_cache_groups
    ]
    config = scheduler.vllm_config
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 20},
    )
    connector = SimpleCPUOffloadConnector(config, KVConnectorRole.SCHEDULER, kv_config)
    scheduler.connector = connector
    manager = scheduler.kv_cache_manager
    connector.bind_gpu_block_pool(manager.block_pool)
    offload = connector.scheduler_manager
    assert offload is not None
    request = make_request(num_blocks=4)
    for index, location in enumerate(locations):
        pool = manager.block_pool if location == "g" else offload.cpu_block_pool
        block = pool.get_new_blocks(1)[0]
        pool._insert_block_hash(
            make_block_hash_with_group_id(request.block_hashes[index], 0),
            block,
            num_tokens=(index + 1) * BLOCK_SIZE,
        )
        pool.free_blocks([block])

    scheduler.add_request(request)
    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, SimpleCPUOffloadMetadata)
    matched_tokens = len(locations) * BLOCK_SIZE
    if matched_tokens <= WINDOW:
        assert request.status == RequestStatus.RUNNING
        assert not metadata.load_gpu_blocks
        assert request.prefill_stats is not None
        assert request.prefill_stats.num_local_cached_tokens == 0
        assert request.prefill_stats.num_external_cached_tokens == 0
    else:
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert len(metadata.load_gpu_blocks) == 1
        scheduler.update_from_output(
            output,
            create_model_runner_output([], finished_recving={request.request_id}),
        )
        output = scheduler.schedule()
    expected_start = max(0, matched_tokens - WINDOW)
    assert output.scheduled_new_reqs[0].num_computed_tokens == expected_start
    assert output.scheduled_new_reqs[0].replay_start == expected_start
    assert not offload._pending_joint_hits
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    metadata = offload.build_connector_meta(make_scheduler_output({}))
    output_metadata = output.kv_connector_metadata
    assert isinstance(output_metadata, SimpleCPUOffloadMetadata)
    for event in (output_metadata.store_event, metadata.store_event):
        if event >= 0:
            simulate_store_completion(offload, event)
    for pool in (manager.block_pool, offload.cpu_block_pool):
        assert all(block.ref_cnt == 0 for block in pool.blocks if not block.is_null)


@pytest.mark.parametrize("dcp", [1, 2])
@pytest.mark.parametrize("eagle", [False, True])
@pytest.mark.parametrize("extra_tokens", [0, 1])
def test_joint_prefix_preserves_dcp_eagle_and_last_token(dcp, eagle, extra_tokens):
    """Joint lookup uses the same effective block and EAGLE drop boundaries."""
    from vllm.distributed.kv_events import BlockStored
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    fix = _make_cp_scheduler(dcp_world_size=dcp)
    size = BLOCK_SIZE * dcp
    manager = KVCacheManager(
        fix.kv_cache_config,
        1024,
        size,
        size,
        dcp_world_size=dcp,
        use_eagle=eagle,
        enable_kv_cache_events=True,
    )
    fix.scheduler.bind_gpu_block_pool(manager.block_pool)
    request = _make_cp_request(4, size)
    if not extra_tokens:
        assert request.prompt_token_ids is not None
        request = Request(
            request_id=request.request_id,
            prompt_token_ids=list(request.prompt_token_ids[:-1]),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_hasher=get_request_block_hasher(size, sha256),
        )
    for index in range(4):
        pool = manager.block_pool if index % 2 == 0 else fix.scheduler.cpu_block_pool
        block = pool.get_new_blocks(1)[0]
        pool._insert_block_hash(
            make_block_hash_with_group_id(request.block_hashes[index], 0),
            block,
            num_tokens=(index + 1) * size,
        )
        pool.free_blocks([block])
    hit = fix.scheduler.get_joint_cache_hit(request, manager.coordinator)
    assert hit.num_computed_tokens == (3 + extra_tokens - int(eagle)) * size
    manager.coordinator.emit_joint_cached_block_events(request, hit)
    events = manager.block_pool.take_events()
    assert len(events) == (hit.num_computed_tokens // size + 1) // 2
    for event in events:
        assert isinstance(event, BlockStored)
        assert event.block_size == size
        assert len(event.token_ids) == len(event.block_hashes) * size
    fix.scheduler.request_finished(request, [])
    assert not hit.pinned


@pytest.mark.parametrize("retention_interval", [None, 0])
@pytest.mark.parametrize("chunk_size,prefill_lookahead", [(64, 1), (1024, 1), (1, 3)])
@pytest.mark.parametrize(
    "draft_sliding_window,draft_sharded",
    [(True, False), (False, False), (False, True)],
    ids=["swa", "replicated_full", "sharded_full"],
)
def test_eager_store_matches_gpu_cacheable_prefix(
    retention_interval: int | None,
    chunk_size: int,
    prefill_lookahead: int,
    draft_sliding_window: bool,
    draft_sharded: bool,
) -> None:
    """Preserve GPU hits for replicated SWA and DCP-sharded full-attention drafts."""
    block_size = 64
    scheduler_block_size = 8 * block_size
    draft_block_size = scheduler_block_size if draft_sharded else block_size
    prompt_len = 16 * scheduler_block_size + draft_block_size + prefill_lookahead
    kv_cache_config = _make_kv_cache_config(256, num_groups=2)
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        group.kv_cache_spec = FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
            dtype=DTYPE,
            dcp_sharded=group_id == 0 or draft_sharded,
        )
    for tensor in kv_cache_config.kv_cache_tensors:
        tensor.size *= block_size // BLOCK_SIZE
        tensor.layer_stride *= block_size // BLOCK_SIZE
        tensor.block_stride *= block_size // BLOCK_SIZE
    if draft_sliding_window:
        kv_cache_config.kv_cache_groups[1].kv_cache_spec = SlidingWindowSpec(
            block_size=block_size,
            num_kv_heads=NUM_KV_HEADS,
            head_size=HEAD_SIZE,
            dtype=DTYPE,
            sliding_window=scheduler_block_size,
            extra_retained_tokens=prefill_lookahead - 1,
            dcp_sharded=False,
        )
    kv_cache_config.kv_cache_groups[1].is_eagle_group = True
    kv_cache_config.prefix_cache_retention_interval = retention_interval
    vllm_config = _make_cp_vllm_config(dcp_world_size=8)
    vllm_config.model_config.max_model_len = 16384
    speculative_config = Mock(spec=SpeculativeConfig)
    speculative_config.num_speculative_tokens = 3
    speculative_config.use_eagle.return_value = True
    speculative_config.use_eagle_block_drop.return_value = True
    speculative_config.use_multi_module_mtp.return_value = prefill_lookahead > 1
    attach_speculator_config(
        speculative_config,
        MultiModuleMTPSpeculatorConfig
        if prefill_lookahead > 1
        else MTPSpeculatorConfig,
    )
    vllm_config.speculative_config = speculative_config
    scheduler = SimpleCPUOffloadScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        cpu_capacity_bytes=kv_cache_config.kv_cache_tensors[0].size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=block_size,
    )
    gpu_manager = KVCacheManager(
        kv_cache_config,
        max_model_len=16384,
        max_in_flight_tokens=chunk_size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=block_size,
        dcp_world_size=8,
        use_eagle=True,
        num_prefill_lookahead=prefill_lookahead,
    )
    scheduler.bind_gpu_block_pool(gpu_manager.block_pool)
    request = Request(
        request_id="dcp-draft-source",
        prompt_token_ids=list(range(prompt_len)),
        sampling_params=SamplingParams(max_tokens=2),
        pooling_params=None,
        mm_features=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )
    # Follow allocate -> connector metadata -> compute completion, including
    # one decode step so the final prefill blocks can be offloaded.
    while request.num_computed_tokens <= prompt_len:
        if request.num_computed_tokens == prompt_len:
            request.append_output_token_ids([prompt_len])
        num_new_tokens = min(
            chunk_size, request.num_tokens - request.num_computed_tokens
        )
        new_blocks = gpu_manager.allocate_slots(
            request, num_new_tokens, num_lookahead_tokens=3
        )
        assert new_blocks is not None
        if request.num_computed_tokens == 0:
            scheduler.update_state_after_alloc(
                request, gpu_manager.get_blocks(request.request_id), 0
            )
            output = make_scheduler_output(
                {request.request_id: num_new_tokens},
                new_reqs={request.request_id: new_blocks.get_block_ids()},
            )
        else:
            output = make_scheduler_output(
                {request.request_id: num_new_tokens},
                cached_req_new_blocks={request.request_id: new_blocks.get_block_ids()},
            )
        store_meta = scheduler.build_connector_meta(output)
        request.num_computed_tokens += num_new_tokens
        if store_meta.store_event >= 0:
            simulate_store_completion(scheduler, store_meta.store_event)

    matching_request = Request(
        request_id="dcp-draft-load",
        prompt_token_ids=request.prompt_token_ids,
        sampling_params=request.sampling_params,
        pooling_params=None,
        mm_features=None,
        block_hasher=request._block_hasher,
    )
    expected_hit = (
        15 if draft_sliding_window and retention_interval is not None else 16
    ) * scheduler_block_size
    assert gpu_manager.get_computed_blocks(matching_request)[1] == expected_hit
    scheduler.request_finished(request, [])
    gpu_manager.free(request)
    assert gpu_manager.block_pool.reset_prefix_cache()

    hit_tokens, is_async = scheduler.get_num_new_matched_tokens(
        matching_request, num_computed_tokens=0
    )
    assert hit_tokens is not None
    assert (hit_tokens, is_async) == (expected_hit, True)

    assert (
        gpu_manager.allocate_slots(
            matching_request,
            num_new_tokens=0,
            num_external_computed_tokens=hit_tokens,
            delay_cache_blocks=True,
        )
        is not None
    )
    load_blocks = gpu_manager.get_blocks(matching_request.request_id)
    scheduler.update_state_after_alloc(matching_request, load_blocks, hit_tokens)
    load_meta = scheduler.build_connector_meta(
        make_scheduler_output(
            {matching_request.request_id: 0},
            new_reqs={matching_request.request_id: load_blocks.get_block_ids()},
        )
    )
    # SWA loads only the eight-block tail after null padding; a sharded full
    # draft must load every prefix block, with the same DCP geometry as the target.
    num_draft_blocks = 8 if draft_sliding_window else hit_tokens // draft_block_size
    assert load_meta.load_gpu_blocks == [
        block.block_id
        for block in (
            *load_blocks.blocks[0],
            *load_blocks.blocks[1][-num_draft_blocks:],
        )
    ]
    assert (
        len(load_meta.load_gpu_blocks)
        == hit_tokens // scheduler_block_size + num_draft_blocks
    )
    target_hashes = [
        make_block_hash_with_group_id(matching_request.block_hashes[(i + 1) * 8 - 1], 0)
        for i in range(hit_tokens // scheduler_block_size)
    ]
    draft_hashes = [
        make_block_hash_with_group_id(
            matching_request.block_hashes[(i + 1) * draft_block_size // block_size - 1],
            1,
        )
        for i in range(
            hit_tokens // draft_block_size - num_draft_blocks,
            hit_tokens // draft_block_size,
        )
    ]
    assert [
        scheduler.cpu_block_pool.blocks[bid].block_hash
        for bid in load_meta.load_cpu_blocks
    ] == target_hashes + draft_hashes


# Joint-hit bookkeeping uses real block pools without model configuration.
def _joint_metadata_case(groups, group_sizes, length, *, uncached=0):
    from types import SimpleNamespace
    from unittest.mock import Mock

    gpu, cpu = (BlockPool(32, True, BLOCK_SIZE) for _ in range(2))
    lookup = JointCacheLookup(gpu, cpu)
    gpu_blocks = gpu.get_new_blocks(4)
    cpu_blocks = cpu.get_new_blocks(4)
    gpu.free_blocks(gpu_blocks)
    cpu.free_blocks(cpu_blocks)
    raw_groups = groups(gpu.null_block, gpu_blocks, cpu_blocks)
    coordinator = SimpleNamespace(
        single_type_managers=[SimpleNamespace(block_size=n) for n in group_sizes],
        find_longest_cache_hit=Mock(return_value=(raw_groups, length, uncached)),
    )
    return lookup, coordinator, raw_groups, gpu_blocks, cpu_blocks


def test_joint_hit_shares_sparse_null_metadata(monkeypatch):
    """Long null prefixes retain their positions without per-position objects."""
    import vllm.v1.core.kv_cache_lookup as module

    lookup, coordinator, raw, gpu, _ = _joint_metadata_case(
        lambda null, gpu, cpu: ([null] * 1024 + [gpu[0]], [null] * 512 + [gpu[1]]),
        [16, 32],
        16400,
    )
    constructed = []

    def record_wrapper(*args):
        wrapper = CacheHitBlock(*args)
        constructed.append(wrapper)
        return wrapper

    monkeypatch.setattr(module, "CacheHitBlock", record_wrapper)
    hit = JointCacheHit.find(coordinator, lookup, [], 16400, 32)
    assert len(constructed) == 3
    assert hit.blocks[0][0] is hit.blocks[0][1023] is hit.blocks[1][511]
    assert hit.num_computed_tokens == hit.num_gpu_prefix_tokens == 16400
    assert not hit.needs_load
    allocated = hit.allocation_blocks()
    assert [len(group) for group in allocated] == [1025, 513]
    assert all(
        a is b for result, source in zip(allocated, raw) for a, b in zip(result, source)
    )
    hit.pin()
    assert [block.ref_cnt for block in gpu[:2]] == [1, 1]
    hit.release()
    assert all(block.ref_cnt == 0 for block in gpu)
    assert lookup.gpu.null_block.ref_cnt == lookup.cpu.null_block.ref_cnt == 0


def test_joint_hit_mixed_group_coverage_and_placeholders():
    """CPU token coverage is a union across group sizes; nulls stay positional."""
    lookup, coordinator, _, gpu, cpu = _joint_metadata_case(
        lambda null, gpu, cpu: ([gpu[0], cpu[0]], [null, cpu[1], gpu[1], gpu[2]]),
        [32, 16],
        64,
        uncached=16,
    )
    hit = JointCacheHit.find(coordinator, lookup, [], 64, 32)
    assert gpu[0].block_id == cpu[0].block_id
    assert not hit.blocks[0][0].is_cpu and hit.blocks[0][1].is_cpu
    assert hit.num_computed_tokens == 64
    assert hit.num_cpu_tokens == 48
    assert hit.num_gpu_tokens == 16
    assert hit.num_gpu_prefix_tokens == 0
    assert hit.shared_prefix_boundary == 80
    allocated = hit.allocation_blocks()
    assert allocated[0][0] is gpu[0]
    assert allocated[1][0] is lookup.null_block
    assert allocated[0][1].block_id == allocated[1][1].block_id == -1
    assert allocated[0][1] is not allocated[1][1]
    assert allocated[0][1].pool is allocated[1][1].pool is None
    hit.pin()
    assert [block.ref_cnt for block in gpu[:3]] == [1, 1, 1]
    assert [block.ref_cnt for block in cpu[:2]] == [1, 1]
    hit.release()
    assert all(block.ref_cnt == 0 for block in [*gpu, *cpu])


def test_joint_hit_pin_preserves_duplicate_reference_counts():
    """Repeated positions own repeated references even to the same block."""
    lookup, coordinator, _, gpu, cpu = _joint_metadata_case(
        lambda null, gpu, cpu: ([gpu[0], gpu[0], cpu[0], cpu[0]],),
        [16],
        64,
    )
    hit = JointCacheHit.find(coordinator, lookup, [], 64, 16)
    hit.pin()
    assert gpu[0].ref_cnt == cpu[0].ref_cnt == 2
    with pytest.raises(AssertionError):
        hit.pin()
    hit.release()
    hit.release()
    assert gpu[0].ref_cnt == cpu[0].ref_cnt == 0
    assert lookup.gpu.get_num_free_blocks() == lookup.cpu.get_num_free_blocks() == 31


def test_joint_hit_pins_retained_cpu_state_beyond_common_prefix():
    """Retained hybrid states must stay pinned even outside CPU token coverage."""
    lookup, coordinator, _, _, cpu = _joint_metadata_case(
        lambda null, gpu, cpu: ([gpu[0]], [null, null, null, cpu[0]]),
        [32, 32],
        32,
        uncached=96,
    )
    hit = JointCacheHit.find(coordinator, lookup, [], 128, 32)
    assert hit.num_cpu_tokens == 0 and not hit.needs_load
    assert hit.shared_prefix_boundary == 128
    assert hit.blocks[1][3].is_cpu
    hit.pin()
    assert cpu[0].ref_cnt == 1
    hit.release()
    assert cpu[0].ref_cnt == 0


def test_joint_hit_reconciles_unaligned_cpu_result_before_pin():
    """A CPU source discarded by alignment must not be pinned or counted."""
    lookup, coordinator, _, gpu, cpu = _joint_metadata_case(
        lambda null, gpu, cpu: ([gpu[0], cpu[0]],),
        [16],
        31,
    )
    coordinator.find_longest_cache_hit.side_effect = [
        (([gpu[0], cpu[0]],), 31, 0),
        (([gpu[0]],), 16, 15),
    ]
    hit = JointCacheHit.find(coordinator, lookup, [], 31, 16)
    assert [
        call.args[1] for call in coordinator.find_longest_cache_hit.call_args_list
    ] == [31, 16]
    assert hit.num_computed_tokens == hit.num_gpu_prefix_tokens == 16
    assert hit.shared_prefix_boundary == 31
    assert not hit.needs_load
    hit.pin()
    assert gpu[0].ref_cnt == 1 and cpu[0].ref_cnt == 0
    hit.release()


def test_joint_hit_pin_and_release_do_not_rescan_padding():
    """Pin lifetime work follows actual blocks, not a long positional prefix."""
    lookup, coordinator, _, gpu, _ = _joint_metadata_case(
        lambda null, gpu, cpu: ([null] * 1024 + [gpu[0]],), [16], 16400
    )
    hit = JointCacheHit.find(coordinator, lookup, [], 16400, 16)

    class NoScan(list):
        def __iter__(self):
            raise AssertionError("pin/release rescanned positional padding")

    hit.blocks = tuple(NoScan(group) for group in hit.blocks)
    hit.pin()
    assert gpu[0].ref_cnt == 1
    hit.release()
    assert gpu[0].ref_cnt == 0


def test_joint_hit_direct_construction_preserves_pin_lifetime():
    """Callers constructing a hit directly still get balanced pool ownership."""
    lookup, _, _, gpu, cpu = _joint_metadata_case(lambda *args: (), [], 0)
    hit = JointCacheHit(
        blocks=(
            [
                CacheHitBlock(lookup.null_block),
                CacheHitBlock(gpu[0]),
                CacheHitBlock(cpu[0], True),
            ],
        ),
        num_computed_tokens=48,
        num_gpu_prefix_tokens=32,
        shared_prefix_boundary=0,
        num_cpu_tokens=16,
        lookup=lookup,
    )
    hit.pin()
    assert gpu[0].ref_cnt == cpu[0].ref_cnt == 1
    hit.release()
    assert gpu[0].ref_cnt == cpu[0].ref_cnt == 0
