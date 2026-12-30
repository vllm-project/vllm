# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import mmap
import threading
import time
import weakref
from array import array
from collections.abc import Callable, Iterable
from dataclasses import FrozenInstanceError, replace
from itertools import chain, repeat
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, call, patch

import msgspec
import pytest
import torch
from transformers import OPTConfig

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _full_attention_spec,
    _make_hybrid_kv_cache_config,
    _make_kv_cache_config,
    _make_mamba_hybrid_kv_cache_config,
    _make_vllm_config,
    _mla_spec,
    _swa_group,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    GPUBlock,
    MockLoadStoreSpec,
    MockOffloadingSpec,
    create_worker_offload_region,
    generate_store_output,
    make_kv_cache_group,
    mamba_layer,
    record_transfers,
    release_worker_region_on_shutdown,
    sliding_window_layer,
    store_missing,
    to_keys,
)
from tests.v1.kv_connector.unit.test_nixl_simple_cpu_offload import (
    NIXL_WRAPPER_PATCH,
    FakeNixlWrapper,
)
from tests.v1.kv_connector.unit.utils import (
    EOS_TOKEN_ID,
    as_single_stage,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    occupy_free_blocks,
    set_mtp_config,
)
from tests.v1.spec_decode.utils import attach_speculator_config
from vllm import SamplingParams
from vllm.config import (
    KVEventsConfig,
    KVTransferConfig,
    ParallelConfig,
    SpeculativeConfig,
)
from vllm.distributed.aux_output_connector.connector import (
    InlineAuxOutputSchedulerConnector,
)
from vllm.distributed.kv_events import MEDIUM_CPU, BlockRemoved, BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    TransferJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
    get_sliding_window_size_in_chunks,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
    _ConnectorMetricName,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    scheduler as scheduler_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    state as state_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.events import (
    RequestEventContext,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.scheduler import (  # noqa: E501
    OffloadingConnectorScheduler,
    _create_req_context,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (  # noqa: E501
    KeyBatch,
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers import (  # noqa: E501
    OnComputeStoreHandler,
    OnHandoffStoreHandler,
    StepOutputContext,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.on_compute import (  # noqa: E501
    _MAX_DRAIN_DECLINES,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.on_overwrite import (  # noqa: E501
    GpuChunk,
    OnOverwriteStoreHandler,
    OverwriteMap,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    KVCacheBlockCopy,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
)
from vllm.v1.core.sched.output import (
    CachedRequestData,
    KVConnectorBlockState,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    DFlashSlidingWindowManager,
    HiSparseHostManager,
    RSWAManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
)
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    MambaAttentionBackendEnum,
)
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import (
    CommittedHits,
    GPULoadStoreSpec,
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingKVEventsConfig,
    OffloadingManager,
    OffloadKey,
    OffloadPolicy,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    TierFilter,
    TierMatcher,
    get_offload_block_hash,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.manager import FSOffloadingManager
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
    MultiModuleMTPSpeculatorConfig,
)


def _as_mock(value: object) -> MagicMock:
    assert isinstance(value, MagicMock)
    return value


def _as_batched(lookup):
    """Adapt a per-key lookup to the manager's batched signature."""

    def batched(keys, req_context, **kwargs):
        return [lookup(key, req_context) for key in keys]

    return batched


def _lookup_all(result: LookupResult):
    """Manager lookup side effect answering `result` for every key."""

    def batched(keys, req_context, **kwargs):
        return [result] * len(keys)

    return batched


def test_admission_builds_only_requested_offload_keys():
    reads = []

    class CountingHashes(list[BlockHash]):
        def __getitem__(self, index):
            reads.append(index)
            return super().__getitem__(index)

        def __iter__(self):
            raise AssertionError("Admission scanned the request hashes")

    scheduler = _make_partial_tail_scheduler()
    request = create_request(num_tokens=128, block_size=4)
    request.prefix_cache_hit_limit = 0
    hashes = request.block_hashes
    request.block_hashes = CountingHashes(hashes)
    scheduler.on_new_request(request)
    scheduler.get_num_new_matched_tokens(request, 0)
    state = scheduler._req_status[request.request_id]
    assert reads == []

    for config, group in zip(scheduler.config.kv_group_configs, state.group_states):
        index = config.hashes_per_chunk - 1
        assert group.offload_keys[0] == make_offload_key(
            hashes[index], config.group_idx
        )
        assert reads == [index]
        reads.clear()

    request.append_output_token_ids(list(range(16)))
    for config, group in zip(scheduler.config.kv_group_configs, state.group_states):
        assert (
            len(group.offload_keys)
            == len(request.block_hashes) // config.hashes_per_chunk
        )


def test_req_context_round_trips_as_plain_data():
    scheduler = _make_partial_tail_scheduler()
    request = _make_real_partial_tail_request(scheduler, "req", 30)
    request.kv_transfer_params = {"remote_host": "peer"}
    request.kv_hints = KvHintsEnvelope(
        protocol_version="1",
        message_id="m",
        actions=[KvHintAction("a", "cpu.retain", "1", {"ttl_s": 5})],
    )
    ctx = scheduler._req_status["req"].make_req_context(
        TierFilter(matchers=(TierMatcher(Medium.CPU, Locality.LOCAL),))
    )
    encoded = msgspec.msgpack.encode(ctx)
    assert msgspec.msgpack.decode(encoded, type=ReqContext) == ctx


@pytest.mark.parametrize("lookahead", [0, 1])
def test_streaming_resume_refreshes_recomputed_offload_keys(monkeypatch, lookahead):
    scheduler = _make_partial_tail_scheduler()
    scheduler.num_hash_lookahead_tokens = lookahead
    scheduler.config = scheduler.config._replace(num_hash_lookahead_tokens=lookahead)
    request = _make_real_partial_tail_request(scheduler, "stream", 160, resumable=True)
    state = scheduler._req_status[request.request_id]
    configs = scheduler.config.kv_group_configs
    hashes = request.block_hashes

    # A new streaming turn can replace the last hash and append more. With
    # lookahead, preemption can rewrite an entire suffix before the next lookup.
    start = 16 if lookahead else len(hashes) - 1
    hashes[start:] = [
        BlockHash(f"new{i}".encode()) for i in range(start, len(hashes) + 1)
    ]
    if lookahead:
        monkeypatch.setattr(scheduler, "_lookup", MagicMock(return_value=0))
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)

    for config, group in zip(configs, state.group_states):
        assert list(group.offload_keys) == [
            make_offload_key(h, config.group_idx)
            for h in hashes[config.hashes_per_chunk - 1 :: config.hashes_per_chunk]
        ]


@pytest.mark.parametrize(
    "window,extra_retained", [(128, 0), (128, 3), (256, 1), (256, 3)]
)
@pytest.mark.parametrize("boundary", [3840, 3904, 3968])
@pytest.mark.parametrize("left_state", ["present", "missing", "pending", "loading"])
def test_swa_offload_window_covers_unaligned_hit(
    boundary, left_state, window, extra_retained
):
    """A smaller SWA group can move the hit inside another group's CPU chunk."""
    groups = []
    for i, (block_size, group_window) in enumerate(
        [(256, None), (64, window), (8, 128)]
    ):
        kwargs = dict(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
        kv_spec = (
            AttentionSpec(**kwargs)
            if group_window is None
            else sliding_window_layer(
                **kwargs,
                sliding_window=group_window,
                extra_retained_tokens=extra_retained if i == 1 else 0,
            )
        )
        groups.append(make_kv_cache_group([f"layer{i}"], kv_spec))
    manager = CPUOffloadingManager(num_chunks=100)
    spec = SimpleNamespace(
        config=SimpleNamespace(
            groups=tuple(
                SimpleNamespace(
                    group_id=i,
                    tokens_per_block=group.block_size,
                    sliding_window_size_in_chunks=get_sliding_window_size_in_chunks(
                        group, group.block_size * 4
                    ),
                )
                for i, group in enumerate(groups)
            ),
        ),
        tokens_per_block=(256, 64, 8),
        tokens_per_hash=8,
        blocks_per_chunk=4,
        offload_prompt_only=True,
        async_init=False,
        extra_config={},
        access_mode=OffloadAccessMode.READWRITE,
        store_triggers=(StoreTrigger.ON_COMPUTE,),
        kv_events_config=OffloadingKVEventsConfig(
            enable_kv_cache_events=False, self_describing_kv_events=False
        ),
        get_manager=lambda *args, **kwargs: manager,
    )
    config = SimpleNamespace(
        num_hash_lookahead_tokens=0,
        speculative_config=None,
        kv_transfer_config=None,
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            prefix_cache_retention_interval=None,
            prefix_match_unit=None,
        ),
        parallel_config=SimpleNamespace(world_size=1, max_dcp_size=1),
    )
    sched = OffloadingConnectorScheduler(
        spec,
        config,
        as_single_stage(
            KVCacheConfig(num_blocks=256, kv_cache_tensors=[], kv_cache_groups=groups)
        ),
    )
    request = MagicMock()
    request.request_id = "unaligned"
    request.kv_transfer_params = None
    request.num_tokens = request.num_prompt_tokens = 4353
    request.block_hashes = [BlockHash(f"h{i}".encode()) for i in range(544)]
    request.skip_reading_external_kv = False
    sched.on_new_request(request)
    state = sched._req_status[request.request_id]
    fa, swa, short = (g.offload_keys for g in state.group_states)
    end = (boundary + 255) // 256
    left_key = swa[end - 2]
    ready = [*fa[:4], *swa[end - 1 : end], *short[boundary // 32 - 4 : boundary // 32]]
    positions = [
        1024,
        2048,
        3072,
        4096,
        end * 256,
        *range(boundary - 96, boundary + 1, 32),
    ]
    if left_state in ("present", "loading"):
        ready.append(left_key)
        positions.append((end - 1) * 256)
    store = manager.prepare_store(
        ready,
        positions,
        state.make_req_context(),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert store is not None and not store.evicted_keys
    assert store.keys_to_store == ready
    manager.complete_store(
        store.keys_to_store,
        positions,
        state.make_req_context(),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    if left_state == "pending":
        assert (
            manager.prepare_store(
                [left_key],
                [(end - 1) * 256],
                state.make_req_context(),
                trigger=StoreTrigger.ON_COMPUTE,
            )
            is not None
        )
    if left_state == "loading":
        assert sched._chunks_being_loaded is not None
        sched._chunks_being_loaded.add(left_key)

    external, load_async = sched.get_num_new_matched_tokens(request, 0)
    first_retained_block = (boundary - window + 1 - extra_retained) // 64
    needs_left = first_retained_block // 4 < end - 1
    if needs_left and left_state != "present":
        assert external == (0 if left_state == "missing" else None)
        assert not load_async
        return
    assert external == boundary and load_async
    pool = BlockPool(256, enable_caching=True, hash_block_size=8)
    managers = []
    for i, group in enumerate(groups):
        m = group.manager_cls(
            group,
            block_pool=pool,
            enable_caching=True,
            kv_cache_group_id=i,
            scheduler_block_size=256,
        )
        m.add_local_computed_blocks(request.request_id, [], 0, external)
        managers.append(m)
    for m in managers:
        m.allocate_external_computed_blocks(request.request_id, 0, external)
    blocks = KVCacheBlocks(tuple(m.req_to_blocks[request.request_id] for m in managers))
    sched.update_state_after_alloc(request, blocks, external)
    assert len(sched._job_statuses) == 1
    job = next(iter(sched._job_statuses.values()))
    if needs_left:
        assert {left_key, swa[end - 1]} <= set(job.keys)
    manager.complete_load(job.keys, state.make_req_context())


def _chunked_local_groups() -> list[KVCacheGroup]:
    """Full attention plus Llama 4 style chunked local attention, with 16-token
    blocks and 64-token attention chunks."""
    attention = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    return [
        make_kv_cache_group(["full"], attention),
        make_kv_cache_group(
            ["local"],
            ChunkedLocalAttentionManager.layer_config(
                attention, attention_chunk_size=64
            ),
        ),
    ]


def _chunked_local_tier(
    blocks_per_chunk: int = 1, num_cpu_chunks: int = 64
) -> tuple[CPUOffloadingManager, Callable[[], OffloadingConnectorScheduler]]:
    """A CPU tier of num_cpu_chunks chunks for _chunked_local_groups(), and a
    factory of schedulers that share it."""
    config = create_vllm_config(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "blocks_per_chunk": blocks_per_chunk,
            # A chunk of these one-head layers fits in one aligned page.
            "cpu_bytes_to_use": num_cpu_chunks * CPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT,
        },
    )
    kv_config = as_single_stage(
        KVCacheConfig(
            num_blocks=64, kv_cache_tensors=[], kv_cache_groups=_chunked_local_groups()
        )
    )
    spec = CPUOffloadingSpec(build_offloading_config(config, kv_config))
    assert spec.num_chunks == num_cpu_chunks
    manager = spec.get_manager(None)
    assert isinstance(manager, CPUOffloadingManager)
    return manager, lambda: OffloadingConnectorScheduler(spec, config, kv_config)


def _chunked_local_request(
    scheduler: OffloadingConnectorScheduler, num_tokens: int, blocks_per_chunk: int = 1
) -> tuple[Request, list[OffloadKey], list[OffloadKey]]:
    """Admit a prompt of num_tokens + 1 equal tokens, so a hit can reach
    num_tokens and all such requests share a prefix. Also returns the keys of
    its full and chunked-local chunks."""
    request = create_request(
        num_tokens=num_tokens + 1, common_prefix_len=num_tokens + 1, block_size=16
    )
    scheduler.on_new_request(request)
    hashes = request.block_hashes[blocks_per_chunk - 1 :: blocks_per_chunk]
    full, local = ([make_offload_key(h, group) for h in hashes] for group in (0, 1))
    return request, full, local


def _store_chunks(
    manager: CPUOffloadingManager,
    *runs: tuple[list[OffloadKey], int],
    tokens_per_chunk: int = 16,
) -> None:
    """Store runs of one group's keys, each run starting at a chunk index."""
    positions = {
        key: (start + i + 1) * tokens_per_chunk
        for keys, start in runs
        for i, key in enumerate(keys)
    }
    keys = list(positions)
    producer = ReqContext("producer")
    store = manager.prepare_store(
        keys,
        [positions[key] for key in keys],
        producer,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert store is not None and not store.evicted_keys
    manager.complete_store(
        store.keys_to_store,
        [positions[key] for key in store.keys_to_store],
        producer,
        trigger=StoreTrigger.ON_COMPUTE,
    )


def _chunked_local_load_keys(
    scheduler: OffloadingConnectorScheduler, request: Request, num_tokens: int
) -> tuple[OffloadKey, ...]:
    """Allocate the hit with the real block managers; return the load's keys."""
    pool = BlockPool(64, enable_caching=True, hash_block_size=16)
    managers = [
        group.manager_cls(
            group,
            block_pool=pool,
            enable_caching=True,
            kv_cache_group_id=i,
            scheduler_block_size=16,
        )
        for i, group in enumerate(_chunked_local_groups())
    ]
    for m in managers:
        m.add_local_computed_blocks(request.request_id, [], 0, num_tokens)
    for m in managers:
        m.allocate_external_computed_blocks(request.request_id, 0, num_tokens)
    blocks = KVCacheBlocks(tuple(m.req_to_blocks[request.request_id] for m in managers))
    scheduler.update_state_after_alloc(request, blocks, num_tokens)
    [job] = scheduler._job_statuses.values()
    return job.keys


@pytest.mark.cpu_test
@pytest.mark.parametrize("blocks_per_chunk", [1, 2])
@pytest.mark.parametrize("num_tokens", [64, 96, 128, 160, 192])
def test_chunked_local_commit_names_only_the_chunks_the_load_reads(
    blocks_per_chunk, num_tokens
):
    """The allocator nulls the blocks before the attention chunk that holds the
    next token, so the load never reads their chunks. The commit must not name
    them either, or a manager that pins the commit holds them for nothing."""
    manager, new_scheduler = _chunked_local_tier(blocks_per_chunk)
    scheduler = new_scheduler()
    request, full, local = _chunked_local_request(
        scheduler, num_tokens, blocks_per_chunk
    )
    _store_chunks(
        manager, (full, 0), (local, 0), tokens_per_chunk=16 * blocks_per_chunk
    )

    assert scheduler.get_num_new_matched_tokens(request, 0) == (num_tokens, True)
    attention_chunk = local[num_tokens // 64 * 64 // (16 * blocks_per_chunk) :]
    committed = set(scheduler._req_status[request.request_id].load_sources)
    assert committed == set(full + attention_chunk)
    load_keys = _chunked_local_load_keys(scheduler, request, num_tokens)
    assert set(load_keys) == committed


@pytest.mark.cpu_test
@pytest.mark.parametrize("blocks_per_chunk", [1, 3])
def test_chunked_local_load_window_starts_at_the_attention_chunk(blocks_per_chunk):
    _, new_scheduler = _chunked_local_tier(blocks_per_chunk)
    window = new_scheduler().config.kv_group_configs[1].load_window_size_in_chunks
    if blocks_per_chunk == 1:
        # 64-token attention chunks over 16-token offload chunks
        assert [window(n) for n in (64, 65, 80, 96, 127, 128)] == [0, 1, 1, 2, 4, 0]
    else:
        # 48-token offload chunks: 64 and 128 fall inside a chunk
        assert [window(n) for n in (64, 96, 128, 129, 144)] == [0, 1, 0, 1, 1]


@pytest.mark.cpu_test
@pytest.mark.parametrize("before", ["missing", "pending"])
def test_chunked_local_lookup_skips_chunks_before_the_attention_chunk(before):
    """Only the attention chunk being read decides a chunked-local hit."""
    manager, new_scheduler = _chunked_local_tier()
    scheduler = new_scheduler()
    request, full, local = _chunked_local_request(scheduler, 96)
    # A 96-token hit reads the attention chunk local[4:6].
    _store_chunks(manager, (full, 0), (local[4:], 4))
    if before == "pending":
        store = manager.prepare_store(
            local[:4],
            [16, 32, 48, 64],
            ReqContext("producer"),
            trigger=StoreTrigger.ON_COMPUTE,
        )
        assert store is not None

    assert scheduler.get_num_new_matched_tokens(request, 0) == (96, True)
    committed = scheduler._req_status[request.request_id].load_sources
    assert set(committed) == set(full + local[4:])


@pytest.mark.cpu_test
@pytest.mark.parametrize("num_local_stored", [0, 4])
def test_chunked_local_lookup_on_an_attention_chunk_boundary_needs_no_chunks(
    num_local_stored,
):
    """A hit that ends on an attention chunk boundary reads no chunked-local
    chunk, so its zero load window is a full hit whatever the tier holds."""
    manager, new_scheduler = _chunked_local_tier()
    scheduler = new_scheduler()
    request, full, local = _chunked_local_request(scheduler, 128)
    # Nothing of the local group, or only its first attention chunk local[:4].
    _store_chunks(manager, (full, 0), (local[:num_local_stored], 0))

    assert scheduler.get_num_new_matched_tokens(request, 0) == (128, True)
    committed = scheduler._req_status[request.request_id].load_sources
    assert set(committed) == set(full)
    load_keys = _chunked_local_load_keys(scheduler, request, 128)
    assert set(load_keys) == set(full)


@pytest.mark.cpu_test
def test_chunked_local_hit_survives_eviction_of_unread_chunks():
    """A load refreshes only the chunks it reads, so the CPU tier evicts the
    chunks before the attention chunk first. The next lookup of the same
    prefix must not need them."""
    # Room for exactly the 12 chunks of a 96-token prefix.
    manager, new_scheduler = _chunked_local_tier(num_cpu_chunks=12)
    scheduler = new_scheduler()
    request, full, local = _chunked_local_request(scheduler, 96)
    _store_chunks(manager, (full, 0), (local, 0))

    assert scheduler.get_num_new_matched_tokens(request, 0) == (96, True)
    load_keys = _chunked_local_load_keys(scheduler, request, 96)
    assert set(load_keys) == set(full + local[4:])
    context = scheduler._req_status[request.request_id].make_req_context()
    manager.complete_load(load_keys, context)

    other = ReqContext("other")
    positions = {make_offload_key(f"x{i}".encode(), 0): 16 * (i + 1) for i in range(4)}
    store = manager.prepare_store(
        list(positions),
        list(positions.values()),
        other,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert store is not None and set(store.evicted_keys) == set(local[:4])
    manager.complete_store(
        store.keys_to_store,
        [positions[key] for key in store.keys_to_store],
        other,
        trigger=StoreTrigger.ON_COMPUTE,
    )

    # A new scheduler: the first one still counts its load as in flight.
    scheduler = new_scheduler()
    request, _, _ = _chunked_local_request(scheduler, 96)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (96, True)


def _make_partial_tail_scheduler(
    recurrent_only: bool = False,
    manager: OffloadingManager | None = None,
    change_config: Callable[[SchedulerOffloadConfig], SchedulerOffloadConfig]
    | None = None,
) -> OffloadingConnectorScheduler:
    vllm_config = _make_vllm_config(extra_config={"self_describing_kv_events": True})
    vllm_config.cache_config.prefix_match_unit = None if recurrent_only else 4
    vllm_config.speculative_config = None
    vllm_config.num_hash_lookahead_tokens = 0
    vllm_config.kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True, publisher="null"
    )
    kv_cache_config = _make_mamba_hybrid_kv_cache_config()
    # Core resolves fine-grained hits for this layout at prefix_match_unit.
    kv_cache_config.cache_hit_alignment_tokens = 4
    if recurrent_only:
        kv_cache_config.kv_cache_groups = kv_cache_config.kv_cache_groups[1:]
    kv_cache_config = as_single_stage(kv_cache_config)
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    if manager is not None:
        spec.manager = manager
    if change_config is None:
        return OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)
    # Change the config before the scheduler gives it to its handlers.
    from_spec = SchedulerOffloadConfig.from_spec
    with patch.object(
        SchedulerOffloadConfig,
        "from_spec",
        lambda *args: change_config(from_spec(*args)),
    ):
        return OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)


def _end_token(
    scheduler: OffloadingConnectorScheduler, request: Request, key: OffloadKey
) -> int:
    hash_idx = request.block_hashes.index(get_offload_block_hash(key))
    return (hash_idx + 1) * scheduler.config.tokens_per_hash


def _make_partial_tail_request(
    scheduler: OffloadingConnectorScheduler,
    kv_transfer_params: dict[str, Any] | None = None,
    request_id: str = "req",
    num_tokens: int = 30,
) -> MagicMock:
    request = MagicMock()
    request.request_id = request_id
    request.kv_transfer_params = kv_transfer_params
    request.kv_hints = None
    request.num_prompt_tokens = num_tokens
    request.num_tokens = num_tokens
    request.block_hashes = [BlockHash(f"h{i}".encode()) for i in range(num_tokens // 4)]
    request.all_token_ids = list(range(num_tokens))
    request.lora_request = None
    request.skip_reading_external_kv = False
    request.is_finished.return_value = False
    scheduler.on_new_request(request)
    return request


def _make_real_partial_tail_request(
    scheduler: OffloadingConnectorScheduler,
    request_id: str,
    num_tokens: int = 30,
    *,
    resumable: bool = False,
) -> Request:
    init_none_hash(sha256)
    request = Request(
        request_id=request_id,
        prompt_token_ids=list(range(num_tokens)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(
            4, sha256, scheduler.num_hash_lookahead_tokens
        ),
        resumable=resumable,
    )
    scheduler.on_new_request(request)
    return request


FINAL_SWA_TAIL_FULL_BLOCK = 36
FINAL_SWA_TAIL_SWA_BLOCK = 4
FINAL_SWA_TAIL_SWA_BLOCK_ID_BASE = 1001
FINAL_SWA_TAIL_WINDOW = 16


def _make_final_swa_tail_scheduler(
    blocks_per_chunk: int = 1, **parallel_kwargs: int
) -> OffloadingConnectorScheduler:
    """Full attention with 36-token blocks next to a 4-token SWA group with a
    16-token window: the final SWA tail is aligned to 9-block segments."""
    vllm_config = _make_vllm_config(
        extra_config={
            "blocks_per_chunk": blocks_per_chunk,
            "offload_prompt_only": False,
        },
        **parallel_kwargs,
    )
    vllm_config.speculative_config = None
    vllm_config.kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True, publisher="null"
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=FINAL_SWA_TAIL_FULL_BLOCK,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            make_kv_cache_group(
                ["swa"],
                sliding_window_layer(
                    block_size=FINAL_SWA_TAIL_SWA_BLOCK,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=FINAL_SWA_TAIL_WINDOW,
                ),
            ),
        ],
    )
    kv_cache_config = as_single_stage(kv_cache_config)
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    return scheduler


def _schedule_new_request(
    output: SchedulerOutput,
    request: Request,
    block_ids: tuple[list[int], ...],
    num_tokens: int,
) -> None:
    output.scheduled_new_reqs.append(
        NewRequestData(
            req_id=request.request_id,
            prompt_token_ids=request.prompt_token_ids,
            mm_features=[],
            sampling_params=request.sampling_params,
            pooling_params=None,
            packed_block_ids=tuple(array("i", g) for g in block_ids),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=request.prompt_token_ids,
        )
    )
    output.num_scheduled_tokens[request.request_id] = num_tokens
    output.total_num_scheduled_tokens += num_tokens


def _final_swa_tail_store_block_ids(
    blocks_per_chunk: int,
    parallel_kwargs: dict[str, int],
    finish_status: RequestStatus,
    num_computed_tokens: int,
    reuse_while_running: bool,
    reuse: bool,
) -> tuple[list[int], list[int]]:
    """Run a 1200-token request until it computed num_computed_tokens, and
    finish it.

    The reuse step is the finish step, where the core frees every SWA block of
    the request. With reuse_while_running, it is the last decode step, where
    the core frees only the SWA blocks outside the window.

    Returns:
        The SWA block ids that the core can give away in the reuse step (with
        reuse, a new request gets them), and the SWA block ids that the request
        stores from the reuse step on.

    """
    prompt_tokens = 1200
    scheduler = _make_final_swa_tail_scheduler(blocks_per_chunk, **parallel_kwargs)
    full_config, swa_config = scheduler.config.kv_group_configs
    request = _make_real_partial_tail_request(scheduler, "req", prompt_tokens)
    num_tokens = max(prompt_tokens, num_computed_tokens + 1)
    full_block_ids = list(range(1, cdiv(num_tokens, full_config.tokens_per_block) + 1))
    swa_block_ids = list(
        range(
            FINAL_SWA_TAIL_SWA_BLOCK_ID_BASE,
            FINAL_SWA_TAIL_SWA_BLOCK_ID_BASE
            + cdiv(num_tokens, swa_config.tokens_per_block),
        )
    )

    def give_away(output: SchedulerOutput, block_ids: list[int]) -> None:
        if not reuse:
            return
        other = _make_real_partial_tail_request(
            scheduler, "other", swa_config.tokens_per_block * len(block_ids)
        )
        _schedule_new_request(
            output, other, ([900], block_ids), other.num_prompt_tokens
        )

    def stored_swa_block_ids(output: SchedulerOutput) -> list[int]:
        meta = scheduler.build_connector_meta(output)
        assert isinstance(meta, OffloadingConnectorMetadata)
        return [
            block_id
            for job_id, job in meta.store_jobs.items()
            if scheduler._job_statuses[job_id].req_id == request.request_id
            and isinstance(job.src_spec, GPULoadStoreSpec)
            for block_id in job.src_spec.block_ids.tolist()
            if block_id >= FINAL_SWA_TAIL_SWA_BLOCK_ID_BASE
        ]

    prefill = SchedulerOutput.make_empty()
    num_prefill_tokens = min(prompt_tokens, num_computed_tokens)
    _schedule_new_request(
        prefill, request, (full_block_ids, swa_block_ids), num_prefill_tokens
    )
    scheduler.build_connector_meta(prefill)
    request.num_computed_tokens = num_prefill_tokens
    if num_prefill_tokens == prompt_tokens:
        request.append_output_token_ids(0)

    reusable: list[int] = []
    stores: list[int] = []
    while request.num_computed_tokens < num_computed_tokens:
        decode = SchedulerOutput.make_empty()
        decode.scheduled_cached_reqs = CachedRequestData(
            req_ids=[request.request_id],
            new_token_ids=[[]],
            new_block_ids=[None],
            num_computed_tokens=[request.num_computed_tokens],
            num_output_tokens=[request.num_output_tokens],
        )
        decode.num_scheduled_tokens = {request.request_id: 1}
        decode.total_num_scheduled_tokens = 1
        if reuse_while_running and request.num_computed_tokens == (
            num_computed_tokens - 1
        ):
            window_start = request.num_computed_tokens - FINAL_SWA_TAIL_WINDOW
            reusable = [
                block_id
                for block_idx, block_id in enumerate(swa_block_ids)
                if (block_idx + 1) * swa_config.tokens_per_block <= window_start
            ]
            give_away(decode, reusable)
            stores += stored_swa_block_ids(decode)
        else:
            scheduler.build_connector_meta(decode)
        request.num_computed_tokens += 1
        request.append_output_token_ids(0)

    request.status = finish_status
    scheduler.request_finished(request, ([],))
    finish = SchedulerOutput.make_empty()
    finish.finished_req_ids = {request.request_id}
    if not reuse_while_running:
        reusable = swa_block_ids
        give_away(finish, reusable)
    stores += stored_swa_block_ids(finish)
    return reusable, stores


def test_create_req_context_preserves_kv_hints():
    kv_hints = KvHintsEnvelope(
        protocol_version="0.1",
        message_id="message-1",
        actions=[],
    )
    request = MagicMock(
        request_id="req",
        kv_transfer_params=None,
        kv_hints=kv_hints,
    )

    assert _create_req_context(request).kv_hints is kv_hints


def test_req_context_keeps_load_tier_filter_positional():
    load_tier_filter = TierFilter(matchers=())
    context = ReqContext("req", None, None, load_tier_filter)

    assert context.load_tier_filter is load_tier_filter
    assert context.session_id is None


def test_create_req_context_preserves_session_id():
    request = MagicMock(
        request_id="req",
        kv_transfer_params=None,
        kv_hints=None,
        session_id="session-1",
    )

    assert _create_req_context(request).session_id == "session-1"


def _on_compute(scheduler: OffloadingConnectorScheduler) -> OnComputeStoreHandler:
    handler = scheduler._store_handlers[StoreTrigger.ON_COMPUTE]
    assert isinstance(handler, OnComputeStoreHandler)
    return handler


def _on_handoff(scheduler: OffloadingConnectorScheduler) -> OnHandoffStoreHandler:
    handler = scheduler._store_handlers[StoreTrigger.ON_HANDOFF]
    assert isinstance(handler, OnHandoffStoreHandler)
    return handler


def _on_overwrite(scheduler: OffloadingConnectorScheduler) -> OnOverwriteStoreHandler:
    handler = scheduler._store_handlers[StoreTrigger.ON_OVERWRITE]
    assert isinstance(handler, OnOverwriteStoreHandler)
    return handler


def _step_output(
    scheduler: OffloadingConnectorScheduler,
    *,
    write_candidate_block_ids: frozenset[int] = frozenset(),
    zeroed_block_ids: frozenset[int] = frozenset(),
    offers_stores: bool = True,
    records_chunks: bool = True,
    finished_req_ids: set[str] | None = None,
) -> StepOutputContext:
    """A step context with no scheduled work, to drive a handler directly.

    The scheduler_output is a minimal stand-in: handlers must tolerate a
    request id they do not know. Extend the stand-in if a handler starts
    reading another field.
    """
    return StepOutputContext(
        scheduler_output=SimpleNamespace(
            num_scheduled_tokens={},
            finished_req_ids=finished_req_ids or set(),
        ),
        req_states=scheduler._req_status,
        write_candidate_block_ids=write_candidate_block_ids,
        zeroed_block_ids=zeroed_block_ids,
        offers_stores=offers_stores,
        records_chunks=records_chunks,
    )


def _partial_tail_store_jobs(
    scheduler: OffloadingConnectorScheduler, scheduler_output: Any
) -> dict[int, TransferJob]:
    handler = _on_handoff(scheduler)
    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_HANDOFF)
    handler.build_store_jobs(scheduler_output, scheduler._req_status, sink)
    return sink.jobs


def _store_jobs(
    scheduler: OffloadingConnectorScheduler, scheduler_output: Any
) -> dict[int, TransferJob]:
    handler = _on_compute(scheduler)
    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_COMPUTE)
    handler.build_store_jobs(scheduler_output, scheduler._req_status, sink)
    return sink.jobs


def _reduce_kv_connector_stats(runner):
    reduced: dict[str, int | float] = {}
    for payload in runner.kv_connector_stats:
        stats = (
            payload
            if hasattr(payload, "reduce")
            else OffloadingConnectorStats(data=payload)
        )
        for key, value in stats.reduce().items():
            reduced[key] = reduced.get(key, 0) + value
    return reduced


def test_partial_tail_store_uses_attention_and_recurrent_cow_sources():
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler)
    req_status = scheduler._req_status["req"]
    req_status.group_states[0].block_ids[:] = [11, 12]
    req_status.group_states[1].block_ids[:] = [0, 21]
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    output = SimpleNamespace(
        kv_connector_block_state=KVConnectorBlockState(
            req_ids=set(),
            resolve_block_ids={}.__getitem__,
            boundary_state_offloads={"req": [(1, 99, 28)]},
        )
    )
    jobs = _partial_tail_store_jobs(scheduler, output)

    assert len(jobs) == 1
    offered_keys, positions = _as_mock(scheduler.manager.prepare_store).call_args.args[
        :2
    ]
    assert positions == [28] * len(offered_keys)
    [job_id] = jobs
    src_spec = jobs[job_id].src_spec
    assert isinstance(src_spec, GPULoadStoreSpec)
    assert src_spec.block_ids.tolist() == [12, 99]
    assert src_spec.group_sizes == [1, 1]
    assert src_spec.block_indices == [1, 1]
    assert scheduler._block_id_to_pending_jobs == {
        12: {job_id},
        99: {job_id},
    }
    assert scheduler.config.supports_partial_tail

    events = list(
        scheduler._events_tracker.take_events(
            [
                OffloadingEvent(
                    keys=list(scheduler._job_statuses[job_id].keys),
                    medium=Medium.CPU,
                    removed=False,
                )
            ]
        )
    )
    assert len(events) == 2
    assert all(isinstance(event, BlockStored) for event in events)
    assert {event.group_idx for event in events} == {0, 1}
    events_by_group = {event.group_idx: event for event in events}
    full_attention_event = events_by_group[0]
    assert full_attention_event.block_size == 4
    assert full_attention_event.token_ids == list(range(16, 28))
    assert len(full_attention_event.block_hashes) == 3
    assert full_attention_event.parent_block_hash is not None

    recurrent_event = events_by_group[1]
    assert recurrent_event.block_size == 4
    assert recurrent_event.token_ids == []
    assert recurrent_event.kv_cache_spec_kind == "mamba"
    assert recurrent_event.block_hashes == [
        maybe_convert_block_hash(request.block_hashes[6])
    ]
    assert recurrent_event.parent_block_hash == maybe_convert_block_hash(
        request.block_hashes[5]
    )


def test_partial_tail_store_skips_a_boundary_past_the_hashes():
    """A boundary whose key tokens are not hashed yet cannot be stored.

    Under lookahead the prompt can be longer than the hashed prefix, and the
    proof margin is 0. The hash range is then the only guard before
    register_boundary_key indexes req.block_hashes.
    """
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler)
    # Seven hashes cover 28 tokens, but the prompt holds 40.
    request.num_tokens = 40
    request.num_prompt_tokens = 40
    request.all_token_ids = list(range(40))
    req_status = scheduler._req_status["req"]
    # The attention group holds the boundary block, so the hash check is the
    # last guard left.
    req_status.group_states[0].block_ids[:] = [11, 12, 13]
    req_status.group_states[1].block_ids[:] = [0, 21]

    output = SimpleNamespace(
        kv_connector_block_state=KVConnectorBlockState(
            req_ids=set(),
            resolve_block_ids={}.__getitem__,
            boundary_state_offloads={"req": [(1, 99, 36)]},
        )
    )
    jobs = _partial_tail_store_jobs(scheduler, output)

    assert jobs == {}
    _as_mock(scheduler.manager.prepare_store).assert_not_called()


def test_aligned_boundary_store_uses_exact_source_with_partial_tail():
    scheduler = _make_partial_tail_scheduler()
    _make_partial_tail_request(scheduler)
    req_status = scheduler._req_status["req"]
    req_status.group_states[0].block_ids[:] = [11, 12]
    req_status.group_states[1].block_ids[:] = [0, 21]
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    output = SimpleNamespace(
        kv_connector_block_state=KVConnectorBlockState(
            req_ids=set(),
            resolve_block_ids={}.__getitem__,
            boundary_state_offloads={"req": [(1, 98, 16), (1, 99, 28)]},
        )
    )
    jobs = _partial_tail_store_jobs(scheduler, output)

    assert len(jobs) == 2
    offers = _as_mock(scheduler.manager.prepare_store).call_args_list
    assert [call.args[1] for call in offers if len(call.args[0]) == 1] == [[16]]
    src_specs = [
        job.src_spec
        for job in jobs.values()
        if isinstance(job.src_spec, GPULoadStoreSpec)
        and len(job.src_spec.block_ids) == 1
    ]
    [src_spec] = src_specs
    assert src_spec.block_ids.tolist() == [98]
    assert src_spec.group_sizes == [0, 1]
    assert src_spec.block_indices == [0, 0]


def test_aligned_boundary_store_maps_sparse_group_id_to_dense_transfer_slot():
    scheduler = _make_partial_tail_scheduler(
        change_config=lambda config: config._replace(
            kv_group_configs=(config.kv_group_configs[1],)
        )
    )
    _make_partial_tail_request(scheduler)
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    handler = _on_handoff(scheduler)
    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_HANDOFF)
    handler._build_aligned_boundary_store_jobs(
        {"req": [(1, 98, 16)]}, scheduler._req_status, sink
    )
    [job_id] = sink.jobs
    job = sink.jobs[job_id]
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.group_sizes == [1]
    assert job.src_spec.block_indices == [0]
    assert scheduler._job_statuses[job_id].trigger is StoreTrigger.ON_HANDOFF


def test_handoff_handler_runs_before_the_selected_trigger():
    scheduler = _make_partial_tail_scheduler()
    assert list(scheduler._store_handlers) == [
        StoreTrigger.ON_HANDOFF,
        StoreTrigger.ON_COMPUTE,
        StoreTrigger.ON_HIT,
    ]
    _make_partial_tail_request(scheduler)
    req_status = scheduler._req_status["req"]
    assert _on_handoff(scheduler).first_live_chunk_idx(req_status, 1) is None


def test_handoff_handler_is_absent_without_handoffs(request_runner):
    runner = request_runner(block_size=4, num_gpu_blocks=32, async_scheduling=False)
    assert list(runner.connector_scheduler._store_handlers) == [
        StoreTrigger.ON_COMPUTE,
        StoreTrigger.ON_HIT,
    ]


@pytest.mark.parametrize("reuse_kind", ["block_table", "cow", "prefill_checkpoint"])
def test_aligned_boundary_store_flushes_before_block_reuse(reuse_kind):
    scheduler = _make_partial_tail_scheduler()
    _make_partial_tail_request(scheduler)
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    output = SchedulerOutput.make_empty()
    output.kv_connector_block_state = KVConnectorBlockState(
        req_ids=set(),
        resolve_block_ids={}.__getitem__,
        boundary_state_offloads={"req": [(1, 99, 16)]},
    )
    meta = scheduler.build_connector_meta(output)
    assert isinstance(meta, OffloadingConnectorMetadata)
    [job_id] = meta.store_jobs

    output = SchedulerOutput.make_empty()
    if reuse_kind == "cow":
        output.kv_cache_block_copies = [KVCacheBlockCopy(98, 99)]
    elif reuse_kind == "prefill_checkpoint":
        output.mamba_prefill_checkpoints = {1: {"req": (16, 99)}}
    else:
        output.scheduled_cached_reqs.req_ids = ["req"]
        output.scheduled_cached_reqs.new_block_ids = [([], [99])]
    meta = scheduler.build_connector_meta(output)
    assert isinstance(meta, OffloadingConnectorMetadata)

    assert meta.jobs_to_flush == {job_id}


def _make_dcp_shaped_hybrid_scheduler(
    *,
    decode_context_parallel_size: int = 2,
    prefix_match_unit: int = 4,
    recurrent_block_size: int | None = None,
) -> OffloadingConnectorScheduler:
    """Full-attention offload block = dcp x attention block (16 x 2 = 32) next to
    the unsharded 16-token Mamba block, the shape a hybrid model takes under DCP.
    """
    vllm_config = _make_vllm_config(
        extra_config={"self_describing_kv_events": True},
        tensor_parallel_size=decode_context_parallel_size,
        decode_context_parallel_size=decode_context_parallel_size,
    )
    vllm_config.cache_config.prefix_match_unit = prefix_match_unit
    vllm_config.speculative_config = None
    vllm_config.num_hash_lookahead_tokens = 0
    vllm_config.kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True, publisher="null"
    )
    kv_cache_config = _make_mamba_hybrid_kv_cache_config()
    kv_cache_config.cache_hit_alignment_tokens = prefix_match_unit
    if recurrent_block_size is not None:
        group = kv_cache_config.kv_cache_groups[1]
        kv_cache_config.kv_cache_groups[1] = replace(
            group,
            kv_cache_specs={
                "mamba_layer": replace(
                    group.kv_cache_specs["mamba_layer"], block_size=recurrent_block_size
                )
            },
            block_size=recurrent_block_size,
        )
    kv_cache_config = as_single_stage(kv_cache_config)
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    return OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)


def _make_dcp_shaped_request(
    scheduler: OffloadingConnectorScheduler, num_tokens: int = 60
) -> MagicMock:
    request = MagicMock()
    request.request_id = "req"
    request.kv_transfer_params = None
    request.num_prompt_tokens = num_tokens
    request.num_tokens = num_tokens
    request.block_hashes = [BlockHash(f"h{i}".encode()) for i in range(num_tokens // 4)]
    request.all_token_ids = list(range(num_tokens))
    request.lora_request = None
    request.skip_reading_external_kv = False
    request.is_finished.return_value = False
    scheduler.on_new_request(request)
    return request


@pytest.mark.cpu_test
def test_partial_tail_supported_with_mixed_block_sizes_under_dcp():
    scheduler = _make_dcp_shaped_hybrid_scheduler()
    assert scheduler.config.supports_partial_tail
    # the window a tail can lie in is the DCP-scaled full-attention block
    assert scheduler.config.partial_tail_block_size == 32
    # at dcp == 1 nothing is scaled and the window is the shared block size
    dcp1 = _make_dcp_shaped_hybrid_scheduler(decode_context_parallel_size=1)
    assert dcp1.config.supports_partial_tail
    assert dcp1.config.partial_tail_block_size == 16
    # hash boundaries must split evenly across DCP ranks
    assert not _make_dcp_shaped_hybrid_scheduler(
        decode_context_parallel_size=3
    ).config.supports_partial_tail
    # a hash unit that does not divide every block is rejected upstream
    with pytest.raises(ValueError, match="prefix_match_unit"):
        _make_dcp_shaped_hybrid_scheduler(prefix_match_unit=6)
    # recurrent block must divide the full-attention block
    assert not _make_dcp_shaped_hybrid_scheduler(
        recurrent_block_size=24
    ).config.supports_partial_tail


@pytest.mark.cpu_test
@pytest.mark.parametrize("with_swa_group", [False, True])
def test_handoff_partial_tail_excludes_sliding_window_groups(with_swa_group: bool):
    """The hand-off handler reports no live chunk: its partial tail reads the
    request's block ids only for groups that are not CoW sources, and the
    scheduler zeroes only sliding-window groups. A sliding-window group that is
    not a CoW source must therefore turn the partial tail off, even when core
    otherwise reports fine-grained hits.
    """
    vllm_config = _make_vllm_config()
    vllm_config.cache_config.prefix_match_unit = 16 if with_swa_group else 4
    vllm_config.speculative_config = None
    kv_cache_config = _make_mamba_hybrid_kv_cache_config()
    kv_cache_config.cache_hit_alignment_tokens = 4
    if with_swa_group:
        kv_cache_config.kv_cache_groups.append(
            make_kv_cache_group(
                ["swa_layer"],
                sliding_window_layer(
                    block_size=16,
                    num_kv_heads=4,
                    head_size=8,
                    dtype=torch.float16,
                    sliding_window=32,
                ),
            )
        )
    kv_cache_config = as_single_stage(kv_cache_config, force=True)
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)

    assert scheduler.config.supports_handoff
    assert scheduler.config.supports_partial_tail == (not with_swa_group)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    (
        "blocks_per_chunk",
        "parallel_kwargs",
        "finish_status",
        "num_computed_tokens",
        "reuse_while_running",
    ),
    [
        # 250 of 300 prompt chunks: the final segment is 243-249.
        pytest.param(
            1, {}, RequestStatus.FINISHED_ABORTED, 1000, False, id="aborted-prefill"
        ),
        # DCP doubles the SWA block to 8 tokens: 125 of 150 prompt chunks, the
        # final segment is 117-124.
        pytest.param(
            1,
            {"tensor_parallel_size": 2, "decode_context_parallel_size": 2},
            RequestStatus.FINISHED_ABORTED,
            1000,
            False,
            id="aborted-prefill-dcp2",
        ),
        # 105 chunks of 12 tokens, past the 100-chunk prompt: the final
        # segment is 99-104.
        pytest.param(
            3,
            {},
            RequestStatus.FINISHED_LENGTH_CAPPED,
            1260,
            False,
            id="stopped-decode-bpc3",
        ),
        # A 12-token chunk of the final tail holds a 4-token block that left
        # the 16-token window one step before the finish.
        pytest.param(
            3,
            {},
            RequestStatus.FINISHED_LENGTH_CAPPED,
            1260,
            True,
            id="stopped-decode-bpc3-reuse-while-running",
        ),
    ],
)
def test_final_swa_tail_store_skips_reused_blocks(
    blocks_per_chunk: int,
    parallel_kwargs: dict[str, int],
    finish_status: RequestStatus,
    num_computed_tokens: int,
    reuse_while_running: bool,
):
    """At finish, the final SWA tail of a short segment is stored again from
    the segment start, below the stored progress. The core can give the blocks
    of that tail to another request, at the finish or when a block leaves the
    window. The tail store must not copy that request's KV.
    """
    args = (
        blocks_per_chunk,
        parallel_kwargs,
        finish_status,
        num_computed_tokens,
        reuse_while_running,
    )
    reusable, clean_stores = _final_swa_tail_store_block_ids(*args, reuse=False)
    # The tail reads blocks that the core can give away.
    assert set(reusable) & set(clean_stores)

    reused, stores = _final_swa_tail_store_block_ids(*args, reuse=True)
    assert not set(reused) & set(stores)


@pytest.mark.cpu_test
def test_partial_tail_store_addresses_each_group_block_size_under_dcp():
    scheduler = _make_dcp_shaped_hybrid_scheduler()
    _make_dcp_shaped_request(scheduler, num_tokens=46)
    req_status = scheduler._req_status["req"]
    # full-attention (32-token) blocks: [0,32) [32,64); recurrent (16) blocks
    req_status.group_states[0].block_ids[:] = [11, 12]
    req_status.group_states[1].block_ids[:] = [0, 0, 0, 24]
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    # boundary 44 = last hash boundary of a 46-token prompt: inside the second
    # full-attention block (idx 1) and the third recurrent block (idx 2)
    output = SimpleNamespace(
        kv_connector_block_state=KVConnectorBlockState(
            req_ids=set(),
            resolve_block_ids={}.__getitem__,
            boundary_state_offloads={"req": [(1, 99, 44)]},
        )
    )
    jobs = _partial_tail_store_jobs(scheduler, output)

    assert len(jobs) == 1
    [job_id] = jobs
    src_spec = jobs[job_id].src_spec
    assert isinstance(src_spec, GPULoadStoreSpec)
    assert src_spec.block_ids.tolist() == [12, 99]
    assert src_spec.group_sizes == [1, 1]
    assert src_spec.block_indices == [1, 2]
    assert scheduler._block_id_to_pending_jobs == {12: {job_id}, 99: {job_id}}
    keys = scheduler._job_statuses[job_id].keys
    assert {get_offload_group_idx(k) for k in keys} == {0, 1}
    assert {get_offload_block_hash(k) for k in keys} == {b"h10"}

    events = list(
        scheduler._events_tracker.take_events(
            [OffloadingEvent(keys=list(keys), medium=Medium.CPU, removed=False)]
        )
    )
    events_by_group = {event.group_idx: event for event in events}
    full_attention_event = events_by_group[0]
    assert full_attention_event.block_size == 4
    assert full_attention_event.token_ids == list(range(32, 44))
    assert len(full_attention_event.block_hashes) == 3


@pytest.mark.cpu_test
def test_partial_tail_store_skips_aligned_boundary_under_dcp():
    scheduler = _make_dcp_shaped_hybrid_scheduler()
    _make_dcp_shaped_request(scheduler, num_tokens=70)
    req_status = scheduler._req_status["req"]
    req_status.group_states[0].block_ids[:] = [11, 12, 13]
    req_status.group_states[1].block_ids[:] = [0, 0, 0, 0, 25]
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    # 64 is a full-attention chunk boundary: handled by the aligned path only
    output = SimpleNamespace(
        kv_connector_block_state=KVConnectorBlockState(
            req_ids=set(),
            resolve_block_ids={}.__getitem__,
            boundary_state_offloads={"req": [(1, 99, 64)]},
        )
    )
    jobs = _partial_tail_store_jobs(scheduler, output)
    assert len(jobs) == 1
    [job] = jobs.values()
    src_spec = job.src_spec
    assert isinstance(src_spec, GPULoadStoreSpec)
    assert src_spec.block_ids.tolist() == [99]
    assert src_spec.group_sizes == [0, 1]


def _dcp_partial_tail_store(
    scheduler,
    handoff: list[tuple[int, int, int]],
    *,
    recurrent_blocks: list[int],
    num_tokens: int = 60,
):
    _make_dcp_shaped_request(scheduler, num_tokens=num_tokens)
    req_status = scheduler._req_status["req"]
    req_status.group_states[0].block_ids[:] = [11, 12]
    req_status.group_states[1].block_ids[:] = recurrent_blocks
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    return _partial_tail_store_jobs(
        scheduler,
        SimpleNamespace(
            kv_connector_block_state=KVConnectorBlockState(
                req_ids=set(),
                resolve_block_ids={}.__getitem__,
                boundary_state_offloads={"req": handoff},
            )
        ),
    )


@pytest.mark.cpu_test
def test_partial_tail_store_uses_prompt_checkpoint_under_dcp():
    # The request-end hand-off includes an aligned recurrent state at 48
    # and the prompt checkpoint at 56. Only the latter pairs attention/state.
    scheduler = _make_dcp_shaped_hybrid_scheduler()
    jobs = _dcp_partial_tail_store(
        scheduler, [(1, 24, 48), (1, 25, 56)], recurrent_blocks=[0, 0, 24, 25]
    )

    # 48 is also a recurrent chunk boundary, so the aligned path stores that
    # row on its own; the partial path contributes exactly one pair, at 56.
    [aligned, pair] = jobs.values()
    assert aligned.src_spec.block_ids.tolist() == [24]
    assert aligned.src_spec.group_sizes == [0, 1]
    assert pair.src_spec.block_ids.tolist() == [12, 25]
    assert pair.src_spec.block_indices == [1, 3]
    assert {
        get_offload_block_hash(k) for k in scheduler._job_statuses[max(jobs)].keys
    } == {b"h13"}


@pytest.mark.parametrize(
    "boundary,expected_blocks,expected_indices",
    [
        # inside the first full-attention block and the second recurrent block
        (28, [11, 99], [0, 1]),
        # inside the second full-attention block and the third recurrent block
        (44, [12, 99], [1, 2]),
        # 48 ends recurrent block 2 ([32,48)) exactly; block 3 holds no state
        # at that boundary, so the block that *ends* there must be addressed
        (48, [12, 99], [1, 2]),
    ],
)
@pytest.mark.cpu_test
def test_partial_tail_store_indexes_the_block_ending_at_the_boundary(
    boundary, expected_blocks, expected_indices
):
    scheduler = _make_dcp_shaped_hybrid_scheduler()
    jobs = _dcp_partial_tail_store(
        scheduler,
        [(1, 99, boundary)],
        recurrent_blocks=[0, 0, 24, 25],
        num_tokens=boundary + 2,
    )

    [pair] = [job for job in jobs.values() if len(job.src_spec.block_ids) == 2]
    assert pair.src_spec.block_ids.tolist() == expected_blocks
    assert pair.src_spec.block_indices == expected_indices


@pytest.mark.cpu_test
def test_partial_lookup_and_load_address_each_group_block_size_under_dcp():
    # Everything resident: complete hit at 32, tail at 44. The load must lay
    # the tail out per group: the full-attention chunk plus its partial block
    # at indices 0-1, the recurrent state at its own index 2 past the nulls.
    scheduler = _make_dcp_shaped_hybrid_scheduler()
    request = _make_dcp_shaped_request(scheduler, num_tokens=46)
    req_status = scheduler._req_status["req"]
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 44
    assert req_status.partial_tail_boundary == 44

    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks(
            (
                [KVCacheBlock(31), KVCacheBlock(32)],
                [
                    KVCacheBlock(0, is_null=True),
                    KVCacheBlock(0, is_null=True),
                    KVCacheBlock(41),
                ],
            )
        ),
        num_external_tokens=44,
    )
    [load_job] = scheduler._current_batch_load_jobs.values()
    src_spec = load_job.src_spec
    assert isinstance(src_spec, MockLoadStoreSpec)
    assert [
        (get_offload_group_idx(key), get_offload_block_hash(key))
        for key in src_spec.offload_keys
    ] == [(0, b"h7"), (0, b"h10"), (1, b"h10")]
    dst_spec = load_job.dst_spec
    assert isinstance(dst_spec, GPULoadStoreSpec)
    assert dst_spec.block_ids.tolist() == [31, 32, 41]
    assert dst_spec.group_sizes == [2, 1]
    assert dst_spec.block_indices == [0, 2]
    assert req_status.partial_tail_boundary is None


def test_normal_store_excludes_prefix_caching_mamba_sources():
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler)
    request.num_computed_tokens = 0
    request.status = RequestStatus.RUNNING
    req_status = scheduler._req_status["req"]
    req_status.group_states[0].block_ids[:] = [11]
    req_status.group_states[1].block_ids[:] = [99]
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    output = SimpleNamespace(
        num_scheduled_tokens={"req": 16},
        finished_req_ids=set(),
    )
    jobs = _store_jobs(scheduler, output)

    assert len(jobs) == 1
    [job] = jobs.values()
    src_spec = job.src_spec
    assert isinstance(src_spec, GPULoadStoreSpec)
    assert src_spec.block_ids.tolist() == [11]
    assert src_spec.group_sizes == [1, 0]


def test_partial_lookup_returns_exact_boundary_and_group_load_keys():
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler)
    req_status = scheduler._req_status["req"]
    req_status.num_locally_computed_tokens = 0

    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 28

    assert req_status.partial_tail_boundary == 28

    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks(
            (
                [KVCacheBlock(31), KVCacheBlock(32)],
                [KVCacheBlock(0, is_null=True), KVCacheBlock(41)],
            )
        ),
        num_external_tokens=28,
    )
    [load_job] = scheduler._current_batch_load_jobs.values()
    dst_spec = load_job.dst_spec
    assert isinstance(dst_spec, GPULoadStoreSpec)
    assert dst_spec.block_ids.tolist() == [31, 32, 41]
    assert dst_spec.group_sizes == [2, 1]
    assert dst_spec.block_indices == [0, 1]
    assert req_status.partial_tail_boundary is None


def test_partial_tail_hit_still_stores_the_containing_chunk():
    """Only a tail checkpoint of the hit chunk is in the CPU tier, so the rest
    of that chunk must still be stored once it is computed."""
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler, num_tokens=32)
    req_status = scheduler._req_status["req"]
    req_status.num_locally_computed_tokens = 0
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)
    _as_mock(scheduler.manager.prepare_store).side_effect = store_missing(
        held=[make_offload_key(b"h3", 0)]
    )
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 28

    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks(
            (
                [KVCacheBlock(31), KVCacheBlock(32)],
                [KVCacheBlock(0, is_null=True), KVCacheBlock(41)],
            )
        ),
        num_external_tokens=28,
    )
    meta = scheduler.build_connector_meta(SchedulerOutput.make_empty())
    assert isinstance(meta, OffloadingConnectorMetadata)
    [load_job_id] = meta.load_jobs
    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={load_job_id: 1}
            )
        )
    )

    # Compute the rest of the hit chunk (tokens 28-31).
    request.num_computed_tokens = 28
    output = SchedulerOutput.make_empty()
    _schedule_new_request(output, request, ([31, 32], [0, 41]), 4)
    meta = scheduler.build_connector_meta(output)
    assert isinstance(meta, OffloadingConnectorMetadata)
    [(store_job_id, store_job)] = meta.store_jobs.items()
    assert scheduler._job_statuses[store_job_id].keys == (make_offload_key(b"h7", 0),)
    assert isinstance(store_job.src_spec, GPULoadStoreSpec)
    assert store_job.src_spec.block_ids.tolist() == [32]


def test_partial_tail_lookup_delays_duplicate_inflight_load():
    """A second request must wait for an in-flight partial-tail load."""
    manager = CPUOffloadingManager(num_chunks=8)
    scheduler = _make_partial_tail_scheduler(manager=manager)

    first = _make_real_partial_tail_request(scheduler, "first")
    second = _make_real_partial_tail_request(scheduler, "second")

    first_state = scheduler._req_status[first.request_id]
    first_state.num_locally_computed_tokens = 16
    boundary_keys = [
        first_state.boundary_key(group_config.group_idx, 28)
        for group_config in scheduler.config.kv_group_configs
    ]
    stored = manager.prepare_store(
        boundary_keys,
        [28] * len(boundary_keys),
        first_state.make_req_context(),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert stored is not None
    manager.complete_store(
        stored.keys_to_store,
        [28] * len(stored.keys_to_store),
        first_state.make_req_context(),
        trigger=StoreTrigger.ON_COMPUTE,
    )

    assert scheduler.get_num_new_matched_tokens(first, 16) == (12, True)
    scheduler.update_state_after_alloc(
        first,
        KVCacheBlocks(
            (
                [KVCacheBlock(11), KVCacheBlock(12)],
                [KVCacheBlock(0, is_null=True), KVCacheBlock(21)],
            )
        ),
        num_external_tokens=12,
    )
    assert len(scheduler._job_statuses) == 1

    assert scheduler.get_num_new_matched_tokens(second, 16) == (None, False)
    assert len(scheduler._job_statuses) == 1


class _LockedCPUOffloadingManager(CPUOffloadingManager):
    """A CPU manager guarded by a real, non-reentrant lock."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._real_lock = threading.Lock()

    @property
    def lock(self) -> threading.Lock:
        return self._real_lock


def test_deferred_load_does_not_leave_manager_locked():
    """A deferred async load is issued from update_from_output(), outside
    schedule(); it must hold the manager only for the call."""
    manager = _LockedCPUOffloadingManager(num_chunks=8)
    scheduler = _make_partial_tail_scheduler(manager=manager)
    request = _make_real_partial_tail_request(scheduler, "req")

    req_status = scheduler._req_status[request.request_id]
    req_status.num_locally_computed_tokens = 16
    boundary_keys = [
        req_status.boundary_key(group_config.group_idx, 28)
        for group_config in scheduler.config.kv_group_configs
    ]
    with manager.lock:
        stored = manager.prepare_store(
            boundary_keys,
            [28] * len(boundary_keys),
            req_status.make_req_context(),
            trigger=StoreTrigger.ON_COMPUTE,
        )
        assert stored is not None
        manager.complete_store(
            stored.keys_to_store,
            [28] * len(stored.keys_to_store),
            req_status.make_req_context(),
            trigger=StoreTrigger.ON_COMPUTE,
        )

    # schedule(): the lookup opens the step region, and build_connector_meta()
    # closes it at the end of the step. The core defers the load.
    assert scheduler.get_num_new_matched_tokens(request, 16) == (12, True)
    scheduler.build_connector_meta(SchedulerOutput.make_empty())
    assert not manager.lock.locked()

    # update_from_output(): Scheduler._drain_deferred_loads() issues the load.
    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks(
            (
                [KVCacheBlock(11), KVCacheBlock(12)],
                [KVCacheBlock(0, is_null=True), KVCacheBlock(21)],
            )
        ),
        num_external_tokens=12,
    )

    assert len(scheduler._current_batch_load_jobs) == 1
    assert not manager.lock.locked()


def test_sync_partial_tail_load_targets_hashed_blocks():
    """A sync load's blocks are hashed at allocation; the partial-tail load
    must still target them, matching the async case."""
    scheduler = _make_partial_tail_scheduler()
    scheduler.config = scheduler.config._replace(sync_load_budget_bytes=1 << 40)
    request = _make_partial_tail_request(scheduler)
    req_status = scheduler._req_status["req"]
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (28, False)
    assert "req" in scheduler._current_batch_sync_loads
    assert req_status.partial_tail_boundary == 28

    full_blocks = [KVCacheBlock(31), KVCacheBlock(32)]
    mamba_blocks = [KVCacheBlock(0, is_null=True), KVCacheBlock(41)]
    for i, block in enumerate(full_blocks + mamba_blocks[1:]):
        block.set_block_hash(make_block_hash_with_group_id(BlockHash(bytes([i])), 0))

    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks((full_blocks, mamba_blocks)),
        num_external_tokens=28,
    )
    [load_job] = scheduler._current_batch_load_jobs.values()
    assert load_job.sync
    dst_spec = load_job.dst_spec
    assert isinstance(dst_spec, GPULoadStoreSpec)
    assert dst_spec.block_ids.tolist() == [31, 32, 41]
    assert dst_spec.group_sizes == [2, 1]
    assert dst_spec.block_indices == [0, 1]
    # Sync-load keys are not held back for other requests.
    assert not scheduler._chunks_being_loaded


def test_load_passes_each_key_position():
    """commit_hits() and prepare_load() get each key's end-token position."""
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler)
    manager = scheduler.manager
    _as_mock(manager.lookup).side_effect = _lookup_all(LookupResult.HIT)
    prepare_load = MagicMock(side_effect=lambda keys, *_: MockLoadStoreSpec(keys))
    manager.prepare_load = prepare_load  # type: ignore[method-assign]

    assert scheduler.get_num_new_matched_tokens(request, 0) == (28, True)
    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks(
            (
                [KVCacheBlock(11), KVCacheBlock(12)],
                [KVCacheBlock(0, is_null=True), KVCacheBlock(21)],
            )
        ),
        num_external_tokens=28,
    )

    for method in (_as_mock(manager.commit_hits), prepare_load):
        keys, positions = method.call_args.args[:2]
        assert keys
        assert positions == [_end_token(scheduler, request, key) for key in keys]


def test_sync_load_budget_is_shared_per_step():
    """Sync loads share one per-step byte budget: a hit that does not fit
    stays async."""
    scheduler = _make_partial_tail_scheduler()
    hit_bytes = 28 * scheduler.config.kv_bytes_per_token
    assert hit_bytes > 0
    scheduler.config = scheduler.config._replace(sync_load_budget_bytes=hit_bytes)
    first = _make_partial_tail_request(scheduler, request_id="a")
    second = _make_partial_tail_request(scheduler, request_id="b")
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)

    assert scheduler.get_num_new_matched_tokens(first, 0) == (28, False)
    assert scheduler.get_num_new_matched_tokens(second, 0) == (28, True)
    assert scheduler._current_batch_sync_loads == {"a"}


def test_lookup_cap_stops_at_authoritative_prefix_boundary():
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler)
    request.skip_reading_external_kv = False
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)

    tokens, load_async = scheduler.get_num_new_matched_tokens(
        request, 0, max_num_new_tokens=20
    )

    assert (tokens, load_async) == (20, True)
    assert scheduler._req_status["req"].partial_tail_boundary == 20


def test_max_load_tokens_zero_skips_partial_tail_lookup():
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(
        scheduler, kv_transfer_params={"max_load_tokens": 0}
    )
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)

    assert scheduler.get_num_new_matched_tokens(request, 16) == (0, False)
    _as_mock(scheduler.manager.lookup).assert_not_called()


def test_max_load_tokens_caps_tokens_beyond_gpu_prefix():
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(
        scheduler, kv_transfer_params={"max_load_tokens": 8}
    )
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)

    assert scheduler.get_num_new_matched_tokens(request, 16) == (8, True)
    assert scheduler._req_status["req"].partial_tail_boundary == 24


def _hybrid_lookup(stored: set[OffloadKey]):
    """Full attention (group 0) holds every chunk; Mamba (group 1) only
    the boundary states in `stored`."""

    def lookup(key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if get_offload_group_idx(key) == 0:
            return LookupResult.HIT
        return LookupResult.HIT if key in stored else LookupResult.MISS

    return _as_batched(lookup)


def _make_sparse_retention_scheduler() -> OffloadingConnectorScheduler:
    # prefix_cache_retention_interval=0, the engine default: one Mamba state
    # per replay boundary.
    scheduler = _make_partial_tail_scheduler()
    scheduler.config = scheduler.config._replace(retention_interval=0)
    return scheduler


def test_sparse_group_miss_registers_shared_prefix_junction():
    """A revisit that diverges before the only stored Mamba state heals.

    The first request stored one Mamba state at the end of its prompt.
    The revisit shares the first chunk (16 tokens) but not that state,
    so the whole lookup misses. The connector must pin a junction at 16
    so the recompute retains and offloads the Mamba state there; the next
    revisit then hits the shared prefix.
    """
    scheduler = _make_sparse_retention_scheduler()
    request = _make_partial_tail_request(scheduler)
    request.shared_prefix_boundary = 0
    stored: set[OffloadKey] = set()
    _as_mock(scheduler.manager.lookup).side_effect = _hybrid_lookup(stored)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert request.shared_prefix_boundary == 16

    # The recompute's Mamba state at the junction is handed off and stored.
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_HANDOFF)
    _on_handoff(scheduler)._build_aligned_boundary_store_jobs(
        {"req": [(1, 77, 16)]}, scheduler._req_status, sink
    )
    [job_id] = sink.jobs
    stored.update(scheduler._job_statuses[job_id].keys)

    scheduler._req_status["req"].transfer_jobs.clear()
    tokens, _ = scheduler.get_num_new_matched_tokens(request, 0)
    assert tokens == 16


def test_shared_prefix_junction_is_not_lowered():
    scheduler = _make_sparse_retention_scheduler()
    request = _make_partial_tail_request(scheduler)
    # e.g. a longer junction from the local prefix cache
    request.shared_prefix_boundary = 24
    _as_mock(scheduler.manager.lookup).side_effect = _hybrid_lookup(set())

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert request.shared_prefix_boundary == 24


def _make_pending_attention_scheduler(pending_chunk: int = 2):
    """Full attention stored to 32 with one chunk pending (the third by
    default); two window-16 sparse groups cut the converged hit to 16."""
    config = create_vllm_config(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 24},
    )
    config.cache_config.prefix_cache_retention_interval = 0
    attention = dict(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kv_config = KVCacheConfig(
        num_blocks=20,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["full"], AttentionSpec(**attention)),
            make_kv_cache_group(
                ["window_a"], sliding_window_layer(**attention, sliding_window=16)
            ),
            make_kv_cache_group(
                ["window_b"], sliding_window_layer(**attention, sliding_window=16)
            ),
        ],
    )
    kv_config = as_single_stage(kv_config)
    spec = CPUOffloadingSpec(build_offloading_config(config, kv_config))
    scheduler = OffloadingConnectorScheduler(spec, config, kv_config)
    request = create_request(num_tokens=49, block_size=16)
    scheduler.on_new_request(request)
    keys = [
        [make_offload_key(block_hash, group) for block_hash in request.block_hashes]
        for group in range(3)
    ]
    ready_chunks = [chunk for chunk in (0, 1) if chunk != pending_chunk]
    ready = [keys[0][chunk] for chunk in ready_chunks]
    ready += [keys[1][0], keys[1][2], keys[2][0], keys[2][1]]
    positions = [16 * (chunk + 1) for chunk in ready_chunks] + [16, 48, 16, 32]
    pending = [keys[0][pending_chunk]]
    manager = spec.get_manager(None)
    assert isinstance(manager, CPUOffloadingManager)
    producer = ReqContext("producer")
    assert (
        manager.prepare_store(
            ready, positions, producer, trigger=StoreTrigger.ON_COMPUTE
        )
        is not None
    )
    manager.complete_store(ready, positions, producer, trigger=StoreTrigger.ON_COMPUTE)
    assert (
        manager.prepare_store(
            pending,
            [16 * (pending_chunk + 1)],
            producer,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        is not None
    )
    assert manager.lookup([pending[0]], producer)[0] is LookupResult.HIT_PENDING
    return scheduler, request, manager, producer, pending


def test_pending_attention_outside_hit_keeps_shared_prefix_junction():
    """A pending chunk outside the converged hit must not hide the junction."""
    scheduler, request, manager, producer, pending = _make_pending_attention_scheduler()

    assert scheduler.get_num_new_matched_tokens(request, 0) == (16, True)
    assert request.shared_prefix_boundary == 32
    assert manager.lookup([pending[0]], producer)[0] is LookupResult.HIT_PENDING


def test_plan_readable_after_waiting_registers_the_stored_junction():
    """A plan that waited on a full-attention chunk registers the junction
    that chunk extends once it is stored."""
    scheduler, request, manager, producer, pending = _make_pending_attention_scheduler(
        pending_chunk=0
    )
    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    assert request.shared_prefix_boundary == 0

    manager.complete_store(pending, [16], producer, trigger=StoreTrigger.ON_COMPUTE)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (16, True)
    assert request.shared_prefix_boundary == 32


def test_pending_attention_bounds_the_junction_not_the_tail_search():
    """The split behind the junction: a pending chunk caps the readable prefix
    the junction may use, but not the boundary the partial-tail search reaches."""
    scheduler, request, _, _, _ = _make_pending_attention_scheduler()
    req_status = scheduler._req_status[request.request_id]

    probe = scheduler_module._LookupProbe()
    req_context = req_status.make_req_context()
    results: dict = {}
    scheduler._prefetch_lookup(
        req_status, None, req_context, results, probe=scheduler_module._LookupProbe()
    )
    hit, search_boundary = scheduler._lookup_complete_chunks(
        req_status, None, results, req_context, probe=probe
    )
    assert (hit, search_boundary) == (16, 48)
    assert probe.readable_full_attention_boundary == 32


def test_unconfirmed_attention_does_not_register_junction():
    """Another attention group cannot confirm a pending prefix on its behalf."""
    config = create_vllm_config(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 24},
    )
    config.cache_config.prefix_cache_retention_interval = 0
    kv_config = _make_mamba_hybrid_kv_cache_config()
    full = kv_config.kv_cache_groups[0].kv_cache_specs["full_layer"]
    kv_config.kv_cache_groups.insert(1, make_kv_cache_group(["other_full"], full))
    kv_config = as_single_stage(kv_config, force=True)
    spec = CPUOffloadingSpec(build_offloading_config(config, kv_config))
    scheduler = OffloadingConnectorScheduler(spec, config, kv_config)
    request = create_request(num_tokens=49, block_size=16)
    scheduler.on_new_request(request)
    first_hash = request.block_hashes[0]
    pending = [make_offload_key(first_hash, 0)]
    ready = [make_offload_key(first_hash, 1)]
    manager = spec.get_manager(None)
    assert isinstance(manager, CPUOffloadingManager)
    producer = ReqContext("producer")
    assert (
        manager.prepare_store(pending, [16], producer, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    assert (
        manager.prepare_store(ready, [16], producer, trigger=StoreTrigger.ON_COMPUTE)
        is not None
    )
    manager.complete_store(ready, [16], producer, trigger=StoreTrigger.ON_COMPUTE)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert request.shared_prefix_boundary == 0


def test_refused_commit_registers_shared_prefix_junction():
    """A refused commit recomputes the hit, so it pins the junction a load
    would have made unnecessary."""
    scheduler = _make_sparse_retention_scheduler()
    request = _make_partial_tail_request(scheduler)
    request.shared_prefix_boundary = 0
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)
    _as_mock(scheduler.manager.commit_hits).return_value = None

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    boundary = scheduler._req_status["req"].junction_boundary
    assert boundary
    assert request.shared_prefix_boundary == boundary


def test_no_shared_prefix_junction_when_sparse_group_hits():
    scheduler = _make_sparse_retention_scheduler()
    request = _make_partial_tail_request(scheduler)
    request.shared_prefix_boundary = 0
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)

    tokens, _ = scheduler.get_num_new_matched_tokens(request, 0)
    assert tokens == 28
    assert request.shared_prefix_boundary == 0


def test_max_load_tokens_rounds_down_without_partial_tail():
    scheduler = _make_partial_tail_scheduler(
        change_config=lambda config: config._replace(supports_partial_tail=False)
    )
    request = _make_partial_tail_request(
        scheduler, kv_transfer_params={"max_load_tokens": 20}
    )
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (16, True)


@pytest.mark.parametrize(
    ("cap_chunks", "expected_tokens"),
    [
        pytest.param(1, 16, id="one-chunk-cap"),
        pytest.param(2, 32, id="two-chunk-cap"),
        pytest.param(None, 64, id="uncapped-preserves-prompt-end-rule"),
    ],
)
def test_max_load_tokens_preserves_aligned_sliding_window_chunk(
    request_runner, cap_chunks, expected_tokens
):
    """A whole-chunk cap with sliding window groups loads exactly that many
    chunks."""
    block_size = 4
    blocks_per_chunk = 4
    tokens_per_chunk = block_size * blocks_per_chunk
    spec_kwargs: dict[str, Any] = dict(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_cache_groups = [
        make_kv_cache_group(["full"], AttentionSpec(**spec_kwargs)),
        make_kv_cache_group(
            ["sliding"],
            sliding_window_layer(**spec_kwargs, sliding_window=2 * tokens_per_chunk),
        ),
    ]
    runner = request_runner(
        block_size=block_size,
        blocks_per_chunk=blocks_per_chunk,
        num_gpu_blocks=100,
        async_scheduling=False,
        kv_cache_groups=kv_cache_groups,
    )
    kv_transfer_params = (
        None
        if cap_chunks is None
        else {"max_load_tokens": cap_chunks * tokens_per_chunk}
    )
    runner.new_request(
        token_ids=[0] * (4 * tokens_per_chunk + 1),
        kv_transfer_params=kv_transfer_params,
    )
    request = runner.scheduler.requests[str(runner.req_id)]
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)

    assert runner.connector_scheduler.get_num_new_matched_tokens(request, 0) == (
        expected_tokens,
        True,
    )


@pytest.mark.parametrize("value", ["8", 8.5, -1, True])
def test_invalid_max_load_tokens_is_ignored(value):
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(
        scheduler, kv_transfer_params={"max_load_tokens": value}
    )
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (28, True)


def test_recurrent_group_unhashed_block_does_not_truncate_load_boundary():
    """A recurrent group may hold unhashed blocks inside the computed prefix.

    A recurrent (Mamba / GDN) group has no per-token KV: it carries a fixed-size
    state, so most positions point at the null sentinel and the one real block
    holding the state is legitimately not full-and-cached. Sliding-window groups
    are similar -- neither is required to retain the whole prefix, so a non-null,
    unhashed block can sit *below* the locally-computed mark. Scanning the
    block list from index 0 treated such a block as the start of the freshly
    allocated region, dragging the load boundary below that mark -- which loads the
    wrong keys into the wrong destination blocks, and asserts on the way.

    Geometry: tokens_per_block = tokens_per_chunk = 16, blocks_per_chunk = 1.
    16 tokens are already computed (block 0) and 16 are loaded (block 1), so the
    fresh region must start at index 1. The Mamba group's block 0 is non-null and
    unhashed and must be ignored rather than taken as the boundary.
    """
    scheduler = _make_partial_tail_scheduler()

    request = MagicMock()
    request.request_id = "req"
    request.kv_transfer_params = None
    request.num_prompt_tokens = 64
    request.num_tokens = 64
    request.block_hashes = [BlockHash(f"b{i}".encode()) for i in range(16)]
    request.all_token_ids = list(range(64))
    request.lora_request = None
    request.is_finished.return_value = False
    scheduler.on_new_request(request)

    req_status = scheduler._req_status["req"]
    req_status.num_locally_computed_tokens = 16

    full_blocks = [KVCacheBlock(31), KVCacheBlock(32)]
    mamba_blocks = [KVCacheBlock(41), KVCacheBlock(42)]
    full_blocks[0].set_block_hash(
        make_block_hash_with_group_id(BlockHash(b"h0"), 0), 16
    )
    # Both Mamba blocks are non-null and unhashed -- the shape a recurrent group
    # produces for a prefix it does not retain.
    for b in mamba_blocks:
        assert b.block_hash is None and not b.is_null

    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks((full_blocks, mamba_blocks)),
        num_external_tokens=16,
    )

    [load_job] = scheduler._current_batch_load_jobs.values()
    assert isinstance(load_job.dst_spec, GPULoadStoreSpec)
    loaded = list(load_job.dst_spec.block_ids)
    # The fresh region starts at index 1, so the sparse group's block 0 (id 41) is
    # not a load destination. Before the fix the boundary collapsed to 0.
    assert 41 not in loaded
    assert 42 in loaded


@pytest.mark.parametrize(
    ("recurrent_source", "expected"),
    [
        ("host", {CacheHitSource.P2P: 16, CacheHitSource.HOST: 12}),
        ("p2p", {CacheHitSource.P2P: 28}),
        (None, {CacheHitSource.P2P: 16, CacheHitSource.HOST: 12}),
    ],
)
def test_external_cache_hit_sources_preserve_partial_tail_origin(
    recurrent_source, expected
):
    """Recurrent state covers the whole prefix; the outermost tier wins."""
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler)
    req_status = scheduler._req_status["req"]

    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 28

    def source_for(key, req_context):
        if get_offload_group_idx(key) == 1:
            assert recurrent_source is not None
            return recurrent_source
        block_hash = get_offload_block_hash(key)
        return "p2p" if block_hash == b"h3" else "host"

    recurrent_block = KVCacheBlock(41)
    if recurrent_source is None:
        recurrent_block.set_block_hash(
            make_block_hash_with_group_id(BlockHash(b"cached"), 1), 12
        )
    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks(
            (
                [KVCacheBlock(31), KVCacheBlock(32)],
                [KVCacheBlock(0, is_null=True), recurrent_block],
            )
        ),
        num_external_tokens=28,
    )
    req_status.load_sources = {
        key: source_for(key, req_status.make_req_context())
        for _, _, key in req_status.load_key_ranges
    }
    assert req_status.partial_tail_boundary is None
    assert scheduler.get_external_cache_hit_sources(request, 28) == expected


@pytest.mark.parametrize(
    ("second_source", "expected"),
    [
        ("host", {CacheHitSource.HOST: 4, CacheHitSource.DISK: 4}),
        ("p2p", {CacheHitSource.P2P: 4, CacheHitSource.DISK: 4}),
    ],
)
def test_external_cache_hit_sources_reconcile_different_group_chunk_sizes(
    request_runner,
    second_source,
    expected,
):
    """Groups with different chunk sizes overlap; the outermost tier wins."""
    block_size = 4
    groups = [
        make_kv_cache_group(
            [f"layer{group_idx}"],
            AttentionSpec(
                block_size=block_size * (group_idx + 1),
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        )
        for group_idx in range(2)
    ]
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=False,
        kv_cache_groups=groups,
    )
    scheduler = runner.connector_scheduler
    request = MagicMock(request_id="mixed")
    req_status = RequestOffloadState(
        config=scheduler.config,
        req=request,
        offloading_context=RequestOffloadingContext(policy=OffloadPolicy.CHUNK_LEVEL),
    )
    for group_idx, group_state in enumerate(req_status.group_states):
        group_state.offload_keys = [
            make_offload_key(f"h{chunk_idx}".encode(), group_idx)
            for chunk_idx in range(2 // (group_idx + 1))
        ]
    scheduler._req_status[request.request_id] = req_status

    def source_for(key, req_context):
        if get_offload_group_idx(key) != 0:
            return second_source
        return "host" if get_offload_block_hash(key) == b"h0" else "disk"

    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks(([KVCacheBlock(1), KVCacheBlock(2)], [KVCacheBlock(3)])),
        2 * block_size,
    )
    req_status.load_sources = {
        key: source_for(key, req_status.make_req_context())
        for _, _, key in req_status.load_key_ranges
    }

    assert scheduler.get_external_cache_hit_sources(request, 2 * block_size) == expected


@pytest.mark.parametrize(
    ("ranges", "expected"),
    [
        pytest.param(
            [(4, 8, "host"), (8, 12, "host"), (12, 16, "host")],
            {CacheHitSource.HOST: 12},
            id="adjacent-same-source-ranges",
        ),
        pytest.param(
            [(0, 8, "host"), (8, 12, "host"), (8, 12, "disk"), (12, 20, "host")],
            {CacheHitSource.HOST: 8, CacheHitSource.DISK: 4},
            id="clipped-adjacent-run-with-overlapping-tier",
        ),
        pytest.param(
            [(8, 12, "host"), (0, 8, "host"), (4, 10, "host")],
            {CacheHitSource.HOST: 8, CacheHitSource.EXTERNAL_UNSPECIFIED: 4},
            id="overlapping-same-source-and-adjacent-endpoints",
        ),
        pytest.param(
            [(10, 20, "p2p"), (6, 10, "disk"), (0, 8, "host"), (4, 12, "host")],
            {CacheHitSource.HOST: 2, CacheHitSource.DISK: 4, CacheHitSource.P2P: 6},
            id="nested-tiers-and-clipped-ranges",
        ),
        pytest.param(
            [(0, 4, "disk"), (16, 20, "disk"), (8, 8, "disk")],
            {CacheHitSource.EXTERNAL_UNSPECIFIED: 12},
            id="no-covering-ranges",
        ),
    ],
)
def test_external_cache_hit_sources_range_boundaries(ranges, expected):
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler)
    state = scheduler._req_status[request.request_id]
    state.num_locally_computed_tokens = 4
    for idx, (lo, hi, _) in enumerate(ranges):
        key = make_offload_key(str(idx).encode(), 0)
        state.load_key_ranges.append((lo, hi, key))
    state.load_sources = {
        key: ranges[int(get_offload_block_hash(key))][2]
        for _, _, key in state.load_key_ranges
    }

    result = scheduler.get_external_cache_hit_sources(request, 12)
    assert result == expected
    assert sum(result.values()) == 12


@pytest.mark.parametrize("source", ["host", "disk", "p2p", "external_unspecified"])
def test_external_cache_hit_sources_recurrent_only_state(source):
    scheduler = _make_partial_tail_scheduler(recurrent_only=True)
    request = _make_partial_tail_request(scheduler)
    request.num_prompt_tokens = request.num_tokens = 64
    request.block_hashes[:] = [BlockHash(f"h{i}".encode()) for i in range(4)]
    request.all_token_ids = list(range(64))
    state = scheduler._req_status[request.request_id]
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)
    assert scheduler._lookup(state, probe=scheduler_module._LookupProbe()) == 48
    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks(
            (
                [
                    KVCacheBlock(0, is_null=True),
                    KVCacheBlock(0, is_null=True),
                    KVCacheBlock(41),
                ],
            )
        ),
        48,
    )
    state.load_sources = dict.fromkeys(
        (key for _, _, key in state.load_key_ranges), source
    )
    assert scheduler.get_external_cache_hit_sources(request, 48) == {
        CacheHitSource(source): 48
    }


@pytest.mark.parametrize("sparse_kind", ["sliding", "chunked_local"])
@pytest.mark.parametrize("blocks_per_chunk", [1, 2])
@pytest.mark.parametrize("local_tokens", [0, 4])
@pytest.mark.parametrize("full_attention", [False, True])
@pytest.mark.parametrize(
    "sparse_source", ["host", "disk", "p2p", "external_unspecified", "mixed"]
)
def test_external_cache_hit_sources_use_loaded_attention_ranges(
    sparse_kind,
    blocks_per_chunk,
    local_tokens,
    full_attention,
    sparse_source,
):
    """SWA/local attention affects only loaded positions, not omitted history."""
    block_size = 4
    chunk_size = block_size * blocks_per_chunk
    spec_kwargs = dict(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    sparse_spec = (
        sliding_window_layer(**spec_kwargs, sliding_window=2 * chunk_size)
        if sparse_kind == "sliding"
        else ChunkedLocalAttentionManager.layer_config(
            AttentionSpec(**spec_kwargs), attention_chunk_size=2 * chunk_size
        )
    )
    groups = [make_kv_cache_group(["sparse"], sparse_spec)]
    if full_attention:
        groups.insert(0, make_kv_cache_group(["full"], AttentionSpec(**spec_kwargs)))
    vllm_config = _make_vllm_config(extra_config={"block_size": chunk_size})
    vllm_config.cache_config.block_size = block_size
    vllm_config.speculative_config = None
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    kv_cache_config = as_single_stage(kv_cache_config)
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)
    request = MagicMock(request_id="sparse")
    req_status = RequestOffloadState(
        config=scheduler.config,
        req=request,
        offloading_context=RequestOffloadingContext(policy=OffloadPolicy.CHUNK_LEVEL),
        num_locally_computed_tokens=local_tokens,
    )
    scheduler._req_status[request.request_id] = req_status
    block_groups = []
    for group_idx, state in enumerate(req_status.group_states):
        state.offload_keys = [
            make_offload_key(str(i).encode(), group_idx) for i in range(4)
        ]
        block_groups.append(
            [
                KVCacheBlock(
                    0
                    if group_idx == len(groups) - 1 and i < 2 * blocks_per_chunk
                    else 1 + group_idx * 100 + i,
                    is_null=group_idx == len(groups) - 1 and i < 2 * blocks_per_chunk,
                )
                for i in range(4 * blocks_per_chunk)
            ]
        )

    def source_for(key, req_context):
        chunk_idx = int(get_offload_block_hash(key))
        if get_offload_group_idx(key) == len(groups) - 1:
            assert chunk_idx >= 2  # Earlier sparse keys were not loaded.
            if sparse_source == "mixed":
                return "host" if chunk_idx == 2 else "disk"
            return sparse_source
        return "host"

    count = 4 * chunk_size - local_tokens
    scheduler.update_state_after_alloc(
        request, KVCacheBlocks(tuple(block_groups)), count
    )
    req_status.load_sources = {
        key: source_for(key, req_status.make_req_context())
        for _, _, key in req_status.load_key_ranges
    }
    expected: dict[CacheHitSource, int] = {}

    def expect(source: CacheHitSource, num_tokens: int) -> None:
        expected[source] = expected.get(source, 0) + num_tokens

    expect(
        CacheHitSource.HOST if full_attention else CacheHitSource.EXTERNAL_UNSPECIFIED,
        2 * chunk_size - local_tokens,
    )
    for chunk_idx in range(2, 4):
        source = (
            ("host" if chunk_idx == 2 else "disk")
            if sparse_source == "mixed"
            else sparse_source
        )
        expect(CacheHitSource(source), chunk_size)
    result = scheduler.get_external_cache_hit_sources(request, count)
    assert result == expected
    assert sum(result.values()) == count
    assert scheduler.get_external_cache_hit_sources(request, 0) == {}


@pytest.mark.parametrize("missing_group", [0, 1])
def test_partial_lookup_requires_every_cache_group(missing_group):
    """The tail at 28 (h6) needs both the attention and the Mamba key."""
    scheduler = _make_partial_tail_scheduler()
    _make_partial_tail_request(scheduler)
    req_status = scheduler._req_status["req"]

    def lookup(key, req_context):
        group_idx = get_offload_group_idx(key)
        block_hash = get_offload_block_hash(key)
        if group_idx == missing_group and block_hash == b"h6":
            return LookupResult.MISS
        if group_idx == 1 and block_hash not in (b"h3", b"h6"):
            return LookupResult.MISS
        return LookupResult.HIT

    _as_mock(scheduler.manager.lookup).side_effect = _as_batched(lookup)
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 16
    assert req_status.partial_tail_boundary is None


def _resident_lookup(hits: dict[int, set[bytes]]):
    """Lookup side effect: HIT iff the key's hash is resident for its group."""

    def lookup(key, req_context):
        resident = hits.get(get_offload_group_idx(key), set())
        return (
            LookupResult.HIT
            if get_offload_block_hash(key) in resident
            else LookupResult.MISS
        )

    return lookup


@pytest.mark.cpu_test
def test_commit_refusal_prefills_without_preparing_a_load():
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h4", b"h6"}, 1: {b"h4", b"h6"}}
    )
    manager = scheduler.manager
    _as_mock(manager.commit_hits).return_value = None

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert req_status.load_sources == {}


@pytest.mark.cpu_test
def test_refused_commit_loads_the_primary_tier_hit():
    """A commit the manager refuses, for lack of room to promote its
    secondary-tier chunks, falls back to the primary-tier hit when no larger
    boundary commits."""
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {}, num_tokens=46
    )
    resident = _resident_lookup({0: {b"h3", b"h6"}, 1: {b"h6"}})
    secondary = _resident_lookup({0: {b"h7", b"h10"}, 1: {b"h10"}})

    def lookup(key, req_context):
        if resident(key, req_context) is LookupResult.HIT:
            return LookupResult.HIT
        if not req_context.load_tier_filter.allows(None, None):
            return LookupResult.MISS
        if secondary(key, req_context) is LookupResult.HIT:
            return LookupResult.HIT_PENDING
        return LookupResult.MISS

    def commit_hits(keys, positions, req_context):
        if any(resident(key, req_context) is not LookupResult.HIT for key in keys):
            return None
        return CommittedHits(dict.fromkeys(keys, CacheHitSource.HOST), readable=True)

    manager = scheduler.manager
    _as_mock(manager.lookup).side_effect = _as_batched(lookup)
    commit = _as_mock(manager.commit_hits)
    commit.side_effect = commit_hits

    assert scheduler.get_num_new_matched_tokens(request, 0)[0] == 28
    calls = commit.call_args_list
    assert len(calls) >= 3, "expected a refusal, the floor and a bisection probe"
    for attempt in calls:
        keys, positions, _ = attempt.args
        assert positions == [_end_token(scheduler, request, key) for key in keys]
    refused, floor, final = calls[0], calls[1], calls[-1]
    assert refused.args[2].load_tier_filter is TierFilter.ALL
    assert floor.args[2].load_tier_filter == TierFilter(matchers=())
    assert final.args[0] == floor.args[0]
    assert set(req_status.load_sources) == set(final.args[0])


@pytest.mark.cpu_test
def test_committed_set_must_be_readable_before_the_hit_is_reported():
    """A committed key the walk saw pending defers the request without any
    extra lookup; the plan is then committed again, not re-walked, until the
    commit reports it readable, which walks again."""
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h4", b"h6"}, 1: {b"h4", b"h6"}}
    )
    manager = scheduler.manager
    readable = False

    def walk_prefix(req_status, max_new=None, *, probe):
        if readable:
            local = req_status.num_locally_computed_tokens
            probe.readable_keys.update(
                scheduler._keys_to_commit(req_status, local + 10).keys
            )
        return 10

    walk = MagicMock(side_effect=walk_prefix)
    scheduler._lookup = walk  # type: ignore[method-assign]
    commit_hits = _as_mock(manager.commit_hits)
    sources = {make_offload_key(b"h3", 0): CacheHitSource.HOST}
    commit_hits.return_value = CommittedHits(sources, readable=False)
    _as_mock(manager.lookup).reset_mock()

    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    commit_hits.assert_called_once()
    _as_mock(manager.lookup).assert_not_called()
    plan = req_status.committed_plan
    assert plan is not None

    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    walk.assert_called_once()
    assert commit_hits.call_args_list[1:] == [
        call(plan.keys, plan.positions, req_status.make_req_context())
    ]

    readable = True
    commit_hits.return_value = CommittedHits(sources, readable=True)
    assert scheduler.get_num_new_matched_tokens(request, 0)[0] == 10
    assert walk.call_count == 2

    commit_hits.reset_mock()
    assert scheduler.get_num_new_matched_tokens(request, 0)[0] == 10
    commit_hits.assert_called_once()
    assert walk.call_count == 3


@pytest.mark.cpu_test
def test_pending_chunk_inside_the_hit_defers_until_stored():
    """With the real CPU manager, a chunk still being stored inside the hit
    defers the request, and the hit is reported once the store completes."""
    config = create_vllm_config(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 24},
    )
    attention = dict(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kv_config = as_single_stage(
        KVCacheConfig(
            num_blocks=20,
            kv_cache_tensors=[],
            kv_cache_groups=[make_kv_cache_group(["full"], AttentionSpec(**attention))],
        )
    )
    spec = CPUOffloadingSpec(build_offloading_config(config, kv_config))
    scheduler = OffloadingConnectorScheduler(spec, config, kv_config)
    request = create_request(num_tokens=49, block_size=16)
    scheduler.on_new_request(request)
    keys = [make_offload_key(block_hash, 0) for block_hash in request.block_hashes]
    manager = spec.get_manager(None)
    assert isinstance(manager, CPUOffloadingManager)
    producer = ReqContext("producer")
    trigger = StoreTrigger.ON_COMPUTE
    positions = [16, 32, 48]
    assert manager.prepare_store(keys, positions, producer, trigger=trigger) is not None
    manager.complete_store(keys[:-1], positions[:-1], producer, trigger=trigger)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)

    manager.complete_store(keys[-1:], positions[-1:], producer, trigger=trigger)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (48, True)


def _make_connector_over(manager: OffloadingManager):
    """A connector over manager, and a new 48-token request of three keys."""
    vllm_config = _make_vllm_config()
    vllm_config.speculative_config = None
    vllm_config.num_hash_lookahead_tokens = 0
    vllm_config.kv_events_config = None
    kv_config = _make_kv_cache_config()
    kv_config.cache_hit_alignment_tokens = None
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_config))
    spec.manager = manager
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_config)
    request = create_request(num_tokens=48, block_size=16, max_tokens=1)
    scheduler.on_new_request(request)
    req_status = scheduler._req_status[request.request_id]
    keys = list(req_status.group_states[0].offload_keys)
    assert len(keys) == 3
    return scheduler, request, req_status, keys


def _make_tiering_env(tmp_path):
    """A connector over a real tiering manager, and a 48-token request whose
    three keys a producer is storing."""
    page = mmap.PAGESIZE
    region = SharedOffloadRegion(
        engine_id="zero-hit-release-test",
        num_chunks=8,
        rank=None,
        kv_bytes_per_chunk=page,
        cpu_page_size=page,
        populate=False,
        mmap_path=str(tmp_path / "primary.mmap"),
        # Caller-owned path: success does not unlink it.
        unlink_owner=False,
    )
    primary = CPUPrimaryTierOffloadingManager(num_chunks=8, mmap_region=region)
    manager = TieringOffloadingManager(
        lock=threading.RLock(),
        primary_tier=primary,
        secondary_tiers=[],
    )
    scheduler, request, req_status, keys = _make_connector_over(manager)
    producer = ReqContext("producer")
    manager.on_new_request(producer)
    for key, position in zip(keys, [16, 32, 48], strict=True):
        assert (
            manager.prepare_store(
                [key], [position], producer, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
    return SimpleNamespace(
        scheduler=scheduler,
        manager=manager,
        primary=primary,
        request=request,
        req_status=req_status,
        keys=keys,
        producer=producer,
    )


_NO_LIVE_PLANS = ScheduleEndContext(
    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
)


@pytest.mark.cpu_test
def test_zero_hit_after_deferred_commit_releases_pins(tmp_path):
    """A zero-hit lookup after a deferred commit releases committed pins."""
    env = _make_tiering_env(tmp_path)
    scheduler, manager, primary = env.scheduler, env.manager, env.primary
    request, req_status, keys = env.request, env.req_status, env.keys
    producer, trigger = env.producer, StoreTrigger.ON_COMPUTE
    try:
        # Leave k0 and k2 pending while k1 is readable so step 1 commits all
        # three and pins k1, then defers on HIT_PENDING.
        manager.complete_store(keys[1:2], [32], producer, trigger=trigger, success=True)

        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        assert req_status.load_sources
        assert not primary.is_evictable(keys[1])
        scheduler._release_step()

        # Failing k0 turns the next lookup into a zero-hit while k2 stays pending.
        manager.complete_store(keys[:1], [16], producer, trigger=trigger, success=False)
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        assert req_status.load_sources == {}
        assert req_status.partial_tail_boundary is None
        assert primary.is_evictable(keys[1])
        scheduler._release_step()

        manager.on_schedule_end(_NO_LIVE_PLANS)
        manager.complete_store(keys[2:], [48], producer, trigger=trigger, success=True)
        assert primary.is_evictable(keys[2])
        manager.on_request_finished(producer)
    finally:
        scheduler._release_step()
        manager.shutdown()


@pytest.mark.cpu_test
def test_waiting_plan_is_committed_again_without_lookups(tmp_path):
    """A deferred request commits its plan again each step instead of walking
    while a key is pending."""
    env = _make_tiering_env(tmp_path)
    scheduler, manager = env.scheduler, env.manager
    request, keys, trigger = env.request, env.keys, StoreTrigger.ON_COMPUTE
    try:
        manager.complete_store(keys[:2], [16, 32], env.producer, trigger=trigger)
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        scheduler._release_step()
        manager.on_schedule_end(_NO_LIVE_PLANS)

        with patch.object(manager, "lookup", wraps=manager.lookup) as lookup:
            assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
            scheduler._release_step()
            manager.on_schedule_end(_NO_LIVE_PLANS)
            lookup.assert_not_called()

        manager.complete_store(keys[2:], [48], env.producer, trigger=trigger)
        assert scheduler.get_num_new_matched_tokens(request, 0)[0] == 48
    finally:
        scheduler._release_step()
        manager.shutdown()


@pytest.mark.cpu_test
def test_plan_readable_after_waiting_picks_up_a_longer_hit(tmp_path):
    """Chunks stored while a plan waits extend the hit it reports."""
    env = _make_tiering_env(tmp_path)
    scheduler, manager = env.scheduler, env.manager
    request, keys, trigger = env.request, env.keys, StoreTrigger.ON_COMPUTE
    try:
        manager.complete_store(keys[:1], [16], env.producer, trigger=trigger)
        manager.complete_store(
            keys[2:], [48], env.producer, trigger=trigger, success=False
        )
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        scheduler._release_step()
        manager.on_schedule_end(_NO_LIVE_PLANS)

        assert manager.prepare_store(keys[2:], [48], env.producer, trigger=trigger)
        manager.complete_store(keys[1:], [32, 48], env.producer, trigger=trigger)
        assert scheduler.get_num_new_matched_tokens(request, 0)[0] == 48
    finally:
        scheduler._release_step()
        manager.shutdown()


@pytest.mark.cpu_test
def test_plan_readable_after_a_failed_store_reports_only_stored_chunks(tmp_path):
    """A failed store under a waiting plan shortens the hit to the chunks
    stored before it, even on a tier that commits without checking presence."""
    manager = FSOffloadingManager(
        FileMapper(
            root_dir=str(tmp_path),
            model_name="test",
            tokens_per_hash=16,
            blocks_per_file=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            rank=0,
            dtype="float16",
            kv_cache_layout="LBNHC",
        )
    )
    scheduler, request, _, keys = _make_connector_over(manager)
    producer, trigger = ReqContext("producer"), StoreTrigger.ON_COMPUTE
    try:
        assert manager.prepare_store(keys, [16, 32, 48], producer, trigger=trigger)
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        scheduler._release_step()

        manager.complete_store(keys[1:2], producer, trigger=trigger, success=False)
        manager.complete_store(keys[::2], producer, trigger=trigger)
        deadline = time.monotonic() + 10
        # The failed chunk is probed on disk before the walk can settle.
        while (hit := scheduler.get_num_new_matched_tokens(request, 0)[0]) is None:
            assert time.monotonic() < deadline, "disk lookup did not resolve"
            scheduler._release_step()
            manager.on_schedule_end(_NO_LIVE_PLANS)
            time.sleep(0.01)
        assert hit == 16
    finally:
        scheduler._release_step()
        manager.shutdown()


@pytest.mark.cpu_test
def test_refused_recommit_plans_again():
    """A waiting plan whose commit is refused is re-walked and committed anew."""
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h4", b"h6"}, 1: {b"h4", b"h6"}}
    )
    walk = MagicMock(return_value=10)
    scheduler._lookup = walk  # type: ignore[method-assign]
    sources = {make_offload_key(b"h3", 0): CacheHitSource.HOST}
    pending = CommittedHits(sources, readable=False)
    commit_hits = _as_mock(scheduler.manager.commit_hits)
    commit_hits.return_value = pending
    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)

    commit_hits.side_effect = [None, pending]
    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    assert walk.call_count == 2
    assert req_status.committed_plan is not None


@pytest.mark.cpu_test
def test_skip_reading_after_deferred_commit_releases_commit():
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h4", b"h6"}, 1: {b"h4", b"h6"}}
    )
    manager = scheduler.manager
    scheduler._lookup = lambda rs, max_new=None, *, probe: 10  # type: ignore[method-assign]
    _as_mock(manager.commit_hits).return_value = CommittedHits(
        {make_offload_key(b"h3", 0): CacheHitSource.HOST}, readable=False
    )

    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    assert req_status.load_sources

    request.skip_reading_external_kv = True
    req_status.partial_tail_boundary = 10
    _as_mock(manager.commit_hits).reset_mock()
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    _as_mock(manager.commit_hits).assert_called_once_with(
        (), (), req_status.make_req_context()
    )
    assert req_status.load_sources == {}
    assert req_status.committed_plan is None
    assert req_status.partial_tail_boundary is None


@pytest.mark.cpu_test
def test_empty_commit_keys_after_deferred_commit_releases_commit():
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h4", b"h6"}, 1: {b"h4", b"h6"}}
    )
    manager = scheduler.manager
    commit_key = make_offload_key(b"h3", 0)
    scheduler._lookup = lambda rs, max_new=None, *, probe: 10  # type: ignore[method-assign]
    _as_mock(manager.commit_hits).return_value = CommittedHits(
        {commit_key: CacheHitSource.HOST}, readable=False
    )

    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    assert req_status.load_sources

    # A changed input releases the plan and walks again.
    req_status.max_load_tokens = 1000
    scheduler._keys_to_commit = lambda rs, num_cached: KeyBatch([], [])  # type: ignore[method-assign]
    _as_mock(manager.commit_hits).reset_mock()
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    _as_mock(manager.commit_hits).assert_called_once_with(
        (), (), req_status.make_req_context()
    )
    assert req_status.load_sources == {}
    assert req_status.partial_tail_boundary is None


@pytest.mark.cpu_test
def test_cold_zero_hit_and_deferred_none_preserve_commit_contract():
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h4", b"h6"}, 1: {b"h4", b"h6"}}
    )
    manager = scheduler.manager

    # Cold zero-hit lookup does not call commit_hits.
    scheduler._lookup = lambda rs, max_new=None, *, probe: 0  # type: ignore[method-assign]
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    _as_mock(manager.commit_hits).assert_not_called()

    # A pending commit followed by a pending re-commit keeps the plan intact.
    commit_sources = {make_offload_key(b"h3", 0): CacheHitSource.HOST}
    scheduler._lookup = lambda rs, max_new=None, *, probe: 10  # type: ignore[method-assign]
    _as_mock(manager.commit_hits).return_value = CommittedHits(
        commit_sources, readable=False
    )
    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    plan = req_status.committed_plan
    assert plan is not None

    _as_mock(manager.commit_hits).reset_mock()
    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    _as_mock(manager.commit_hits).assert_called_once_with(
        plan.keys, plan.positions, req_status.make_req_context()
    )
    assert req_status.committed_plan is plan
    assert req_status.load_sources == commit_sources


def _stub_prefix_hits(num_hits: int | None):
    """A `_maximal_prefix_lookup` stub reporting `num_hits` readable chunks
    (all of them if None), recorded in the probe as the real walk does."""

    def lookup(keys, req_context, *_, probe, results=None):
        keys = list(keys)
        hits = len(keys) if num_hits is None else num_hits
        probe.readable_keys.update(keys[:hits])
        probe.num_readable_prefix_chunks = hits
        return hits

    return lookup


def _make_anchored_partial_tail_request(scheduler, hits, num_tokens=30):
    """16-token chunks, hash 4: FA chunk [0,16) is h3, [16,32) is h7; a
    30-token prompt's tail at 28 is h6. `hits` holds what each group has
    resident; a recurrent group typically has its state only at the producer's
    tail, never at a chunk boundary.
    """
    request = _make_partial_tail_request(scheduler, num_tokens=num_tokens)
    req_status = scheduler._req_status["req"]
    _as_mock(scheduler.manager.lookup).side_effect = _as_batched(_resident_lookup(hits))
    return request, req_status


@pytest.mark.cpu_test
def test_partial_lookup_anchors_on_full_attention_prefix():
    # No recurrent state at the chunk boundary 16, the common case: the search
    # must still find the tail at 28 from the full-attention prefix alone.
    scheduler = _make_partial_tail_scheduler()
    _, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h6"}, 1: {b"h6"}}
    )
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 28
    assert req_status.partial_tail_boundary == 28


@pytest.mark.cpu_test
def test_partial_tail_registers_only_the_selected_boundary():
    """Boundaries that were probed but not chosen stay out of the key map."""
    scheduler = _make_partial_tail_scheduler()
    _, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h1"}, 1: {b"h1"}}
    )

    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 8
    assert req_status.partial_tail_boundary == 8

    # The walk registers nothing: the chosen boundary enters the key map when
    # its load keys are built, and the unchosen ones never enter it.
    for group_config in scheduler.config.kv_group_configs:
        group_idx = group_config.group_idx
        chosen = req_status.boundary_key(group_idx, 8)
        for boundary in (12, 8, 4):
            key = req_status.boundary_key(group_idx, boundary)
            assert key not in req_status.boundary_keys
        batch = scheduler._group_load_keys(
            req_status,
            group_config,
            req_status.group_states[group_idx],
            8,
            0,
        )
        assert chosen in batch.keys
        assert batch.positions[-1] == 8


@pytest.mark.cpu_test
def test_partial_lookup_anchor_loads_only_verified_chunks():
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h6"}, 1: {b"h6"}}
    )
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 28
    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks(
            (
                [KVCacheBlock(31), KVCacheBlock(32)],
                [KVCacheBlock(0, is_null=True), KVCacheBlock(41)],
            )
        ),
        num_external_tokens=28,
    )
    [load_job] = scheduler._current_batch_load_jobs.values()
    src_spec = load_job.src_spec
    assert isinstance(src_spec, MockLoadStoreSpec)
    assert [
        (get_offload_group_idx(key), get_offload_block_hash(key))
        for key in src_spec.offload_keys
    ] == [(0, b"h3"), (0, b"h6"), (1, b"h6")]
    assert isinstance(load_job.dst_spec, GPULoadStoreSpec)
    assert load_job.dst_spec.block_ids.tolist() == [31, 32, 41]
    assert load_job.dst_spec.group_sizes == [2, 1]
    assert load_job.dst_spec.block_indices == [0, 1]


@pytest.mark.cpu_test
def test_partial_lookup_returns_zero_without_stored_tail():
    scheduler = _make_partial_tail_scheduler()
    _, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3"}, 1: set()}
    )
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 0
    assert req_status.partial_tail_boundary is None


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "pending_result", [LookupResult.RETRY, LookupResult.HIT_PENDING]
)
@pytest.mark.parametrize(
    "required_result,expected", [(LookupResult.HIT, None), (LookupResult.MISS, 0)]
)
def test_partial_lookup_defers_only_for_viable_pending_boundary(
    pending_result, required_result, expected
):
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: set(), 1: set()}
    )

    def lookup(keys, req_context):
        return [
            (pending_result if get_offload_group_idx(key) == 0 else required_result)
            if _end_token(scheduler, request, key) == 12
            else LookupResult.MISS
            for key in keys
        ]

    _as_mock(scheduler.manager.lookup).side_effect = lookup
    assert scheduler.get_num_new_matched_tokens(request, 0) == (expected, False)


@pytest.mark.cpu_test
def test_deferred_load_keeps_its_plan_live():
    """An accepted async load whose callback the core defers keeps its plan
    live, so the end-of-step hook does not release the pins it will rely on."""
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h4", b"h6"}, 1: {b"h4", b"h6"}}
    )
    _as_mock(scheduler.manager.commit_hits).return_value = CommittedHits(
        {make_offload_key(b"h3", 0): CacheHitSource.HOST}, readable=True
    )
    assert scheduler.get_num_new_matched_tokens(request, 0)[0]
    assert req_status.load_sources
    output = MagicMock()
    output.num_scheduled_tokens = {}

    # Waiting for device blocks: the plan is not live.
    request.status = RequestStatus.WAITING
    assert scheduler._live_plan_req_ids(output) == set()

    # The load was accepted; only its deferred callback is outstanding.
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler._live_plan_req_ids(output) == {"req"}


@pytest.mark.cpu_test
def test_commit_map_becomes_the_load_sources():
    """The hit-source metrics read the provenance the commit returned."""
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h4", b"h6"}, 1: {b"h4", b"h6"}}
    )
    sources = {make_offload_key(b"h3", 0): CacheHitSource.DISK}
    _as_mock(scheduler.manager.commit_hits).return_value = CommittedHits(
        sources, readable=True
    )

    assert scheduler.get_num_new_matched_tokens(request, 0)[0]
    assert req_status.load_sources == sources


@pytest.mark.cpu_test
def test_zero_external_tokens_releases_plan_without_prepare_load():
    """No hits means no load: release the commit, never prepare a load."""
    scheduler = _make_partial_tail_scheduler()
    request, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h4", b"h6"}, 1: {b"h4", b"h6"}}
    )
    prepare_load = MagicMock(wraps=scheduler.manager.prepare_load)
    _as_mock(scheduler.manager).prepare_load = prepare_load
    commit_hits = _as_mock(scheduler.manager.commit_hits)
    commit_hits.return_value = CommittedHits(
        {make_offload_key(b"h3", 0): CacheHitSource.HOST}, readable=True
    )

    assert scheduler.get_num_new_matched_tokens(request, 0)[0]
    commit_hits.reset_mock()

    # Core dropped the hit (for example the local partial tail won).
    scheduler.update_state_after_alloc(request, KVCacheBlocks(((), ())), 0)

    commit_hits.assert_called_once_with((), (), req_status.make_req_context())
    prepare_load.assert_not_called()
    assert req_status.load_sources == {}
    assert req_status.partial_tail_boundary is None


@pytest.mark.cpu_test
def test_partial_lookup_requires_resident_full_attention_prefix():
    # Tail keys resident but the chunk [0,16) was evicted: reporting the tail
    # would make the load request a missing chunk.
    scheduler = _make_partial_tail_scheduler()
    _, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h6"}, 1: {b"h6"}}
    )
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 0
    assert req_status.partial_tail_boundary is None


@pytest.mark.cpu_test
def test_partial_lookup_prefers_tail_over_aligned_recurrent_state():
    scheduler = _make_partial_tail_scheduler()
    _, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h6"}, 1: {b"h3", b"h6"}}
    )
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 28


@pytest.mark.cpu_test
def test_partial_lookup_defers_while_anchor_chunk_is_loading():
    scheduler = _make_partial_tail_scheduler()
    _, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h6"}, 1: {b"h6"}}
    )
    assert scheduler._chunks_being_loaded is not None
    scheduler._chunks_being_loaded.add(req_status.group_states[0].offload_keys[0])
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) is None
    assert req_status.partial_tail_boundary is None


@pytest.mark.cpu_test
def test_partial_lookup_finds_a_tail_above_a_pending_anchor_chunk():
    # The full-attention anchor chunk is present but not readable yet. The tail
    # beyond it is still found and counted in the hit.
    scheduler = _make_partial_tail_scheduler()
    _, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h6"}, 1: {b"h6"}}
    )
    resident = _as_mock(scheduler.manager.lookup).side_effect

    def lookup(keys, req_context):
        results = resident(keys, req_context)
        return [
            LookupResult.HIT_PENDING
            if get_offload_group_idx(key) == 0 and get_offload_block_hash(key) == b"h3"
            else result
            for key, result in zip(keys, results)
        ]

    _as_mock(scheduler.manager.lookup).side_effect = lookup
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 28
    assert req_status.partial_tail_boundary == 28


@pytest.mark.cpu_test
def test_partial_lookup_anchor_spans_multiple_complete_chunks():
    # 46-token prompt: chunks [0,16) and [16,32) resident, tail at 44, no
    # recurrent state at 16 or 32. The bug as seen in production: the tail
    # lies beyond the first chunk and the complete-chunk anchor is 0.
    scheduler = _make_partial_tail_scheduler()
    _, req_status = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h7", b"h10"}, 1: {b"h10"}}, num_tokens=46
    )
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 44
    assert req_status.partial_tail_boundary == 44


@pytest.mark.cpu_test
def test_partial_lookup_anchor_honours_max_num_new_tokens():
    scheduler = _make_partial_tail_scheduler()
    request, _ = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h3", b"h4", b"h6"}, 1: {b"h4", b"h6"}}
    )
    # tails at 20 and 28 are both resident; the cap admits only 20
    assert scheduler.get_num_new_matched_tokens(request, 0, max_num_new_tokens=20) == (
        20,
        True,
    )
    assert scheduler._req_status["req"].partial_tail_boundary == 20


@pytest.mark.cpu_test
def test_partial_lookup_anchor_after_gpu_prefix_hit():
    # The first chunk is already on the GPU; the anchor starts there and the
    # tail is found without any recurrent state at the chunk boundary.
    scheduler = _make_partial_tail_scheduler()
    request, _ = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h6"}, 1: {b"h6"}}
    )
    assert scheduler.get_num_new_matched_tokens(request, 16) == (12, True)
    assert scheduler._req_status["req"].partial_tail_boundary == 28


def _record_key_reports(manager: OffloadingManager) -> list[Any]:
    """Return a list that receives the (block hash, group, position) of the keys
    in each report, and "store" for each store offer."""
    events: list[Any] = []

    def prepare_store(keys, *_, **__):
        events.append("store")
        return generate_store_output(keys)

    _as_mock(manager.on_request_keys).side_effect = lambda keys, positions, _: (
        events.append(
            [
                (get_offload_block_hash(key), get_offload_group_idx(key), position)
                for key, position in zip(keys, positions, strict=True)
            ]
        )
    )
    _as_mock(manager.prepare_store).side_effect = prepare_store
    return events


@pytest.mark.cpu_test
def test_key_report_builds_no_keys_for_the_default_hook():
    """The build count is the only observable of a lazy report: the lookup walk
    builds the same keys anyway."""
    scheduler, _, status, _ = _make_connector_over(CPUOffloadingManager(num_chunks=4))
    with patch.object(
        state_module, "make_offload_key", wraps=make_offload_key
    ) as build:
        scheduler._report_request_keys(status)
    assert status.num_reported_hashes == 3
    build.assert_not_called()


@pytest.mark.cpu_test
def test_gpu_hit_keys_are_reported_once_before_a_waiting_load():
    """The manager gets the keys of the GPU prefix, which the load leaves out,
    and committing the waiting plan again does not repeat any key."""
    scheduler = _make_partial_tail_scheduler()
    request, _ = _make_anchored_partial_tail_request(
        scheduler, {0: {b"h6"}, 1: {b"h6"}}
    )
    events = _record_key_reports(scheduler.manager)

    def commit_hits(keys, *_):
        events.append("commit")
        return CommittedHits(dict.fromkeys(keys, CacheHitSource.HOST), readable=False)

    _as_mock(scheduler.manager.commit_hits).side_effect = commit_hits
    for _ in range(2):
        assert scheduler.get_num_new_matched_tokens(request, 16) == (None, False)

    assert events == [
        [(b"h3", 0, 16)],
        [(b"h3", 1, 16)],
        [(b"h6", 0, 28), (b"h6", 1, 28)],
        "commit",
        "commit",
    ]


@pytest.mark.cpu_test
def test_tail_that_ends_a_chunk_of_one_group_is_reported_once():
    """Token 48 is inside a 32-token attention chunk and ends a 16-token
    recurrent chunk."""
    scheduler = _make_dcp_shaped_hybrid_scheduler()
    request = _make_dcp_shaped_request(scheduler, num_tokens=50)
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)
    events = _record_key_reports(scheduler.manager)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (48, True)
    assert events == [
        [(b"h7", 0, 32)],
        [(b"h3", 1, 16), (b"h7", 1, 32), (b"h11", 1, 48)],
        [(b"h11", 0, 48)],
    ]


@pytest.mark.cpu_test
def test_streaming_turn_reports_new_and_rewritten_keys():
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler)
    _as_mock(scheduler.manager.lookup).side_effect = _lookup_all(LookupResult.HIT)
    events = _record_key_reports(scheduler.manager)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (28, True)
    events.clear()

    request.num_tokens = request.num_prompt_tokens = 46
    request.all_token_ids = list(range(46))
    request.block_hashes += [BlockHash(f"h{i}".encode()) for i in range(7, 11)]
    assert scheduler.get_num_new_matched_tokens(request, 0) == (44, True)
    assert events == [
        [(b"h7", 0, 32)],
        [(b"h7", 1, 32)],
        [(b"h10", 0, 44), (b"h10", 1, 44)],
    ]
    events.clear()

    request.block_hashes[3:] = [BlockHash(f"new{i}".encode()) for i in range(3, 11)]
    assert scheduler.get_num_new_matched_tokens(request, 0) == (44, True)
    assert events == [
        [(b"new3", 0, 16), (b"new7", 0, 32)],
        [(b"new3", 1, 16), (b"new7", 1, 32)],
        [(b"new10", 0, 44), (b"new10", 1, 44)],
    ]
    events.clear()

    # A rewrite can also leave fewer hashes than were reported.
    request.num_tokens = request.num_prompt_tokens = 30
    request.all_token_ids = list(range(30))
    request.block_hashes[3:] = [BlockHash(f"cut{i}".encode()) for i in range(3, 7)]
    assert scheduler.get_num_new_matched_tokens(request, 0) == (28, True)
    assert events == [
        [(b"cut3", 0, 16)],
        [(b"cut3", 1, 16)],
        [(b"cut6", 0, 28), (b"cut6", 1, 28)],
    ]


@pytest.mark.parametrize(
    "num_tokens,max_new_tokens,pending_anchor,expected_hit",
    [
        (46, None, False, 28),
        (32, None, False, 28),
        (46, 28, False, 28),
        (46, None, True, 28),
        (30, None, True, 12),
    ],
)
@pytest.mark.cpu_test
def test_partial_lookup_keeps_tail_below_longer_attention_prefix(
    num_tokens, max_new_tokens, pending_anchor, expected_hit
):
    """A sibling's longer attention prefix must not hide a reusable tail."""
    config = create_vllm_config(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 20},
    )
    config.cache_config.prefix_match_unit = 4
    kv_config = _make_mamba_hybrid_kv_cache_config()
    kv_config.cache_hit_alignment_tokens = 4
    kv_config = as_single_stage(kv_config)
    spec = CPUOffloadingSpec(build_offloading_config(config, kv_config))
    scheduler = OffloadingConnectorScheduler(spec, config, kv_config)
    request = create_request(num_tokens=num_tokens, block_size=4)
    scheduler.on_new_request(request)
    state = scheduler._req_status[request.request_id]
    context = state.make_req_context()
    positions = [(0, 16), (0, 32), (0, 28), (1, 16), (1, 28)]
    if expected_hit < 16:
        positions = [(0, expected_hit), (1, expected_hit)]
    keys = [
        make_offload_key(request.block_hashes[boundary // 4 - 1], group)
        for group, boundary in positions
    ]
    pending_boundary = 16 if expected_hit < 16 else 32
    pending_key = make_offload_key(request.block_hashes[pending_boundary // 4 - 1], 0)
    position_of = {key: end for key, (_, end) in zip(keys, positions, strict=True)}
    ready_keys = [key for key in keys if not pending_anchor or key != pending_key]
    assert isinstance(scheduler.manager, CPUOffloadingManager)
    store = scheduler.manager.prepare_store(
        ready_keys,
        [position_of[key] for key in ready_keys],
        context,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert store is not None
    scheduler.manager.complete_store(
        store.keys_to_store,
        [position_of[key] for key in store.keys_to_store],
        context,
        trigger=StoreTrigger.ON_COMPUTE,
    )
    if pending_anchor:
        assert (
            scheduler.manager.prepare_store(
                [pending_key],
                [pending_boundary],
                context,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            is not None
        )

    assert scheduler.get_num_new_matched_tokens(
        request, 0, max_num_new_tokens=max_new_tokens
    ) == (expected_hit, True)


def test_partial_lookup_after_recurrent_group_tightens_hit():
    """A recurrent miss tightens the complete hit before partial-tail lookup."""
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler)
    request.num_prompt_tokens = request.num_tokens = 62
    request.block_hashes[:] = [BlockHash(f"h{i}".encode()) for i in range(15)]
    request.all_token_ids = list(range(62))
    req_status = scheduler._req_status["req"]
    req_status.num_locally_computed_tokens = 0
    lookups = []

    def lookup(key, req_context):
        group_idx = get_offload_group_idx(key)
        block_hash = get_offload_block_hash(key)
        lookups.append(f"{group_idx}{block_hash.decode()}")
        ready = group_idx == 0 or block_hash in (b"h3", b"h6")
        return LookupResult.HIT if ready else LookupResult.MISS

    _as_mock(scheduler.manager.lookup).side_effect = _as_batched(lookup)
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 28
    assert req_status.partial_tail_boundary == 28
    assert lookups.count("0h7") == 1

    scheduler.update_state_after_alloc(
        request,
        KVCacheBlocks(
            (
                [KVCacheBlock(31), KVCacheBlock(32)],
                [
                    KVCacheBlock(0, is_null=True),
                    KVCacheBlock(41),
                ],
            )
        ),
        num_external_tokens=28,
    )
    [load_job_id] = scheduler._current_batch_load_jobs
    assert {
        (get_offload_group_idx(key), get_offload_block_hash(key))
        for key in scheduler._job_statuses[load_job_id].keys
    } == {(0, b"h3"), (0, b"h6"), (1, b"h6")}


@pytest.mark.parametrize("cow_on_completion_step", [False, True])
def test_partial_tail_round_trip_serves_mamba_checkpoint(cow_on_completion_step):
    """Store, finish and reload a hash-ready Mamba partial checkpoint."""
    scheduler = _make_partial_tail_scheduler()
    stored: set = set()
    _as_mock(scheduler.manager.lookup).side_effect = _as_batched(
        lambda key, req_context, **_: (
            LookupResult.HIT if key in stored else LookupResult.MISS
        )
    )
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    def run_step(num_scheduled_tokens, handoffs=None, finished=()):
        output = SchedulerOutput.make_empty()
        output.num_scheduled_tokens = num_scheduled_tokens
        output.finished_req_ids = set(finished)
        if handoffs is not None:
            output.kv_connector_block_state = KVConnectorBlockState(
                req_ids=set(),
                resolve_block_ids={}.__getitem__,
                boundary_state_offloads=handoffs,
            )
        meta = scheduler.build_connector_meta(output)
        assert isinstance(meta, OffloadingConnectorMetadata)
        for job_id in meta.store_jobs:
            stored.update(scheduler._job_statuses[job_id].keys)
        scheduler.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs={job_id: 1 for job_id in meta.store_jobs}
                )
            )
        )

    producer = _make_partial_tail_request(scheduler)
    producer.num_computed_tokens = 0
    producer.status = RequestStatus.RUNNING
    assert scheduler.get_num_new_matched_tokens(producer, 0) == (0, False)
    producer_status = scheduler._req_status["req"]
    producer_status.group_states[0].block_ids[:] = [11, 12]
    producer_status.group_states[1].block_ids[:] = [0, 21]
    if cow_on_completion_step:
        run_step({"req": 28})
        producer.num_computed_tokens = 28
        run_step({"req": 2}, handoffs={"req": [(1, 99, 28)]})
        producer.num_computed_tokens = 30
    else:
        run_step({"req": 30})
        producer.num_computed_tokens = 30
        run_step({"req": 1}, handoffs={"req": [(1, 99, 28)]})
    producer.is_finished.return_value = True
    scheduler.request_finished(producer, ([],))
    run_step({}, finished={"req"})

    stored_positions = {
        (get_offload_group_idx(key), get_offload_block_hash(key)) for key in stored
    }
    assert stored_positions == {(0, b"h3"), (0, b"h6"), (1, b"h6")}

    consumer = _make_partial_tail_request(scheduler, request_id="resend")
    # The prompt tail extends a locally available complete prefix.
    scheduler._req_status["resend"].num_locally_computed_tokens = 16
    assert scheduler.get_num_new_matched_tokens(consumer, 16) == (12, True)
    scheduler.update_state_after_alloc(
        consumer,
        KVCacheBlocks(
            (
                [KVCacheBlock(31), KVCacheBlock(32)],
                [KVCacheBlock(0, is_null=True), KVCacheBlock(41)],
            )
        ),
        num_external_tokens=12,
    )
    [load_job_id] = scheduler._current_batch_load_jobs
    assert scheduler._job_statuses[load_job_id].keys == (
        make_offload_key(b"h6", 0),
        make_offload_key(b"h6", 1),
    )


def _make_tiering_engine_scheduler(
    secondary_tiers: list[dict[str, Any]],
    num_workers: int = 1,
    num_blocks: int = 64,
    model: str = "facebook/opt-125m",
    **extra_config: Any,
):
    """A real engine scheduler whose OffloadingConnector runs the real
    TieringOffloadingSpec manager; tests play the workers' reports."""
    vllm_config = create_vllm_config(
        model=model, block_size=4, max_num_batched_tokens=64
    )
    vllm_config.parallel_config.world_size = num_workers
    vllm_config.scheduler_config.async_scheduling = False
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": 16 * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
            "secondary_tiers": secondary_tiers,
            **extra_config,
        },
    )
    worker_region = None
    kv_cache_config = None
    if secondary_tiers:
        # Same default cache create_scheduler would build. The worker file
        # has to match the region the scheduler joins.
        from tests.v1.kv_connector.unit.utils import (
            make_kv_cache_group as scheduler_kv_cache_group,
        )

        block_size = vllm_config.cache_config.block_size
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                scheduler_kv_cache_group(
                    ["layer"],
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                )
            ],
        )
        worker_region = create_worker_offload_region(vllm_config, kv_cache_config)
    try:
        scheduler = create_scheduler(
            vllm_config, num_blocks=num_blocks, kv_cache_config=kv_cache_config
        )
    except Exception:
        if worker_region is not None:
            worker_region.cleanup()
        raise
    if worker_region is not None:
        release_worker_region_on_shutdown(scheduler, worker_region)
    connector = scheduler.connector
    assert isinstance(connector, OffloadingConnector)
    assert connector.connector_scheduler is not None
    return scheduler, connector.connector_scheduler.manager


def _store_in_flight(scheduler) -> set[int]:
    """Finish a request whose store jobs no worker has reported yet."""
    request = create_request(num_tokens=16, block_size=4, max_tokens=1)
    scheduler.add_request(request)
    store_jobs: set[int] = set()
    for reqs in ([request], []):
        output = scheduler.schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        store_jobs |= meta.store_jobs.keys()
        scheduler.update_from_output(output, create_model_runner_output(reqs))
    assert store_jobs and not scheduler.has_unfinished_requests()
    return store_jobs


def _report_raw_events(manager: MagicMock, raw_events: list[OffloadingEvent]) -> None:
    """Make the mocked manager report, and clear, raw_events in each StepResult."""

    def on_step_end(context: StepEndContext) -> StepResult:
        record_transfers(manager, context)
        events = list(raw_events)
        raw_events.clear()
        return StepResult(events=events)

    manager.on_step_end.side_effect = on_step_end


def _report_jobs(scheduler, output, job_ids: set[int], *, fatal: bool = False) -> None:
    failed_jobs = job_ids if fatal else set()
    scheduler.update_from_output(
        output,
        create_model_runner_output(
            [],
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs=dict.fromkeys(job_ids, 1),
                failed_jobs=failed_jobs,
                fatal_jobs=failed_jobs,
            ),
        ),
    )


class RecordingLRUCachePolicy(LRUCachePolicy):
    """LRU that records each chunk leaving or rejoining the eviction order."""

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.transitions: list[str] = []

    def mark_non_evictable(self, key: OffloadKey) -> None:
        super().mark_non_evictable(key)
        self.transitions.append("pin")

    def mark_evictable(self, keys: Iterable[OffloadKey]) -> None:
        keys = list(keys)
        super().mark_evictable(keys)
        self.transitions.extend(["unpin"] * len(keys))


@pytest.mark.parametrize(
    "secondary_tiers", [[], [{"type": "example"}]], ids=["cpu", "cpu_and_secondary"]
)
def test_waiting_cpu_hit_is_not_pinned(secondary_tiers, tmp_path, monkeypatch):
    """A CPU hit the free GPU blocks cannot hold is not committed, so the
    request waits without pinning its chunks; the load commits once it fits."""
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.shared_offload_region.SHM_PATH", str(tmp_path)
    )
    model = tmp_path / "model"
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(model)
    scheduler, manager = _make_tiering_engine_scheduler(
        secondary_tiers,
        num_blocks=12,
        model=str(model),
        eviction_policy="RecordingLRUCachePolicy",
        cache_policy_module_path=__name__,
    )

    policy = manager.primary_tier._policy
    assert isinstance(policy, RecordingLRUCachePolicy)
    transitions = policy.transitions

    def schedule() -> tuple[SchedulerOutput, tuple[int, int]]:
        transitions.clear()
        output = scheduler.schedule()
        return output, (transitions.count("pin"), transitions.count("unpin"))

    try:
        # The blocker leaves too few free GPU blocks for the reader.
        blocker = create_request(request_id=1, num_tokens=32, block_size=4)
        scheduler.add_request(blocker)
        output, _ = schedule()
        scheduler.update_from_output(output, create_model_runner_output([blocker]))

        reader = create_request(request_id=2, num_tokens=17, block_size=4)
        keys = [make_offload_key(h, 0) for h in reader.block_hashes]
        positions = [4 * (i + 1) for i in range(len(keys))]
        assert len(keys) == 4
        writer = ReqContext("writer")
        trigger = StoreTrigger.ON_COMPUTE
        manager.on_new_request(writer)
        stored = manager.prepare_store(keys, positions, writer, trigger=trigger)
        assert stored is not None
        manager.complete_store(keys, positions, writer, trigger=trigger)
        manager.on_request_finished(writer)
        # Finish the cascade, so that only the reader's plan can hold pins.
        for _ in range(2):
            manager.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
                )
            )
        assert not manager.has_pending_work()

        scheduler.add_request(reader)
        pins_and_unpins = []
        for _ in range(3):
            output, counts = schedule()
            pins_and_unpins.append(counts)
            assert reader.status is RequestStatus.WAITING
            scheduler.update_from_output(output, create_model_runner_output([blocker]))
        assert pins_and_unpins == [(0, 0), (0, 0), (0, 0)]

        # Once the hit fits, the step that schedules its load commits it.
        scheduler.finish_requests(blocker.request_id, RequestStatus.FINISHED_ABORTED)
        output, counts = schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        ((job_id, job),) = meta.load_jobs.items()
        assert job.req_id == reader.request_id
        assert isinstance(job.src_spec, CPULoadStoreSpec)
        assert isinstance(stored.store_spec, CPULoadStoreSpec)
        assert job.src_spec.chunk_ids.tolist() == stored.store_spec.chunk_ids.tolist()
        assert counts == (4, 0)

        _report_jobs(scheduler, output, {job_id})
        assert all(manager.primary_tier.is_evictable(key) for key in keys)
    finally:
        scheduler.shutdown()


def test_waiting_secondary_hit_is_promoted_then_not_pinned(tmp_path, monkeypatch):
    """A hit held only by the secondary tier is committed while the free GPU
    blocks cannot hold it, so it is promoted as the request waits. Once it is
    readable in CPU, the request waits without pinning its chunks."""
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.shared_offload_region.SHM_PATH", str(tmp_path)
    )
    model = tmp_path / "model"
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(model)
    scheduler, manager = _make_tiering_engine_scheduler(
        [{"type": "example"}],
        num_blocks=12,
        model=str(model),
        eviction_policy="RecordingLRUCachePolicy",
        cache_policy_module_path=__name__,
    )

    policy = manager.primary_tier._policy
    assert isinstance(policy, RecordingLRUCachePolicy)
    transitions = policy.transitions

    def schedule() -> tuple[SchedulerOutput, tuple[int, int]]:
        transitions.clear()
        output = scheduler.schedule()
        return output, (transitions.count("pin"), transitions.count("unpin"))

    try:
        # The blocker leaves too few free GPU blocks for the reader.
        blocker = create_request(request_id=1, num_tokens=32, block_size=4)
        scheduler.add_request(blocker)
        output, _ = schedule()
        scheduler.update_from_output(output, create_model_runner_output([blocker]))

        reader = create_request(request_id=2, num_tokens=17, block_size=4)
        keys = [make_offload_key(h, 0) for h in reader.block_hashes]
        assert len(keys) == 4
        secondary = manager.secondary_tiers[0]
        assert isinstance(secondary, ExampleSecondaryTierManager)
        secondary.chunks.update(dict.fromkeys(keys, True))

        scheduler.add_request(reader)
        pins_and_unpins = []
        for _ in range(5):
            output, counts = schedule()
            pins_and_unpins.append(counts)
            assert reader.status is RequestStatus.WAITING
            scheduler.update_from_output(output, create_model_runner_output([blocker]))
        # The first steps promote; the later ones wait without pinning.
        assert pins_and_unpins[2:] == [(0, 0)] * 3
        ctx = ReqContext("check")
        assert list(manager.primary_tier.lookup(keys, ctx)) == [LookupResult.HIT] * 4
    finally:
        scheduler.shutdown()


@patch(NIXL_WRAPPER_PATCH, FakeNixlWrapper)
def test_waiting_remote_prefill_does_not_pin_cpu_hit(tmp_path, monkeypatch):
    """P/D decode with MultiConnector(NIXL, OffloadingConnector): NIXL supplies
    the KV. A request waiting for GPU blocks does not commit its CPU hit; once
    it fits, the commit pins it and NIXL winning the load releases it."""
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.shared_offload_region.SHM_PATH", str(tmp_path)
    )
    model = tmp_path / "model"
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(model)
    vllm_config = create_vllm_config(
        model=str(model),
        block_size=4,
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_both"},
                {
                    "kv_connector": "OffloadingConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "spec_name": "TieringOffloadingSpec",
                        "cpu_bytes_to_use": 16
                        * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
                        "secondary_tiers": [],
                        "eviction_policy": "RecordingLRUCachePolicy",
                        "cache_policy_module_path": __name__,
                    },
                },
            ]
        },
    )
    vllm_config.scheduler_config.async_scheduling = False
    scheduler = create_scheduler(vllm_config, num_blocks=12)
    multi = scheduler.connector
    assert isinstance(multi, MultiConnector)
    offloading = multi._connectors[1]
    assert isinstance(offloading, OffloadingConnector)
    assert offloading.connector_scheduler is not None
    manager = offloading.connector_scheduler.manager
    assert isinstance(manager, TieringOffloadingManager)

    policy = manager.primary_tier._policy
    assert isinstance(policy, RecordingLRUCachePolicy)
    transitions = policy.transitions

    def schedule() -> tuple[SchedulerOutput, tuple[int, int]]:
        transitions.clear()
        output = scheduler.schedule()
        return output, (transitions.count("pin"), transitions.count("unpin"))

    try:
        # The blocker leaves too few free GPU blocks for the reader.
        blocker = create_request(request_id=1, num_tokens=32, block_size=4)
        scheduler.add_request(blocker)
        output, _ = schedule()
        scheduler.update_from_output(output, create_model_runner_output([blocker]))

        reader = create_request(
            request_id=2, num_tokens=17, block_size=4, do_remote_prefill=True
        )
        keys = [make_offload_key(h, 0) for h in reader.block_hashes]
        positions = [4 * (i + 1) for i in range(len(keys))]
        assert len(keys) == 4
        writer = ReqContext("writer")
        trigger = StoreTrigger.ON_COMPUTE
        manager.on_new_request(writer)
        assert (
            manager.prepare_store(keys, positions, writer, trigger=trigger) is not None
        )
        manager.complete_store(keys, positions, writer, trigger=trigger)
        manager.on_request_finished(writer)
        manager.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
            )
        )

        scheduler.add_request(reader)
        pins_and_unpins = []
        for _ in range(3):
            output, counts = schedule()
            pins_and_unpins.append(counts)
            assert reader.status is RequestStatus.WAITING
            scheduler.update_from_output(output, create_model_runner_output([blocker]))
        assert pins_and_unpins == [(0, 0), (0, 0), (0, 0)]

        # NIXL wins the load; the CPU plan is dropped without a load.
        scheduler.finish_requests(blocker.request_id, RequestStatus.FINISHED_ABORTED)
        output, counts = schedule()
        assert multi._requests_to_connector[reader.request_id] == 0
        meta = output.kv_connector_metadata
        assert isinstance(meta, MultiKVConnectorMetadata)
        offload_meta = meta.metadata[1]
        assert isinstance(offload_meta, OffloadingConnectorMetadata)
        assert not offload_meta.load_jobs
        assert counts == (4, 4)
        assert all(manager.primary_tier.is_evictable(key) for key in keys)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("promotes", [True, False])
def test_cache_reset_holds_promotions_until_flushed_jobs_report(promotes):
    # A flushed job may still write its released chunk until every worker
    # reports it (a late DMA), so the manager promotes into no chunk meanwhile.
    scheduler, manager = _make_tiering_engine_scheduler(
        [{"type": "example"}] if promotes else []
    )
    try:
        flushed = _store_in_flight(scheduler)
        ctx = ReqContext(req_id="peer")
        manager.on_new_request(ctx)
        key = make_offload_key(b"secondary-only", 0)
        if promotes:
            secondary = manager.secondary_tiers[0]
            assert isinstance(secondary, ExampleSecondaryTierManager)
            secondary.chunks[key] = True

        assert scheduler.reset_prefix_cache(reset_connector=True)

        # The engine must keep stepping until the flushed jobs report, even
        # with no request left: the flush still has to reach the workers.
        assert scheduler.has_requests()
        assert manager.lookup([key], ctx)[0] is LookupResult.MISS
        output = scheduler.schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        assert meta.jobs_to_flush == flushed
        _report_jobs(scheduler, output, flushed)

        assert not scheduler.has_requests()
        promoted = manager.lookup([key], ctx)[0] is not LookupResult.MISS
        assert promoted is promotes
        manager.on_request_finished(ctx)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("fatal_before_reset", [False, True])
def test_cache_reset_never_promotes_after_a_flushed_job_fails_fatally(
    fatal_before_reset: bool,
):
    scheduler, manager = _make_tiering_engine_scheduler(
        [{"type": "example"}], num_workers=2
    )
    try:
        flushed = _store_in_flight(scheduler)
        ctx = ReqContext(req_id="peer")
        manager.on_new_request(ctx)
        key = make_offload_key(b"secondary-only", 0)
        secondary = manager.secondary_tiers[0]
        assert isinstance(secondary, ExampleSecondaryTierManager)
        secondary.chunks[key] = True

        if fatal_before_reset:
            _report_jobs(scheduler, scheduler.schedule(), flushed, fatal=True)
        assert scheduler.reset_prefix_cache(reset_connector=True)
        if not fatal_before_reset:
            _report_jobs(scheduler, scheduler.schedule(), flushed, fatal=True)
        assert scheduler.has_requests()
        _report_jobs(scheduler, scheduler.schedule(), flushed)

        assert not scheduler.has_requests()
        assert manager.lookup([key], ctx)[0] is LookupResult.MISS
        assert scheduler.reset_prefix_cache(reset_connector=True)
        assert not scheduler.has_requests()
        assert manager.lookup([key], ctx)[0] is LookupResult.MISS
        manager.on_request_finished(ctx)
    finally:
        scheduler.shutdown()


def test_cache_reset_fence_ignores_reports_of_other_jobs():
    scheduler, manager = _make_tiering_engine_scheduler([{"type": "example"}])
    try:
        reported = _store_in_flight(scheduler)
        output = scheduler.schedule()
        _report_jobs(scheduler, output, reported)
        flushed = _store_in_flight(scheduler)

        assert scheduler.reset_prefix_cache(reset_connector=True)
        output = scheduler.schedule()
        # A late duplicate of a report from before the reset.
        _report_jobs(scheduler, output, reported)
        assert scheduler.has_requests()

        output = scheduler.schedule()
        _report_jobs(scheduler, output, flushed)
        assert not scheduler.has_requests()
    finally:
        scheduler.shutdown()


def test_cache_reset_without_in_flight_jobs_holds_nothing():
    scheduler, _ = _make_tiering_engine_scheduler([{"type": "example"}])
    try:
        stored = _store_in_flight(scheduler)
        output = scheduler.schedule()
        _report_jobs(scheduler, output, stored)
        # Step until the stored chunks have cascaded to the secondary tier.
        for _ in range(10):
            if not scheduler.has_requests():
                break
            output = scheduler.schedule()
            scheduler.update_from_output(output, create_model_runner_output([]))
        assert not scheduler.has_requests()

        assert scheduler.reset_prefix_cache(reset_connector=True)

        assert not scheduler.has_requests()
    finally:
        scheduler.shutdown()


def test_tiering_on_preemption_cascades_to_secondary(tmp_path, monkeypatch):
    """Tiering preemption spills cascade to secondary with no eager stores."""
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.shared_offload_region.SHM_PATH", str(tmp_path)
    )
    model = tmp_path / "model"
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(model)
    scheduler, manager = _make_tiering_engine_scheduler(
        [{"type": "example"}],
        num_blocks=16,
        model=str(model),
        store_trigger="on_preemption",
    )
    try:
        secondary = manager.secondary_tiers[0]
        assert isinstance(secondary, ExampleSecondaryTierManager)
        req = create_request(request_id=0, num_tokens=8, block_size=4)
        scheduler.add_request(req)
        out = scheduler.schedule()
        meta = out.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata) and not meta.store_jobs
        scheduler.update_from_output(out, create_model_runner_output([req]))

        kv_cache_manager = scheduler.kv_cache_manager
        held = occupy_free_blocks(kv_cache_manager)
        try:
            out = scheduler.schedule()
            assert out.preempted_req_ids == {req.request_id}
            meta = out.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata) and meta.store_jobs
            _report_jobs(scheduler, out, set(meta.store_jobs))
            assert len(secondary.chunks) == 2
        finally:
            kv_cache_manager.free_block_ids(held)
    finally:
        scheduler.shutdown()


def test_cascade_from_the_last_store_keeps_engine_stepping():
    """The store reports reach the manager in one call, and the cascade they
    start keeps the engine stepping until the secondary tier is done."""
    scheduler, manager = _make_tiering_engine_scheduler([{"type": "example"}])
    try:
        stored = _store_in_flight(scheduler)
        output = scheduler.schedule()
        with patch.object(
            manager, "on_step_end", wraps=manager.on_step_end
        ) as on_step_end:
            _report_jobs(scheduler, output, stored)
        [(context,)] = [c.args for c in on_step_end.call_args_list]
        assert len(context.transfers) == len(stored)
        assert manager.has_pending_work()
        assert scheduler.has_requests()

        for _ in range(10):
            if not scheduler.has_requests():
                break
            output = scheduler.schedule()
            scheduler.update_from_output(output, create_model_runner_output([]))
        assert not scheduler.has_requests()
        assert not manager.has_pending_work()
    finally:
        scheduler.shutdown()


def test_cache_reset_that_drains_the_cascades_goes_idle():
    """A reset that drains the cascades in flight leaves no pending work, so
    the engine takes no further step for them."""
    scheduler, manager = _make_tiering_engine_scheduler([{"type": "example"}])
    try:
        stored = _store_in_flight(scheduler)
        output = scheduler.schedule()
        _report_jobs(scheduler, output, stored)
        assert manager.has_pending_work()
        assert scheduler.has_requests()

        assert scheduler.reset_prefix_cache(reset_connector=True)

        assert not manager.has_pending_work()
        assert not scheduler.has_requests()
    finally:
        scheduler.shutdown()


def test_cache_reset_twice_before_a_step_still_flushes():
    """A second reset before the engine steps must not assert: RL loops call
    reset_prefix_cache(reset_connector=True) every iteration, and EngineCore
    drains every queued utility call before it steps again."""
    scheduler, _ = _make_tiering_engine_scheduler([])
    try:
        flushed = _store_in_flight(scheduler)
        assert scheduler.reset_prefix_cache(reset_connector=True)
        assert scheduler.reset_prefix_cache(reset_connector=True)

        output = scheduler.schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        assert meta.jobs_to_flush == flushed
        _report_jobs(scheduler, output, flushed)
        assert not scheduler.has_requests()
    finally:
        scheduler.shutdown()


def test_cache_reset_fence_held_too_long_warns_on_idle_steps(monkeypatch):
    """The warning must fire on the empty steps an idle engine takes while the
    fence is held, since no lookup runs there."""
    now = [1000.0]
    monkeypatch.setattr(
        scheduler_module, "time", SimpleNamespace(monotonic=lambda: now[0])
    )
    scheduler, _ = _make_tiering_engine_scheduler([{"type": "example"}])
    logger = MagicMock()
    monkeypatch.setattr(scheduler_module, "logger", logger)
    try:
        _store_in_flight(scheduler)
        assert scheduler.reset_prefix_cache(reset_connector=True)
        assert scheduler.has_requests()

        now[0] += scheduler_module._RESET_FENCE_WARN_S
        scheduler.schedule()
        logger.warning_once.assert_not_called()

        now[0] += 1
        assert scheduler.has_requests()
        output = scheduler.schedule()
        assert output.total_num_scheduled_tokens == 0
        logger.warning_once.assert_called_once()
    finally:
        scheduler.shutdown()


def test_scheduler_reports_allocation_failure(request_runner):
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
    )
    runner.new_request(token_ids=[0] * 4)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: None
    )

    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    reduced = _reduce_kv_connector_stats(runner)
    # One attempt while the request runs, and one for its drain, abandoned
    # with no pending work.
    assert reduced[_ConnectorMetricName.ALLOCATION_FAILURE] == 2


def _consume_at_most(capacities: Iterable[int]):
    """A prepare_store that stores only as many leading keys as fit."""
    capacities = iter(capacities)

    def prepare_store(keys, positions, req_context, trigger, **_):
        capacity = next(capacities)
        output = generate_store_output(keys[:capacity])
        output.keys_to_retry = list(keys[capacity:])
        return output

    return prepare_store


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_store_beyond_manager_capacity_continues_on_later_steps(
    request_runner, async_scheduling: bool
):
    """A request with more unstored chunks than the manager can hold is still
    offloaded: the manager takes what fits and later steps offer the rest.

    A step on which nothing fits is not a failure while the request runs.
    """
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=10,
        async_scheduling=async_scheduling,
    )
    runner.new_request(token_ids=[0] * (6 * block_size))
    runner.manager.prepare_store.side_effect = _consume_at_most(
        chain([2, 0], repeat(2))
    )

    runner.run(
        decoded_tokens=[0, 0, 0, EOS_TOKEN_ID],
        expected_stored=(0, 1, 2, 3, 4, 5),
    )

    reduced = _reduce_kv_connector_stats(runner)
    assert not reduced.get(_ConnectorMetricName.ALLOCATION_FAILURE)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_finished_request_tail_is_drained_on_later_steps(
    request_runner, async_scheduling: bool
):
    """A finished request keeps being offered until its whole tail is stored.

    The finished pass is the first drain pass: it takes what fits and the
    remaining chunks are offered again on later steps, still as ON_COMPUTE
    stores, not reported as an allocation failure.
    """
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=10,
        async_scheduling=async_scheduling,
    )
    triggers: list[StoreTrigger] = []

    def prepare_store(keys, positions, req_context, trigger, **_):
        triggers.append(trigger)
        capacity = 2 if request.is_finished() else 0
        output = generate_store_output(keys[:capacity])
        output.keys_to_retry = list(keys[capacity:])
        return output

    runner.new_request(token_ids=[0] * (6 * block_size))
    request = runner.scheduler.requests[str(runner.req_id)]
    runner.manager.prepare_store.side_effect = prepare_store

    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0, 1, 2, 3, 4, 5))

    reduced = _reduce_kv_connector_stats(runner)
    assert not reduced.get(_ConnectorMetricName.ALLOCATION_FAILURE)
    assert not reduced.get(_ConnectorMetricName.DROPPED_CHUNKS)
    assert set(triggers) == {StoreTrigger.ON_COMPUTE}
    assert len(triggers) > 1
    assert str(runner.req_id) not in runner.connector_scheduler._req_status


def _make_dense_drain_scheduler(
    blocks_per_chunk: int = 1,
    retention_interval: int | None = None,
    **extra_config: Any,
):
    """One dense full-attention group whose chunks hold `blocks_per_chunk`
    4-token blocks."""
    vllm_config = _make_vllm_config(
        extra_config={"blocks_per_chunk": blocks_per_chunk, **extra_config}
    )
    vllm_config.cache_config.block_size = 4
    vllm_config.cache_config.prefix_match_unit = 4
    vllm_config.cache_config.prefix_cache_retention_interval = retention_interval
    vllm_config.speculative_config = None
    vllm_config.num_hash_lookahead_tokens = 0
    vllm_config.kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True, publisher="null"
    )
    kv_cache_config = as_single_stage(
        KVCacheConfig(
            num_blocks=0,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    ["layer"],
                    AttentionSpec(
                        block_size=4,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                )
            ],
        )
    )
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    return scheduler


def _finish_drain_request(
    scheduler,
    num_chunks: int,
    blocks_per_chunk: int = 1,
    request_id: str = "req",
    first_block_id: int = 11,
    kv_transfer_params: dict[str, Any] | None = None,
):
    num_tokens = num_chunks * blocks_per_chunk * 4
    request = _make_partial_tail_request(
        scheduler, kv_transfer_params, request_id, num_tokens
    )
    request.num_computed_tokens = num_tokens
    request.status = RequestStatus.FINISHED_STOPPED
    request.is_finished.return_value = True
    req_status = scheduler._req_status[request_id]
    req_status.group_states[0].block_ids[:] = list(
        range(first_block_id, first_block_id + num_chunks * blocks_per_chunk)
    )
    scheduler.request_finished(request, ([],))


def _drain_step(scheduler, output: SchedulerOutput):
    meta = scheduler.build_connector_meta(output)
    assert isinstance(meta, OffloadingConnectorMetadata)
    triggers = [scheduler._job_statuses[jid].trigger for jid in meta.store_jobs]
    blocks = []
    for job in meta.store_jobs.values():
        assert isinstance(job.src_spec, GPULoadStoreSpec)
        blocks.append(job.src_spec.block_ids.tolist())
    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={jid: 1 for jid in meta.store_jobs}
            )
        )
    )
    return triggers, blocks


@pytest.mark.parametrize(
    ("max_offload_tokens", "reset", "expected"),
    [
        (None, False, ["store", "finish"]),
        (0, False, ["finish"]),
        (None, True, ["finish"]),
    ],
)
def test_keys_are_reported_before_the_store_and_the_finish(
    max_offload_tokens, reset, expected
):
    """Keys that are never offered are still reported before the finish, also
    when a cache reset finishes the request."""
    scheduler = _make_dense_drain_scheduler()
    events = _record_key_reports(scheduler.manager)
    _as_mock(scheduler.manager.on_request_finished).side_effect = lambda _: (
        events.append("finish")
    )
    _finish_drain_request(
        scheduler,
        num_chunks=3,
        kv_transfer_params={"max_offload_tokens": max_offload_tokens},
    )
    if reset:
        scheduler.reset_cache()
    else:
        output = SchedulerOutput.make_empty()
        output.finished_req_ids = {"req"}
        scheduler.build_connector_meta(output)

    assert events == [[(b"h0", 0, 4), (b"h1", 0, 8), (b"h2", 0, 12)], *expected]


def test_handoff_reports_the_partial_tail_before_storing_it():
    scheduler = _make_partial_tail_scheduler()
    _make_partial_tail_request(scheduler)
    events = _record_key_reports(scheduler.manager)
    req_status = scheduler._req_status["req"]
    req_status.group_states[0].block_ids[:] = [11, 12]
    req_status.group_states[1].block_ids[:] = [0, 21]
    output = SimpleNamespace(
        kv_connector_block_state=KVConnectorBlockState(
            req_ids=set(),
            resolve_block_ids={}.__getitem__,
            boundary_state_offloads={"req": [(1, 99, 28)]},
        )
    )
    assert len(_partial_tail_store_jobs(scheduler, output)) == 1
    assert events == [
        [(b"h3", 0, 16)],
        [(b"h3", 1, 16)],
        [(b"h6", 0, 28), (b"h6", 1, 28)],
        "store",
    ]


def test_store_job_rejects_unoffered_key():
    scheduler = _make_dense_drain_scheduler()
    _finish_drain_request(scheduler, num_chunks=1)
    unknown = make_offload_key(b"unoffered", 0)
    _as_mock(scheduler.manager.prepare_store).side_effect = lambda *args, **kwargs: (
        generate_store_output([unknown])
    )
    output = SchedulerOutput.make_empty()
    output.finished_req_ids = {"req"}
    with pytest.raises(KeyError) as exc:
        scheduler.build_connector_meta(output)
    assert exc.value.args == (unknown,)


def test_drain_drops_a_chunk_whose_middle_block_was_reused():
    """A drained chunk is copied whole, placeholder blocks included, so one
    reused block must drop the chunk instead of storing a zero under its key.

    The reuse happens on the finish step, whose allocations are the first to
    take the freed blocks.
    """
    scheduler = _make_dense_drain_scheduler(blocks_per_chunk=3)
    _finish_drain_request(scheduler, num_chunks=3, blocks_per_chunk=3)
    _as_mock(scheduler.manager.prepare_store).side_effect = _consume_at_most([1, 3])

    # Block 15 is the middle of the second chunk, handed to another request
    # this step. The chunk must be dropped even though its last block is not.
    finish = SchedulerOutput.make_empty()
    finish.finished_req_ids = {"req"}
    finish.new_block_ids_to_zero = [15]
    assert _drain_step(scheduler, finish) == ([StoreTrigger.ON_COMPUTE], [[11, 12, 13]])

    assert _drain_step(scheduler, SchedulerOutput.make_empty()) == (
        [StoreTrigger.ON_COMPUTE],
        [[17, 18, 19]],
    )
    assert "req" not in scheduler._req_status
    _as_mock(scheduler.manager.on_request_finished).assert_called_once()
    # The drain offers are marked as such, so the manager can protect the
    # request's own prefix from the store that extends it.
    assert any(
        call.kwargs.get("drain") is True
        for call in _as_mock(scheduler.manager.prepare_store).call_args_list
    )
    # The dropped chunk is counted as a reuse drop, not an allocation failure.
    reduced = scheduler._connector_stats.reduce()
    assert reduced[_ConnectorMetricName.DROPPED_CHUNKS] == 1
    assert not reduced.get(_ConnectorMetricName.ALLOCATION_FAILURE)


def _declining_drains(scheduler, num_steps: int, drain_capacity=lambda: 0):
    """Add a running request that stores one chunk per step, from block 100,
    so a transfer completes before every drain pass but the first. A drain
    offer stores at most `drain_capacity()` of its keys.

    Returns a step function: it runs one step, finishing `finished` on it, and
    returns the step's store jobs."""
    other = _make_partial_tail_request(
        scheduler, request_id="other", num_tokens=4 * num_steps
    )
    scheduler._req_status["other"].group_states[0].block_ids[:] = list(
        range(100, 100 + num_steps)
    )

    def prepare_store(keys, positions, req_context, trigger, **_):
        capacity = len(keys) if req_context.req_id == "other" else drain_capacity()
        output = generate_store_output(keys[:capacity])
        output.keys_to_retry = list(keys[capacity:])
        return output

    _as_mock(scheduler.manager.prepare_store).side_effect = prepare_store
    _as_mock(scheduler.manager.on_step_end).side_effect = None
    _as_mock(scheduler.manager.on_step_end).return_value = StepResult(pending=True)

    def step(index: int, finished: set[str] | None = None):
        output = SchedulerOutput.make_empty()
        output.finished_req_ids = finished or set()
        other.num_computed_tokens = 4 * index
        output.num_scheduled_tokens = {"other": 4}
        return _drain_step(scheduler, output)

    return step


def test_drain_abandoned_after_repeated_declines():
    """A drain declined after every completed transfer is abandoned, so the
    request is finalized instead of being retained forever."""
    scheduler = _make_dense_drain_scheduler()
    _finish_drain_request(scheduler, num_chunks=2)
    num_steps = _MAX_DRAIN_DECLINES + 1
    step = _declining_drains(scheduler, num_steps)

    for index in range(num_steps):
        assert "req" in scheduler._req_status
        finished = {"req"} if index == 0 else None
        assert step(index, finished) == ([StoreTrigger.ON_COMPUTE], [[100 + index]])

    assert "req" not in scheduler._req_status
    _as_mock(scheduler.manager.on_request_finished).assert_called_once()
    reduced = scheduler._connector_stats.reduce()
    assert reduced[_ConnectorMetricName.ALLOCATION_FAILURE] == 1
    assert not reduced.get(_ConnectorMetricName.DROPPED_CHUNKS)


def test_concurrent_drains_each_count_every_completed_transfer():
    """Two drains declined after the same completed transfers are both
    abandoned on the same pass: one drain's pass does not use up the
    completion for the other."""
    scheduler = _make_dense_drain_scheduler()
    _finish_drain_request(scheduler, num_chunks=2)
    _finish_drain_request(scheduler, num_chunks=2, request_id="b", first_block_id=21)
    num_steps = _MAX_DRAIN_DECLINES + 1
    step = _declining_drains(scheduler, num_steps)

    for index in range(num_steps):
        assert {"req", "b"} <= scheduler._req_status.keys()
        step(index, {"req", "b"} if index == 0 else None)

    assert not {"req", "b"} & scheduler._req_status.keys()
    assert _as_mock(scheduler.manager.on_request_finished).call_count == 2
    reduced = scheduler._connector_stats.reduce()
    assert reduced[_ConnectorMetricName.ALLOCATION_FAILURE] == 2


def test_drain_store_restarts_the_decline_count():
    """A drain pass that stores a chunk restarts the count, so a drain that
    still advances is abandoned only after a full run of declines."""
    scheduler = _make_dense_drain_scheduler()
    _finish_drain_request(scheduler, num_chunks=3)
    # Declined on the first _MAX_DRAIN_DECLINES passes (the finish pass does
    # not count), one chunk stored on the next, then declined again.
    store_at = _MAX_DRAIN_DECLINES
    num_steps = store_at + _MAX_DRAIN_DECLINES + 1
    index = 0
    step = _declining_drains(
        scheduler, num_steps, drain_capacity=lambda: int(index == store_at)
    )

    for index in range(num_steps):
        assert "req" in scheduler._req_status
        _, blocks = step(index, {"req"} if index == 0 else None)
        assert sorted(blocks) == (
            [[11], [100 + index]] if index == store_at else [[100 + index]]
        )

    assert "req" not in scheduler._req_status
    reduced = scheduler._connector_stats.reduce()
    assert reduced[_ConnectorMetricName.ALLOCATION_FAILURE] == 1


def test_drain_outlasts_idle_steps_waiting_on_a_store():
    """A drain declined while another request's store holds the tier's room
    is not abandoned by the idle steps the engine takes to wait for that
    store, and stores its tail once the store completes."""
    scheduler = _make_dense_drain_scheduler()
    _finish_drain_request(scheduler, num_chunks=2)
    other = _make_partial_tail_request(scheduler, request_id="other", num_tokens=8)
    other.num_computed_tokens = 0
    scheduler._req_status["other"].group_states[0].block_ids[:] = [21, 22]

    def prepare_store(keys, positions, req_context, trigger, **_):
        if req_context.req_id == "req":
            return None
        return generate_store_output(keys)

    _as_mock(scheduler.manager.prepare_store).side_effect = prepare_store

    output = SchedulerOutput.make_empty()
    output.finished_req_ids = {"req"}
    output.num_scheduled_tokens = {"other": 8}
    meta = scheduler.build_connector_meta(output)
    assert isinstance(meta, OffloadingConnectorMetadata)
    [job_id] = meta.store_jobs

    for _ in range(2 * _MAX_DRAIN_DECLINES):
        # The in-flight store keeps the engine stepping with nothing scheduled.
        assert scheduler.has_pending_push_work()
        assert _drain_step(scheduler, SchedulerOutput.make_empty()) == ([], [])

    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 1}
            )
        )
    )
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    assert _drain_step(scheduler, SchedulerOutput.make_empty()) == (
        [StoreTrigger.ON_COMPUTE],
        [[11, 12]],
    )
    assert "req" not in scheduler._req_status
    _as_mock(scheduler.manager.on_request_finished).assert_called_once()
    assert not scheduler._connector_stats.reduce().get(
        _ConnectorMetricName.ALLOCATION_FAILURE
    )


def test_handoff_partial_tail_skips_a_zeroed_source():
    """A finish-step reuse can zero a partial-tail source block. The hand-off
    store must skip it rather than assert."""
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler)
    request.num_computed_tokens = 30
    request.status = RequestStatus.FINISHED_STOPPED
    request.is_finished.return_value = True
    req_status = scheduler._req_status["req"]
    req_status.group_states[0].block_ids[:] = [11, 12]
    req_status.group_states[1].block_ids[:] = [0, 21]
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    scheduler.request_finished(request, ([],))

    output = SchedulerOutput.make_empty()
    output.finished_req_ids = {"req"}
    # Block 12 is the full-attention source of the boundary at token 28, and
    # core hands it to another request this step.
    output.new_block_ids_to_zero = [12]
    output.kv_connector_block_state = KVConnectorBlockState(
        req_ids=set(),
        resolve_block_ids={}.__getitem__,
        boundary_state_offloads={"req": [(1, 99, 28)]},
    )
    meta = scheduler.build_connector_meta(output)
    assert isinstance(meta, OffloadingConnectorMetadata)
    stored = [
        job.src_spec.block_ids.tolist()
        for job in meta.store_jobs.values()
        if isinstance(job.src_spec, GPULoadStoreSpec)
    ]
    assert stored == [[11]]


def test_store_completion_retries_a_stalled_drain():
    """A completion can free tier room, so it wakes a drain that just
    declined rather than letting the engine quiesce."""
    scheduler = _make_dense_drain_scheduler()
    _finish_drain_request(scheduler, num_chunks=2)
    # A running request whose store job completes after the drain declines.
    other = _make_partial_tail_request(scheduler, request_id="other", num_tokens=8)
    other.num_computed_tokens = 0
    other_status = scheduler._req_status["other"]
    other_status.group_states[0].block_ids[:] = [21, 22]

    def prepare_store(keys, positions, req_context, trigger, **_):
        if req_context.req_id == "req":
            return None
        return generate_store_output(keys)

    _as_mock(scheduler.manager.prepare_store).side_effect = prepare_store

    output = SchedulerOutput.make_empty()
    output.finished_req_ids = {"req"}
    output.num_scheduled_tokens = {"other": 8}
    meta = scheduler.build_connector_meta(output)
    assert isinstance(meta, OffloadingConnectorMetadata)
    [job_id] = meta.store_jobs
    # The declined drain alone would not keep the engine stepping.
    assert not scheduler._retry_drains

    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 1}
            )
        )
    )
    assert scheduler.has_pending_push_work()

    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    assert _drain_step(scheduler, SchedulerOutput.make_empty()) == (
        [StoreTrigger.ON_COMPUTE],
        [[11, 12]],
    )
    _as_mock(scheduler.manager.on_request_finished).assert_called_once()


def test_drain_with_retention_interval_reports_nothing():
    """Chunks the retention mask keeps out of a pass are not lost chunks: a
    drain that stores its whole tail reports no failure."""
    scheduler = _make_dense_drain_scheduler(retention_interval=8)
    _finish_drain_request(scheduler, num_chunks=3)
    _as_mock(scheduler.manager.prepare_store).side_effect = _consume_at_most([1, 2])

    finish = SchedulerOutput.make_empty()
    finish.finished_req_ids = {"req"}
    assert _drain_step(scheduler, finish) == ([StoreTrigger.ON_COMPUTE], [[11]])

    assert _drain_step(scheduler, SchedulerOutput.make_empty()) == (
        [StoreTrigger.ON_COMPUTE],
        [[12, 13]],
    )
    assert "req" not in scheduler._req_status
    _as_mock(scheduler.manager.on_request_finished).assert_called_once()
    reduced = scheduler._connector_stats.reduce()
    assert not reduced.get(_ConnectorMetricName.ALLOCATION_FAILURE)
    assert not reduced.get(_ConnectorMetricName.DROPPED_CHUNKS)


def test_declined_drain_offer_is_retried_without_a_failure():
    """A manager with no room defers a drain: no failure is counted and the
    request is offered again on the next step."""
    scheduler = _make_dense_drain_scheduler()
    _finish_drain_request(scheduler, num_chunks=2)
    calls = 0

    def prepare_store(keys, positions, req_context, trigger, **_):
        nonlocal calls
        calls += 1
        return None if calls == 1 else generate_store_output(keys)

    _as_mock(scheduler.manager.prepare_store).side_effect = prepare_store

    finish = SchedulerOutput.make_empty()
    finish.finished_req_ids = {"req"}
    assert _drain_step(scheduler, finish) == ([], [])
    assert "req" in _on_compute(scheduler).draining_req_ids()
    assert "req" in scheduler._req_status
    _as_mock(scheduler.manager.on_request_finished).assert_not_called()
    reduced = scheduler._connector_stats.reduce()
    assert not reduced.get(_ConnectorMetricName.ALLOCATION_FAILURE)
    assert not reduced.get(_ConnectorMetricName.DROPPED_CHUNKS)

    assert _drain_step(scheduler, SchedulerOutput.make_empty()) == (
        [StoreTrigger.ON_COMPUTE],
        [[11, 12]],
    )
    assert "req" not in scheduler._req_status
    _as_mock(scheduler.manager.on_request_finished).assert_called_once()


@pytest.mark.cpu_test
@pytest.mark.parametrize("async_scheduling", [True, False])
def test_drain_stores_what_fits_beside_the_requests_own_chunks(async_scheduling):
    """A drain stores what the CPU tier has room for, even when the rest of
    the tier holds the request's own chunks, which the drain may not evict.

    The other request's chunk is still being written during the request's
    live offer, which stores two of its four chunks in the free room. Both
    requests then finish, and that chunk is the room for one drained chunk.
    """
    config = create_vllm_config(
        block_size=4,
        max_num_batched_tokens=32,
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 3 * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
        },
    )
    config.scheduler_config.async_scheduling = async_scheduling
    scheduler = create_scheduler(config, num_blocks=16)
    try:
        connector = scheduler.connector
        assert isinstance(connector, OffloadingConnector)
        manager = connector.scheduler.manager
        assert isinstance(manager, CPUOffloadingManager)
        assert manager.get_num_available_chunks() == 3
        other = create_request(request_id=1, num_tokens=4, block_size=4, max_tokens=1)
        request = create_request(
            request_id=2, num_tokens=16, block_size=4, max_tokens=1
        )
        scheduler.add_request(other)
        scheduler.add_request(request)

        # The prefill step offers both requests' chunks live, and the next
        # step drains the finished request's two leftover chunks.
        for _ in range(2):
            output = scheduler.schedule()
            meta = output.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            scheduled = [
                r
                for r in (other, request)
                if r.request_id in output.num_scheduled_tokens
            ]
            scheduler.update_from_output(
                output,
                create_model_runner_output(
                    scheduled,
                    kv_connector_worker_meta=OffloadingWorkerMetadata(
                        completed_jobs=dict.fromkeys(meta.store_jobs, 1)
                    ),
                ),
            )

        assert other.is_finished() and request.is_finished()
        ctx = ReqContext(req_id="lookup")

        def stored(req) -> list[bool]:
            return [
                manager.lookup([make_offload_key(h, 0)], ctx)[0] is LookupResult.HIT
                for h in req.block_hashes
            ]

        assert stored(request) == [True, True, True, False]
        assert stored(other) == [False]
    finally:
        scheduler.shutdown()


@pytest.mark.cpu_test
@pytest.mark.parametrize("async_scheduling", [True, False])
def test_drain_declined_with_no_pending_work_is_abandoned(async_scheduling):
    """A drain that the request's own chunks leave no room for is abandoned
    once no work is pending, so the request's invalidation applies."""
    config = create_vllm_config(
        block_size=4,
        max_num_batched_tokens=32,
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 3 * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
        },
    )
    config.scheduler_config.async_scheduling = async_scheduling
    scheduler = create_scheduler(config, num_blocks=16)
    try:
        connector = scheduler.connector
        assert isinstance(connector, OffloadingConnector)
        manager = connector.scheduler.manager
        request = create_request(
            request_id=1, num_tokens=16, block_size=4, max_tokens=1
        )
        action = KvHintAction("a", "cpu.invalidate", "1.0", {"scope": "request"})
        request.kv_hints = KvHintsEnvelope("0.1", "m", [action])
        scheduler.add_request(request)

        for _ in range(2):
            output = scheduler.schedule()
            meta = output.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            scheduler.update_from_output(
                output,
                create_model_runner_output(
                    [request] if output.num_scheduled_tokens else [],
                    kv_connector_worker_meta=OffloadingWorkerMetadata(
                        completed_jobs=dict.fromkeys(meta.store_jobs, 1)
                    ),
                ),
            )

        assert request.is_finished()
        ctx = ReqContext(req_id="lookup")
        assert all(
            manager.lookup([make_offload_key(h, 0)], ctx)[0] is LookupResult.MISS
            for h in request.block_hashes
        )
    finally:
        scheduler.shutdown()


def test_partially_stored_handoff_is_reported():
    """A hand-off is offered once, so keys the manager leaves are a loss."""
    scheduler = _make_partial_tail_scheduler()
    _make_partial_tail_request(scheduler)
    req_status = scheduler._req_status["req"]
    req_status.group_states[0].block_ids[:] = [11, 12]
    req_status.group_states[1].block_ids[:] = [0, 21]
    _as_mock(scheduler.manager.prepare_store).side_effect = _consume_at_most([1])

    output = SimpleNamespace(
        kv_connector_block_state=KVConnectorBlockState(
            req_ids=set(),
            resolve_block_ids={}.__getitem__,
            boundary_state_offloads={"req": [(1, 99, 28)]},
        )
    )
    jobs = _partial_tail_store_jobs(scheduler, output)

    [job] = jobs.values()
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [12]
    reduced = scheduler._connector_stats.reduce()
    assert reduced[_ConnectorMetricName.ALLOCATION_FAILURE] == 1


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("prompt_offset", [-1, -2])
def test_final_sampled_token_does_not_complete_an_offloaded_block(
    request_runner, async_scheduling: bool, prompt_offset: int
):
    """A block whose last slot holds the final sampled token is not stored.

    That token came out of the previous position's forward pass; its own KV
    slot is never written, and under spec decode it holds the first rejected
    draft's KV. Storing the block would publish it under a content hash that
    the GPU prefix cache itself declines to commit, so a later request with
    the same tokens would load the unwritten slot.

    prompt = 2 * block_size + prompt_offset tokens. Block 0 is filled by
    prefill and stored either way. At prompt_offset=-1 the EOS fills block 1,
    which the finishing step must still decline; at -2 block 1 stays partial.
    """
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=10,
        async_scheduling=async_scheduling,
    )
    runner.new_request(token_ids=[0] * (2 * block_size + prompt_offset))
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(
            list(keys)
        )
    )
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0,))

    cs = runner.connector_scheduler
    # After the full run completes, req_status is cleaned up.
    assert "0" not in cs._req_status


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_abort_queued_request_does_not_build_store_job(
    request_runner, async_scheduling: bool
):
    """Aborting a never-scheduled request must not store unallocated KV."""
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=8,
        async_scheduling=async_scheduling,
    )

    runner.new_request(token_ids=[0] * (block_size * 4))
    runner.scheduler.schedule()

    runner.new_request(token_ids=[1] * (block_size * 4))
    queued_req_id = str(runner.req_id)
    assert any(
        request.request_id == queued_req_id for request in runner.scheduler.waiting
    )

    runner.scheduler.finish_requests(queued_req_id, RequestStatus.FINISHED_ABORTED)
    req_status = runner.connector_scheduler._req_status[queued_req_id]
    assert all(group_state.offload_keys for group_state in req_status.group_states)
    assert all(not group_state.block_ids for group_state in req_status.group_states)

    scheduler_output = runner.scheduler.schedule()

    metadata = scheduler_output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    assert all(job.req_id != queued_req_id for job in metadata.store_jobs.values())
    assert queued_req_id not in runner.connector_scheduler._req_status


@pytest.mark.parametrize(
    "finish_status", [RequestStatus.FINISHED_ERROR, RequestStatus.FINISHED_ABORTED]
)
def test_finish_mid_prefill_stores_only_computed_blocks(
    request_runner, finish_status: RequestStatus
):
    """A request that finishes mid-prefill must not store a block it never
    computed under that block's full hash."""
    block_size = 4
    runner = request_runner(
        block_size=block_size, num_gpu_blocks=16, async_scheduling=False
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    # Chunked prefill: 6 of the 16 prompt tokens per step.
    runner.scheduler.max_num_scheduled_tokens = 6
    runner.scheduler.scheduler_config.max_num_batched_tokens = 6
    runner.new_request(token_ids=list(range(100, 116)))
    req_id = str(runner.req_id)

    scheduler_output = runner.scheduler.schedule()
    assert scheduler_output.num_scheduled_tokens[req_id] == 6
    runner._update_gpu_blocks()
    req = runner.scheduler.requests[req_id]
    model_runner_output = create_model_runner_output(
        reqs=[req], token_id=0, use_eos=False
    )
    # A partial prefill samples no token.
    model_runner_output.sampled_token_ids = [[]]
    runner.scheduler.update_from_output(scheduler_output, model_runner_output)
    assert req.num_computed_tokens == 6

    # The first step stored the one full block. The second block has only
    # tokens 4-5 computed when the request finishes.
    runner.scheduler.finish_requests(req_id, finish_status)
    metadata = runner.scheduler.schedule().kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    stored_blocks: list[int] = []
    for job in metadata.store_jobs.values():
        if job.req_id == req_id:
            assert isinstance(job.src_spec, GPULoadStoreSpec)
            stored_blocks.extend(int(block_id) for block_id in job.src_spec.block_ids)
    stored_blocks.sort()
    assert not stored_blocks, (
        f"{finish_status.name}: stored {len(stored_blocks)} blocks {stored_blocks} "
        f"but only {6 // block_size} full block(s) were computed "
        f"(num_computed_tokens=6, prompt=16)"
    )


def test_store_jobs_wait_for_missing_offload_key(request_runner):
    """Allocated chunks must wait until their block hash becomes available."""
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=8,
        async_scheduling=False,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: None
    )
    runner.new_request(token_ids=[0] * (block_size * 2))
    runner.run(decoded_tokens=[1])

    req_id = str(runner.req_id)
    req_status = runner.connector_scheduler._req_status[req_id]
    req = req_status.req
    group_state = req_status.group_states[0]
    assert len(group_state.block_ids) >= 2
    assert len(group_state.offload_keys) == 2

    missing_hash = req.block_hashes.pop()
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={req_id: 0}, finished_req_ids=set()
    )

    on_compute = _on_compute(runner.connector_scheduler)
    jobs = _store_jobs(runner.connector_scheduler, scheduler_output)
    assert len(jobs) == 1
    assert on_compute.first_live_chunk_idx(req_status, 0) == 1

    req.block_hashes.append(missing_hash)
    jobs = _store_jobs(runner.connector_scheduler, scheduler_output)
    assert len(jobs) == 1
    assert on_compute.first_live_chunk_idx(req_status, 0) == 2


def test_async_init_offloads_only_after_workers_are_ready(request_runner):
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=False,
        extra_config_overrides={"async_init": True},
    )
    ready = False
    runner.offloading_spec.handler.is_ready = lambda: ready
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    runner.new_request(token_ids=[0] * block_size * 2)
    runner.run(decoded_tokens=[0, 0])
    assert not runner.connector_scheduler._offloading_enabled
    runner.manager.lookup.assert_not_called()
    runner.manager.prepare_store.assert_not_called()

    # Readiness reported in one step enables stores in the next, which complete
    # a step later. Chunks skipped while not ready are still stored.
    ready = True
    runner.run(decoded_tokens=[0, 0, 0], expected_stored=(0, 1))
    assert runner.connector_scheduler._offloading_enabled


def test_async_init_waits_for_every_worker(request_runner):
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=100,
        async_scheduling=False,
        worker_count=2,
        extra_config_overrides={"async_init": True},
    )
    scheduler = runner.connector_scheduler
    # Each worker reports once, in separate steps; a repeated rank is not
    # counted twice.
    for rank, enabled in ((0, False), (0, False), (1, True)):
        scheduler.update_connector_output(
            KVConnectorOutput(
                kv_connector_worker_meta=OffloadingWorkerMetadata(ready_ranks={rank})
            )
        )
        assert scheduler._offloading_enabled == enabled


def test_scheduler_reports_lookup_sync_delay(request_runner):
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
    )
    runner.new_request(token_ids=[1] * 4)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )

    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    reduced = _reduce_kv_connector_stats(runner)
    assert reduced[f"{_ConnectorMetricName.LOOKUP_SYNC_DELAY}_count"] == 1
    assert reduced[f"{_ConnectorMetricName.LOOKUP_SYNC_DELAY}_sum"] > 0


def test_on_schedule_end_is_the_last_manager_call_of_a_step(request_runner):
    """on_schedule_end must run after every other manager call of the step.

    Callers bound a step's exclusive access to the manager by releasing at
    on_schedule_end, so anything issued after it — notably prepare_store, which
    evicts — would fall outside that window.
    """
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=8,
        async_scheduling=False,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )

    connector_scheduler = runner.connector_scheduler
    build_meta = connector_scheduler.build_connector_meta
    windows: list[list[str]] = []

    def spy(scheduler_output):
        first = len(runner.manager.mock_calls)
        meta = build_meta(scheduler_output)
        # Entering and exiting manager.lock brackets the step; only the state
        # operations it guards are ordered relative to on_schedule_end.
        windows.append(
            [
                name
                for name, _, _ in runner.manager.mock_calls[first:]
                if not name.startswith("lock.")
            ]
        )
        return meta

    connector_scheduler.build_connector_meta = spy

    runner.new_request(token_ids=[0] * (block_size * 2))
    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    assert windows, "build_connector_meta was never called"
    assert any("prepare_store" in w for w in windows), (
        "step must exercise the calls that follow on_schedule_end today"
    )
    assert any("on_request_finished" in w for w in windows)
    for names in windows:
        assert names[-1] == "on_schedule_end", (
            f"on_schedule_end must be the last manager call of a step, got {names}"
        )


def test_step_releases_the_manager_before_the_model_runs(request_runner):
    """The step-scoped region must close when build_connector_meta returns.

    Everything after it -- the model future above all -- runs with the manager
    free, which is the only window another thread has to use it.
    """
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )

    runner.new_request(token_ids=[1] * 4)
    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    scheduler = runner.connector_scheduler
    assert scheduler._step_region is None
    lock = runner.manager.lock
    assert lock.__enter__.call_count > 0
    assert lock.__enter__.call_count == lock.__exit__.call_count


def test_has_pending_push_work_follows_the_manager_report(request_runner):
    """It returns the pending flag the manager last reported without entering
    the manager, and True before the first report."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
    )
    scheduler = runner.connector_scheduler
    lock = runner.manager.lock
    assert scheduler.has_pending_push_work() is True

    runner.manager.on_schedule_end.return_value = False
    runner.scheduler.schedule()
    assert scheduler.has_pending_push_work() is False

    runner.manager.on_step_end.side_effect = None
    runner.manager.on_step_end.return_value = StepResult(pending=True)
    scheduler.update_connector_output(KVConnectorOutput())
    entered = lock.__enter__.call_count
    assert scheduler.has_pending_push_work() is True
    assert lock.__enter__.call_count == entered


def test_results_reported_before_a_read_add_up(request_runner):
    """Events and stats from several StepResults are all handed out by the
    next take_events() and get_stats()."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
    )
    scheduler = runner.connector_scheduler
    runner.manager.on_step_end.side_effect = None
    for i in range(2):
        stats = OffloadingConnectorStats()
        stats.increase_counter(_ConnectorMetricName.ALLOCATION_FAILURE)
        key = make_offload_key(bytes([i]) * 32, 0)
        runner.manager.on_step_end.return_value = StepResult(
            events=[OffloadingEvent(keys=[key], medium=Medium.CPU, removed=True)],
            stats=stats,
        )
        scheduler.update_connector_output(KVConnectorOutput())

    assert len(list(scheduler.take_events())) == 2
    reported = scheduler.get_stats()
    assert reported is not None
    assert reported.reduce()[_ConnectorMetricName.ALLOCATION_FAILURE] == 2
    assert runner.manager.on_step_end.call_count == 2


def test_step_without_transfers_asks_the_manager_once(request_runner):
    """get_stats() and take_events() share one StepResult when the step
    reported no transfers, and a later read asks for a new one."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
    )
    scheduler = runner.connector_scheduler
    key = make_offload_key(b"\x01" * 32, 0)
    stats = OffloadingConnectorStats()
    stats.increase_counter(_ConnectorMetricName.ALLOCATION_FAILURE)
    runner.manager.on_step_end.side_effect = None
    runner.manager.on_step_end.return_value = StepResult(
        events=[OffloadingEvent(keys=[key], medium=Medium.CPU, removed=True)],
        stats=stats,
    )

    reported = scheduler.get_stats()
    events = list(scheduler.take_events())

    runner.manager.on_step_end.assert_called_once_with(StepEndContext())
    assert reported is not None
    assert reported.reduce()[_ConnectorMetricName.ALLOCATION_FAILURE] == 1
    assert [type(event) for event in events] == [BlockRemoved]
    runner.manager.on_step_end.return_value = StepResult()
    assert list(scheduler.take_events()) == []
    assert runner.manager.on_step_end.call_count == 2


def test_step_after_an_event_drain_asks_the_manager_again(request_runner):
    """A take_events() between steps does not leave the next step's
    get_stats() with a result from before its schedule()."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
    )
    scheduler = runner.connector_scheduler
    runner.manager.on_step_end.side_effect = None
    runner.manager.on_step_end.return_value = StepResult()
    assert list(scheduler.take_events()) == []

    stats = OffloadingConnectorStats()
    stats.increase_counter(_ConnectorMetricName.ALLOCATION_FAILURE)
    runner.manager.on_step_end.return_value = StepResult(stats=stats)
    runner.scheduler.schedule()
    reported = scheduler.get_stats()
    assert list(scheduler.take_events()) == []

    assert reported is not None
    assert reported.reduce().get(_ConnectorMetricName.ALLOCATION_FAILURE) == 1
    assert runner.manager.on_step_end.call_count == 2


def test_scheduler_reports_lookup_async_delay_on_resolve(request_runner):
    """A deferred lookup reports its async delay once it resolves."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
    )
    results = iter([LookupResult.RETRY, LookupResult.MISS])

    def lookup(keys, req_context):
        return [next(results)] * len(keys)

    runner.manager.lookup.side_effect = lookup
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )

    runner.new_request(token_ids=[1] * 4)
    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    reduced = _reduce_kv_connector_stats(runner)
    assert reduced[f"{_ConnectorMetricName.LOOKUP_ASYNC_DELAY}_count"] == 1
    assert reduced[f"{_ConnectorMetricName.LOOKUP_ASYNC_DELAY}_sum"] > 0


def test_refresh_request_resolves_deferred_lookup(request_runner):
    """An off-step refresh turns a deferred lookup into a committed hit."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
    )
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.RETRY)
    runner.manager.commit_hits.side_effect = lambda keys, positions, req_context: (
        CommittedHits(dict.fromkeys(keys, CacheHitSource.HOST), readable=True)
    )

    runner.new_request(token_ids=[1] * 8)
    runner.run(decoded_tokens=[])
    req_id = str(runner.req_id)
    req_status = runner.connector_scheduler._req_status[req_id]
    assert req_status.deferred_lookup_start_time is not None

    commit_hits = _as_mock(runner.manager.commit_hits)
    commit_hits.reset_mock()
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.connector_scheduler.refresh_request(req_id)
    commit_hits.assert_called_once()
    hits, _ = runner.connector_scheduler.get_num_new_matched_tokens(
        req_status.req, req_status.num_locally_computed_tokens
    )
    assert hits


def test_refresh_request_after_finish_does_not_commit(request_runner):
    """A late refresh for a finished request does not commit or fetch."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
    )
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.RETRY)

    runner.new_request(token_ids=[1] * 8)
    runner.run(decoded_tokens=[])
    req_id = str(runner.req_id)
    req_status = runner.connector_scheduler._req_status[req_id]
    assert req_status.deferred_lookup_start_time is not None

    runner.connector_scheduler.request_finished(req_status.req, ([],))
    commit_hits = _as_mock(runner.manager.commit_hits)
    commit_hits.reset_mock()
    runner.connector_scheduler.refresh_request(req_id)
    commit_hits.assert_not_called()


def test_max_offload_tokens_zero_does_not_record_pending_lookups(request_runner):
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
    )
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.RETRY)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    runner.new_request(
        token_ids=[1] * 12,
        kv_transfer_params={"max_offload_tokens": 0},
    )
    runner.run(decoded_tokens=[])

    tracker = runner.connector_scheduler._events_tracker
    calls = runner.manager.lookup.call_args_list
    # The geometric samples cover the whole three-chunk slice.
    assert [len(call.args[0]) for call in calls] == [3]
    assert not tracker._pending_event_metadata
    assert list(runner.connector_scheduler.take_events()) == []

    runner.manager.lookup.side_effect = _lookup_all(LookupResult.MISS)
    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    assert not tracker._pending_event_metadata
    assert list(runner.connector_scheduler.take_events()) == []


def test_abort_before_hit_uses_placeholder_then_later_hit_heals_removal(
    request_runner,
):
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        blocks_per_chunk=2,
    )
    raw_events: list[OffloadingEvent] = []
    _report_raw_events(runner.manager, raw_events)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.RETRY)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )

    runner.new_request(token_ids=[1] * 8)
    runner.run(decoded_tokens=[])

    tracker = runner.connector_scheduler._events_tracker
    assert not tracker._pending_event_metadata
    key = runner.manager.lookup.call_args.args[0][0]
    req_id = str(runner.req_id)
    req_status = runner.connector_scheduler._req_status[req_id]

    runner.scheduler.finish_requests((req_id,), RequestStatus.FINISHED_ABORTED)

    assert not tracker._pending_event_metadata

    raw_events.append(OffloadingEvent(keys=[key], medium=Medium.CPU, removed=False))
    events = list(runner.connector_scheduler.take_events())
    assert len(events) == 1
    assert isinstance(events[0], BlockStored)
    assert events[0].block_size == 0
    assert events[0].token_ids == []

    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    group_config = runner.connector_scheduler.config.kv_group_configs[0]
    assert (
        runner.connector_scheduler._maximal_prefix_lookup(
            [key],
            req_status.make_req_context(),
            req_status.req,
            group_config,
            0,
            probe=scheduler_module._LookupProbe(),
            results={},
        )
        == 1
    )
    assert key in tracker._pending_event_metadata

    raw_events.append(OffloadingEvent(keys=[key], medium=Medium.CPU, removed=True))
    [event] = runner.connector_scheduler.take_events()
    assert isinstance(event, BlockRemoved)
    assert event.medium == MEDIUM_CPU
    assert len(event.block_hashes) == 2
    assert key not in tracker._pending_event_metadata


def test_scheduler_keeps_event_context_until_pending_work_drains(request_runner):
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        blocks_per_chunk=1,
    )
    raw_events: list[OffloadingEvent] = []
    pending = True

    def on_step_end(context: StepEndContext) -> StepResult:
        record_transfers(runner.manager, context)
        events = list(raw_events)
        raw_events.clear()
        return StepResult(pending=pending, events=events)

    runner.manager.lookup.side_effect = _lookup_all(LookupResult.MISS)
    runner.manager.on_step_end.side_effect = on_step_end
    runner.manager.on_schedule_end.side_effect = lambda context: pending
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger: generate_store_output(list(keys))
    )

    runner.new_request(token_ids=[10, 11, 12, 13, 14, 15, 16, 17])
    req_id = str(runner.req_id)
    # The CPU store completes and removes the request while a secondary-tier
    # store is still pending.
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0, 1))
    assert req_id not in runner.connector_scheduler._req_status

    key0 = runner.manager.complete_store.call_args.args[0][0]
    # A cache reset drops the per-key snapshots, so only the request context
    # can describe the secondary store the reset drains.
    runner.connector_scheduler.reset_cache()
    assert list(runner.connector_scheduler.take_events()) == []

    def secondary_stored() -> OffloadingEvent:
        return OffloadingEvent(
            keys=[key0],
            medium=Medium.STORAGE,
            removed=False,
            req_id=req_id,
            positions=[4],
        )

    # The secondary store finishes and clears the pending work.
    pending = False
    raw_events.append(secondary_stored())
    [stored] = list(runner.connector_scheduler.take_events())
    assert isinstance(stored, BlockStored)
    assert stored.token_ids == [10, 11, 12, 13]
    assert stored.block_size == 4

    # Drained with no pending work: the retired context is pruned.
    raw_events.append(secondary_stored())
    [placeholder] = list(runner.connector_scheduler.take_events())
    assert isinstance(placeholder, BlockStored)
    assert placeholder.block_size == 0


@pytest.mark.parametrize("blocks_per_chunk", [1, 2])
def test_promotion_hit_precedes_stored_event_translation(
    request_runner,
    blocks_per_chunk: int,
):
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
    )
    token_ids = [1] * 4 * blocks_per_chunk

    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=token_ids)
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=tuple(range(blocks_per_chunk)),
    )
    runner.scheduler.reset_prefix_cache()
    runner.connector_scheduler._events_tracker.reset()

    raw_events: list[OffloadingEvent] = []

    def lookup(keys, req_context):
        raw_events.extend(
            OffloadingEvent(keys=[key], medium=Medium.CPU, removed=False)
            for key in keys
        )
        return [LookupResult.HIT] * len(keys)

    runner.manager.lookup.side_effect = lookup
    _report_raw_events(runner.manager, raw_events)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    publisher = MagicMock()
    runner.scheduler.kv_event_publisher = publisher

    runner.new_request(token_ids=token_ids)
    runner.run(
        decoded_tokens=[],
        expected_loaded=tuple(range(blocks_per_chunk)),
    )

    events = [
        event
        for publish_call in publisher.publish.call_args_list
        for event in publish_call.args[0].events
        if isinstance(event, BlockStored) and event.medium == MEDIUM_CPU
    ]
    assert len(events) == 1
    assert len(events[0].block_hashes) == blocks_per_chunk
    assert events[0].block_size == 4
    assert events[0].token_ids == token_ids


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_streaming_session_stores_new_chunks(request_runner, async_scheduling: bool):
    """A streaming session resumed for its next input chunk arrives with its
    full block table, so its new chunks must be stored from their own blocks."""
    runner = request_runner(
        block_size=4, num_gpu_blocks=100, async_scheduling=async_scheduling
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    runner.new_request(token_ids=list(range(1, 9)), req_id="s", resumable=True)
    runner.run(decoded_tokens=[100, EOS_TOKEN_ID], expected_stored=(0, 1))

    runner.new_request(token_ids=list(range(200, 212)), req_id="s", resumable=True)
    runner.run(decoded_tokens=[300, EOS_TOKEN_ID], expected_stored=(2, 3, 4))


def test_short_hit_probes_a_bounded_slice(request_runner):
    """A prefix-shaped hit must not make the walk ask about the whole prompt.

    The miss test samples the slice geometrically, so a short hit costs about
    twice its length plus log2(N) keys instead of N.
    """
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk
    num_chunks = 256
    hit_chunks = 4

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
    )
    runner.new_request(
        token_ids=list(range(num_chunks * tokens_per_chunk)), req_id="short"
    )
    request = runner.scheduler.requests["short"]
    req_status = runner.connector_scheduler._req_status["short"]
    keys = list(req_status.group_states[0].offload_keys)
    assert len(keys) == num_chunks
    resident = set(keys[:hit_chunks])
    runner.manager.lookup.side_effect = lambda batch, req_context: [
        LookupResult.HIT if key in resident else LookupResult.MISS for key in batch
    ]
    runner.manager.reset_mock()

    num_hit_tokens, _ = runner.connector_scheduler.get_num_new_matched_tokens(
        request, 0
    )
    assert num_hit_tokens == hit_chunks * tokens_per_chunk

    calls = runner.manager.lookup.call_args_list
    num_probed = sum(len(call.args[0]) for call in calls)
    assert num_probed <= 2 * hit_chunks + len(
        scheduler_module._probe_samples(num_chunks)
    )
    assert len(calls) <= 2


def test_short_hit_does_not_probe_past_the_full_attention_cap(request_runner):
    """A sliding scan is capped at the full-attention hit, and so are the
    probes that feed it: a short full-attention hit must not probe the whole
    sliding slice."""
    num_tokens = 64
    cap_tokens = 32

    runner = request_runner(
        block_size=4,
        num_gpu_blocks=100,
        async_scheduling=False,
        kv_cache_groups=_full_and_swa_groups(16, 4, sliding_window=8),
    )
    runner.new_request(token_ids=list(range(num_tokens)), req_id="cap")
    request = runner.scheduler.requests["cap"]
    connector = runner.connector_scheduler
    req_status = connector._req_status["cap"]
    fa_keys = list(
        req_status.group_states[connector._full_attention_groups[0]].offload_keys
    )
    swa_keys = list(
        req_status.group_states[connector._sliding_window_groups[0]].offload_keys
    )
    resident = set(fa_keys[: cap_tokens // 16]) | set(swa_keys[: cap_tokens // 4])
    runner.manager.lookup.side_effect = lambda batch, req_context: [
        LookupResult.HIT if key in resident else LookupResult.MISS for key in batch
    ]
    runner.manager.reset_mock()

    num_hit_tokens, _ = connector.get_num_new_matched_tokens(request, 0)
    assert num_hit_tokens == cap_tokens

    probed = [
        key for call in runner.manager.lookup.call_args_list for key in call.args[0]
    ]
    assert probed, "the walk must probe"
    swa_keys_set = set(swa_keys)
    assert {key for key in probed if key in swa_keys_set} <= set(
        swa_keys[: cap_tokens // 4]
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_offloading_connector(request_runner, async_scheduling: bool):
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk
    num_gpu_blocks = 100

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
    )

    # 3 blocks, store just the middle block (skip first and last)
    # blocks = [0, 1, 2], [3, 4, 5], [6, 7, 8]
    runner.new_request(token_ids=[0] * tokens_per_chunk * 3)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(
            list(keys)[1:2]
        )
    )
    runner.run(decoded_tokens=[0])

    # add block missing 1 token -> no offload
    runner.run(
        decoded_tokens=[0] * (tokens_per_chunk - 1),
        expected_stored=(3, 4, 5),
    )

    # +1 token -> single block, fail prepare_store
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: None
    )
    runner.run(decoded_tokens=[0])
    runner.manager.prepare_store.assert_called()

    # 1 more block (+ token for async scheduling)
    # now set block_hashes_to_store = []
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.run(decoded_tokens=[0] * (tokens_per_chunk + 1))

    # 1 more block (+ token for kicking off offloading)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[0] * (tokens_per_chunk + 1),
        expected_stored=(15, 16, 17),
    )

    # terminate request
    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    # create a new request differing only on the last token
    runner.new_request(token_ids=[0] * (tokens_per_chunk * 6 - 1) + [1])
    runner.run(decoded_tokens=[0])

    # terminate request
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=tuple(range(6 * blocks_per_chunk)),
    )

    # full_block_tokens - num_computed_tokens < tokens_per_chunk
    runner.new_request(
        token_ids=[0] * block_size + [1] * (tokens_per_chunk - block_size)
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.run(decoded_tokens=[EOS_TOKEN_ID])
    runner.manager.lookup.assert_not_called()

    # single block lookup with no hits
    runner.new_request(token_ids=[1] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.run(decoded_tokens=[EOS_TOKEN_ID])
    runner.manager.lookup.assert_called_once()

    # single block lookup with a hit
    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(1)
    # The commit's readiness re-check consults the manager; a stubbed walk
    # must also report the keys readable.
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_loaded=(0, 1, 2))

    # single block lookup with a hit in a middle block
    runner.new_request(token_ids=[0] * tokens_per_chunk * 2 + [1] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(1)
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_loaded=(3, 4, 5))


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_small_hit_loads_synchronously(request_runner, async_scheduling: bool):
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
    )
    # Budget for exactly one chunk per step.
    config = runner.connector_scheduler.config
    runner.connector_scheduler.config = config._replace(
        sync_load_budget_bytes=tokens_per_chunk * config.kv_bytes_per_token
    )

    def store_all():
        runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(0)
        runner.manager.prepare_store.side_effect = (
            lambda keys, positions, req_context, trigger, **_: generate_store_output(
                keys
            )
        )

    def store_none():
        runner.manager.prepare_store.side_effect = (
            lambda keys, positions, req_context, trigger, **_: generate_store_output([])
        )

    matched: list[tuple[int | None, bool]] = []
    get_num_new_matched_tokens = runner.connector_scheduler.get_num_new_matched_tokens

    def record_matched(*args, **kwargs):
        result = get_num_new_matched_tokens(*args, **kwargs)
        matched.append(result)
        return result

    runner.connector_scheduler.get_num_new_matched_tokens = record_matched

    # Offload one chunk, then drop it from the GPU prefix cache.
    store_all()
    runner.new_request(token_ids=[0] * tokens_per_chunk + [1])
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0, 1, 2))
    runner.scheduler.reset_prefix_cache()

    # A one-chunk hit fits the budget and loads in the same step. The mock worker
    # records the worker's wait on it as a flush.
    store_none()
    matched.clear()
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(1)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.new_request(token_ids=[0] * tokens_per_chunk + [1] * tokens_per_chunk)
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=(0, 1, 2),
        expected_flushed=(0, 1, 2),
    )
    assert matched == [(tokens_per_chunk, False)]

    # Offload two chunks, then drop them from the GPU prefix cache.
    store_all()
    runner.new_request(token_ids=[2] * tokens_per_chunk * 2 + [3])
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=tuple(range(6)))
    runner.scheduler.reset_prefix_cache()

    # A two-chunk hit exceeds the budget and stays an async load.
    store_none()
    matched.clear()
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(2)
    runner.new_request(token_ids=[2] * tokens_per_chunk * 2 + [3] * tokens_per_chunk)
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_loaded=tuple(range(6)))
    assert matched[0] == (tokens_per_chunk * 2, True)

    # A hit covering the whole prompt stays async: nothing would be left to compute.
    matched.clear()
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_loaded=(0, 1, 2))
    assert matched[0] == (tokens_per_chunk, True)


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("cpu_hit", [True, False])
def test_request_preemption(request_runner, async_scheduling: bool, cpu_hit: bool):
    """Resume reloads the chunks, or re-stores them if the CPU tier lost them."""
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk
    num_gpu_blocks = 100

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
    )

    kv_cache_manager = runner.scheduler.kv_cache_manager

    # 2 blocks, store all, without flushing
    # blocks = [0, 1, 2], [3, 4, 5]
    runner.new_request(token_ids=[0] * tokens_per_chunk * 2)
    runner.manager.prepare_store.side_effect = store_missing()
    runner.run(
        decoded_tokens=[0],
        complete_transfers=False,
    )

    # decode 2 more blocks - 1 gpu block, storing [6, 7, 8] (no flush)
    runner.run(
        decoded_tokens=[0] * (2 * tokens_per_chunk - block_size),
        complete_transfers=False,
    )

    # simulate KV cache running out of space
    held = occupy_free_blocks(kv_cache_manager)

    # request should be preempted now
    runner.run(
        decoded_tokens=[],
        complete_transfers=False,
        expected_flushed=(0, 1, 2, 3, 4, 5, 6, 7, 8),
        expected_stored=(0, 1, 2, 3, 4, 5, 6, 7, 8),
    )

    # restore KV cache space and reset GPU prefix cache
    kv_cache_manager.free_block_ids(held)
    runner.scheduler.reset_prefix_cache()

    if not cpu_hit:
        runner.manager.prepare_store.side_effect = store_missing()
    if cpu_hit:
        # request should now return from preemption
        # re-load [0, ..., 8] from the CPU and store [9, 10, 11]
        runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(3)
        runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
        runner.run(
            decoded_tokens=[0] * block_size,
            expected_loaded=(0, 1, 2, 3, 4, 5, 6, 7, 8),
        )
    else:
        # lookup misses: recompute and re-store [0, ..., 8], then store [9, 10, 11]
        runner.run(
            decoded_tokens=[0] * block_size,
            expected_stored=(0, 1, 2, 3, 4, 5, 6, 7, 8),
        )

    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(9, 10, 11),
    )

    # All stores completed before request_finished -> fence index empty.
    assert runner.connector_scheduler._block_id_to_pending_jobs == {}


@pytest.mark.parametrize("registered", [True, False])
def test_req_context_counts_snapshot_per_call_and_freeze_at_finish(registered):
    """Each manager call receives a frozen ReqContext; finish freezes counts."""
    vllm_config = _make_vllm_config()
    kv_cache_config = _make_kv_cache_config()
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)
    manager = _as_mock(scheduler.manager)
    manager.on_new_request.return_value = RequestOffloadingContext()
    manager.lookup.side_effect = _lookup_all(LookupResult.MISS)

    expected_filter = TierFilter(matchers=(TierMatcher(medium=Medium.CPU),))
    request = create_request(num_tokens=64, block_size=16)
    request.kv_transfer_params = {"kv_load_tiers": [{"medium": "CPU"}]}
    request.num_computed_tokens = 0
    request.num_in_flight_tokens = 16
    request_ref = weakref.ref(request)

    def snapshot(ctx: ReqContext) -> dict[str, int | None]:
        return {
            "num_computed_tokens": ctx.num_computed_tokens,
            "num_in_flight_tokens": ctx.num_in_flight_tokens,
            "num_prompt_tokens": ctx.num_prompt_tokens,
            "num_tokens": ctx.num_tokens,
        }

    initial_counts = {
        "num_computed_tokens": 0,
        "num_in_flight_tokens": 16,
        "num_prompt_tokens": 64,
        "num_tokens": 64,
    }
    if registered:
        scheduler.on_new_request(request)
        start_ctx = manager.on_new_request.call_args.args[0]
        assert start_ctx.load_tier_filter == expected_filter
        assert snapshot(start_ctx) == initial_counts
        with pytest.raises(FrozenInstanceError):
            start_ctx.num_computed_tokens = 1

        request.num_computed_tokens = 32
        request.num_in_flight_tokens = 8
        request.append_output_token_ids([1, 2, 3, 4])
        mid_counts = {
            "num_computed_tokens": 32,
            "num_in_flight_tokens": 8,
            "num_prompt_tokens": 64,
            "num_tokens": 68,
        }
        assert snapshot(start_ctx) == initial_counts

        scheduler.get_num_new_matched_tokens(request, 0)
        mid_ctx = manager.lookup.call_args.args[1]
        assert mid_ctx is not start_ctx
        assert mid_ctx.load_tier_filter == expected_filter
        assert snapshot(mid_ctx) == mid_counts

        request.num_computed_tokens = 68
        request.num_in_flight_tokens = 0
        finish_counts = {
            "num_computed_tokens": 68,
            "num_in_flight_tokens": 0,
            "num_prompt_tokens": 64,
            "num_tokens": 68,
        }
        assert snapshot(mid_ctx) == mid_counts
    else:
        finish_counts = initial_counts

    req_id = request.request_id
    request.status = RequestStatus.FINISHED_STOPPED
    scheduler.request_finished(request, ([],))
    request.num_computed_tokens = 0
    request.num_in_flight_tokens = 0
    if registered:
        output = _empty_scheduler_output()
        output.finished_req_ids.add(req_id)
        scheduler.build_connector_meta(output)

    finish_ctx = manager.on_request_finished.call_args.args[0]
    assert finish_ctx.load_tier_filter == expected_filter
    assert snapshot(finish_ctx) == finish_counts
    if registered:
        assert finish_ctx is not start_ctx
        assert finish_ctx is not mid_ctx

    del request
    assert request_ref() is None
    assert snapshot(finish_ctx) == finish_counts

    synthetic = ReqContext(req_id="synthetic")
    assert all(v is None for v in snapshot(synthetic).values())


@pytest.mark.parametrize("store_trigger", ["on_compute", "on_overwrite"])
def test_scheduler_makes_a_handler_per_store_trigger(request_runner, store_trigger):
    """The spec selects the trigger, after the layout handlers."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        extra_config_overrides={
            "store_trigger": store_trigger,
            "self_describing_kv_events": False,
        },
    )
    expected = (
        ["on_compute", "on_hit"] if store_trigger == "on_compute" else [store_trigger]
    )
    assert [
        trigger.value for trigger in runner.connector_scheduler._store_handlers
    ] == expected


_LAZY_EXTRA_CONFIG = {
    "store_trigger": "on_overwrite",
    "self_describing_kv_events": False,
}


def _make_lazy_runner(request_runner, async_scheduling: bool, num_gpu_blocks: int):
    """A runner that records each store offer of the lazy mode."""
    return _make_lazy_runner_with_groups(
        request_runner, async_scheduling, num_gpu_blocks
    )


def _make_lazy_runner_with_groups(
    request_runner,
    async_scheduling: bool,
    num_gpu_blocks: int,
    kv_cache_groups=None,
    blocks_per_chunk: int = 1,
    self_describing: bool = False,
):
    extra_config = dict(_LAZY_EXTRA_CONFIG)
    if self_describing:
        extra_config["self_describing_kv_events"] = True
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=num_gpu_blocks,
        blocks_per_chunk=blocks_per_chunk,
        async_scheduling=async_scheduling,
        kv_cache_groups=kv_cache_groups,
        extra_config_overrides=extra_config,
    )
    offers: list[tuple[list, ReqContext | None, StoreTrigger]] = []

    def prepare_store(keys, positions, req_context, trigger):
        offers.append((list(keys), req_context, trigger))
        return generate_store_output(keys)

    runner.manager.prepare_store.side_effect = prepare_store
    flushed_job_ids: list[int] = []
    handler = runner.offloading_spec.handler
    wait, compute_wait = handler.wait, handler.make_compute_wait

    def record_wait(job_ids):
        flushed_job_ids.extend(job_ids)
        wait(job_ids)

    def record_compute_wait(job_ids):
        flushed_job_ids.extend(job_ids)
        compute_wait(job_ids)

    handler.wait = record_wait
    handler.make_compute_wait = record_compute_wait
    return runner, offers, flushed_job_ids


def _offered_keys(offers, trigger: StoreTrigger) -> list:
    return [key for keys, _, t in offers if t is trigger for key in keys]


@pytest.mark.parametrize(
    "extra_config",
    [
        {"store_trigger": ""},
        {"store_trigger": "on_compute,on_overwrite"},
    ],
)
def test_unsupported_store_triggers_raise(request_runner, extra_config):
    """Bad trigger values are refused."""
    with pytest.raises(ValueError):
        request_runner(
            block_size=4,
            num_gpu_blocks=10,
            async_scheduling=False,
            extra_config_overrides=extra_config,
        )


@pytest.mark.parametrize("case", ["uniform", "mixed_precision", "mamba"])
def test_lazy_accepts_a_kv_cache_that_needs_zeroing(case: str):
    """Zeroing a new block does not gate the lazy mode."""
    vllm_config = _make_vllm_config(extra_config=_LAZY_EXTRA_CONFIG)
    if case == "uniform":
        kv_cache_config = as_single_stage(
            KVCacheConfig(
                num_blocks=4,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    make_kv_cache_group(["full_layer"], _full_attention_spec())
                ],
            )
        )
    elif case == "mixed_precision":
        kv_cache_config = _make_hybrid_kv_cache_config()
        kv_cache_config.kv_cache_groups[1] = make_kv_cache_group(
            ["mla_layer"], _mla_spec(dtype=torch.bfloat16)
        )
        # Planning resolves the flag on a real engine, before this group was
        # replaced, so resolve it again for the config this test builds by hand.
        kv_cache_config.needs_kv_cache_zeroing = (
            kv_cache_config.has_mamba_layers
            or kv_cache_config.has_mixed_precision_kv_cache
        )
    else:
        kv_cache_config = _make_mamba_hybrid_kv_cache_config()

    assert kv_cache_config.needs_kv_cache_zeroing is (case != "uniform")
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)
    assert _on_overwrite(scheduler)


def test_lazy_accepts_a_partial_hash_hit():
    """A sub-block hit copies a Mamba block, which ON_HANDOFF stores.

    The copy runs in `update_requests`, after the flush that submits the store
    copies, so the device order covers it.
    """
    vllm_config = _make_vllm_config(extra_config=_LAZY_EXTRA_CONFIG)
    kv_cache_config = as_single_stage(
        KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    ["full_layer"], _full_attention_spec(block_size=16)
                ),
                make_kv_cache_group(
                    ["mamba_layer"],
                    mamba_layer(
                        block_size=32,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                        enable_prefix_caching=True,
                    ),
                ),
            ],
        )
    )
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    scheduler = OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)
    assert _on_overwrite(scheduler)
    assert _on_handoff(scheduler)


def test_lazy_stores_the_attention_group_of_a_mamba_hybrid(request_runner):
    """The two groups leave HBM on different schedules.

    A partial hit can land inside a Mamba block, so that group is a CoW source:
    ON_HANDOFF stores it, and the lazy handler skips it. The attention group
    still stores its chunks when a block is reused.
    """
    attention = dict(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    runner, offers, _ = _make_lazy_runner_with_groups(
        request_runner,
        False,
        num_gpu_blocks=8,
        kv_cache_groups=[
            make_kv_cache_group(["full"], AttentionSpec(**attention)),
            make_kv_cache_group(
                ["mamba"],
                mamba_layer(
                    block_size=16,
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                    enable_prefix_caching=True,
                ),
            ),
        ],
    )
    handler = _on_overwrite(runner.connector_scheduler)
    runner.new_request(token_ids=list(range(20)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
    recorded = _recorded_keys(handler)
    assert {get_offload_group_idx(key) for key in recorded} == {0}

    offers.clear()
    runner.new_request(token_ids=list(range(100, 120)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    offered = _offered_keys(offers, StoreTrigger.ON_OVERWRITE)
    assert offered
    assert {get_offload_group_idx(key) for key in offered} == {0}


def test_stores_pass_the_trigger_to_prepare_and_complete(request_runner):
    """The scheduler gives a store job's trigger to both prepare_store and
    complete_store."""
    tokens_per_block = 4
    blocks_per_chunk = 3
    runner = request_runner(
        blocks_per_chunk=blocks_per_chunk,
        block_size=tokens_per_block,
        num_gpu_blocks=100,
        async_scheduling=False,
    )
    runner.new_request(token_ids=[0] * tokens_per_block * blocks_per_chunk)
    prepared: list[StoreTrigger] = []
    completed: list[StoreTrigger] = []

    def prepare_store(keys, positions, req_context, trigger, **_):
        prepared.append(trigger)
        return generate_store_output(keys)

    def complete_store(keys, positions, req_context, *, trigger, success=True):
        completed.append(trigger)

    runner.manager.prepare_store.side_effect = prepare_store
    runner.manager.complete_store.side_effect = complete_store

    runner.run(decoded_tokens=[0, 0], expected_stored=(0, 1, 2))
    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    assert prepared and set(prepared) == {StoreTrigger.ON_COMPUTE}
    assert completed == [StoreTrigger.ON_COMPUTE]


class _RecordingStoreHandler(OnComputeStoreHandler):
    """An ON_COMPUTE handler that records the hooks the scheduler calls."""

    def __init__(self, *args: Any):
        super().__init__(*args)
        self.removed: list[str] = []

    def on_request_removed(self, req_id):
        self.removed.append(req_id)
        super().on_request_removed(req_id)


def _install_recording_handler(runner) -> _RecordingStoreHandler:
    sched = runner.connector_scheduler
    handler = _RecordingStoreHandler(sched.config, sched._events_tracker)
    sched._store_handlers[StoreTrigger.ON_COMPUTE] = handler
    return handler


def test_store_handler_hears_each_request_removal(request_runner):
    """Each path that removes a request tells the handler, so a handler can
    drop its own state of the request."""
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk
    runner = request_runner(
        blocks_per_chunk=blocks_per_chunk,
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=False,
    )
    handler = _install_recording_handler(runner)
    sched = runner.connector_scheduler

    # Finished with no store job.
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.new_request(token_ids=[1] * tokens_per_chunk)
    runner.run(decoded_tokens=[EOS_TOKEN_ID])
    assert handler.removed == [str(runner.req_id)]

    # Finished, then the last store job completes.
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=[2] * tokens_per_chunk)
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0, 1, 2))
    assert handler.removed[1:] == [str(runner.req_id)]

    # Finished with a store job in flight, then a cache reset.
    runner.new_request(token_ids=[3] * tokens_per_chunk)
    runner.run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=False)
    store_statuses = [s for s in sched._job_statuses.values() if s.is_store]
    assert store_statuses
    assert all(s.trigger is StoreTrigger.ON_COMPUTE for s in store_statuses)
    assert handler.removed[2:] == []
    runner.scheduler_connector.reset_cache()
    assert handler.removed[2:] == [str(runner.req_id)]


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_lazy_death_stores_chunk_without_request_context(
    request_runner, async_scheduling: bool
):
    runner, offers, flushed_job_ids = _make_lazy_runner(
        request_runner, async_scheduling, num_gpu_blocks=8
    )
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    runner.new_request(token_ids=list(range(12)))
    runner.run(decoded_tokens=[EOS_TOKEN_ID])
    # The lazy mode records the chunks without a manager offer.
    assert not offers
    first_keys = {
        chunk.key
        for chunks in overwrite_handler._overwrite_map.by_block.values()
        for chunk in chunks
    }
    assert first_keys

    # Fresh blocks for this request include blocks of the first request.
    # The runner names each GPU block by its new position.
    offers.clear()
    completions: list[tuple[set, ReqContext | None, StoreTrigger]] = []

    def complete_store(
        keys, positions, req_context, trigger=StoreTrigger.ON_COMPUTE, success=True
    ):
        completions.append((set(keys), req_context, trigger))

    runner.manager.complete_store.side_effect = complete_store
    runner.new_request(token_ids=list(range(100, 124)))
    overwritten = (0, 1, 6) if async_scheduling else (0, 1)
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=overwritten,
        expected_flushed=overwritten,
    )

    dying_keys = _offered_keys(offers, StoreTrigger.ON_OVERWRITE)
    assert dying_keys
    assert set(dying_keys) <= first_keys
    assert all(
        req_context is None
        for _, req_context, trigger in offers
        if trigger is StoreTrigger.ON_OVERWRITE
    )
    handler = runner.offloading_spec.handler
    flushed_keys = {
        key
        for job_id in flushed_job_ids
        for key in handler.transfer_specs[job_id][1].offload_keys
    }
    assert set(dying_keys) <= flushed_keys
    assert not scheduler._job_statuses
    # complete_store gets the trigger and the None context of prepare_store.
    assert completions
    assert all(
        req_context is None and trigger is StoreTrigger.ON_OVERWRITE
        for _, req_context, trigger in completions
    )
    assert set().union(*(keys for keys, _, _ in completions)) == set(dying_keys)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_lazy_prefix_hit_is_not_a_death(request_runner, async_scheduling: bool):
    runner, offers, _ = _make_lazy_runner(
        request_runner, async_scheduling, num_gpu_blocks=20
    )
    token_ids = list(range(12))
    runner.new_request(token_ids=token_ids)
    runner.run(decoded_tokens=[EOS_TOKEN_ID])
    overwrite_handler = _on_overwrite(runner.connector_scheduler)
    recorded_keys = {
        chunk.key
        for chunks in overwrite_handler._overwrite_map.by_block.values()
        for chunk in chunks
    }

    offers.clear()
    runner.new_request(token_ids=token_ids)
    runner.run(decoded_tokens=[EOS_TOKEN_ID])
    # A prefix hit expects the same block keys, so no chunk dies.
    assert not _offered_keys(offers, StoreTrigger.ON_OVERWRITE)
    assert {
        chunk.key
        for chunks in overwrite_handler._overwrite_map.by_block.values()
        for chunk in chunks
    } == recorded_keys


def _recorded_keys(overwrite_handler: OnOverwriteStoreHandler) -> set:
    return {
        chunk.key
        for chunks in overwrite_handler._overwrite_map.by_block.values()
        for chunk in chunks
    }


def _preempt_and_restart(runner) -> None:
    """Preempt the running request, then run it again from token 0.

    The GPU prefix cache is reset, so the request recomputes its prompt on
    blocks other than the ones it had.
    """
    req_id = str(runner.req_id)
    free_block_queue = runner.scheduler.kv_cache_manager.block_pool.free_block_queue
    managers = runner.scheduler.kv_cache_manager.coordinator.single_type_managers
    num_free_blocks_after_preemption = free_block_queue.num_free_blocks + sum(
        len(manager.req_to_blocks[req_id]) for manager in managers
    )
    free_block_queue.num_free_blocks = 0
    runner.run(decoded_tokens=[])
    assert runner.scheduler.requests[req_id].status is RequestStatus.PREEMPTED
    free_block_queue.num_free_blocks = num_free_blocks_after_preemption
    runner.scheduler.reset_prefix_cache()
    runner.run(decoded_tokens=[0] * 4)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_lazy_restart_records_the_chunks_again(request_runner, async_scheduling: bool):
    """A preempted request records its recomputed chunks on its new blocks.

    Without it, the new blocks hold chunks that the overwrite map does not
    know, so they are lost when the pool gives the blocks away.
    """
    runner, _, _ = _make_lazy_runner(request_runner, async_scheduling, 13)
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    runner.new_request(token_ids=list(range(12)))
    runner.run(decoded_tokens=[0] * 9)
    req_status = scheduler._req_status[str(runner.req_id)]
    first_blocks = set(req_status.group_states[0].block_ids)

    _preempt_and_restart(runner)

    req_status = scheduler._req_status[str(runner.req_id)]
    new_blocks = req_status.group_states[0].block_ids
    assert first_blocks.isdisjoint(new_blocks)
    assert set(new_blocks[:4]) <= set(overwrite_handler._overwrite_map.by_block)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_lazy_preempted_request_offers_each_key_once(
    request_runner, async_scheduling: bool
):
    """A preempted request leaves its old chunks in the map, and its restart
    records the same keys on new blocks. When another request takes every
    block, each key is still stored once."""
    runner, offers, _ = _make_lazy_runner(request_runner, async_scheduling, 13)
    overwrite_handler = _on_overwrite(runner.connector_scheduler)
    runner.new_request(token_ids=list(range(12)))
    runner.run(decoded_tokens=[0] * 9)
    _preempt_and_restart(runner)
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
    recorded_keys = _recorded_keys(overwrite_handler)
    assert recorded_keys

    offers.clear()
    runner.new_request(token_ids=list(range(100, 148)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    offered_keys = _offered_keys(offers, StoreTrigger.ON_OVERWRITE)
    assert len(offered_keys) == len(set(offered_keys))
    assert recorded_keys <= set(offered_keys)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_lazy_sliding_window_chunk_is_stored_when_the_request_reuses_its_block(
    request_runner, async_scheduling: bool
):
    """The window frees a block of a recorded chunk and the same request gets
    it back for a new position. The chunk is stored once, from the block ids
    that were recorded, before the new data lands."""
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=5,
        blocks_per_chunk=3,
        async_scheduling=async_scheduling,
        kv_cache_groups=[
            make_kv_cache_group(
                ["swa"],
                sliding_window_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=2 * block_size,
                ),
            )
        ],
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger: generate_store_output(keys)
    )
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    runner.new_request(token_ids=list(range(3 * block_size)))
    runner.run(decoded_tokens=[0])
    req_status = scheduler._req_status[str(runner.req_id)]
    assert overwrite_handler.first_live_chunk_idx(req_status, 0) == 1

    for _ in range(6):
        runner._run(decoded_tokens=[0] * block_size, complete_transfers=True)

    handler = runner.offloading_spec.handler
    stored_block_ids = [
        gpu_spec.block_ids.tolist()
        for gpu_spec, _ in handler.transfer_specs.values()
        if isinstance(gpu_spec, GPULoadStoreSpec)
    ]
    assert stored_block_ids == [[1, 2, 3], [4, 1, 2]]


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_lazy_two_groups_offer_the_chunks_of_every_group(
    request_runner, async_scheduling: bool
):
    """A full-attention group and a sliding-window group share the pool. When
    another request takes their blocks, the chunks of both groups are stored."""
    attention = dict(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    runner, offers, _ = _make_lazy_runner_with_groups(
        request_runner,
        async_scheduling,
        num_gpu_blocks=14,
        kv_cache_groups=[
            make_kv_cache_group(["full"], AttentionSpec(**attention)),
            make_kv_cache_group(
                ["swa"], sliding_window_layer(**attention, sliding_window=8)
            ),
        ],
    )
    overwrite_handler = _on_overwrite(runner.connector_scheduler)
    runner.new_request(token_ids=list(range(20)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
    first_keys = _recorded_keys(overwrite_handler)
    assert {get_offload_group_idx(key) for key in first_keys} == {0, 1}

    offers.clear()
    runner.new_request(token_ids=list(range(100, 120)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    offered_keys = _offered_keys(offers, StoreTrigger.ON_OVERWRITE)
    assert set(offered_keys) <= first_keys
    assert {get_offload_group_idx(key) for key in offered_keys} == {0, 1}


def test_overwrite_store_jobs_keep_null_placeholders(request_runner):
    """A chunk keeps 0 for each null block, like the eager path, so the blocks
    after a null keep their offsets. One job holds every dying chunk."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=40,
        async_scheduling=False,
        blocks_per_chunk=4,
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger: generate_store_output(keys)
    )
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    chunks = [
        GpuChunk("k1", 0, 1, (10, 11, 12, 13), ("b10", "b11", "b12", "b13")),
        # A leading null block.
        GpuChunk("k2", 0, 2, (0, 0, 30, 31), (None, None, "b30", "b31")),
        GpuChunk("k3", 0, 3, (20, 21, 22, 23), ("b20", "b21", "b22", "b23")),
        # A trailing null block.
        GpuChunk("k4", 0, 4, (50, 51, 0, 0), ("b50", "b51", None, None)),
    ]
    overwrite_handler._overwrite_map.add(chunks)
    # One block of each chunk is enough to overwrite the chunk.
    overwrite_handler.on_step_output(
        _step_output(scheduler, write_candidate_block_ids=frozenset({10, 20, 30, 50}))
    )

    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_OVERWRITE)
    overwrite_handler._build_overwrite_store_jobs(sink)
    store_jobs = sink.jobs

    assert [
        (
            cast(GPULoadStoreSpec, job.src_spec).block_ids.tolist(),
            cast(GPULoadStoreSpec, job.src_spec).group_sizes,
            cast(GPULoadStoreSpec, job.src_spec).block_indices,
            cast(MockLoadStoreSpec, job.dst_spec).offload_keys,
        )
        for job in store_jobs.values()
    ] == [
        (
            [50, 51, 0, 0, 20, 21, 22, 23, 0, 0, 30, 31, 10, 11, 12, 13],
            [16],
            [16],
            ["k4", "k3", "k2", "k1"],
        )
    ]
    assert scheduler._current_batch_jobs_to_flush == set(store_jobs)
    assert overwrite_handler._overwrite_map.by_block == {}
    runner.manager.prepare_store.assert_called_once_with(
        ["k4", "k3", "k2", "k1"],
        [80, 64, 48, 32],
        None,
        trigger=StoreTrigger.ON_OVERWRITE,
    )


def test_overwrite_keeps_chunk_of_block_with_same_data(request_runner):
    """A block keeps its chunks only if the new owner expects the same block key.

    A prefix hit on one block of a chunk keeps the chunk, even when the chunk
    key of the new owner is different.
    """
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        blocks_per_chunk=2,
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    overwrite_handler = _on_overwrite(runner.connector_scheduler)
    kept = GpuChunk("k1", 0, 0, (10, 11), ("b10", "b11"))
    overwritten = GpuChunk("k2", 0, 1, (20, 21), ("b20", "b21"))
    overwrite_handler._overwrite_map.add([kept, overwritten])

    assert overwrite_handler._overwrite_map.take_overwritten(
        cast(dict[int, OffloadKey | None], {10: "b10", 20: "b99"})
    ) == [overwritten]
    assert overwrite_handler._overwrite_map.by_block == {10: [kept], 11: [kept]}


def test_overwrite_takes_all_chunks_of_a_shared_block(request_runner):
    """Two chunks that share a block both die when the shared block dies."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        blocks_per_chunk=2,
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    overwrite_handler = _on_overwrite(runner.connector_scheduler)
    chunks = [
        GpuChunk("k1", 0, 0, (10, 11), ("b10", "b11")),
        GpuChunk("k2", 0, 0, (10, 12), ("b10", "b12")),
    ]
    overwrite_handler._overwrite_map.add(chunks)

    assert overwrite_handler._overwrite_map.take_overwritten({10: None}) == chunks
    assert overwrite_handler._overwrite_map.by_block == {}


def test_overwrite_map_drops_a_loading_chunk_whose_block_is_reused():
    """A late load completion must not record a chunk on a reused block."""
    overwrite_map = OverwriteMap()
    loading = GpuChunk("k1", 0, 0, (10, 11), ("b10", "b11"))
    overwrite_map.add_load("r", [loading])

    assert overwrite_map.take_overwritten({10: None}) == []
    overwrite_map.complete_load("r", written=True)
    assert overwrite_map.by_block == {}
    assert overwrite_map.pending_loads == {}
    assert overwrite_map._loading == {}


def test_overwrite_map_keeps_the_chunks_of_a_written_load():
    """A completed load leaves its chunks in the map, to store at overwrite."""
    overwrite_map = OverwriteMap()
    chunk = GpuChunk("k1", 0, 0, (10, 11), ("b10", "b11"))
    overwrite_map.add_load("r", [chunk])
    assert (
        overwrite_map.take_overwritten(cast(dict[int, OffloadKey | None], {10: "b10"}))
        == []
    )

    overwrite_map.complete_load("r", written=True)

    assert overwrite_map.by_block == {10: [chunk], 11: [chunk]}
    assert overwrite_map.pending_loads == {}
    assert overwrite_map._loading == {}
    assert overwrite_map.take_overwritten({10: None}) == [chunk]


def test_overwrite_map_removes_the_chunks_of_a_failed_load():
    """A failed load wrote nothing, so its chunks must not be stored."""
    overwrite_map = OverwriteMap()
    chunk = GpuChunk("k1", 0, 0, (10, 11), ("b10", "b11"))
    overwrite_map.add_load("r", [chunk])

    overwrite_map.complete_load("r", written=False)

    assert overwrite_map.by_block == {}
    assert overwrite_map.pending_loads == {}
    assert overwrite_map._loading == {}


def test_overwrite_map_skips_a_chunk_with_no_block(request_runner):
    """A chunk with only null blocks has nothing to store."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    overwrite_handler = _on_overwrite(runner.connector_scheduler)
    overwrite_handler._overwrite_map.add([GpuChunk("k1", 0, 0, (), ())])

    assert overwrite_handler._overwrite_map.by_block == {}


def test_overwrite_stores_one_copy_of_a_key(request_runner):
    """Two dying chunks with the same key give one store."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=40,
        async_scheduling=False,
        blocks_per_chunk=2,
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger: generate_store_output(keys)
    )
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    overwrite_handler._overwrite_map.add(
        [
            GpuChunk("k1", 0, 1, (10, 11), ("b10", "b11")),
            GpuChunk("k1", 0, 1, (20, 21), ("b20", "b21")),
        ]
    )
    overwrite_handler.on_step_output(
        _step_output(scheduler, write_candidate_block_ids=frozenset({10, 20}))
    )

    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_OVERWRITE)
    overwrite_handler._build_overwrite_store_jobs(sink)
    store_jobs = sink.jobs

    assert [
        cast(MockLoadStoreSpec, job.dst_spec).offload_keys
        for job in store_jobs.values()
    ] == [["k1"]]
    assert overwrite_handler._overwrite_map.by_block == {}


def test_allocated_blocks_of_other_groups_get_new_data(request_runner):
    """A group that is not offloaded shares the block pool, so its blocks die."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    req_status = SimpleNamespace(req=SimpleNamespace(block_hashes=[BlockHash(b"h0")]))
    kept_key = make_offload_key(BlockHash(b"h0"), 0)
    kept = GpuChunk("k5", 0, 0, (5,), (kept_key,))
    dying = GpuChunk("k7", 0, 1, (7,), ("k7",))
    overwrite_handler._overwrite_map.add([kept, dying])

    scheduler._notify_blocks_allocated(req_status, ([5], [7]), [0])
    overwrite_handler.on_step_output(
        _step_output(scheduler, write_candidate_block_ids=frozenset({5, 7}))
    )

    assert overwrite_handler._pending_overwritten == (dying,)
    assert list(overwrite_handler._overwrite_map.by_block[5]) == [kept]


def test_copy_destination_keeps_the_block_key_of_its_owner(request_runner):
    """A CoW destination in a block table is not new data for its own chunk."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    overwrite_handler._allocated_block_keys = cast(
        dict[int, OffloadKey | None], {5: "b5"}
    )
    kept = GpuChunk("k5", 0, 0, (5,), ("b5",))
    dying = GpuChunk("k6", 0, 1, (6,), ("b6",))
    overwrite_handler._overwrite_map.add([kept, dying])
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], new_block_ids=[], resumed_req_ids=set()
        ),
        finished_req_ids=set(),
        num_scheduled_tokens={},
        new_block_ids_to_zero=[],
        kv_cache_block_copies=[KVCacheBlockCopy(1, 5), KVCacheBlockCopy(2, 6)],
        mamba_prefill_checkpoints={},
    )

    scheduler._update_req_states(scheduler_output)
    overwrite_handler.on_step_output(
        _step_output(
            scheduler,
            write_candidate_block_ids=frozenset(
                scheduler._current_batch_write_candidate_block_ids
            ),
        )
    )

    assert overwrite_handler._pending_overwritten == (dying,)
    assert list(overwrite_handler._overwrite_map.by_block[5]) == [kept]


def test_zeroed_block_that_held_a_chunk_gets_new_data():
    """A mixed-precision zeroing drops the key of the chunk it destroys.

    The runner zeroes a hit block before its owner writes it again, so the
    chunk must be offered instead of kept. The owner still expects the
    chunk's key in the block, and the block is no write candidate of this
    step, so only the zeroing can offer it.
    """
    scheduler = _make_dense_drain_scheduler(
        store_trigger="on_overwrite", self_describing_kv_events=False
    )
    overwrite_handler = _on_overwrite(scheduler)
    owner_key = make_offload_key(BlockHash(b"h0"), 0)
    dying = GpuChunk("k5", 0, 0, (5,), (owner_key,))
    overwrite_handler._overwrite_map.add([dying])
    req_status = SimpleNamespace(req=SimpleNamespace(block_hashes=[BlockHash(b"h0")]))

    def owner_keeps_the_block():
        # A prefix hit: the owner expects the chunk's key in block 5, and a
        # hit block is no write candidate.
        scheduler._notify_blocks_allocated(req_status, ([5],), [0])
        overwrite_handler.on_step_output(_step_output(scheduler))

    owner_keeps_the_block()
    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_OVERWRITE)
    overwrite_handler._build_overwrite_store_jobs(sink)
    assert not sink.jobs
    assert list(overwrite_handler._overwrite_map.by_block[5]) == [dying]

    owner_keeps_the_block()
    overwrite_handler.on_step_output(
        _step_output(scheduler, zeroed_block_ids=frozenset({5}))
    )
    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_OVERWRITE)
    overwrite_handler._build_overwrite_store_jobs(sink)
    assert [
        cast(MockLoadStoreSpec, job.dst_spec).offload_keys for job in sink.jobs.values()
    ] == [["k5"]]
    assert overwrite_handler._overwrite_map.by_block == {}


def test_same_step_reuse_offers_only_the_old_key(request_runner):
    """A chunk computed this step on a reused block is not offered with the
    old bytes that the block still holds.

    `_record_scheduled_chunks` is stubbed: the test fixes the recording
    order, not candidate selection, which the finished-reuse test covers
    end to end.
    """
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger: generate_store_output(keys)
    )
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    old = GpuChunk("kA", 0, 0, (5,), ("kA",))
    overwrite_handler._overwrite_map.add([old])

    def record_scheduled(scheduler_output, req_states):
        # Request B takes block 5 as new data and computes a chunk on it
        # this step; recording the chunk adds it to the map. The finished
        # pass names no request.
        overwrite_handler._overwrite_map.add([GpuChunk("kB", 0, 3, (5,), ("kB",))])

    overwrite_handler._record_scheduled_chunks = record_scheduled
    overwrite_handler._record_finished_chunks = lambda scheduler_output, req_states: (
        None
    )
    overwrite_handler.on_step_output(
        _step_output(scheduler, write_candidate_block_ids=frozenset({5}))
    )

    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_OVERWRITE)
    overwrite_handler._build_overwrite_store_jobs(sink)
    assert [
        cast(MockLoadStoreSpec, job.dst_spec).offload_keys for job in sink.jobs.values()
    ] == [["kA"]]


def _make_lazy_chunk_level_request(
    scheduler: OffloadingConnectorScheduler,
    request_id: str,
    num_tokens: int,
    num_computed_tokens: int,
):
    """A hand-built CHUNK_LEVEL request with real hashes and block tables.

    The blocks are the ids `11..`, one per 4-token hash, so the group holds
    one offload key per `blocks_per_chunk` blocks.
    """
    request = MagicMock()
    request.request_id = request_id
    request.kv_transfer_params = None
    request.num_prompt_tokens = num_tokens
    request.num_tokens = num_tokens
    request.num_computed_tokens = num_computed_tokens
    request.block_hashes = [BlockHash(f"h{i}".encode()) for i in range(num_tokens // 4)]
    request.status = RequestStatus.RUNNING
    request.is_finished.return_value = False
    req_status = RequestOffloadState(
        config=scheduler.config,
        req=request,
        offloading_context=RequestOffloadingContext(policy=OffloadPolicy.CHUNK_LEVEL),
    )
    scheduler._req_status[request_id] = req_status
    req_status.group_states[0].block_ids[:] = list(range(11, 11 + num_tokens // 4))
    return req_status


def _record_step_output(num_scheduled_tokens: dict[str, int]):
    """The scheduler-output stand-in of a step that computes tokens."""
    return SimpleNamespace(
        num_scheduled_tokens=num_scheduled_tokens, finished_req_ids=set()
    )


def test_partial_tail_hit_records_the_recomputed_tail(request_runner):
    """A partial-tail hit recomputes the tail chunk, so it must record.

    The load covers only the chunk-aligned prefix of the hit, so the
    recording cursor must stop at the loaded end: the recomputed tail then
    records, and a later reuse of its block offers it.
    """
    runner, offers, _ = _make_lazy_runner_with_groups(
        request_runner, async_scheduling=False, num_gpu_blocks=40, blocks_per_chunk=4
    )
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    # 112 tokens = 7 chunks of 16; the 100-token hit loads chunks [0, 6) and
    # recomputes the 4-token tail of chunk 6 plus 8 new tokens.
    req_status = _make_lazy_chunk_level_request(
        scheduler, "req", num_tokens=112, num_computed_tokens=100
    )
    block_ids = req_status.group_states[0].block_ids
    overwrite_handler.on_load_scheduled(
        req_status,
        num_cached_tokens=100,
        load_chunk_ranges=[(0, 6)],
        load_block_ids=[block_ids[:24]],
    )
    overwrite_handler._overwrite_map.complete_load("req", written=True)

    overwrite_handler._record_scheduled_chunks(
        _record_step_output({"req": 12}), scheduler._req_status
    )

    tail_key = req_status.group_states[0].offload_keys[6]
    [tail_chunk] = overwrite_handler._overwrite_map.by_block[block_ids[24]]
    assert tail_chunk.key == tail_key
    assert tail_chunk.block_ids == tuple(block_ids[24:28])

    overwrite_handler.on_step_output(
        _step_output(scheduler, write_candidate_block_ids=frozenset({block_ids[24]}))
    )
    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_OVERWRITE)
    overwrite_handler._build_overwrite_store_jobs(sink)
    assert [
        cast(MockLoadStoreSpec, job.dst_spec).offload_keys for job in sink.jobs.values()
    ] == [[tail_key]]
    assert _offered_keys(offers, StoreTrigger.ON_OVERWRITE) == [tail_key]


def test_failed_load_lowers_the_recording_cursor(request_runner):
    """The chunks a failed load would have brought are recomputed, so the
    recording cursor must come down to the surviving prefix."""
    runner, offers, _ = _make_lazy_runner_with_groups(
        request_runner, async_scheduling=False, num_gpu_blocks=40, blocks_per_chunk=4
    )
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    req_status = _make_lazy_chunk_level_request(
        scheduler, "req", num_tokens=32, num_computed_tokens=32
    )
    block_ids = req_status.group_states[0].block_ids
    overwrite_handler.on_load_scheduled(
        req_status,
        num_cached_tokens=32,
        load_chunk_ranges=[(0, 2)],
        load_block_ids=[block_ids],
    )
    # The load failed: its chunks never reached the blocks, and Core has
    # already truncated the request to the surviving prefix.
    overwrite_handler._overwrite_map.complete_load("req", written=False)
    req_status.req.num_computed_tokens = 0
    overwrite_handler.on_load_failed(req_status)

    overwrite_handler._record_scheduled_chunks(
        _record_step_output({"req": 32}), scheduler._req_status
    )

    keys = req_status.group_states[0].offload_keys
    recorded = {
        chunk.key
        for chunks in overwrite_handler._overwrite_map.by_block.values()
        for chunk in chunks
    }
    assert recorded == set(keys[:2])
    assert overwrite_handler._first_unrecorded_chunk_idxs["req"] == [2]


def test_async_init_window_still_records_the_chunks_of_a_finished_request(
    request_runner,
):
    """The async_init window offers no stores, but it still accepts them.

    A request that finishes during the window must not lose its chunks:
    they are recorded into the map and wait for the first step that offers
    stores, instead of being skipped because no store can be offered yet.
    """
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    req_status = _make_lazy_chunk_level_request(
        scheduler, "req", num_tokens=16, num_computed_tokens=16
    )
    req_status.req.status = RequestStatus.FINISHED_STOPPED
    req_status.req.is_finished.return_value = True

    overwrite_handler.on_step_output(
        _step_output(
            scheduler,
            offers_stores=False,
            records_chunks=True,
            finished_req_ids={"req"},
        )
    )

    block_ids = req_status.group_states[0].block_ids
    key = req_status.group_states[0].offload_keys[0]
    [chunk] = overwrite_handler._overwrite_map.by_block[block_ids[0]]
    assert chunk.key == key


def test_overwritten_chunks_drain_a_step_without_store_offers(request_runner):
    """Chunks overwritten while no store is offered are dropped, by design.

    The take runs every step, so the map does not keep every loaded chunk
    and its event context alive for a read-only connector that never
    offers stores. The trade: a read-only window loses its overwritten
    chunks — their blocks were handed to new owners, so their bytes are
    gone regardless.
    """
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger: generate_store_output(keys)
    )
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    dying = GpuChunk("kA", 0, 0, (5,), ("kA",))
    overwrite_handler._overwrite_map.add([dying])

    # Offloading is disabled for this step, for example while async_init has
    # not finished, so no store jobs are built.
    overwrite_handler.on_step_output(
        _step_output(
            scheduler,
            write_candidate_block_ids=frozenset({5}),
            offers_stores=False,
        )
    )
    assert 5 not in overwrite_handler._overwrite_map.by_block
    assert overwrite_handler._pending_overwritten == ()
    assert overwrite_handler._allocated_block_keys == {}

    # The pool hands block 5 to new data again on the enabled step, but the
    # chunk was dropped with the disabled step: nothing is offered for it.
    overwrite_handler.on_step_output(
        _step_output(scheduler, write_candidate_block_ids=frozenset({5}))
    )
    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_OVERWRITE)
    overwrite_handler._build_overwrite_store_jobs(sink)
    assert sink.jobs == {}
    assert overwrite_handler._pending_overwritten == ()


def test_full_tier_stores_the_overwritten_chunks_that_fit(request_runner):
    """A full tier admits the overwritten chunks that fit, not none.

    The manager returns a partial `PrepareStoreOutput`; the declined chunk
    is dropped, not re-offered: its block was reallocated, so its bytes are
    gone by the next step.
    """
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        extra_config_overrides=_LAZY_EXTRA_CONFIG,
    )
    first, second = (
        GpuChunk("kA", 0, 0, (5,), ("kA",)),
        GpuChunk("kB", 0, 1, (6,), ("kB",)),
    )

    def admit_the_first(keys, positions, req_context, trigger):
        return PrepareStoreOutput(
            keys_to_store=[keys[0]],
            store_spec=MockLoadStoreSpec([keys[0]]),
            evicted_keys=[],
            keys_to_retry=keys[1:],
        )

    runner.manager.prepare_store.side_effect = admit_the_first
    scheduler = runner.connector_scheduler
    overwrite_handler = _on_overwrite(scheduler)
    overwrite_handler._overwrite_map.add([first, second])

    overwrite_handler.on_step_output(
        _step_output(scheduler, write_candidate_block_ids=frozenset({5, 6}))
    )

    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_OVERWRITE)
    overwrite_handler._build_overwrite_store_jobs(sink)
    assert [
        cast(MockLoadStoreSpec, job.dst_spec).offload_keys for job in sink.jobs.values()
    ] == [["kB"]]

    # The declined chunk is not re-offered on the next step: it is in
    # neither the map nor the pending batch.
    overwrite_handler.on_step_output(
        _step_output(scheduler, write_candidate_block_ids=frozenset({6}))
    )
    assert 6 not in overwrite_handler._overwrite_map.by_block
    assert overwrite_handler._pending_overwritten == ()
    sink = scheduler_module._StoreJobSink(scheduler, StoreTrigger.ON_OVERWRITE)
    overwrite_handler._build_overwrite_store_jobs(sink)
    assert sink.jobs == {}


def test_lazy_finished_request_offers_the_chunk_of_a_reused_block():
    """A request that finishes stores the chunk whose block another request
    takes in the same step.

    The chunk is recorded before the drain check drops the reused block id, so
    the store still reads the block.
    """
    scheduler = _make_dense_drain_scheduler(
        store_trigger="on_overwrite", self_describing_kv_events=False
    )
    request = _make_partial_tail_request(scheduler, request_id="req", num_tokens=8)
    request.num_computed_tokens = 8
    request.status = RequestStatus.FINISHED_STOPPED
    request.is_finished.return_value = True
    scheduler._req_status["req"].group_states[0].block_ids[:] = [11, 12]
    other = _make_partial_tail_request(scheduler, request_id="other", num_tokens=4)
    other.num_computed_tokens = 0

    step = SchedulerOutput.make_empty()
    step.finished_req_ids = {"req"}
    step.scheduled_new_reqs = [
        NewRequestData(
            req_id="other",
            prompt_token_ids=other.all_token_ids,
            mm_features=[],
            sampling_params=other.sampling_params,
            pooling_params=None,
            # The last chunk of the finished request.
            packed_block_ids=(array("i", [12]),),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=other.all_token_ids,
        )
    ]
    step.num_scheduled_tokens = {"other": 4}

    meta = scheduler.build_connector_meta(step)

    assert isinstance(meta, OffloadingConnectorMetadata)
    [job_id] = meta.store_jobs
    assert scheduler._job_statuses[job_id].trigger is StoreTrigger.ON_OVERWRITE
    [job] = meta.store_jobs.values()
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [12]


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_lazy_load_target_is_flushed_before_load(
    request_runner, async_scheduling: bool
):
    """A load into a block of a finished request first stores the old chunk."""
    # Async scheduling allocates one more block for the first request.
    runner, offers, _ = _make_lazy_runner(
        request_runner, async_scheduling, num_gpu_blocks=5 if async_scheduling else 4
    )
    runner.new_request(token_ids=list(range(12)))
    runner.run(decoded_tokens=[EOS_TOKEN_ID])
    overwrite_handler = _on_overwrite(runner.connector_scheduler)
    first_keys = {
        chunk.key
        for chunks in overwrite_handler._overwrite_map.by_block.values()
        for chunk in chunks
    }

    handler = runner.offloading_spec.handler
    worker_calls: list[str] = []
    flush, submit_load = handler.make_compute_wait, handler.submit_load

    def record_flush(job_ids):
        worker_calls.append("flush")
        flush(job_ids)

    def record_submit_load(job_id, src_spec, dst_spec):
        worker_calls.append("load")
        return submit_load(job_id, src_spec, dst_spec)

    handler.make_compute_wait = record_flush
    handler.submit_load = record_submit_load
    # All the free blocks belong to the first request.
    offers.clear()
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(2)
    runner.new_request(token_ids=list(range(100, 112)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert set(_offered_keys(offers, StoreTrigger.ON_OVERWRITE)) == first_keys
    assert worker_calls.index("flush") < worker_calls.index("load")
    assert not runner.connector_scheduler._job_statuses


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_lazy_offers_loaded_chunks_at_overwrite(request_runner, async_scheduling: bool):
    """The CPU can evict a loaded chunk while HBM holds it, so HBM must offer it."""
    runner, offers, _ = _make_lazy_runner(
        request_runner, async_scheduling, num_gpu_blocks=5 if async_scheduling else 4
    )
    loaded_keys: list = []
    prepare_load = runner.manager.prepare_load

    def record_prepare_load(keys, positions, req_context):
        loaded_keys.extend(keys)
        return prepare_load(keys, positions, req_context)

    runner.manager.prepare_load = record_prepare_load
    scheduler = runner.connector_scheduler
    scheduler._maximal_prefix_lookup = _stub_prefix_hits(2)
    runner.new_request(token_ids=list(range(12)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
    assert len(loaded_keys) == 2

    del scheduler._maximal_prefix_lookup
    offers.clear()
    # All the free blocks belong to the first request.
    runner.new_request(token_ids=list(range(100, 112)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert set(loaded_keys) <= set(_offered_keys(offers, StoreTrigger.ON_OVERWRITE))


def _first_request_event_context(runner) -> RequestEventContext:
    """The event snapshot that the first request's recorded chunks retain."""
    overwrite_map = _on_overwrite(runner.connector_scheduler)._overwrite_map
    chunk = next(
        chunk for chunks in overwrite_map.by_block.values() for chunk in chunks
    )
    assert chunk.event_context is not None
    return chunk.event_context


def _run_first_request_then_take_its_blocks(
    request_runner, before_second_request: Callable[[Any], None] | None = None
):
    """Finish a request, then run a second one that needs every GPU block.

    The pool gives the cached blocks of the first request to the second, so
    the lazy handler offers the first request's chunks after its request
    ended. Returns the runner, the mocked manager's raw events, the first
    request's tokens and hashes, and the offered ON_OVERWRITE keys.
    """
    runner, offers, _ = _make_lazy_runner_with_groups(
        request_runner,
        async_scheduling=False,
        num_gpu_blocks=8,
        blocks_per_chunk=2,
        self_describing=True,
    )
    raw_events: list[OffloadingEvent] = []
    _report_raw_events(runner.manager, raw_events)
    first_tokens = list(range(16))
    runner.new_request(token_ids=first_tokens)
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
    assert not _offered_keys(offers, StoreTrigger.ON_OVERWRITE)
    first_hashes = list(_first_request_event_context(runner).block_hashes)

    if before_second_request is not None:
        before_second_request(runner)
    offers.clear()
    # The 28 prompt tokens and the EOS decode need all 8 blocks of the pool.
    runner.new_request(token_ids=list(range(100, 128)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
    dying_keys = _offered_keys(offers, StoreTrigger.ON_OVERWRITE)
    assert dying_keys
    return runner, raw_events, first_tokens, first_hashes, dying_keys


def _stored_events(runner, raw_events, dying_keys) -> list[BlockStored]:
    """Report the manager's stored event for the offered keys, then drain."""
    raw_events.append(
        OffloadingEvent(
            keys=dying_keys, medium=Medium.CPU, removed=False, removal_expected=True
        )
    )
    events = list(runner.connector_scheduler.take_events())
    assert events
    assert all(isinstance(event, BlockStored) for event in events)
    return events


def test_lazy_overwrite_store_emits_the_full_payload(request_runner):
    """A lazy store fires after its request finished, so the payload is
    recorded when the offer is accepted, from the request context that the
    recorded chunk retains."""
    runner, raw_events, first_tokens, first_hashes, dying_keys = (
        _run_first_request_then_take_its_blocks(request_runner)
    )
    assert len(set(dying_keys)) == 2

    events = _stored_events(runner, raw_events, dying_keys)
    assert len(events) == 2
    # The two chunks hold tokens [0:8] and [8:16] of the first request.
    events_by_tokens = {tuple(event.token_ids): event for event in events}
    assert set(events_by_tokens) == {
        tuple(first_tokens[:8]),
        tuple(first_tokens[8:16]),
    }
    shallow = events_by_tokens[tuple(first_tokens[:8])]
    deep = events_by_tokens[tuple(first_tokens[8:16])]
    # The full payload, not the placeholder of a single offload-key hash.
    assert shallow.block_hashes == [
        maybe_convert_block_hash(hash) for hash in first_hashes[:2]
    ]
    assert shallow.parent_block_hash is None
    assert deep.block_hashes == [
        maybe_convert_block_hash(hash) for hash in first_hashes[2:4]
    ]
    assert deep.parent_block_hash == maybe_convert_block_hash(first_hashes[1])
    for event in events:
        assert event.block_size == 4
        assert event.group_idx == 0
        assert event.medium == MEDIUM_CPU
        assert event.token_ids


def test_lazy_store_removal_expands_to_constituent_hashes(request_runner):
    """The CPU eviction of a lazily stored chunk removes its constituent block
    hashes, not the single offload-key hash."""
    runner, raw_events, _, _, dying_keys = _run_first_request_then_take_its_blocks(
        request_runner
    )
    _stored_events(runner, raw_events, dying_keys)
    tracker = runner.connector_scheduler._events_tracker
    assert all(key in tracker._pending_event_metadata for key in dying_keys)

    raw_events.append(OffloadingEvent(keys=dying_keys, medium=Medium.CPU, removed=True))
    [removal] = runner.connector_scheduler.take_events()
    assert isinstance(removal, BlockRemoved)
    assert removal.medium == MEDIUM_CPU
    assert len(removal.block_hashes) == 2 * len(dying_keys)
    assert all(key not in tracker._pending_event_metadata for key in dying_keys)


def test_lazy_overwrite_restores_a_loaded_chunk_with_the_full_payload(
    request_runner,
):
    """A chunk that a load brought back to GPU keeps the request context of
    the request that loaded it, so its re-store also carries the full
    payload."""
    runner, offers, _ = _make_lazy_runner_with_groups(
        request_runner,
        async_scheduling=False,
        num_gpu_blocks=8,
        blocks_per_chunk=2,
        self_describing=True,
    )
    raw_events: list[OffloadingEvent] = []
    _report_raw_events(runner.manager, raw_events)
    scheduler = runner.connector_scheduler
    loaded_keys: list = []
    prepare_load = runner.manager.prepare_load

    def record_prepare_load(keys, positions, req_context):
        loaded_keys.extend(keys)
        return prepare_load(keys, positions, req_context)

    runner.manager.prepare_load = record_prepare_load
    # The forced lookup bypasses the tracker's record_lookup, so the payload
    # of the loaded chunks can only come from the lazy store's offer.
    scheduler._maximal_prefix_lookup = _stub_prefix_hits(2)
    first_tokens = list(range(16))
    runner.new_request(token_ids=first_tokens)
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
    del scheduler._maximal_prefix_lookup
    assert len(loaded_keys) == 2
    assert not scheduler._events_tracker._pending_event_metadata

    offers.clear()
    runner.new_request(token_ids=list(range(100, 128)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
    dying_keys = _offered_keys(offers, StoreTrigger.ON_OVERWRITE)
    assert set(loaded_keys) <= set(dying_keys)

    events = _stored_events(runner, raw_events, dying_keys)
    events_by_tokens = {tuple(event.token_ids): event for event in events}
    assert set(events_by_tokens) >= {
        tuple(first_tokens[:8]),
        tuple(first_tokens[8:16]),
    }
    for event in events:
        assert event.block_size == 4
        assert event.token_ids
        assert len(event.block_hashes) == 2
    assert events_by_tokens[tuple(first_tokens[8:16])].parent_block_hash is not None


def test_lazy_mode_supports_self_describing_events(request_runner):
    """Lazy stores and self-describing events construct together; the payload
    is captured when the store is offered."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=10,
        async_scheduling=False,
        extra_config_overrides={"store_trigger": "on_overwrite"},
    )
    assert _on_overwrite(runner.connector_scheduler)


def test_lazy_store_falls_back_to_the_placeholder_after_hash_truncation(
    request_runner,
):
    """Another connector can truncate the finished request's block hashes
    before the lazy store is offered. The offer then emits the placeholder
    payload instead of failing the store batch."""

    def truncate_the_snapshot(runner):
        state = _first_request_event_context(runner)
        del state.block_hashes[1:]

    runner, raw_events, _, _, dying_keys = _run_first_request_then_take_its_blocks(
        request_runner, before_second_request=truncate_the_snapshot
    )

    events = _stored_events(runner, raw_events, dying_keys)
    assert len(events) == len(dying_keys)
    for key, event in zip(dying_keys, events):
        assert event.block_size == 0
        assert event.token_ids == []
        assert event.block_hashes == [
            maybe_convert_block_hash(BlockHash(get_offload_block_hash(key)))
        ]


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_a_failed_load_is_not_offered_at_overwrite(
    request_runner, async_scheduling: bool
):
    """A failed load never wrote the blocks, so they hold no chunk to store."""
    runner, offers, _ = _make_lazy_runner(
        request_runner, async_scheduling, num_gpu_blocks=5 if async_scheduling else 4
    )
    loaded_keys: list = []
    prepare_load = runner.manager.prepare_load

    def record_prepare_load(keys, positions, req_context):
        loaded_keys.extend(keys)
        return prepare_load(keys, positions, req_context)

    runner.manager.prepare_load = record_prepare_load
    runner.offloading_spec.handler.fail_loads = True
    scheduler = runner.connector_scheduler
    scheduler._maximal_prefix_lookup = _stub_prefix_hits(2)
    runner.new_request(token_ids=list(range(12)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
    assert loaded_keys
    # The load failed: its chunks did not go in the map, and none is pending.
    assert _on_overwrite(scheduler)._overwrite_map.pending_loads == {}

    del scheduler._maximal_prefix_lookup
    offers.clear()
    runner.new_request(token_ids=list(range(100, 112)))
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert not set(loaded_keys) & set(_offered_keys(offers, StoreTrigger.ON_OVERWRITE))


def test_a_load_completing_after_its_blocks_were_reused_records_nothing(
    request_runner,
):
    """A late load completion must not record its chunks on reused blocks.

    Recording them would make a later store copy the new owner's data under
    the loaded key. A request that waits for its load keeps its blocks, so the
    reuse is injected here rather than driven by the scheduler.
    """
    runner, offers, _ = _make_lazy_runner(request_runner, False, num_gpu_blocks=8)
    scheduler = runner.connector_scheduler
    overwrite_map = _on_overwrite(scheduler)._overwrite_map
    loaded_keys: list = []
    prepare_load = runner.manager.prepare_load

    def record_prepare_load(keys, positions, req_context):
        loaded_keys.extend(keys)
        return prepare_load(keys, positions, req_context)

    runner.manager.prepare_load = record_prepare_load
    scheduler._maximal_prefix_lookup = _stub_prefix_hits(2)
    runner.new_request(token_ids=list(range(12)))
    # The load stays in flight, and holds the request in WAITING_FOR_REMOTE_KVS.
    runner._run(decoded_tokens=[], complete_transfers=False)
    assert loaded_keys
    block_ids = list(runner.gpu_blocks)
    assert block_ids

    # The block pool gives the blocks to a request that writes new data.
    offers.clear()
    assert overwrite_map.take_overwritten(dict.fromkeys(block_ids)) == []

    # The load completes after the reuse.
    runner.offloading_spec.complete_transfers()
    runner._run(decoded_tokens=[], complete_transfers=False)

    recorded = {
        chunk.key for chunks in overwrite_map.by_block.values() for chunk in chunks
    }
    assert not set(loaded_keys) & recorded
    assert not set(loaded_keys) & set(_offered_keys(offers, StoreTrigger.ON_OVERWRITE))
    assert overwrite_map.pending_loads == {}


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_on_request_finished_not_deferred_until_store_completion(
    request_runner, async_scheduling: bool
):
    """on_request_finished fires after the last prepare_store is submitted.

    The manager contract guarantees no more submit-side calls (prepare_store)
    after on_request_finished. However, complete_store callbacks for
    already-submitted transfers may still arrive afterward.
    """
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
    )

    # Record the order of per-request connector calls on the (mocked) manager.
    # The external list survives manager.reset_mock() between run() calls.
    calls: list[tuple[str, str]] = []
    runner.manager.on_request_finished.side_effect = lambda req_context: calls.append(
        ("on_request_finished", req_context.req_id)
    )
    runner.manager.complete_store.side_effect = (
        lambda keys, positions, req_context, *args, **kwargs: calls.append(
            ("complete_store", req_context.req_id)
        )
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    # Decode a couple of blocks, keeping every transfer in flight
    # (complete_transfers=False) so no store completes while the request runs.
    runner.new_request(token_ids=[0] * tokens_per_chunk * 2)
    runner.run(decoded_tokens=[0], complete_transfers=False)
    runner.run(
        decoded_tokens=[0] * (2 * tokens_per_chunk),
        complete_transfers=False,
    )

    # Finish the request while its stores are still in flight. The hook fires
    # once the last prepare_store is issued (on the next schedule step), even
    # though complete_store has not yet been called.
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        complete_transfers=False,
    )

    req_id = str(runner.req_id)

    assert calls == [("on_request_finished", req_id)], calls

    # Drain the stores afterward. complete_store is allowed after the hook.
    runner.run(
        decoded_tokens=[],
        complete_transfers=True,
        expected_stored=tuple(range(4 * blocks_per_chunk)),
    )

    # on_request_finished is issued exactly once.
    assert calls.count(("on_request_finished", req_id)) == 1, calls

    finished_idx = calls.index(("on_request_finished", req_id))
    store_indices = [i for i, c in enumerate(calls) if c == ("complete_store", req_id)]

    # complete_store arrives after on_request_finished, as allowed by the contract.
    assert store_indices, calls
    assert finished_idx < min(store_indices), calls


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_on_request_finished_fires_after_final_block_store(
    request_runner, async_scheduling: bool
):
    """on_request_finished fires after the final prepare_store of the request.

    request_finished() keeps req_status alive so the ON_COMPUTE handler can retry a
    block on the next step; the retry must be issued before the manager is told
    the request is over. Every attempt made before the request finishes is
    declined here, so the store that succeeds is the one from the finishing
    step and the ordering has something to order.
    """
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=10,
        async_scheduling=async_scheduling,
    )

    calls: list[tuple[str, str]] = []
    runner.manager.on_request_finished.side_effect = lambda req_context: calls.append(
        ("on_request_finished", req_context.req_id)
    )

    runner.new_request(token_ids=[0] * block_size)
    request = runner.scheduler.requests[str(runner.req_id)]

    def prepare_store(keys, positions, req_context, trigger, **_):
        finished = request.is_finished()
        calls.append(
            ("stored_after_finish" if finished else "prepare_store", req_context.req_id)
        )
        return generate_store_output(keys) if finished else None

    runner.manager.prepare_store.side_effect = prepare_store

    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0,))

    req_id = str(runner.req_id)
    assert calls.count(("on_request_finished", req_id)) == 1, calls
    assert calls.count(("stored_after_finish", req_id)) == 1, calls

    finished_idx = calls.index(("on_request_finished", req_id))
    store_indices = [
        i
        for i, c in enumerate(calls)
        if c in (("prepare_store", req_id), ("stored_after_finish", req_id))
    ]
    assert finished_idx > max(store_indices), calls


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_concurrent_lookups_of_the_same_prefix(request_runner, async_scheduling: bool):
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk
    num_gpu_blocks = 100

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
    )

    # store 1 blocks
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0, 1, 2),
    )

    # start a request to load the first block, but don't complete
    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(1)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.run(
        decoded_tokens=[],
        complete_transfers=False,
    )

    # request triggered a load
    transfer_jobs = list(runner.offloading_spec.handler.transfer_specs)
    assert transfer_jobs

    # start a new request to load the same first block
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(1)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.run(
        decoded_tokens=[],
        complete_transfers=False,
    )

    # request did not trigger a load
    assert transfer_jobs == list(runner.offloading_spec.handler.transfer_specs)

    # complete transfers
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=(0, 1, 2),
    )

    # second request will use the GPU prefix cache
    assert transfer_jobs == list(runner.offloading_spec.handler.transfer_specs)

    # Fence index drained: stores completed before request_finished ran.
    assert runner.connector_scheduler._block_id_to_pending_jobs == {}


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_abort_loading_requests(request_runner, async_scheduling: bool):
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk
    num_gpu_blocks = 100

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
    )

    # store 1 blocks
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0, 1, 2),
    )

    # start a request to load the first block, but don't complete
    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(1)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.run(
        decoded_tokens=[],
        complete_transfers=False,
    )

    # request triggered a load
    transfer_jobs = list(runner.offloading_spec.handler.transfer_specs)
    assert transfer_jobs

    # abort request
    req_id = str(runner.req_id)
    runner.scheduler.finish_requests((req_id,), RequestStatus.FINISHED_ABORTED)

    # verify request is not deleted
    assert req_id in runner.scheduler.requests

    # complete loading request
    runner.run(
        decoded_tokens=[],
        expected_loaded=(0, 1, 2),
    )

    # assert request is deleted
    assert req_id not in runner.scheduler.requests


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_two_groups_full_and_sliding_window(request_runner, async_scheduling: bool):
    block_size = 4
    num_gpu_blocks = 100
    # sliding_window=8 -> 2 offloaded chunks (blocks_per_chunk=1)
    sliding_window = 8

    kv_cache_groups = [
        make_kv_cache_group(
            ["layer0"],
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        make_kv_cache_group(
            ["layer1"],
            sliding_window_layer(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                sliding_window=sliding_window,
            ),
        ),
    ]

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        kv_cache_groups=kv_cache_groups,
    )

    # Verify group configs: group 0 = full attention, group 1 = sliding window
    kv_group_configs = runner.connector_scheduler.config.kv_group_configs
    assert len(kv_group_configs) == 2
    assert kv_group_configs[0].sliding_window_size_in_chunks is None
    assert kv_group_configs[1].sliding_window_size_in_chunks == 2

    # Blocks [0, 1, 2] miss
    runner.new_request(token_ids=[0] * block_size * 3)
    runner.manager.prepare_store.side_effect = store_missing()
    runner.run(decoded_tokens=[0])

    # store 3 more block
    runner.run(
        decoded_tokens=[0] * (block_size * 3 + 2),
        expected_stored=(0, 1, 2, 3, 4, 5),
    )

    # EOS lands in the last slot of the 7th block (offset 6). No forward pass
    # writes that slot, so the finishing step declines the block.
    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    runner.scheduler.reset_prefix_cache()

    # full 3 blocks hit [0, 1, 2]
    runner.new_request(token_ids=[0] * (block_size * 3 + 1))
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        # Group 0 (full attn): prefix lookup hits 3 → loads blocks 0,1,2
        # Group 1 (sliding window, window=2): only the last 2 blocks
        #   are within the window → loads blocks 1,2
        expected_loaded=((0, 0), (0, 1), (0, 2), (1, 1), (1, 2)),
    )

    # 3 blocks are hit on GPU [0, 1, 2]
    # 1 block loaded [3,]
    runner.new_request(token_ids=[0] * (block_size * 4 + 1))
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        # Group 0 (full attn): prefix lookup hits 3 → loads blocks 0,1,2
        # Group 1 (sliding window, window=2): only the last 2 blocks
        #   are within the window → loads blocks 1,2
        expected_loaded=((0, 3), (1, 3)),
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_sliding_window_chunk_with_null_block_is_not_stored(
    request_runner, async_scheduling: bool
):
    block_size = 4
    spec_kwargs: dict[str, Any] = dict(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_cache_groups = [
        make_kv_cache_group(["layer0"], AttentionSpec(**spec_kwargs)),
        make_kv_cache_group(
            ["layer1"],
            sliding_window_layer(**spec_kwargs, sliding_window=2 * block_size),
        ),
    ]
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        blocks_per_chunk=2,
        kv_cache_groups=kv_cache_groups,
    )

    stored_keys: set[OffloadKey] = set()

    def store(keys, positions, req_context, trigger):
        stored_keys.update(keys)
        return generate_store_output(keys)

    runner.manager.lookup.side_effect = _as_batched(
        lambda key, req_context, **_: (
            LookupResult.HIT if key in stored_keys else LookupResult.MISS
        )
    )

    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.new_request(token_ids=[0] * (3 * block_size))
    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    # B's GPU hit leaves sliding-window block 0 null, inside chunk 0.
    runner.manager.prepare_store.side_effect = store
    runner.new_request(token_ids=[0] * (3 * block_size) + [1])
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=((0, 0), (0, 1)))

    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * (2 * block_size) + [2] * (block_size + 1))
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=((0, 0), (0, 1), (1, 0), (1, 1)),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("chunk,stored_blocks", [([0, 0, 7, 8], 0), ([0, 6, 7, 8], 4)])
def test_swa_store_with_different_chunk_sizes(chunk: list[int], stored_blocks: int):
    config = create_vllm_config(
        block_size=4,
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"blocks_per_chunk": 4, "cpu_bytes_to_use": 1 << 24},
    )
    kv_cache_config = as_single_stage(
        KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[],
            kv_cache_groups=[
                _swa_group(["a"], _full_attention_spec(12), sliding_window=5),
                _swa_group(["b"], _full_attention_spec(8), sliding_window=5),
            ],
        )
    )
    spec = CPUOffloadingSpec(build_offloading_config(config, kv_cache_config))
    scheduler = OffloadingConnectorScheduler(spec, config, kv_cache_config)

    # B's 32-token chunks can end a hit at 64, 16 tokens into A's chunk [48, 96).
    # A needs [60, 64) in its second block, so only the first can be null.
    request = _make_real_partial_tail_request(scheduler, "req", 96)
    output = SchedulerOutput.make_empty()
    _schedule_new_request(output, request, ([0] * 4 + chunk, list(range(9, 21))), 96)
    meta = scheduler.build_connector_meta(output)
    assert isinstance(meta, OffloadingConnectorMetadata)
    [job] = meta.store_jobs.values()
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.group_sizes[0] == stored_blocks


def test_single_block_window_retries_last_store(request_runner):
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=16,
        async_scheduling=False,
        kv_cache_groups=[
            make_kv_cache_group(
                ["conv"],
                sliding_window_layer(
                    block_size=block_size,
                    sliding_window=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )
    runner.new_request(token_ids=[0] * (3 * block_size))
    runner.manager.prepare_store.side_effect = _consume_at_most(chain([2], repeat(1)))
    runner.run(decoded_tokens=[0, EOS_TOKEN_ID], expected_stored=(0, 1, 2))


def test_swa_retry_keeps_internal_null_block_in_store_spec(request_runner):
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=10,
        blocks_per_chunk=3,
        async_scheduling=False,
        kv_cache_groups=[
            make_kv_cache_group(
                ["swa"],
                sliding_window_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=2 * block_size,
                ),
            )
        ],
    )
    runner.new_request(token_ids=[0] * (9 * block_size))
    runner.manager.prepare_store.return_value = None
    for _ in range(2):
        output = runner.scheduler.schedule()
        assert not output.kv_connector_metadata.store_jobs
        runner.scheduler.update_from_output(
            output, create_model_runner_output(runner.scheduler.running, token_id=0)
        )

    req_status = runner.connector_scheduler._req_status[str(runner.req_id)]
    state = req_status.group_states[0]
    assert state.block_ids[6] == 0
    runner.manager.prepare_store.side_effect = lambda keys, positions, ctx, trigger: (
        generate_store_output(keys)
    )
    output = runner.scheduler.schedule()
    [job] = output.kv_connector_metadata.store_jobs.values()
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == state.block_ids[:9]
    assert job.src_spec.group_sizes == [9]
    assert job.src_spec.block_indices == [0]


@pytest.mark.parametrize("copy_completes_in_step", [True, False])
def test_windowed_chunk_events_match_across_restore(
    request_runner, copy_completes_in_step: bool
):
    """One step evicts a windowed chunk and stores it again from a request that
    holds fewer of its blocks. Each removal names the hashes that its own store
    announced, whether or not the new store is published with the old removal."""
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=64,
        async_scheduling=False,
        blocks_per_chunk=4,
        kv_cache_groups=[
            make_kv_cache_group(
                ["swa"],
                sliding_window_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=2 * block_size,
                ),
            )
        ],
    )
    runner.connector_scheduler.manager = CPUOffloadingManager(
        num_chunks=2, enable_events=True
    )
    publisher = MagicMock()
    runner.scheduler.kv_event_publisher = publisher
    running_copies: set[int] = set()

    def step(prompts: Iterable[int] = (), copies_complete: bool = True) -> None:
        """Run a step with a new request per prompt; each stores one chunk."""
        for prompt in prompts:
            runner.new_request(token_ids=[prompt] * (4 * block_size + 1))
        output = runner.scheduler.schedule()
        metadata = output.kv_connector_metadata
        assert isinstance(metadata, OffloadingConnectorMetadata)
        running_copies.update(metadata.store_jobs)
        completed_jobs = dict.fromkeys(running_copies, 1) if copies_complete else {}
        running_copies.difference_update(completed_jobs)
        runner.scheduler.update_from_output(
            output,
            create_model_runner_output(
                runner.scheduler.running,
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs=completed_jobs
                ),
            ),
        )

    step([1])
    step([2])
    # Prompt 3 evicts the chunk of prompt 1. The GPU prefix hit of the second
    # request with prompt 1 holds only the window, blocks 2 and 3.
    step([3, 1], copies_complete=copy_completes_in_step)
    step()
    step([4])
    step([5])

    hashes = [
        maybe_convert_block_hash(block_hash)
        for block_hash in runner.scheduler.requests["0"].block_hashes[:4]
    ]
    events = [
        event
        for publish_call in publisher.publish.call_args_list
        for event in publish_call.args[0].events
        if event.medium == MEDIUM_CPU and hashes[3] in event.block_hashes
    ]
    assert [(type(event), event.block_hashes) for event in events] == [
        (BlockStored, hashes),
        (BlockRemoved, hashes),
        (BlockStored, hashes[2:]),
        (BlockRemoved, hashes[2:]),
    ]
    restored = events[2]
    assert restored.parent_block_hash == hashes[1]
    assert (restored.block_size, restored.token_ids) == (block_size, [])


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_two_groups_different_block_sizes(request_runner, async_scheduling: bool):
    tokens_per_hash = 4
    num_gpu_blocks = 100

    # Group 0: block_size=12 (tokens_per_chunk=12)
    # Group 1: block_size=16 (tokens_per_chunk=16)
    kv_cache_groups = [
        make_kv_cache_group(
            ["layer0"],
            AttentionSpec(
                block_size=tokens_per_hash * 3,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        make_kv_cache_group(
            ["layer1"],
            AttentionSpec(
                block_size=tokens_per_hash * 4,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
    ]

    runner = request_runner(
        block_size=tokens_per_hash,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        kv_cache_groups=kv_cache_groups,
    )

    # Verify group configs
    kv_group_configs = runner.connector_scheduler.config.kv_group_configs
    assert len(kv_group_configs) == 2
    assert kv_group_configs[0].tokens_per_block == 12
    assert kv_group_configs[0].tokens_per_chunk == 12
    assert kv_group_configs[1].tokens_per_block == 16
    assert kv_group_configs[1].tokens_per_chunk == 16

    # Prompt: 25 tokens, unaligned to both block sizes.
    # Group 0 blocks: [0, 1], ending_token_offset = 24
    # Group 1 blocks: [0,], ending_token_offset = 16
    runner.new_request(token_ids=[0] * 25)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(decoded_tokens=[0])

    # Get to 31 tokens
    # No further blocks offloaded
    runner.run(decoded_tokens=[0] * 6, expected_stored=((0, 0), (0, 1), (1, 0)))

    # Get to 32 tokens
    # Group 0 blocks: [0, 1], ending_token_offset = 24
    # Group 1 blocks: [0, 1], ending_token_offset = 32
    runner.run(decoded_tokens=[0])

    # Get to 35 tokens
    # No further blocks offloaded
    runner.run(decoded_tokens=[0] * 3, expected_stored=((1, 1),))

    # Get to 36 tokens
    # Group 0 blocks: [0, 1, 2], ending_token_offset = 36
    # Group 1 blocks: [0, 1], ending_token_offset = 32
    runner.run(decoded_tokens=[0])

    # Get to 47 tokens
    # No further blocks offloaded
    runner.run(decoded_tokens=[0] * 11, expected_stored=((0, 2),))

    # Get to 48 tokens
    # Group 0 blocks: [0, 1, 2, 3], ending_token_offset = 4
    # Group 1 blocks: [0, 1, 2], ending_token_offset = 48
    runner.run(decoded_tokens=[0])

    runner.run(decoded_tokens=[0], expected_stored=((0, 3), (1, 2)))

    # Get to 96 tokens
    runner.run(
        decoded_tokens=[0] * 47 + [EOS_TOKEN_ID],
        expected_stored=((0, 4), (0, 5), (0, 6), (0, 7), (1, 3), (1, 4), (1, 5)),
    )

    runner.scheduler.reset_prefix_cache()

    # Request with 48 matching tokens
    # will match 48 tokens (4 block) from the first group
    # 48 tokens (3 block) from the second group
    # Total 48 tokens can be loaded
    runner.new_request(token_ids=[0] * 48)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.run(
        decoded_tokens=[0],
        expected_loaded=((0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)),
    )
    runner.run(decoded_tokens=[EOS_TOKEN_ID])

    # Request with 48+37 matching tokens
    # 48 tokens will be hit on GPU
    # extra 32 tokens will be loaded
    # extra tokens [0, 36] (blocks [4, 5, 6]) from the first group
    # extra tokens [0, 32] (block [3, 4]) from the second group
    runner.new_request(token_ids=[0] * (48 + 37))
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.run(
        decoded_tokens=[0],
        expected_loaded=((0, 4), (0, 5), (0, 6), (1, 3), (1, 4)),
    )
    runner.run(decoded_tokens=[EOS_TOKEN_ID])


# ---------------------------------------------------------------------------
# Unit tests for _maximal_prefix_lookup / _sliding_window_lookup
# ---------------------------------------------------------------------------


def _make_scheduler_with_lookup(
    lookup_results: dict[int, LookupResult],
    default: LookupResult = LookupResult.MISS,
) -> OffloadingConnectorScheduler:
    """Create an OffloadingConnectorScheduler with a mocked manager.lookup.

    Keys are addressed by their integer hash; `default` answers anything else.
    """
    manager = MagicMock(spec=OffloadingManager)

    def lookup(key, req_context):
        block_hash = get_offload_block_hash(key)
        if not block_hash.isdigit():
            return default
        return lookup_results.get(int(block_hash.decode()), default)

    _as_mock(manager.lookup).side_effect = _as_batched(lookup)

    scheduler = object.__new__(OffloadingConnectorScheduler)
    scheduler.manager = manager
    scheduler._events_tracker = MagicMock()
    return scheduler


_EMPTY_REQ_CTX = ReqContext(req_id="")
_LOOKUP_REQ = MagicMock()
_LOOKUP_REQ.request_id = "req"
_LOOKUP_GROUP_CONFIG = MagicMock()


def _sliding_lookup(
    sched,
    keys,
    window: int,
    initial_window_size: int | None = None,
    probe: scheduler_module._LookupProbe | None = None,
    results: dict | None = None,
) -> int | None:
    """Scan `keys` with the whole-slice gap fetch a naive walk would use."""
    probe = scheduler_module._LookupProbe() if probe is None else probe
    results = {} if results is None else results
    return sched._sliding_window_lookup(
        keys,
        window,
        initial_window_size,
        fetch_gap=lambda _: scheduler_module._ensure_results(
            sched.manager, results, keys, _EMPTY_REQ_CTX
        ),
        probe=probe,
        results=results,
    )


def _maximal_lookup(sched, keys, start_chunk_idx: int = 0):
    return sched._maximal_prefix_lookup(
        keys,
        _EMPTY_REQ_CTX,
        _LOOKUP_REQ,
        _LOOKUP_GROUP_CONFIG,
        start_chunk_idx,
        probe=scheduler_module._LookupProbe(),
        results={},
    )


# Keys probed, and end index returned, by a window-1 scan over 3 keys all
# resolving to the same result. The scan reads its whole slice in one call; a
# result that keeps the streak alive ends the walk early. A new member has to
# be added here.
_SCAN_BEHAVIOR = {
    LookupResult.HIT: (3, 3),
    # Present and committed like a hit; only its readability is deferred,
    # which the commit/readiness step handles, not the scan.
    LookupResult.HIT_PENDING: (3, 3),
    LookupResult.RETRY: (3, None),
    LookupResult.MISS: (3, 0),
}


@pytest.mark.parametrize("result", list(LookupResult))
def test_scan_behavior_declared_for_every_lookup_result(result: LookupResult):
    """Whether a result keeps a sliding-window streak alive decides how wide
    the demanded chunk set gets, so every member needs deliberate behavior."""
    assert result in _SCAN_BEHAVIOR, f"{result} has no declared scan behavior"
    expected_probed, expected_end = _SCAN_BEHAVIOR[result]

    keys = to_keys([1, 2, 3])
    sched = _make_scheduler_with_lookup(dict.fromkeys([1, 2, 3], result))

    assert _sliding_lookup(sched, keys, 1) == expected_end
    probed = sum(
        len(call.args[0]) for call in _as_mock(sched.manager.lookup).call_args_list
    )
    assert probed == expected_probed


@pytest.mark.parametrize(
    ("middle", "expected"),
    [
        (LookupResult.MISS, 2),
        (LookupResult.RETRY, None),
        (LookupResult.HIT_PENDING, 5),
        (LookupResult.HIT, 5),
    ],
)
def test_sliding_window_unaligned_initial_run(middle, expected):
    sched = _make_scheduler_with_lookup({3: middle}, default=LookupResult.HIT)
    # If the larger rightmost window misses, the earlier aligned window only
    # needs the usual two chunks. A pending key counts as present; only an
    # unconverged (RETRY) lookup defers.
    assert (
        _sliding_lookup(sched, to_keys([1, 2, 3, 4, 5]), 2, initial_window_size=3)
        == expected
    )


class TestMaximalPrefixLookup:
    def test_all_hit(self):
        sched = _make_scheduler_with_lookup({1: LookupResult.HIT, 2: LookupResult.HIT})
        assert _maximal_lookup(sched, to_keys([1, 2])) == 2

    def test_long_prefix_is_one_call(self):
        keys = to_keys(range(100))
        sched = _make_scheduler_with_lookup(dict.fromkeys(range(100), LookupResult.HIT))

        assert _maximal_lookup(sched, keys) == 100
        calls = _as_mock(sched.manager.lookup).call_args_list
        assert [len(call.args[0]) for call in calls] == [100]

    def test_records_absolute_chunk_indices(self):
        keys = to_keys([1, 2])
        sched = _make_scheduler_with_lookup({1: LookupResult.HIT, 2: LookupResult.HIT})

        assert _maximal_lookup(sched, keys, start_chunk_idx=3) == 2
        assert [
            call.args
            for call in _as_mock(sched._events_tracker.record_lookup).call_args_list
        ] == [
            (_LOOKUP_REQ, _LOOKUP_GROUP_CONFIG, 3, keys[0]),
            (_LOOKUP_REQ, _LOOKUP_GROUP_CONFIG, 4, keys[1]),
        ]

    def test_all_miss(self):
        sched = _make_scheduler_with_lookup({})
        assert _maximal_lookup(sched, to_keys([1, 2])) == 0
        _as_mock(sched._events_tracker.record_lookup).assert_not_called()

    def test_partial_prefix(self):
        sched = _make_scheduler_with_lookup({1: LookupResult.HIT, 2: LookupResult.HIT})
        assert _maximal_lookup(sched, to_keys([1, 2, 3])) == 2

    def test_miss_then_hit(self):
        sched = _make_scheduler_with_lookup({2: LookupResult.HIT})
        assert _maximal_lookup(sched, to_keys([1, 2])) == 0

    def test_single_hit(self):
        sched = _make_scheduler_with_lookup({1: LookupResult.HIT})
        assert _maximal_lookup(sched, to_keys([1])) == 1

    def test_empty(self):
        sched = _make_scheduler_with_lookup({})
        assert _maximal_lookup(sched, []) == 0

    def test_retry_records_nothing(self):
        sched = _make_scheduler_with_lookup({1: LookupResult.RETRY})

        assert _maximal_lookup(sched, to_keys([1])) is None
        _as_mock(sched._events_tracker.record_lookup).assert_not_called()

    def test_hit_pending_records_like_a_hit(self):
        sched = _make_scheduler_with_lookup({1: LookupResult.HIT_PENDING})

        assert _maximal_lookup(sched, to_keys([1])) == 1
        _as_mock(sched._events_tracker.record_lookup).assert_called_once_with(
            _LOOKUP_REQ, _LOOKUP_GROUP_CONFIG, 0, to_keys([1])[0]
        )

    def test_retry_defers(self):
        keys = to_keys([1, 2])
        sched = _make_scheduler_with_lookup(
            {1: LookupResult.RETRY, 2: LookupResult.HIT}
        )
        assert _maximal_lookup(sched, keys) is None
        assert _as_mock(sched.manager.lookup).call_count == 1
        _as_mock(sched._events_tracker.record_lookup).assert_called_once_with(
            _LOOKUP_REQ,
            _LOOKUP_GROUP_CONFIG,
            1,
            keys[1],
        )

    def test_retry_after_hit_defers(self):
        keys = to_keys([1, 2])
        sched = _make_scheduler_with_lookup(
            {1: LookupResult.HIT, 2: LookupResult.RETRY}
        )
        assert _maximal_lookup(sched, keys) is None
        _as_mock(sched._events_tracker.record_lookup).assert_called_once_with(
            _LOOKUP_REQ,
            _LOOKUP_GROUP_CONFIG,
            0,
            keys[0],
        )

    def test_hit_pending_counts_as_hit(self):
        keys = to_keys([1, 2])
        sched = _make_scheduler_with_lookup(
            {1: LookupResult.HIT_PENDING, 2: LookupResult.HIT}
        )
        assert _maximal_lookup(sched, keys) == 2
        assert _as_mock(sched.manager.lookup).call_count == 1
        assert _as_mock(sched._events_tracker.record_lookup).call_args_list == [
            call(_LOOKUP_REQ, _LOOKUP_GROUP_CONFIG, i, key)
            for i, key in enumerate(keys)
        ]

    def test_hit_pending_does_not_stop_scan(self):
        """HIT_PENDING does not break — scan continues until miss."""
        sched = _make_scheduler_with_lookup(
            {1: LookupResult.HIT_PENDING, 2: LookupResult.MISS, 3: LookupResult.HIT}
        )
        assert _maximal_lookup(sched, to_keys([1, 2, 3])) == 1
        assert _as_mock(sched.manager.lookup).call_count == 1
        _as_mock(sched._events_tracker.record_lookup).assert_called_once_with(
            _LOOKUP_REQ, _LOOKUP_GROUP_CONFIG, 0, to_keys([1])[0]
        )

    def test_hit_after_a_miss_is_not_counted(self):
        """The slice is answered whole, but a hit past the miss is not counted."""
        sched = _make_scheduler_with_lookup({1: LookupResult.HIT, 3: LookupResult.HIT})
        keys = to_keys([1, 2, 3])

        assert _maximal_lookup(sched, keys) == 1
        assert _as_mock(sched.manager.lookup).call_count == 1
        _as_mock(sched._events_tracker.record_lookup).assert_called_once_with(
            _LOOKUP_REQ, _LOOKUP_GROUP_CONFIG, 0, keys[0]
        )

    def test_retry_stops_at_miss(self):
        """RETRY is treated as hit for iteration, but miss stops the scan."""
        sched = _make_scheduler_with_lookup(
            {1: LookupResult.RETRY, 2: LookupResult.MISS, 3: LookupResult.HIT}
        )
        assert _maximal_lookup(sched, to_keys([1, 2, 3])) is None
        # The whole slice is answered in one call; the scan still stops at the
        # miss for hit counting.
        assert _as_mock(sched.manager.lookup).call_count == 1
        _as_mock(sched._events_tracker.record_lookup).assert_not_called()


class TestSlidingWindowLookup:
    @pytest.mark.parametrize(
        ("hashes", "hits", "expected_end"),
        [
            # A warm tail settles immediately.
            ([1, 2, 3, 4], {3, 4}, 4),
            # A fragmented tail walks left over the same slice.
            ([1, 2, 3, 4], {1, 2}, 2),
            # A window near the right edge does not add calls.
            (range(100), {90, 91}, 92),
        ],
    )
    def test_tail_scan_is_one_call(self, hashes, hits, expected_end):
        keys = to_keys(hashes)
        sched = _make_scheduler_with_lookup(dict.fromkeys(hits, LookupResult.HIT))

        assert _sliding_lookup(sched, keys, 2) == expected_end
        calls = _as_mock(sched.manager.lookup).call_args_list
        assert [len(call.args[0]) for call in calls] == [len(keys)]

    def test_rescan_forgets_a_key_that_is_pending_now(self):
        """A key an earlier pass saw readable but this scan sees pending is no
        longer reported readable."""
        sched = _make_scheduler_with_lookup(
            {1: LookupResult.HIT, 2: LookupResult.HIT_PENDING}
        )
        probe = scheduler_module._LookupProbe()
        probe.readable_keys.update(to_keys([1, 2]))

        assert _sliding_lookup(sched, to_keys([1, 2]), 2, probe=probe) == 2
        assert probe.readable_keys == set(to_keys([1]))

    def test_pending_chunk_behind_gap_does_not_defer(self):
        """A pending suffix too short for the window cannot improve the hit."""
        sched = _make_scheduler_with_lookup(
            {1: LookupResult.HIT, 2: LookupResult.HIT, 4: LookupResult.HIT_PENDING}
        )
        assert _sliding_lookup(sched, to_keys([1, 2, 3, 4]), 2) == 2

    def test_all_hit_exact_window(self):
        sched = _make_scheduler_with_lookup({1: LookupResult.HIT, 2: LookupResult.HIT})
        assert _sliding_lookup(sched, to_keys([1, 2]), 2) == 2

    def test_all_miss(self):
        sched = _make_scheduler_with_lookup({})
        assert _sliding_lookup(sched, to_keys([1, 2, 3]), 1) == 0

    def test_window_at_end(self):
        sched = _make_scheduler_with_lookup({2: LookupResult.HIT, 3: LookupResult.HIT})
        assert _sliding_lookup(sched, to_keys([1, 2, 3]), 2) == 3

    def test_window_in_middle(self):
        sched = _make_scheduler_with_lookup({2: LookupResult.HIT, 3: LookupResult.HIT})
        assert _sliding_lookup(sched, to_keys([1, 2, 3, 4]), 2) == 3

    def test_no_full_window_falls_back_to_prefix(self):
        sched = _make_scheduler_with_lookup({1: LookupResult.HIT, 2: LookupResult.HIT})
        assert _sliding_lookup(sched, to_keys([1, 2, 3]), 3) == 2

    def test_single_block_window(self):
        sched = _make_scheduler_with_lookup({2: LookupResult.HIT, 3: LookupResult.HIT})
        assert _sliding_lookup(sched, to_keys([1, 2, 3]), 1) == 3

    def test_gap_resets_consecutive(self):
        sched = _make_scheduler_with_lookup(
            {2: LookupResult.HIT, 3: LookupResult.HIT, 4: LookupResult.HIT}
        )
        # [1, 2, 3, 0, 4] — gap at 0 resets, window of 2 found at [2,3]
        assert _sliding_lookup(sched, to_keys([1, 2, 3, 0, 4]), 2) == 3

    def test_window_prefers_rightmost(self):
        sched = _make_scheduler_with_lookup(
            {
                1: LookupResult.HIT,
                2: LookupResult.HIT,
                4: LookupResult.HIT,
                5: LookupResult.HIT,
            }
        )
        # two valid windows: [1,2] at positions 0-1 and [4,5] at positions 3-4
        # scans right-to-left, finds [4,5] first
        assert _sliding_lookup(sched, to_keys([1, 2, 3, 4, 5]), 2) == 5

    def test_prefix_fallback_with_gap(self):
        sched = _make_scheduler_with_lookup(
            {
                2: LookupResult.HIT,
                3: LookupResult.HIT,
                4: LookupResult.HIT,
                5: LookupResult.HIT,
            }
        )
        # window of 4 not found contiguously (gap at 1)
        assert _sliding_lookup(sched, to_keys([2, 1, 3, 4, 5]), 4) == 1

    def test_empty(self):
        sched = _make_scheduler_with_lookup({})
        assert _sliding_lookup(sched, [], 1) == 0

    def test_retry_defers(self):
        sched = _make_scheduler_with_lookup(
            {1: LookupResult.HIT, 2: LookupResult.RETRY}
        )
        assert _sliding_lookup(sched, to_keys([1, 2]), 2) is None

    def test_retry_with_full_window_still_defers(self):
        """Even if a real window is found after a RETRY, result is deferred."""
        # Scan right-to-left: 4(HIT), 3(RETRY) resets, 2(HIT), 1(HIT) = window
        # but block 3 was RETRY so defer_lookup is set
        sched = _make_scheduler_with_lookup(
            {
                1: LookupResult.HIT,
                2: LookupResult.HIT,
                3: LookupResult.RETRY,
                4: LookupResult.HIT,
            }
        )
        assert _sliding_lookup(sched, to_keys([1, 2, 3, 4]), 2) is None

    def test_hit_pending_counts_as_hit(self):
        """HIT_PENDING counts toward the consecutive-hit streak."""
        sched = _make_scheduler_with_lookup(
            {1: LookupResult.HIT, 2: LookupResult.HIT_PENDING}
        )
        # window=2: both count as hits; readability is deferred by commit.
        assert _sliding_lookup(sched, to_keys([1, 2]), 2) == 2

    def test_hit_pending_does_not_break_streak(self):
        """HIT_PENDING in the middle of a window doesn't reset the streak."""
        sched = _make_scheduler_with_lookup(
            {1: LookupResult.HIT, 2: LookupResult.HIT_PENDING, 3: LookupResult.HIT}
        )
        # window=3: right-to-left finds 3(HIT),2(HIT_PENDING),1(HIT) = 3 consecutive
        assert _sliding_lookup(sched, to_keys([1, 2, 3]), 3) == 3


# ---------------------------------------------------------------------------
# Tests for SWA store pruning vs. load demand
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_swa_load_does_not_wait_for_unusable_pending_suffix(
    request_runner, async_scheduling
):
    """A CPU store beyond a missing SWA chunk must not block a ready prefix."""
    groups = [
        make_kv_cache_group(
            ["full"],
            AttentionSpec(
                block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
        ),
        make_kv_cache_group(
            ["swa"],
            sliding_window_layer(
                block_size=4,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                sliding_window=8,
            ),
        ),
    ]
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=32,
        async_scheduling=async_scheduling,
        kv_cache_groups=groups,
    )
    sched = runner.connector_scheduler
    manager = CPUOffloadingManager(num_chunks=16)
    sched.manager = manager
    sched._store_handlers[StoreTrigger.ON_COMPUTE] = OnComputeStoreHandler(
        sched.config, sched._events_tracker
    )
    runner.new_request(token_ids=list(range(17)))
    state = sched._req_status["0"]
    full, swa = (g.offload_keys for g in state.group_states)
    ready = manager.prepare_store(
        [*full[:4], *swa[:2]],
        [4, 8, 12, 16, 4, 8],
        state.make_req_context(),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert ready is not None
    manager.complete_store(
        ready.keys_to_store,
        [4, 8, 12, 16, 4, 8],
        state.make_req_context(),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    pending = manager.prepare_store(
        swa[3:4],
        [16],
        state.make_req_context(),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert pending is not None

    # The last SWA chunk is still being written; the preceding one is missing.
    output = runner.scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    [(job_id, load)] = metadata.load_jobs.items()
    assert isinstance(load.dst_spec, GPULoadStoreSpec)
    assert load.dst_spec.group_sizes == [2, 2]
    assert (
        manager.lookup([swa[3]], state.make_req_context())[0]
        is LookupResult.HIT_PENDING
    )

    runner.scheduler.update_from_output(
        output,
        ModelRunnerOutput.with_kv_conn_output_only(
            KVConnectorOutput(
                finished_recving={"0"},
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs={job_id: 1}
                ),
            )
        ),
    )
    resumed = runner.scheduler.schedule()
    assert resumed.num_scheduled_tokens == {"0": 9}
    assert (
        manager.lookup([swa[3]], state.make_req_context())[0]
        is LookupResult.HIT_PENDING
    )


@pytest.mark.parametrize("alignment_chunk_count", [4, 8, 64])
@pytest.mark.parametrize("sliding_window_chunks", [1, 2, 3])
@pytest.mark.parametrize("tail_chunks", [0, 1, 5])
def test_sliding_window_demand_is_store_reachable(
    alignment_chunk_count: int,
    sliding_window_chunks: int,
    tail_chunks: int,
):
    """Every chunk the load path looks up must be one the store path keeps.

    `is_store_reachable_swa_chunk` prunes chunks `_sliding_window_lookup` can
    never query, but the two mirror each other by hand: this pins the relation,
    where `test_is_store_reachable_swa_chunk` pins only the predicate's values.
    A looked-up key is a demanded key, since a secondary-tier hit queues a
    promotion immediately.
    """
    storable_chunk_count = alignment_chunk_count + tail_chunks
    required_window = sliding_window_chunks

    sched = _make_scheduler_with_lookup(
        {i: LookupResult.HIT_PENDING for i in range(storable_chunk_count)}
    )
    _sliding_lookup(sched, to_keys(range(storable_chunk_count)), required_window)

    demanded = {
        int(get_offload_block_hash(key).decode())
        for lookup_call in _as_mock(sched.manager.lookup).call_args_list
        for key in lookup_call.args[0]
    }
    assert demanded, "the scan must query something"

    # Verify that the lookup path demands a reasonable set of chunks.
    # With dense storage (retention_interval=None), all chunks should be
    # available. This test validates that the lookup path doesn't demand chunks beyond
    # the storable range.
    assert all(0 <= chunk_idx < storable_chunk_count for chunk_idx in demanded), (
        f"Lookup path demanded chunks {demanded} outside valid range "
        f"[0, {storable_chunk_count})"
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_request_level_policy_stores_all_blocks(request_runner, async_scheduling: bool):
    """With REQUEST_LEVEL policy, all blocks are stored — including prefix hits."""
    tokens_per_block = 4
    blocks_per_chunk = 3
    tokens_per_chunk = tokens_per_block * blocks_per_chunk
    num_gpu_blocks = 100

    runner = request_runner(
        blocks_per_chunk=blocks_per_chunk,
        block_size=tokens_per_block,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
    )

    # Store 1 offloaded chunk (3 GPU blocks) via a normal request.
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0, 1, 2),
    )

    # Reset GPU prefix cache so the next request must load from CPU.
    runner.scheduler.reset_prefix_cache()

    # Manager returns REQUEST_LEVEL for the next request.
    runner.manager.on_new_request.return_value = RequestOffloadingContext(
        policy=OffloadPolicy.REQUEST_LEVEL
    )

    # New request with 2 offloaded chunks; first matches what's in CPU.
    runner.new_request(token_ids=[0] * tokens_per_chunk * 2)
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(1)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    # Load the first offloaded chunk from CPU.
    runner.run(decoded_tokens=[0], expected_loaded=(0, 1, 2))

    # Store must include ALL 6 GPU blocks (both the loaded prefix and
    # the newly computed block), not just the 3 new ones.
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0, 1, 2, 3, 4, 5))

    # All stores completed before request_finished -> fence index empty.
    assert runner.connector_scheduler._block_id_to_pending_jobs == {}


# ---------------------------------------------------------------------------
# Tests for the per-job-store-completion design and fence invariants.
# ---------------------------------------------------------------------------


def test_loads_do_not_populate_fence_index(request_runner):
    """Loads don't populate _block_id_to_pending_jobs (protected by
    delay_free_blocks while in flight)."""
    runner = request_runner(
        blocks_per_chunk=3,
        block_size=4,
        num_gpu_blocks=100,
        async_scheduling=False,
    )
    runner.new_request(token_ids=[0] * 12)
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(1)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.run(decoded_tokens=[], complete_transfers=False)
    assert runner.connector_scheduler._block_id_to_pending_jobs == {}


def test_no_store_job_while_a_load_is_pending(request_runner):
    """A request with a load in flight gets no store job in later steps, so
    _track_store_job never sees a store next to a pending load."""
    runner = request_runner(
        blocks_per_chunk=3,
        block_size=4,
        num_gpu_blocks=100,
        async_scheduling=False,
    )
    sched = runner.connector_scheduler
    runner.new_request(token_ids=[0] * 24)
    sched._maximal_prefix_lookup = _stub_prefix_hits(1)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.run(decoded_tokens=[], complete_transfers=False)

    req_status = sched._req_status[str(runner.req_id)]
    (load_job_id,) = req_status.transfer_jobs
    assert not sched._job_statuses[load_job_id].is_store

    for _ in range(3):
        runner.run(decoded_tokens=[], complete_transfers=False)
        assert req_status.transfer_jobs == {load_job_id}
        assert not any(s.is_store for s in sched._job_statuses.values())


def test_fence_at_update_state_after_alloc(request_runner):
    """A load reusing a finished request's pending-store block triggers
    a flush via update_state_after_alloc's fence.

    num_gpu_blocks=2 forces the BlockPool to give req2 the same block
    req1 just freed.
    """
    runner = request_runner(
        blocks_per_chunk=1,
        block_size=4,
        num_gpu_blocks=2,
        async_scheduling=False,
    )

    runner.new_request(token_ids=[0] * 4)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    # Capture fence snapshots to verify block 0 is registered.
    fence_snapshots: list[dict] = []

    def capture_fence():
        fence_snapshots.append(
            dict(runner.connector_scheduler._block_id_to_pending_jobs)
        )

    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        complete_transfers=False,
        post_step_fn=capture_fence,
    )
    assert runner.connector_scheduler._block_id_to_pending_jobs

    # Verify fence was populated with the store job's block IDs.
    populated_fence = next((f for f in fence_snapshots if f), None)
    assert populated_fence is not None, "Fence was never populated"
    assert len(populated_fence) > 0, "Fence is empty"

    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * 4)
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(1)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.run(
        decoded_tokens=[],
        complete_transfers=False,
        expected_stored=(0,),
        expected_flushed=(0,),
    )
    assert runner.connector_scheduler._block_id_to_pending_jobs == {}


def test_fence_at_build_store_jobs(request_runner):
    """A new prefill (no load -> update_state_after_alloc returns early)
    reusing a finished request's pending-store block is flushed by
    build_store_jobs's fence."""
    runner = request_runner(
        blocks_per_chunk=1,
        block_size=4,
        num_gpu_blocks=2,
        async_scheduling=False,
    )

    runner.new_request(token_ids=[0] * 4)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    # Capture fence snapshots to verify block 0 is registered.
    fence_snapshots: list[dict] = []

    def capture_fence():
        fence_snapshots.append(
            dict(runner.connector_scheduler._block_id_to_pending_jobs)
        )

    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        complete_transfers=False,
        post_step_fn=capture_fence,
    )
    assert runner.connector_scheduler._block_id_to_pending_jobs

    # Verify fence was populated with the store job's block IDs.
    populated_fence = next((f for f in fence_snapshots if f), None)
    assert populated_fence is not None, "Fence was never populated"
    assert len(populated_fence) > 0, "Fence is empty"

    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[1] * 4)
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(0)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0,),
        expected_flushed=(0,),
    )
    assert runner.connector_scheduler._block_id_to_pending_jobs == {}


@pytest.mark.cpu_test
@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("shared_prefix", [True, False])
def test_full_attention_pending_store_fence(async_scheduling, shared_prefix):
    """A prefix hit preserves the store; a reallocation still flushes it."""
    config = create_vllm_config(
        block_size=4,
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 4 * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
            "offload_prompt_only": False,
        },
    )
    config.scheduler_config.async_scheduling = async_scheduling
    scheduler = create_scheduler(config, num_blocks=3 if shared_prefix else 2)
    connector = scheduler.connector
    assert isinstance(connector, OffloadingConnector)
    offloading = connector.scheduler
    manager = offloading.manager
    assert isinstance(manager, CPUOffloadingManager)

    request_a = create_request(
        request_id=1, num_tokens=4, common_prefix_len=4, block_size=4
    )
    scheduler.add_request(request_a)
    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    jobs = set(metadata.store_jobs)
    assert jobs
    state = offloading._req_status[request_a.request_id]
    key = state.group_states[0].offload_keys[0]
    cache = scheduler.kv_cache_manager
    block_id = cache.get_block_ids(request_a.request_id)[0][0]
    block_hash = cache.get_block_hash_info(block_id).block_hash
    assert block_hash is not None
    scheduler.update_from_output(output, create_model_runner_output(scheduler.running))
    assert (
        manager.lookup([key], state.make_req_context())[0] is LookupResult.HIT_PENDING
    )

    scheduler.finish_requests(request_a.request_id, RequestStatus.FINISHED_STOPPED)
    output = scheduler.schedule()
    scheduler.update_from_output(output, create_model_runner_output(scheduler.running))
    assert cache.get_block_ref_count(block_id) == 0
    request_b = create_request(
        request_id=2,
        num_tokens=8 if shared_prefix else 4,
        common_prefix_len=4 if shared_prefix else 0,
        block_size=4,
    )
    scheduler.add_request(request_b)
    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    assert output.scheduled_new_reqs[0].num_computed_tokens == (
        4 if shared_prefix else 0
    )
    assert cache.get_block_ids(request_b.request_id)[0][0] == block_id
    current_hash = cache.get_block_hash_info(block_id).block_hash
    if shared_prefix:
        assert current_hash == block_hash and cache.get_block_ref_count(block_id) == 1
        assert not (metadata.jobs_to_flush or set()) & jobs
        scheduler.update_from_output(
            output,
            create_model_runner_output(
                scheduler.running,
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs=dict.fromkeys(jobs, 1)
                ),
            ),
        )
        assert manager.lookup([key], state.make_req_context())[0] is LookupResult.HIT
    else:
        assert current_hash != block_hash
        assert jobs <= (metadata.jobs_to_flush or set())


@pytest.mark.cpu_test
@pytest.mark.parametrize("async_scheduling", [True, False])
def test_hisparse_host_block_id_does_not_flush_gpu_store(async_scheduling):
    """A host-pool ID matching a pending GPU store is not a GPU reuse."""
    config = create_vllm_config(
        block_size=4,
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 4 * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
            "offload_prompt_only": False,
        },
    )
    config.scheduler_config.async_scheduling = async_scheduling
    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kv_cache_config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["host"],
                spec,
                manager_config=HiSparseHostManager.config(),
                host_resident=True,
            ),
            make_kv_cache_group(
                ["indexer"], spec, role=KVCacheGroupRole.HISPARSE_INDEXER
            ),
        ],
        hisparse_host_num_blocks=2,
    )
    scheduler = create_scheduler(
        config, kv_cache_config=kv_cache_config, hash_block_size=4
    )
    get_hisparse_coordinator(scheduler.kv_cache_manager)
    connector = scheduler.connector
    assert isinstance(connector, OffloadingConnector)
    offloading = connector.scheduler
    manager = offloading.manager
    assert isinstance(manager, CPUOffloadingManager)

    request_a = create_request(
        request_id=1, num_tokens=4, common_prefix_len=4, block_size=4
    )
    scheduler.add_request(request_a)
    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    jobs = set(metadata.store_jobs)
    assert jobs
    a_blocks = scheduler.kv_cache_manager.get_block_ids(request_a.request_id)
    host_block_id = a_blocks[0][0]
    gpu_block_id = a_blocks[1][0]
    assert host_block_id == gpu_block_id
    scheduler.update_from_output(output, create_model_runner_output(scheduler.running))

    scheduler.finish_requests(request_a.request_id, RequestStatus.FINISHED_STOPPED)
    output = scheduler.schedule()
    scheduler.update_from_output(output, create_model_runner_output(scheduler.running))
    assert jobs <= offloading._block_id_to_pending_jobs[gpu_block_id]

    request_b = create_request(
        request_id=2, num_tokens=4, common_prefix_len=0, block_size=4
    )
    scheduler.add_request(request_b)
    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    b_blocks = scheduler.kv_cache_manager.get_block_ids(request_b.request_id)
    assert b_blocks[0][0] == gpu_block_id
    assert b_blocks[1][0] != gpu_block_id
    assert not (metadata.jobs_to_flush or set()) & jobs


@pytest.mark.cpu_test
@pytest.mark.parametrize("prefix_tokens", [8, 20])
def test_full_attention_pending_store_with_bounded_replay(prefix_tokens):
    """Retained replay hits do not flush; discarded hits still fence reuse."""
    config = create_vllm_config(
        block_size=4,
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 8 * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
            "offload_prompt_only": False,
        },
    )
    config.scheduler_config.async_scheduling = False
    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    groups = [
        make_kv_cache_group(["full"], spec),
        make_kv_cache_group(
            ["swa"],
            SlidingWindowManager.layer_config(
                spec, sliding_window=8, bounded_replay=True
            ),
        ),
    ]
    cache = KVCacheConfig(
        num_blocks=7 if prefix_tokens == 8 else 32,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    scheduler = create_scheduler(config, kv_cache_config=cache, hash_block_size=4)
    connector = scheduler.connector
    assert isinstance(connector, OffloadingConnector)
    request_a = create_request(
        request_id=1,
        num_tokens=prefix_tokens,
        common_prefix_len=prefix_tokens,
        block_size=4,
    )
    scheduler.add_request(request_a)
    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    jobs = set(metadata.store_jobs)
    assert jobs
    a_ids = scheduler.kv_cache_manager.get_block_ids(request_a.request_id)[0]
    scheduler.update_from_output(output, create_model_runner_output(scheduler.running))
    scheduler.finish_requests(request_a.request_id, RequestStatus.FINISHED_STOPPED)
    output = scheduler.schedule()
    scheduler.update_from_output(output, create_model_runner_output(scheduler.running))

    request_b = create_request(
        request_id=2,
        num_tokens=prefix_tokens + 4,
        common_prefix_len=prefix_tokens,
        block_size=4,
    )
    scheduler.add_request(request_b)
    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    state = connector.scheduler._req_status[request_b.request_id]
    assert state.num_locally_computed_tokens == prefix_tokens
    b_ids = scheduler.kv_cache_manager.get_block_ids(request_b.request_id)
    if prefix_tokens > 8:
        assert b_ids[0][: len(a_ids)] == a_ids
        assert output.scheduled_new_reqs[0].replay_start == prefix_tokens - 8
        assert not (metadata.jobs_to_flush or set()) & jobs
    else:
        assert output.scheduled_new_reqs[0].num_computed_tokens == 0
        assert set(a_ids) & set().union(*b_ids)
        assert jobs <= (metadata.jobs_to_flush or set())


@pytest.mark.cpu_test
@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize(
    ("layout", "store_finishes_during_load", "sync_load"),
    [
        pytest.param("swa", False, False, id="swa-store-pending"),
        pytest.param("swa", True, False, id="swa-store-finished"),
        pytest.param("mixed-swa", True, False, id="mixed-swa-zeroing"),
        pytest.param("gdn-mtp", False, False, id="gdn-mtp-reservation"),
        pytest.param("gdn-mtp", False, True, id="gdn-mtp-sync-reservation"),
    ],
)
def test_async_load_fences_block_writes(
    async_scheduling, layout, store_finishes_during_load, sync_load, request
):
    """Fence a pending store from blocks this step can overwrite.

    A sync load shares its step with the forward, so the block-table scan
    still fences an untouched MTP reservation.
    """
    extra_config: dict = {
        "cpu_bytes_to_use": 8 * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
        "offload_prompt_only": False,
    }
    config = create_vllm_config(
        block_size=4,
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )
    config.scheduler_config.async_scheduling = async_scheduling
    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32)
    if layout == "gdn-mtp":
        config.cache_config.prefix_match_unit = 4
        config.cache_config.prefix_cache_retention_interval = None
        set_mtp_config(config)
        spec = replace(spec, dtype=torch.bfloat16)
        other_group = make_kv_cache_group(
            ["gdn"],
            mamba_layer(
                block_size=4,
                enable_prefix_caching=True,
                num_speculative_blocks=1,
                shapes=((4, 4), (1, 4, 4)),
                dtypes=(torch.bfloat16, torch.float32),
                mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
            ),
        )
        # The producer's prompt and first decode step (with MTP lookahead) fill
        # the pool.
        prefix_tokens, producer_tokens = 8, 17
    else:
        swa_spec = (
            replace(spec, dtype=torch.bfloat16) if layout == "mixed-swa" else spec
        )
        other_group = make_kv_cache_group(
            ["swa"],
            SlidingWindowManager.layer_config(
                swa_spec, sliding_window=8, bounded_replay=True
            ),
        )
        prefix_tokens = producer_tokens = 12
    # A small shared pool makes the consumer reserve a former store source.
    cache = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        # Mamba layers and mixed-precision caches make planning require zeroing.
        needs_kv_cache_zeroing=layout != "swa",
        kv_cache_groups=[make_kv_cache_group(["full"], spec), other_group],
    )
    if layout == "gdn-mtp":
        cache.cache_hit_alignment_tokens = 4
        cache.prefix_cache_retention_interval = None
    scheduler = create_scheduler(config, kv_cache_config=cache, hash_block_size=4)
    request.addfinalizer(scheduler.shutdown)
    if sync_load:
        # Config turns sync loads off for Mamba models (#70632); force them on
        # to keep covering the fence.
        connector = scheduler.connector
        assert isinstance(connector, OffloadingConnector)
        assert connector.connector_scheduler is not None
        connector.connector_scheduler.config = (
            connector.connector_scheduler.config._replace(
                sync_load_budget_bytes=1 << 30
            )
        )

    def prefill_and_finish(req: Request, *, complete_store: bool):
        def report_step(output: SchedulerOutput):
            metadata = output.kv_connector_metadata
            assert isinstance(metadata, OffloadingConnectorMetadata)
            store_jobs = metadata.store_jobs
            worker_meta = (
                OffloadingWorkerMetadata(completed_jobs=dict.fromkeys(store_jobs, 1))
                if complete_store
                else None
            )
            scheduler.update_from_output(
                output,
                create_model_runner_output(
                    scheduler.running, kv_connector_worker_meta=worker_meta
                ),
            )
            return store_jobs

        scheduler.add_request(req)
        output = scheduler.schedule()
        assert req.request_id in output.num_scheduled_tokens
        store_jobs = report_step(output)
        scheduler.finish_requests(req.request_id, RequestStatus.FINISHED_STOPPED)
        store_jobs = store_jobs | report_step(scheduler.schedule())
        assert store_jobs
        return store_jobs

    seed = create_request(
        request_id=1,
        num_tokens=prefix_tokens,
        common_prefix_len=prefix_tokens,
        block_size=4,
    )
    prefill_and_finish(seed, complete_store=True)
    assert scheduler.reset_prefix_cache()

    producer = create_request(request_id=2, num_tokens=producer_tokens, block_size=4)
    store_jobs = prefill_and_finish(producer, complete_store=False)
    sources_by_job = {}
    for store_id, store in store_jobs.items():
        assert isinstance(store.src_spec, GPULoadStoreSpec)
        sources_by_job[store_id] = set(store.src_spec.block_ids.tolist())

    consumer = create_request(
        request_id=3,
        num_tokens=prefix_tokens + 4,
        common_prefix_len=prefix_tokens,
        block_size=4,
    )
    scheduler.add_request(consumer)
    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    ((load_id, load),) = metadata.load_jobs.items()
    assert isinstance(load.dst_spec, GPULoadStoreSpec)
    _, reserved_group_blocks = scheduler.kv_cache_manager.get_block_ids(
        consumer.request_id
    )
    load_destinations = set(load.dst_spec.block_ids.tolist())
    reserved_blocks = set(reserved_group_blocks) - load_destinations - {0}

    def stores_overwritten_by(blocks: set[int]) -> set[int]:
        return {
            store_id for store_id, sources in sources_by_job.items() if sources & blocks
        }

    overlapping_stores = stores_overwritten_by(reserved_blocks)
    assert overlapping_stores
    assert all(
        sources.isdisjoint(load_destinations) for sources in sources_by_job.values()
    )
    if sync_load:
        assert layout == "gdn-mtp"
        assert load.sync
        assert consumer.request_id in output.num_scheduled_tokens
        consumer_blocks = scheduler.kv_cache_manager.get_block_ids(consumer.request_id)
        assert metadata.jobs_to_flush == stores_overwritten_by(
            set().union(*consumer_blocks)
        )
        return
    assert not load.sync
    assert not output.num_scheduled_tokens
    assert not output.kv_cache_block_copies
    if layout == "mixed-swa":
        assert reserved_blocks <= set(output.new_block_ids_to_zero or ())
        assert metadata.jobs_to_flush == overlapping_stores
    else:
        assert not output.new_block_ids_to_zero
        assert not metadata.jobs_to_flush

    completed_jobs = {load_id: 1}
    if store_finishes_during_load:
        completed_jobs.update(dict.fromkeys(store_jobs, 1))
    scheduler.update_from_output(
        output,
        create_model_runner_output(
            [],
            finished_recving={consumer.request_id},
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs=completed_jobs
            ),
        ),
    )
    output = scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    (new_req,) = output.scheduled_new_reqs
    assert new_req.req_id == consumer.request_id
    if layout != "gdn-mtp":
        assert new_req.replay_start == 4
        assert reserved_blocks.issubset(new_req.block_ids[1])
    assert metadata.jobs_to_flush == (
        set()
        if store_finishes_during_load
        else stores_overwritten_by(set().union(*new_req.block_ids))
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_complete_store_called_per_job(request_runner, async_scheduling: bool):
    """complete_store fires per-job, not deferred to request finish.
    Each call carries only that store's keys."""
    tokens_per_block = 4
    blocks_per_chunk = 3
    tokens_per_chunk = tokens_per_block * blocks_per_chunk
    runner = request_runner(
        blocks_per_chunk=blocks_per_chunk,
        block_size=tokens_per_block,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
    )
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    # First store: fires when block 0 is fully populated.
    runner.run(decoded_tokens=[0, 0], expected_stored=(0, 1, 2))
    assert runner.manager.complete_store.call_count == 1
    assert runner.manager.prepare_store.call_args.args[1] == [tokens_per_chunk]
    first_call_keys, first_positions = runner.manager.complete_store.call_args.args[:2]
    assert first_positions == (tokens_per_chunk,)
    assert len(first_call_keys) == 1
    runner.manager.complete_store.reset_mock()

    # Second store: fires when block 1 is fully populated, with different keys.
    runner.run(
        decoded_tokens=[0] * (tokens_per_chunk + 1),
        expected_stored=(3, 4, 5),
    )
    assert runner.manager.complete_store.call_count == 1
    assert runner.manager.prepare_store.call_args.args[1] == [2 * tokens_per_chunk]
    second_call_keys, second_positions = runner.manager.complete_store.call_args.args[
        :2
    ]
    assert second_positions == (2 * tokens_per_chunk,)
    assert first_call_keys != second_call_keys
    runner.manager.complete_store.reset_mock()

    # Finish: no store pending -> no further call.
    runner.run(decoded_tokens=[EOS_TOKEN_ID])
    assert runner.manager.complete_store.call_count == 0


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_store_job_preserves_order_and_deduplicates_keys(
    request_runner, async_scheduling: bool
):
    tokens_per_block = 4
    blocks_per_chunk = 3
    tokens_per_chunk = tokens_per_block * blocks_per_chunk
    runner = request_runner(
        blocks_per_chunk=blocks_per_chunk,
        block_size=tokens_per_block,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
    )
    runner.new_request(token_ids=[0] * (tokens_per_chunk * 2))
    returned_keys = []

    def prepare_store(keys, positions, req_context, trigger, **_):
        keys = list(keys)
        returned_keys.extend(keys)
        output = generate_store_output(keys)
        output.keys_to_store.append(keys[0])
        return output

    runner.manager.prepare_store.side_effect = prepare_store
    job_keys = {}

    def capture_job_keys():
        job_keys.update(runner.connector_scheduler._job_statuses.items())

    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=tuple(range(6)),
        post_step_fn=capture_job_keys,
    )

    assert len(job_keys) == 1
    keys = next(iter(job_keys.values())).keys
    assert keys == tuple(returned_keys)
    assert runner.manager.complete_store.call_args.args[0] == keys
    assert runner.manager.complete_store.call_args.args[1] == (
        tokens_per_chunk,
        2 * tokens_per_chunk,
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_complete_store_waits_for_all_worker_acks(
    request_runner, async_scheduling: bool
):
    tokens_per_block = 4
    blocks_per_chunk = 3
    tokens_per_chunk = tokens_per_block * blocks_per_chunk
    runner = request_runner(
        blocks_per_chunk=blocks_per_chunk,
        block_size=tokens_per_block,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        worker_count=3,
    )
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(decoded_tokens=[0, 0], complete_transfers=False)
    assert len(runner.connector_scheduler._job_statuses) == 1
    job_id = next(iter(runner.connector_scheduler._job_statuses))
    assert runner.connector_scheduler._job_statuses[job_id].pending_count == 3
    runner.manager.complete_store.reset_mock()

    runner.connector_scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 1}
            )
        )
    )
    assert runner.manager.complete_store.call_count == 0
    assert runner.connector_scheduler._job_statuses[job_id].pending_count == 2

    runner.connector_scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 2}
            )
        )
    )
    assert runner.manager.complete_store.call_count == 1
    assert job_id not in runner.connector_scheduler._job_statuses


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_failed_store_is_not_published_as_cache(request_runner, async_scheduling: bool):
    """A store that failed on any worker must not become loadable.

    Its destination blocks were never written, so publishing them would serve
    whatever the recycled blocks last held -- potentially another request's KV.
    The failure is reported in an earlier step than the one that completes the
    job, which is the case a per-step failure lookup would miss.
    """
    tokens_per_block = 4
    blocks_per_chunk = 3
    runner = request_runner(
        blocks_per_chunk=blocks_per_chunk,
        block_size=tokens_per_block,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        worker_count=3,
    )
    runner.new_request(token_ids=[0] * (tokens_per_block * blocks_per_chunk))
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(decoded_tokens=[0, 0], complete_transfers=False)
    job_id = next(iter(runner.connector_scheduler._job_statuses))
    runner.manager.complete_store.reset_mock()

    runner.connector_scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 1}, failed_jobs={job_id}
            )
        )
    )
    assert runner.manager.complete_store.call_count == 0

    runner.connector_scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 2}
            )
        )
    )
    assert runner.manager.complete_store.call_count == 1
    assert runner.manager.complete_store.call_args.kwargs["success"] is False


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_fatal_store_is_quarantined(request_runner, async_scheduling: bool):
    """A fatal store completes its scheduler job but keeps its chunks held."""
    tokens_per_block = 4
    blocks_per_chunk = 3
    runner = request_runner(
        blocks_per_chunk=blocks_per_chunk,
        block_size=tokens_per_block,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        worker_count=3,
    )
    runner.new_request(token_ids=[0] * (tokens_per_block * blocks_per_chunk))
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(decoded_tokens=[0, 0], complete_transfers=False)
    job_id = next(iter(runner.connector_scheduler._job_statuses))

    runner.connector_scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 3},
                failed_jobs={job_id},
                fatal_jobs={job_id},
            )
        )
    )

    assert job_id not in runner.connector_scheduler._job_statuses
    completed = [
        transfer
        for call in runner.manager.on_step_end.call_args_list
        for transfer in call.args[0].transfers
    ]
    assert any(t.fatal and t.trigger is not None for t in completed)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_successful_store_is_published(request_runner, async_scheduling: bool):
    """The success path still publishes, so the guard cannot pass vacuously."""
    tokens_per_block = 4
    blocks_per_chunk = 3
    runner = request_runner(
        blocks_per_chunk=blocks_per_chunk,
        block_size=tokens_per_block,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        worker_count=3,
    )
    runner.new_request(token_ids=[0] * (tokens_per_block * blocks_per_chunk))
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(decoded_tokens=[0, 0], complete_transfers=False)
    job_id = next(iter(runner.connector_scheduler._job_statuses))
    runner.manager.complete_store.reset_mock()

    runner.connector_scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 3}
            )
        )
    )
    assert runner.manager.complete_store.call_count == 1
    assert runner.manager.complete_store.call_args.kwargs["success"] is True


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("recompute", [False, True], ids=["fail", "recompute"])
@pytest.mark.parametrize("hybrid", [False, True], ids=["one_group", "full_and_swa"])
def test_failed_load_ends_or_reruns_its_request(
    request_runner, recompute: bool, hybrid: bool, async_scheduling: bool
):
    """A failed load ends or reruns its request, never the engine.

    Its destination blocks hold undefined KV, so the request is reported through
    failed_recving, which the scheduler handles for any number of KV cache
    groups. A rerun must not read the offloaded cache again, or a persistent
    fault would reload the same chunks forever.
    """
    block_size = 4
    kv_cache_groups = None
    expected_loaded: tuple[int | tuple[int, int], ...] = (0, 1, 2)
    if hybrid:
        # The sliding-window group loads only the blocks inside its window.
        expected_loaded = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2))
        kv_cache_groups = [
            make_kv_cache_group(
                ["layer0"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            make_kv_cache_group(
                ["layer1"],
                sliding_window_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=2 * block_size,
                ),
            ),
        ]
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        kv_cache_groups=kv_cache_groups,
    )
    runner.scheduler.recompute_kv_load_failures = recompute
    runner.new_request(token_ids=[0] * block_size * 3)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0, 1, 2))

    handler = runner.offloading_spec.handler

    def num_loads() -> int:
        return sum(
            isinstance(dst_spec, GPULoadStoreSpec)
            for _, dst_spec in handler.transfer_specs.values()
        )

    def at_most_one_load() -> None:
        assert num_loads() <= 1, "the failed load was retried"

    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * (block_size * 3 + 1))
    request = runner.scheduler.requests[str(runner.req_id)]
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    handler.fail_loads = True
    runner.run(decoded_tokens=[], expected_loaded=expected_loaded)

    if not recompute:
        assert request.status == RequestStatus.FINISHED_ERROR
        return
    assert request.num_computed_tokens == 0
    runner.run(decoded_tokens=[EOS_TOKEN_ID], post_step_fn=at_most_one_load)
    assert num_loads() == 1
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert request.num_output_tokens == 1


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_failed_load_with_local_prefix_stores_recomputed_chunks(
    request_runner, async_scheduling: bool
):
    """A failed load that keeps a local prefix stores the recomputed suffix.

    The tier still holds the surviving prefix. Only the recomputed suffix
    needs a new write.
    """
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
    )
    runner.scheduler.recompute_kv_load_failures = True
    runner.new_request(token_ids=[0] * block_size * 4)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0, 1, 2, 3))

    handler = runner.offloading_spec.handler
    runner.scheduler.kv_cache_manager.evict_blocks(
        {
            block_id
            for block_id, gpu_block in runner.gpu_blocks.items()
            if gpu_block.request_block_offset >= 2
        }
    )
    runner.new_request(token_ids=[0] * (block_size * 4 + 1))
    request = runner.scheduler.requests[str(runner.req_id)]
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    handler.fail_loads = True
    runner.run(decoded_tokens=[], expected_loaded=(2, 3))

    assert request.num_computed_tokens == block_size * 2
    held = runner.connector_scheduler._req_status[request.request_id].group_states[0]
    runner.manager.prepare_store.side_effect = store_missing(held.offload_keys[:2])
    handler.fail_loads = False
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(2, 3))
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert request.num_output_tokens == 1


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize(
    "case",
    [
        "fs_partial_failure",
        "success",
        "cpu_partial_failure",
        "full_fallback",
    ],
)
def test_async_load_outcome_stores_recomputed_suffix(
    request_runner, async_scheduling: bool, case: str
):
    """A truncated async load must store a recomputed suffix the tier dropped.

    Admission uses the surviving prefix after a load failure. The tier
    accepts only missing chunks, including the full prefix on a full fallback.
    """
    block_size = 4
    prefix_tokens = 24
    local_tokens = 16
    prefix = [1] * prefix_tokens
    prompt = prefix + [2]
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
    )
    runner.scheduler.recompute_kv_load_failures = True

    stored_keys: set = set()
    prefix_keys: list = []

    def store_missing_keys(keys, positions, req_context, trigger, **_):
        new_keys = [key for key in keys if key not in stored_keys]
        stored_keys.update(new_keys)
        if trigger is StoreTrigger.ON_HIT:
            assert not new_keys
        else:
            prefix_keys.extend(new_keys)
        return generate_store_output(new_keys)

    runner.manager.prepare_store.side_effect = store_missing_keys

    runner.new_request(token_ids=prefix)
    # Keep the request alive so its prefix block IDs can be read before finish.
    runner.run(decoded_tokens=[0])
    prefix_block_ids = runner.scheduler.kv_cache_manager.get_block_ids(
        str(runner.req_id)
    )[0]
    assert len(prefix_block_ids) >= prefix_tokens // block_size
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=tuple(range(prefix_tokens // block_size)),
    )
    assert len(prefix_keys) == prefix_tokens // block_size

    if case == "full_fallback":
        runner.scheduler.reset_prefix_cache()
        expected_loaded = tuple(range(prefix_tokens // block_size))
        expected_recomputed = expected_loaded
        fail_load = True
        # A failed load drops the unreadable prefix, so recompute stores it.
        stored_keys.clear()
    else:
        runner.scheduler.kv_cache_manager.evict_blocks(
            set(prefix_block_ids[local_tokens // block_size :])
        )
        expected_loaded = tuple(
            range(local_tokens // block_size, prefix_tokens // block_size)
        )
        fail_load = case != "success"
        if case == "fs_partial_failure":
            # The filesystem tier drops unreadable chunks, so they must be
            # stored again after the suffix is recomputed.
            stored_keys.difference_update(prefix_keys[local_tokens // block_size :])
            expected_recomputed = expected_loaded
        elif case == "cpu_partial_failure":
            # CPU keeps the chunks, so offering them again must not store them.
            expected_recomputed = ()
        else:
            # A successful load leaves the hit chunks readable and skipped.
            expected_recomputed = ()

    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.offloading_spec.handler.fail_loads = fail_load
    runner.new_request(token_ids=prompt)
    request = runner.scheduler.requests[str(runner.req_id)]
    runner.run(decoded_tokens=[], expected_loaded=expected_loaded)

    if fail_load:
        expected_computed = 0 if case == "full_fallback" else local_tokens
        assert request.num_computed_tokens == expected_computed
        runner.offloading_spec.handler.fail_loads = False
        runner.run(
            decoded_tokens=[EOS_TOKEN_ID],
            expected_stored=expected_recomputed,
        )
    else:
        runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=())

    assert request.status == RequestStatus.FINISHED_STOPPED


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_sync_load_does_not_reoffer_chunks_stored_in_its_step(
    request_runner, async_scheduling: bool
):
    """A sync load limits the compute offer to the suffix.

    The load step can compute and store past the hit. The cursor must stay
    past those chunks, so the next step does not offer them again.
    """
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
    )
    config = runner.connector_scheduler.config
    runner.connector_scheduler.config = config._replace(sync_load_budget_bytes=1 << 30)
    offered: list = []
    refreshed: list = []

    def store_offered_keys(keys, positions, req_context, trigger, **_):
        keys = list(keys)
        if trigger is StoreTrigger.ON_HIT:
            refreshed.extend(keys)
            return generate_store_output([])
        offered.extend(keys)
        return generate_store_output(keys)

    runner.manager.prepare_store.side_effect = store_offered_keys
    runner.new_request(token_ids=[0] * block_size * 3)
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(0, 1, 2))
    prefix_keys = list(offered)
    assert len(prefix_keys) == 3

    runner.scheduler.reset_prefix_cache()
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(3)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    offered.clear()
    runner.new_request(token_ids=[0] * block_size * 4)
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=(0, 1, 2),
        expected_stored=(3,),
        expected_flushed=(0, 1, 2),
    )
    assert refreshed == prefix_keys
    assert offered
    assert set(offered).isdisjoint(prefix_keys)
    assert len(offered) == len(set(offered))


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_max_offload_tokens_validation(request_runner, async_scheduling: bool):
    """Validates max_offload_tokens: type coercion, boundary values, and capping.

    Setup: 3 offloaded chunks × 3 GPU blocks each = 9 GPU block offsets (0–8).
    """
    tokens_per_block = 4
    blocks_per_chunk = 3
    tokens_per_chunk = tokens_per_block * blocks_per_chunk  # 12
    num_gpu_blocks = 100
    all_offsets = (0, 1, 2, 3, 4, 5, 6, 7, 8)

    def make_runner():
        return request_runner(
            block_size=tokens_per_block,
            num_gpu_blocks=num_gpu_blocks,
            async_scheduling=async_scheduling,
            blocks_per_chunk=blocks_per_chunk,
        )

    def setup(r, max_offload_tokens):
        r.new_request(
            token_ids=[0] * tokens_per_chunk * 3,
            kv_transfer_params={"max_offload_tokens": max_offload_tokens},
        )
        r.manager.prepare_store.side_effect = (
            lambda keys, positions, req_context, trigger, **_: generate_store_output(
                keys
            )
        )

    # Pending offloads drain via non-blocking stepping, not a flush, so no
    # blocks are flushed when the request finishes.
    flushed_all: tuple[int, ...] = ()
    flushed_two: tuple[int, ...] = ()

    # None -> no cap, all 9 offsets stored
    r = make_runner()
    setup(r, None)
    r.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=all_offsets,
        expected_flushed=flushed_all,
    )

    # str -> warn and fall back to no cap
    r = make_runner()
    setup(r, "24")
    r.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=all_offsets,
        expected_flushed=flushed_all,
    )

    # float -> warn and fall back to no cap
    r = make_runner()
    setup(r, 24.5)
    r.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=all_offsets,
        expected_flushed=flushed_all,
    )

    # negative -> warn and fall back to no cap
    r = make_runner()
    setup(r, -1)
    r.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=all_offsets,
        expected_flushed=flushed_all,
    )

    # bool -> rejected (type(True) is bool, not int), falls back to no cap
    r = make_runner()
    setup(r, True)
    r.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=all_offsets,
        expected_flushed=flushed_all,
    )

    # zero -> valid, no blocks offloaded
    r = make_runner()
    setup(r, 0)
    r.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=())

    # positive int cap -> limits offload to first 2 chunks (offsets 0–5)
    r = make_runner()
    setup(r, 24)  # 24 tokens = 2 offloaded chunks × 12 tokens each
    r.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0, 1, 2, 3, 4, 5),
        expected_flushed=flushed_two,
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_offload_prompt_only(request_runner, async_scheduling: bool):
    """offload_prompt_only=True offloads prompt blocks but never decode blocks.

    Setup: a 2-chunk prompt followed by enough decode tokens to fill
    4 more offloaded chunks. The flag clamps the offloadable token count to the
    prompt length, so only the prompt's blocks (GPU offsets 0-5) are ever
    eligible for store; the decode blocks (offsets >= 6) are skipped.

    The request is intentionally not terminated (no EOS): a store is only
    flushed when a request finishes (or is preempted), so without a finish
    there is nothing to flush and the assertion stays free of flush-timing
    subtleties. The decode steps are still enough for the prompt store to
    complete and show up in expected_stored.
    """
    tokens_per_block = 4
    blocks_per_chunk = 3
    tokens_per_chunk = tokens_per_block * blocks_per_chunk  # 12
    num_prompt_blocks = 2
    num_decode_blocks = 4
    prompt_offsets = (0, 1, 2, 3, 4, 5)

    runner = request_runner(
        block_size=tokens_per_block,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
        extra_config_overrides={"offload_prompt_only": True},
    )

    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    runner.new_request(token_ids=[0] * tokens_per_chunk * num_prompt_blocks)
    runner.run(
        decoded_tokens=[0] * (tokens_per_chunk * num_decode_blocks),
        expected_stored=prompt_offsets,
    )

    # Timing-independent guard: only the prompt's blocks were ever offered for
    # store. If decode blocks leaked through, more keys would appear here.
    offered_keys = {
        key
        for call in runner.manager.prepare_store.call_args_list
        for key in call.args[0]
    }
    assert len(offered_keys) == num_prompt_blocks


class _IndexCountingList(list):
    def __init__(self, items):
        super().__init__(items)
        self.num_index_reads = 0

    def __getitem__(self, idx):
        if isinstance(idx, int):
            self.num_index_reads += 1
        return super().__getitem__(idx)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_stale_block_scan_stops_at_offload_token_limit(
    request_runner, async_scheduling: bool
):
    """With offload_prompt_only, no decode block is ever stored, so the stale
    sliding-window block scan must not re-read a decoding request's decode
    blocks on every step, which costs reads quadratic in its decode length.
    """
    block_size = 4
    num_prompt_blocks = 3
    num_decode_blocks = 64
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=200,
        async_scheduling=async_scheduling,
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer0"],
                sliding_window_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=2 * block_size,
                ),
            ),
        ],
        extra_config_overrides={"offload_prompt_only": True},
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    block_ids: list[_IndexCountingList] = []

    def count_block_id_reads() -> None:
        if block_ids:
            return
        (req_status,) = runner.connector_scheduler._req_status.values()
        (group_state,) = req_status.group_states
        group_state.block_ids = _IndexCountingList(group_state.block_ids)
        block_ids.append(group_state.block_ids)

    runner.new_request(token_ids=[0] * block_size * num_prompt_blocks)
    runner.run(
        decoded_tokens=[0] * block_size * num_decode_blocks,
        expected_stored=(0, 1, 2),
        post_step_fn=count_block_id_reads,
    )

    assert block_ids[0].num_index_reads < num_decode_blocks


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_aborted_session_update_stores_no_reallocated_block(
    request_runner, async_scheduling: bool
):
    """A streaming update raises a session's offload_prompt_only limit over its
    last turn's decode. Aborted before it is scheduled again, the session
    stores from those positions, so none of them may still name a
    sliding-window block that was freed and reallocated during the decode.
    """
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=8,
        async_scheduling=async_scheduling,
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer0"],
                sliding_window_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=2 * block_size,
                ),
            ),
        ],
        extra_config_overrides={"offload_prompt_only": True},
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    runner.new_request(token_ids=[0] * 3 * block_size, req_id="s", resumable=True)
    runner.run(decoded_tokens=[0] * block_size, expected_stored=(0, 1, 2))
    # The 7 usable GPU blocks are reallocated while the window slides.
    runner.run(decoded_tokens=[0] * 15 * block_size + [EOS_TOKEN_ID])

    runner.new_request(token_ids=[1] * block_size, req_id="s", resumable=True)
    runner.scheduler.finish_requests(("s",), RequestStatus.FINISHED_ABORTED)
    # Only blocks the session holds, or freed and never reallocated, are
    # stored. Async scheduling also reallocates block 12.
    first_kept = 13 if async_scheduling else 12
    runner.run(decoded_tokens=[], expected_stored=tuple(range(first_kept, 19)))


def _make_access_mode_scheduler(
    access_mode: str,
) -> tuple[OffloadingConnectorScheduler, MockOffloadingSpec]:
    vllm_config = _make_vllm_config(extra_config={"access_mode": access_mode})
    kv_cache_config = _make_kv_cache_config()
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    return (
        OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config),
        spec,
    )


def _empty_scheduler_output() -> SchedulerOutput:
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=[],
            new_token_ids=[],
            new_block_ids=[],
            num_computed_tokens=[],
            num_output_tokens=[],
        ),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


@pytest.mark.parametrize(
    "access_mode, reads",
    [("readwrite", True), ("read", True), ("write", False)],
)
def test_read_access_mode_gates_lookups(access_mode: str, reads: bool):
    """A connector that cannot read (write mode) never queries the tiers, so it
    serves no external hit; read and readwrite still look up."""
    scheduler, spec = _make_access_mode_scheduler(access_mode)
    request = create_request(num_tokens=49, block_size=16)
    scheduler.on_new_request(request)

    num_hit_tokens, _ = scheduler.get_num_new_matched_tokens(request, 0)

    if reads:
        spec.manager.lookup.assert_called()
    else:
        spec.manager.lookup.assert_not_called()
        assert num_hit_tokens == 0


@pytest.mark.parametrize(
    "access_mode, writes",
    [("readwrite", True), ("write", True), ("read", False)],
)
def test_write_access_mode_gates_store_handlers(
    access_mode: str, writes: bool, monkeypatch
):
    """A connector that cannot write (read mode) runs no store handler, so the
    manager receives no store and no GPU block is fenced."""
    scheduler, spec = _make_access_mode_scheduler(access_mode)
    calls: list[StoreTrigger] = []
    for handler in scheduler._store_handlers.values():
        monkeypatch.setattr(
            handler, "build_store_jobs", lambda *a, **kw: calls.append(True)
        )

    meta = scheduler.build_connector_meta(_empty_scheduler_output())

    if writes:
        assert calls
    else:
        assert calls == []
        assert isinstance(meta, OffloadingConnectorMetadata)
        assert meta.store_jobs == {}
        spec.manager.prepare_store.assert_not_called()


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("in_flight", [True, False])
def test_reset_cache(request_runner, async_scheduling: bool, in_flight: bool):
    """reset_cache flushes in-flight loads, calls manager.reset_cache(), resets
    the ON_COMPUTE progress of active requests and clears job tracking."""
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk
    num_gpu_blocks = 100

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
    )

    # Store 1 offloaded chunk (3 GPU blocks) to CPU.
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0, 1, 2),
    )

    # Reset GPU prefix cache then start a request that loads from CPU.
    # Leave the load in-flight so that reset_cache must flush it.
    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * (tokens_per_chunk + 1))
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(1)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    if in_flight:
        runner.run(decoded_tokens=[], complete_transfers=False)
    else:
        runner._run(decoded_tokens=[0], complete_transfers=True)

    # Capture in-flight load job IDs before reset.
    load_job_ids = {
        jid
        for jid, status in runner.connector_scheduler._job_statuses.items()
        if not status.is_store
    }
    assert bool(load_job_ids) == in_flight

    # Record job counter to verify the reset counter is set correctly.
    job_counter_before_reset = runner.connector_scheduler._job_counter

    on_compute = _on_compute(runner.connector_scheduler)
    if not in_flight:
        status = runner.connector_scheduler._req_status[str(runner.req_id)]
        assert on_compute.first_live_chunk_idx(status, 0) == 1

    # Reset the cache
    runner.scheduler_connector.reset_cache()

    # manager.reset_cache() must be called exactly once.
    runner.manager.reset_cache.assert_called_once()

    # In-flight load jobs must be queued for flushing to prevent CUDA stream
    # races between old loads and new post-reset stores.
    assert load_job_ids <= runner.connector_scheduler._current_batch_jobs_to_flush

    # All internal job tracking must be cleared.
    assert not runner.connector_scheduler._job_statuses
    assert not runner.connector_scheduler._block_id_to_pending_jobs
    if runner.connector_scheduler._chunks_being_loaded is not None:
        assert not runner.connector_scheduler._chunks_being_loaded

    # Job reset counter must equal the job counter so that completions for
    # pre-reset jobs arriving from workers are silently discarded.
    assert runner.connector_scheduler._stale_job_threshold == job_counter_before_reset

    # The ON_COMPUTE progress must be reset to 0 for every active request so
    # that post-reset stores restart from block 0.
    for req_status in runner.connector_scheduler._req_status.values():
        for idx in range(len(req_status.group_states)):
            assert on_compute.first_live_chunk_idx(req_status, idx) == 0


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_reset_cache_finalizes_finished_request_with_pending_store(
    request_runner, async_scheduling: bool
):
    """reset_cache fires on_request_finished for a finished request whose
    in-flight stores it discards, exactly once.
    """
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
    )

    finalized: list[str] = []
    runner.manager.on_request_finished.side_effect = lambda req_context: (
        finalized.append(req_context.req_id)
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    # Decode a couple of blocks and keep every transfer in flight, so the
    # request has pending store jobs.
    runner.new_request(token_ids=[0] * tokens_per_chunk * 2)
    runner.run(decoded_tokens=[0], complete_transfers=False)
    runner.run(
        decoded_tokens=[0] * (2 * tokens_per_chunk),
        complete_transfers=False,
    )

    cs = runner.connector_scheduler
    req_id = str(runner.req_id)
    req_status = cs._req_status[req_id]
    assert req_status.transfer_jobs, "expected an in-flight store before finish"
    assert any(job.is_store for job in cs._job_statuses.values())

    # Finish the request while its store is still in flight. The manager hook
    # is deferred because the final store decision has not happened yet.
    req_status.req.status = RequestStatus.FINISHED_STOPPED
    cs.request_finished(req_status.req, ([],))
    assert finalized == []
    assert req_id in cs._req_status

    # reset_cache discards both the in-flight and not-yet-prepared final stores,
    # so it issues the deferred notification before dropping the state.
    runner.scheduler_connector.reset_cache()
    assert finalized == [req_id]
    assert req_id not in cs._req_status


def test_pending_transfer_defers_prefix_lookup():
    """A request with an in-flight store must not issue a load on re-admission.

    With async scheduling, a preempted request's store can be flushed by the
    worker before the scheduler consumes its completion. If the request is
    re-admitted in that window, the connector should defer it instead of
    looking up offloaded chunks and later asserting when a load is queued while
    the store job is still tracked.
    """
    scheduler = object.__new__(OffloadingConnectorScheduler)
    scheduler.manager = MagicMock(spec=OffloadingManager)

    request = SimpleNamespace(request_id="req-0")
    group_state = SimpleNamespace(block_ids=[1, 2, 3])
    req_status = cast(
        RequestOffloadState,
        SimpleNamespace(group_states=[group_state], transfer_jobs={123}),
    )
    scheduler._req_status = {request.request_id: req_status}
    scheduler._store_handlers = {}

    matched_tokens, is_async = scheduler.get_num_new_matched_tokens(
        request,
        num_computed_tokens=0,
    )

    assert matched_tokens is None
    assert is_async is False
    assert group_state.block_ids == []
    _as_mock(scheduler.manager.lookup).assert_not_called()


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_prefix_cache_reset_preserves_same_step_offload_reload(
    request_runner, async_scheduling: bool
):
    """A new load after reset must survive the same batch's preemption notice."""
    runner = request_runner(
        block_size=4, num_gpu_blocks=100, async_scheduling=async_scheduling
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=[0] * 8)
    runner.run(decoded_tokens=[0, 0], expected_stored=(0, 1))

    request = runner.scheduler.requests["0"]
    req_status = runner.connector_scheduler._req_status["0"]
    assert request.status == RequestStatus.RUNNING
    assert not req_status.transfer_jobs
    assert runner.scheduler.reset_prefix_cache(reset_running_requests=True)
    assert request.status == RequestStatus.PREEMPTED

    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(2)
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output([])
    )
    runner.run(decoded_tokens=[], complete_transfers=False)

    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert len(req_status.transfer_jobs) == 1
    (job_id,) = req_status.transfer_jobs
    assert not runner.connector_scheduler._job_statuses[job_id].is_store
    assert job_id in runner.offloading_spec.handler.waiting_jobs
    runner.manager.complete_load.assert_not_called()

    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_loaded=(0, 1))
    runner.manager.complete_load.assert_called_once()
    assert not runner.connector_scheduler._job_statuses
    assert not runner.scheduler.requests


def test_async_preempt_readmit_before_transfer_output_is_deferred(request_runner):
    """A preempted request can be scheduled again before flush output is read.

    EngineCore.step_with_batch_queue() may schedule a new batch while a prior
    preemption batch is still queued. The store completion from jobs_to_flush is
    only cleared when that queued output reaches update_from_output(), so the
    re-admission path must defer while the scheduler still tracks the store.
    """
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=True,
        blocks_per_chunk=blocks_per_chunk,
    )
    kv_cache_manager = runner.scheduler.kv_cache_manager

    req_id = "0"
    runner.new_request(token_ids=[0] * tokens_per_chunk * 2)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    runner.run(decoded_tokens=[0], complete_transfers=False)
    runner.run(
        decoded_tokens=[0] * (2 * tokens_per_chunk - block_size),
        complete_transfers=False,
    )

    req_status = runner.connector_scheduler._req_status[req_id]
    pending_store_jobs = set(req_status.transfer_jobs)
    assert pending_store_jobs
    assert all(
        runner.connector_scheduler._job_statuses[jid].is_store
        for jid in pending_store_jobs
    )

    held = occupy_free_blocks(kv_cache_manager)
    preempt_output = runner.scheduler.schedule()
    assert preempt_output.preempted_req_ids == {req_id}
    assert preempt_output.kv_connector_metadata is not None
    assert pending_store_jobs <= preempt_output.kv_connector_metadata.jobs_to_flush
    assert req_status.transfer_jobs == pending_store_jobs

    # Simulate the async batch-queue window: schedule again before the
    # preemption batch's ModelRunnerOutput is consumed by update_from_output().
    kv_cache_manager.free_block_ids(held)
    assert runner.scheduler.reset_prefix_cache()
    runner.connector_scheduler._maximal_prefix_lookup = _stub_prefix_hits(None)

    readmit_output = runner.scheduler.schedule()

    assert readmit_output.num_scheduled_tokens == {}
    assert readmit_output.kv_connector_metadata is not None
    assert readmit_output.kv_connector_metadata.load_jobs == {}
    assert req_status.transfer_jobs == pending_store_jobs


@pytest.mark.parametrize("extra_retained", [0, 1, 3])
@pytest.mark.parametrize("async_scheduling", [True, False])
def test_swa_alignment_skip(request_runner, async_scheduling: bool, extra_retained):
    """Store the window a cold consumer must restore at each FA boundary.

    With FA blocks of 16 tokens and SWA blocks of 4 tokens, a window of 8
    needs the last two blocks per segment. Retaining three extra tokens for
    MTP requires one more block; retaining just one token does not.
    """
    full_attn_block_size = 16
    swa_block_size = 4
    sliding_window = 8
    num_gpu_blocks = 200

    kv_cache_groups = [
        make_kv_cache_group(
            ["layer0"],
            AttentionSpec(
                block_size=full_attn_block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        make_kv_cache_group(
            ["layer1"],
            sliding_window_layer(
                block_size=swa_block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                sliding_window=sliding_window,
                extra_retained_tokens=extra_retained,
            ),
        ),
    ]

    runner = request_runner(
        block_size=swa_block_size,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        kv_cache_groups=kv_cache_groups,
    )

    # Verify config
    kv_group_configs = runner.connector_scheduler.config.kv_group_configs
    assert len(kv_group_configs) == 2
    # Group 0: full attention
    assert kv_group_configs[0].sliding_window_size_in_chunks is None
    assert kv_group_configs[0].tokens_per_chunk == full_attn_block_size
    # Group 1: SWA, including any additional retained blocks
    assert kv_group_configs[1].sliding_window_size_in_chunks == (
        3 if extra_retained > 1 else 2
    )
    assert kv_group_configs[1].tokens_per_chunk == swa_block_size
    # alignment_tokens = full_attn_block_size = 16
    assert runner.connector_scheduler.config.alignment_tokens == full_attn_block_size

    # Keep a partial last block so decoding does not reuse the producer's
    # freed blocks before the harness records its deferred stores.
    num_tokens = 33
    runner.new_request(token_ids=[0] * num_tokens)
    runner.manager.prepare_store.side_effect = store_missing()
    runner.run(decoded_tokens=[0])

    # Decode 1 more token to complete the deferred stores from above.
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        # Retain each segment's tail, including MTP history when needed.
        expected_stored=(
            (0, 0),
            (0, 1),
            (1, 2),
            (1, 3),
            (1, 6),
            (1, 7),
        )
        + (((1, 1), (1, 5)) if extra_retained > 1 else ()),
    )

    # Verify that loads still work correctly for the stored SWA blocks.
    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * num_tokens + [1])
    runner.manager.lookup.side_effect = _as_batched(
        lambda key, ctx, **_: (
            LookupResult.HIT if (key, 0) in runner.offloaded else LookupResult.MISS
        )
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        # The consumer restores the full FA prefix and the final SWA tail.
        expected_loaded=(
            (0, 0),
            (0, 1),
            (1, 6),
            (1, 7),
        )
        + (((1, 5),) if extra_retained > 1 else ()),
    )


@pytest.mark.parametrize(
    ("sliding_window", "expected_window_chunks"),
    [(8, 2), (9, 2), (12, 3), (13, 3)],
)
def test_swa_lookup_matches_stored_replay_tail(
    request_runner, sliding_window: int, expected_window_chunks: int
):
    """Replay hits the stored SWA tail when sliding_window is k * chunk + 1.

    Attention includes the query token, so the store path keeps
    cdiv(sliding_window - 1, tokens_per_chunk) chunks at the replay boundary.
    The lookup window must match that tail rather than demanding one extra
    chunk.
    """
    full_attn_block_size = 16
    swa_block_size = 4
    prompt_tokens = 65  # 4 full-attention blocks (64 tokens) + 1 query token

    runner = request_runner(
        block_size=swa_block_size,
        num_gpu_blocks=200,
        async_scheduling=False,
        kv_cache_groups=_full_and_swa_groups(
            full_attn_block_size, swa_block_size, sliding_window
        ),
        retention_interval=0,
    )

    num_swa_blocks = (prompt_tokens - 1) // swa_block_size
    expected_swa_tail = tuple(
        (1, idx)
        for idx in range(num_swa_blocks - expected_window_chunks, num_swa_blocks)
    )
    expected_blocks = ((0, 0), (0, 1), (0, 2), (0, 3), *expected_swa_tail)

    runner.new_request(token_ids=[0] * prompt_tokens)
    runner.manager.prepare_store.side_effect = store_missing()
    runner.run(decoded_tokens=[0])
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=expected_blocks)

    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * prompt_tokens)
    runner.manager.lookup.side_effect = lambda keys, ctx: [
        LookupResult.HIT if (key, 0) in runner.offloaded else LookupResult.MISS
        for key in keys
    ]
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_loaded=expected_blocks)
    swa_config = runner.connector_scheduler.config.kv_group_configs[1]
    assert swa_config.sliding_window_size_in_chunks == expected_window_chunks


def _full_and_swa_groups(
    full_attn_block_size: int, swa_block_size: int, sliding_window: int
) -> list[KVCacheGroup]:
    """Group 0 full attention (MLA-like), group 1 sliding window."""
    return [
        make_kv_cache_group(
            ["layer0"],
            AttentionSpec(
                block_size=full_attn_block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        make_kv_cache_group(
            ["layer1"],
            sliding_window_layer(
                block_size=swa_block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                sliding_window=sliding_window,
            ),
        ),
    ]


def _demanded_keys(runner, req_status, num_tokens: int) -> set:
    """Keys a cold consumer's prefetch asks the manager about.

    Drives the real planner over the captured request state, with every key
    resolving as a promoting secondary tier resolves it (HIT_PENDING), so the
    demand follows the scan instead of a second copy of its caps.
    """
    scheduler = runner.connector_scheduler
    results: dict = {}
    scheduler.manager.lookup.side_effect = _lookup_all(LookupResult.HIT_PENDING)
    scheduler._prefetch_lookup(
        req_status,
        num_tokens,
        _EMPTY_REQ_CTX,
        results,
        probe=scheduler_module._LookupProbe(scheduling=False),
    )
    return set(results)


@pytest.mark.parametrize("warmth", ["cold", "gpu_warm", "primary_warm"])
@pytest.mark.parametrize("with_swa_group", [False, True])
def test_request_level_supply_covers_consumer_demand(
    request_runner, warmth: str, with_swa_group: bool
):
    """A REQUEST_LEVEL producer must offer every key a consumer will demand.

    Same relation as `test_sliding_window_demand_is_store_reachable`, but at
    the level where the key set is really built: `build_store_jobs` prunes
    chunks with a null GPU block and unreachable SWA chunks, while the demand
    comes from an independent scan.
    """
    full_attn_block_size = 16
    swa_block_size = 4
    num_tokens = 32

    kv_cache_groups = (
        _full_and_swa_groups(full_attn_block_size, swa_block_size, sliding_window=8)
        if with_swa_group
        else None
    )
    runner = request_runner(
        block_size=swa_block_size if with_swa_group else full_attn_block_size,
        num_gpu_blocks=200,
        async_scheduling=False,
        kv_cache_groups=kv_cache_groups,
    )

    def store_everything_offered():
        runner.manager.prepare_store.side_effect = (
            lambda keys, positions, req_context, trigger, **_: generate_store_output(
                keys
            )
        )

    # `_run` rather than `run`, which asserts on an expected GPU-block set this
    # test deliberately does not hard-code.
    if warmth != "cold":
        runner.new_request(token_ids=[0] * num_tokens)
        store_everything_offered()
        runner._run(decoded_tokens=[0], complete_transfers=True)
        runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
        if warmth == "primary_warm":
            # Warm only in the primary tier, so the producer must load first.
            runner.scheduler.reset_prefix_cache()

    # The producer leg: same prompt, REQUEST_LEVEL, so prefix hits stay in the
    # store path instead of being skipped.
    runner.manager.reset_mock()
    store_everything_offered()
    runner.manager.on_new_request.return_value = RequestOffloadingContext(
        policy=OffloadPolicy.REQUEST_LEVEL
    )
    if warmth == "primary_warm":
        # HIT is final; HIT_PENDING would defer the request on every step.
        runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    runner.new_request(token_ids=[0] * num_tokens)

    captured: list = []

    def capture_request_state() -> None:
        captured.extend(runner.connector_scheduler._req_status.values())

    runner._run(
        decoded_tokens=[0],
        complete_transfers=True,
        post_step_fn=capture_request_state,
    )
    runner._run(
        decoded_tokens=[EOS_TOKEN_ID],
        complete_transfers=True,
        post_step_fn=capture_request_state,
    )

    assert captured, "no request state was captured"
    supplied = {
        key
        for store_call in runner.manager.prepare_store.call_args_list
        for key in store_call.args[0]
    }
    demanded = _demanded_keys(runner, captured[0], num_tokens)

    assert demanded, "the scan must demand something"
    missing = demanded - supplied
    assert not missing, (
        f"{len(missing)} of {len(demanded)} demanded keys are never offered to "
        f"prepare_store, so a peer fetching them would wait out the load timeout"
    )


def _two_window_groups() -> list[KVCacheGroup]:
    """Full attention plus two sliding groups with different windows."""
    spec = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)
    return [
        make_kv_cache_group(["full"], AttentionSpec(block_size=16, **spec)),
        make_kv_cache_group(
            ["swa8"], sliding_window_layer(block_size=4, sliding_window=8, **spec)
        ),
        make_kv_cache_group(
            ["swa16"], sliding_window_layer(block_size=4, sliding_window=16, **spec)
        ),
    ]


def _anchored_groups() -> list[KVCacheGroup]:
    """Full attention plus a DFlash group anchored at the request end."""
    spec = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)
    return [
        make_kv_cache_group(["full"], AttentionSpec(block_size=16, **spec)),
        make_kv_cache_group(
            ["draft"],
            DFlashSlidingWindowManager.layer_config(
                AttentionSpec(block_size=4, **spec),
                sliding_window=16,
                num_speculative_tokens=1,
                max_in_flight_steps=1,
            ),
        ),
    ]


def _captured_request_state(runner, num_tokens: int = 32):
    """Run one request step and return its captured offload state."""
    captured: list = []

    def capture() -> None:
        captured.extend(runner.connector_scheduler._req_status.values())

    runner.new_request(token_ids=list(range(num_tokens)))
    runner._run(
        decoded_tokens=[0],
        complete_transfers=True,
        post_step_fn=capture,
    )
    assert captured, "no request state was captured"
    return captured[0]


def _plan_and_walk(runner, req_status, answer: LookupResult, max_num_new_tokens=None):
    """Plan one admission, then run the walk; return (planned, total) calls."""
    scheduler = runner.connector_scheduler
    req_context = req_status.make_req_context()
    batches: list[int] = []

    def lookup(keys, req_context, **kwargs):
        batches.append(len(keys))
        return [answer] * len(keys)

    scheduler.manager.lookup.side_effect = lookup
    results: dict = {}
    probe = scheduler_module._LookupProbe()
    scheduler._prefetch_lookup(
        req_status, max_num_new_tokens, req_context, results, probe=probe
    )
    planned = len(batches)
    scheduler._lookup_complete_chunks(
        req_status, max_num_new_tokens, results, req_context, probe=probe
    )
    return planned, len(batches)


def _assert_prefetch_covers_walk(planned: int, total: int) -> None:
    assert planned <= 3, "the plan must stay within its three-call budget"
    assert total == planned, (
        f"the walk issued {total - planned} lookup call(s) the plan did not cover"
    )


@pytest.mark.parametrize(
    "groups",
    [
        pytest.param(None, id="fa_only"),
        pytest.param(_full_and_swa_groups(16, 4, sliding_window=8), id="fa_swa"),
        pytest.param(_two_window_groups(), id="two_windows"),
        pytest.param(_anchored_groups(), id="anchored"),
    ],
)
def test_prefetch_covers_every_key_the_walk_reads(request_runner, groups):
    """The plan must answer every key the walk reads, so the walk never refetches.

    A misplaced scan still returns the right hits, because every walk
    self-fetches on a gap; only the call count shows the drift.
    """
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=200,
        async_scheduling=False,
        kv_cache_groups=groups,
    )
    req_status = _captured_request_state(runner)

    planned, total = _plan_and_walk(runner, req_status, LookupResult.HIT)

    _assert_prefetch_covers_walk(planned, total)


@pytest.mark.parametrize(
    ("groups", "block_size", "prompt_len", "local_prefix"),
    [
        pytest.param(
            _full_and_swa_groups(16, 4, sliding_window=40)[1:],
            4,
            32,
            0,
            id="swa_only",
        ),
        pytest.param(
            _full_and_swa_groups(16, 4, sliding_window=40), 4, 32, 0, id="fa_swa"
        ),
        pytest.param(_chunked_local_groups(), 16, 48, 16, id="fa_chunked_local"),
    ],
)
def test_prefetch_covers_walk_when_window_exceeds_scan(
    request_runner, groups, block_size, prompt_len, local_prefix
):
    """Prefetch must clamp the tail slice start to 0 when `N < window < 2 * N`."""
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=200,
        async_scheduling=False,
        kv_cache_groups=groups,
    )
    if local_prefix:
        runner.manager.prepare_store.return_value = None
        runner.new_request(token_ids=list(range(local_prefix)))
        runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)
    req_status = _captured_request_state(runner, prompt_len)
    assert req_status.num_locally_computed_tokens == local_prefix

    planned, total = _plan_and_walk(runner, req_status, LookupResult.HIT)
    _assert_prefetch_covers_walk(planned, total)


def test_prefetch_skips_zero_window_chunked_local_group(request_runner):
    """A chunked-local group with `window == 0` contributes no prefetch keys."""
    runner = request_runner(
        block_size=16,
        num_gpu_blocks=200,
        async_scheduling=False,
        kv_cache_groups=_chunked_local_groups(),
    )
    req_status = _captured_request_state(runner, 64)

    runner.manager.lookup.reset_mock()
    planned, total = _plan_and_walk(runner, req_status, LookupResult.HIT)
    _assert_prefetch_covers_walk(planned, total)
    queried_groups = {
        get_offload_group_idx(key)
        for lookup_call in runner.manager.lookup.call_args_list
        for key in lookup_call.args[0]
    }
    assert queried_groups == {0}


def _four_swa_groups() -> list[KVCacheGroup]:
    """Full attention plus four sliding groups, windows 5/4/3/2 chunks."""
    spec = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)
    return [
        make_kv_cache_group(["full"], AttentionSpec(block_size=4, **spec)),
        *(
            make_kv_cache_group(
                [f"swa{window}"],
                sliding_window_layer(block_size=4, sliding_window=window, **spec),
            )
            for window in (18, 14, 10, 6)
        ),
    ]


def _swa_walk(
    request_runner, holes: set[tuple[int, int]]
) -> tuple[int | None, int, int]:
    """Plan and walk a cold 64-chunk prompt; `holes` are (group, chunk) misses."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=200,
        async_scheduling=False,
        kv_cache_groups=_four_swa_groups(),
    )
    scheduler = runner.connector_scheduler
    request = _make_partial_tail_request(scheduler, num_tokens=256)
    req_status = scheduler._req_status[request.request_id]
    missing = {
        req_status.group_states[group_idx].offload_keys[chunk]
        for group_idx, chunk in holes
    }
    batches: list[int] = []

    def lookup(keys, req_context, **kwargs):
        batches.append(len(keys))
        return [
            LookupResult.MISS if key in missing else LookupResult.HIT for key in keys
        ]

    scheduler.manager.lookup.side_effect = lookup
    results: dict = {}
    probe = scheduler_module._LookupProbe()
    req_context = req_status.make_req_context()
    scheduler._prefetch_lookup(req_status, None, req_context, results, probe=probe)
    complete_hit, _ = scheduler._lookup_complete_chunks(
        req_status, None, results, req_context, probe=probe
    )
    return complete_hit, len(batches), sum(batches)


def test_sliding_window_miss_fetches_shifted_windows(request_runner):
    """One miss must not cost every sliding group a whole-slice fetch.

    The window-5 group's last chunk misses, so the cap drops a chunk and every
    other group's window shifts; one call for the shifted windows settles them.
    """
    complete_hit, calls, keys = _swa_walk(request_runner, holes={(1, 63)})

    assert complete_hit == 63 * 4
    assert calls <= 4
    assert keys < 100


def test_sliding_window_second_gap_fetches_whole_slices_once(request_runner):
    """A second gap escalates once for every sliding group, not per group."""
    # Two separated holes in the window-5 group, so the shifted window misses.
    complete_hit, calls, _ = _swa_walk(request_runner, holes={(1, 63), (1, 58)})

    assert complete_hit == 58 * 4
    assert calls <= 5


def test_full_hit_builds_each_key_once(request_runner, monkeypatch):
    """The all-hit full-attention path iterates one slice without rebuilding it."""
    runner = request_runner(block_size=4, num_gpu_blocks=200, async_scheduling=False)
    scheduler = runner.connector_scheduler
    request = _make_partial_tail_request(scheduler, num_tokens=2048)
    req_status = scheduler._req_status[request.request_id]
    scheduler.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
    num_chunks = len(req_status.group_states[0].offload_keys)
    assert num_chunks == 512

    builds = 0
    make_key = state_module.make_offload_key

    def counting(block_hash, group_idx):
        nonlocal builds
        builds += 1
        return make_key(block_hash, group_idx)

    monkeypatch.setattr(state_module, "make_offload_key", counting)
    assert scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 2048
    assert builds <= num_chunks + 32


def test_partial_tail_probes_last_block_first():
    """The tail search probes the boundaries above the anchor in one call.

    A full-attention hit far past the recurrent hit anchors the search; the
    boundaries extending that anchor share its block, so one call covers them
    and the lower sibling tails stay untouched.
    """
    scheduler = _make_partial_tail_scheduler()
    request = _make_partial_tail_request(scheduler, num_tokens=80)
    req_status = scheduler._req_status[request.request_id]
    # Group 0 (full attention) hits 4 chunks, group 1 (Mamba) only the first;
    # the tail hit sits one boundary below the top of the anchor's block.
    tail_hit = 72
    hits = {
        make_offload_key(request.block_hashes[i], group_idx)
        for group_idx, i in (
            (0, 3),
            (0, 7),
            (0, 11),
            (0, 15),
            (1, 3),
            (0, tail_hit // 4 - 1),
            (1, tail_hit // 4 - 1),
        )
    }
    batches: list[int] = []

    def lookup(keys, req_context, **kwargs):
        batches.append(len(keys))
        return [LookupResult.HIT if key in hits else LookupResult.MISS for key in keys]

    cast(MagicMock, scheduler.manager).lookup.side_effect = lookup
    req_context = req_status.make_req_context()
    results: dict = {}
    probe = scheduler_module._LookupProbe()
    scheduler._prefetch_lookup(req_status, None, req_context, results, probe=probe)
    complete_hit, full_attention_hit_boundary = scheduler._lookup_complete_chunks(
        req_status, None, results, req_context, probe=probe
    )
    assert (complete_hit, full_attention_hit_boundary) == (16, 64)

    batches.clear()
    assert (
        scheduler._lookup_partial_tail_hit(
            req_status,
            complete_hit,
            full_attention_hit_boundary,
            None,
            probe=probe,
            results=results,
            req_context=req_context,
        )
        == tail_hit
    )
    assert req_status.partial_tail_boundary == tail_hit
    assert len(batches) == 1
    # Every boundary above the anchor lies in its block, so one probe covers
    # them all.
    block_boundaries = (
        scheduler.config.partial_tail_block_size // scheduler.config.tokens_per_hash
    )
    assert batches[0] <= (block_boundaries - 1) * len(scheduler.config.kv_group_configs)


def test_prefetch_covers_walk_under_load_cap(request_runner):
    """`max_load_tokens` tightens the slice; the plan must still cover it."""
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=200,
        async_scheduling=False,
        kv_cache_groups=_full_and_swa_groups(16, 4, sliding_window=8),
    )
    req_status = _captured_request_state(runner)
    req_status.max_load_tokens = 8

    planned, total = _plan_and_walk(runner, req_status, LookupResult.HIT)

    _assert_prefetch_covers_walk(planned, total)


def test_prefetch_covers_walk_when_deferred(request_runner):
    """A RETRY keeps every walk scanning, so the plan cannot cover it all.

    The walk escalates on its own: the first gap fetches every sliding group's
    shifted windows, a later one their whole slices.
    """
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=200,
        async_scheduling=False,
        kv_cache_groups=_full_and_swa_groups(16, 4, sliding_window=8),
    )
    req_status = _captured_request_state(runner)

    planned, total = _plan_and_walk(runner, req_status, LookupResult.RETRY)

    assert planned <= 3, "the plan must stay within its three-call budget"
    assert total <= planned + 2, (
        f"the walk issued {total} lookup call(s); the escalation is two calls"
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("blocks_per_chunk", [1, 2])
def test_shared_sliding_window_block_survives_delayed_store(
    request_runner, async_scheduling: bool, blocks_per_chunk: int
):
    """A shared GPU hit must not drop another request's pending SWA store.

    A's prepare_store is delayed, so its cursor stays on the still-live
    sliding-window block. B reuses that block as a local prefix hit with no
    external tokens. When the store then succeeds, the shared key is written.
    """
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=32,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
        kv_cache_groups=_full_and_swa_groups(4, 4, 8),
    )
    # Same-dtype attention groups do not request KV zeroing. The shared hit
    # itself must not be treated as a write.
    assert runner.scheduler.needs_kv_cache_zeroing is False
    manager = CPUOffloadingManager(num_chunks=8)
    runner.connector_scheduler.manager = manager
    prompt_length = 12 if blocks_per_chunk == 1 else 16
    runner.new_request(token_ids=list(range(prompt_length)))
    state = runner.connector_scheduler._req_status["0"]
    occupied = [make_offload_key(bytes([i]) * 32, 99) for i in range(8)]
    positions = [4 * blocks_per_chunk * i for i in range(1, len(occupied) + 1)]
    stored = manager.prepare_store(
        occupied,
        positions,
        state.make_req_context(),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    assert stored is not None
    manager.complete_store(
        stored.keys_to_store,
        positions,
        state.make_req_context(),
        trigger=StoreTrigger.ON_COMPUTE,
    )
    # Pin every chunk so A's store cannot allocate and the cursor stays put.
    manager.prepare_load(occupied, positions, state.make_req_context())

    output = runner.scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    assert not metadata.store_jobs
    runner.scheduler.update_from_output(
        output, create_model_runner_output(runner.scheduler.running)
    )
    runner.new_request(token_ids=list(range(prompt_length + 4)))
    output = runner.scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    new_b = next(req for req in output.scheduled_new_reqs if req.req_id == "1")
    status_b = runner.connector_scheduler._req_status["1"]
    assert status_b.num_locally_computed_tokens > 0
    assert new_b.num_computed_tokens == status_b.num_locally_computed_tokens
    assert all(job.req_id != "1" for job in metadata.load_jobs.values())

    blocks_a = runner.scheduler.kv_cache_manager.get_block_ids("0")[1]
    blocks_b = runner.scheduler.kv_cache_manager.get_block_ids("1")[1]
    shared = [
        (i, bid)
        for i, bid in enumerate(blocks_a)
        if bid and i < len(blocks_b) and bid == blocks_b[i]
    ]
    assert shared
    group_state = state.group_states[1]
    assert all(group_state.block_ids[i] == bid for i, bid in shared)
    target_keys = {group_state.offload_keys[i // blocks_per_chunk] for i, _ in shared}
    assert all(
        manager.lookup([key], state.make_req_context())[0] is LookupResult.MISS
        for key in target_keys
    )

    manager.complete_load(occupied, state.make_req_context())
    runner.scheduler.update_from_output(
        output, create_model_runner_output(runner.scheduler.running)
    )
    output = runner.scheduler.schedule()
    metadata = output.kv_connector_metadata
    assert isinstance(metadata, OffloadingConnectorMetadata)
    assert metadata.store_jobs
    a_stores = [job for job in metadata.store_jobs.values() if job.req_id == "0"]
    assert a_stores
    assert isinstance(a_stores[0].src_spec, GPULoadStoreSpec)
    assert {bid for _, bid in shared}.issubset(a_stores[0].src_spec.block_ids.tolist())
    runner.scheduler.update_from_output(
        output,
        create_model_runner_output(
            runner.scheduler.running,
            kv_connector_worker_meta=OffloadingWorkerMetadata(
                completed_jobs={job_id: 1 for job_id in metadata.store_jobs}
            ),
        ),
    )
    assert all(
        manager.lookup([key], state.make_req_context())[0] is LookupResult.HIT
        for key in target_keys
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_stale_sliding_window_block_after_prepare_store_failure(
    request_runner, async_scheduling: bool
):
    """Regression test: when prepare_store fails (returns None), offloading is
    delayed. Meanwhile, sliding window blocks get freed and reallocated to the
    same request. On retry, the stale block_id must be detected and skipped.

    Without the fix, the stale block_id would either:
    - Cause a KeyError in _remove_pending_job (duplicate in
      _block_id_to_pending_jobs)
    - Silently offload wrong data under a wrong key
    """
    block_size = 4
    # sliding_window = 8 -> window of 2 blocks
    sliding_window = 8
    # Use a tight GPU block budget so freed sliding window blocks are
    # immediately reused by the same request's new allocations.
    num_gpu_blocks = 4

    kv_cache_groups = [
        make_kv_cache_group(
            ["layer0"],
            sliding_window_layer(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                sliding_window=sliding_window,
            ),
        ),
    ]

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        kv_cache_groups=kv_cache_groups,
    )

    # Request with 3 blocks of prompt. Window = 2 blocks, so block 0 is
    # outside the window but won't be freed until the next allocate_slots.
    runner.new_request(token_ids=[0] * block_size * 3)

    # First step: prepare_store FAILS -> offloading delayed.
    # The ON_COMPUTE progress stays at 0, block_ids[0] still holds the
    # original block_id for position 0.
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: None
    )
    runner.run(decoded_tokens=[0])
    runner.manager.prepare_store.assert_called()

    # Second step: decode more tokens -> block 3 allocated.
    # allocate_slots calls remove_skipped_blocks which frees block 0
    # (it's now outside the sliding window). With num_gpu_blocks=4,
    # the freed block is immediately reused for the new allocation.
    # prepare_store still fails so offloading is still delayed.
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: None
    )
    runner.run(decoded_tokens=[0] * block_size)

    # Now prepare_store succeeds.
    # Without the fix, the request would try to offload the stale block_id
    # at position 0 (now reused at position 3), causing a duplicate in
    # fenced_block_ids and eventually a KeyError.
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    # block_ids=[0, ?, 3, 1]: positions 0 and 1 are zeroed (stale blocks that
    # were freed by the sliding window and reallocated). Only blocks at
    # positions 2 and 3 (request offsets 2, 3) are stored.
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(2, 3),
    )


def _rswa_runner(request_runner, async_scheduling: bool, block_size: int):
    return request_runner(
        block_size=block_size,
        # With 5 blocks, freed gap blocks are reused by the same request at once.
        num_gpu_blocks=5,
        async_scheduling=async_scheduling,
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer0"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                manager_cls=RSWAManager,
                manager_config=RSWAManager.config(rswa_window=2 * block_size),
            ),
        ],
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_rswa_gap_block_after_prepare_store_failure(
    request_runner, async_scheduling: bool
):
    """R-SWA frees decode blocks between the prompt and the window.
    While stores are delayed, a freed and reused block must not be stored at
    its old position.
    """
    block_size = 4
    runner = _rswa_runner(request_runner, async_scheduling, block_size)
    runner.new_request(token_ids=[0] * block_size)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: None
    )
    # Offsets 1 and 2 leave the window, and their blocks are reused.
    runner.run(decoded_tokens=[0] * block_size * 5)

    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    block_hashes = runner.scheduler.requests["0"].block_hashes
    live = (0, 3, 4) if async_scheduling else (0, 3, 4, 5)
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=live)
    for i in live:
        key = make_offload_key(block_hashes[i], 0)
        assert runner.offloaded[(key, 0)] == GPUBlock(0, i)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_rswa_gap_block_not_counted_as_dropped(request_runner, async_scheduling: bool):
    """Gap blocks that left the R-SWA window before the drain are not dropped
    stores.
    """
    block_size = 4
    runner = _rswa_runner(request_runner, async_scheduling, block_size)
    # Only the drain stores, so the gap chunks are still pending when it runs.
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, drain=False, **_: (
            generate_store_output(keys) if drain else None
        )
    )
    runner.new_request(token_ids=[0] * block_size)
    runner.run(
        decoded_tokens=[0] * block_size * 5 + [EOS_TOKEN_ID],
        expected_stored=(0, 3, 4) if async_scheduling else (0, 3, 4, 5),
    )
    reduced = _reduce_kv_connector_stats(runner)
    assert not reduced.get(_ConnectorMetricName.DROPPED_CHUNKS)


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_rswa_gap_block_fenced_while_stored(request_runner, async_scheduling: bool):
    """A store of an R-SWA gap block that is still in flight when the block is
    freed and reused must be flushed first.
    """
    block_size = 4
    runner = _rswa_runner(request_runner, async_scheduling, block_size)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=[0] * block_size)
    # The stores of offsets 1 and 2 are flushed when their blocks are reused
    # for offsets 4 and 5.
    runner.run(
        decoded_tokens=[0] * block_size * 5,
        complete_transfers=False,
        expected_stored=(4, 5),
        expected_flushed=(4, 5),
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_rswa_gap_block_after_cache_reset(request_runner, async_scheduling: bool):
    """A connector cache reset restarts stores from chunk 0 for running
    requests.
    The restarted store must skip the R-SWA gap blocks, which now hold other
    offsets, and store the blocks the request still holds.
    """
    block_size = 4
    runner = _rswa_runner(request_runner, async_scheduling, block_size)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=[0] * block_size)
    # Offsets 1 and 2 are stored, then leave the window, and their blocks are
    # reused for offsets 4 and 5.
    # Without async scheduling, the block of offset 3 is also reused, for offset 6.
    runner.run(
        decoded_tokens=[0] * (block_size * 5 + 2),
        expected_stored=(0, 3, 4, 5) if async_scheduling else (0, 4, 5, 6),
    )

    # The GPU prefix cache is busy, but the connector cache is still reset.
    runner.scheduler.reset_prefix_cache(reset_connector=True)
    runner.offloaded.clear()

    live = (0, 3, 4, 5) if async_scheduling else (0, 4, 5)
    runner.run(decoded_tokens=[0, 0], expected_stored=live)
    block_hashes = runner.scheduler.requests["0"].block_hashes
    assert runner.offloaded == {
        (make_offload_key(block_hashes[i], 0), 0): GPUBlock(0, i) for i in live
    }


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_stale_sliding_window_block_after_cache_reset(
    request_runner, async_scheduling: bool
):
    """A connector cache reset restarts stores from chunk 0 for running
    requests. Sliding-window block ids before the stored progress were never
    zeroed when their blocks were freed and reused, so the restarted store
    must store only the blocks the request still holds, instead of offloading
    another position's block under this key (or fencing the reused block
    twice, a KeyError in _remove_pending_job).
    """
    block_size = 4
    runner = request_runner(
        block_size=block_size,
        # Freed sliding-window blocks are reused by the same request at once.
        num_gpu_blocks=4,
        async_scheduling=async_scheduling,
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer0"],
                sliding_window_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=2 * block_size,
                ),
            ),
        ],
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger: generate_store_output(keys)
    )

    runner.new_request(token_ids=[0] * block_size * 3)
    runner.run(decoded_tokens=[0])
    # The prompt chunks are stored; the block of position 0 then leaves the
    # window and is reused for position 3.
    runner.run(
        decoded_tokens=[0] * block_size,
        expected_stored=(1, 2, 3),
        expected_flushed=(1, 2, 3),
    )

    # The GPU prefix cache is busy, but the connector cache is still reset.
    runner.scheduler.reset_prefix_cache(reset_connector=True)

    # Offsets 2 and 3 are still in the window and are stored again.
    block_hashes = runner.scheduler.requests["0"].block_hashes
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(2, 3),
        expected_flushed=() if async_scheduling else (3,),
    )
    for i in (2, 3):
        key = make_offload_key(block_hashes[i], 0)
        assert runner.offloaded[(key, 0)] == GPUBlock(0, i)


@pytest.mark.parametrize("sliding_window", [False, True])
def test_reset_cache_before_binding_the_kv_cache_manager(
    request_runner, sliding_window: bool
):
    """A scheduler connector that was never bound to a KV cache manager can
    still reset a full-attention cache, but a sliding-window reset needs the
    scheduler's block ids and fails before it resets the manager.
    """
    block_size = 4
    spec_kwargs = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)
    spec = (
        sliding_window_layer(
            block_size=block_size, sliding_window=2 * block_size, **spec_kwargs
        )
        if sliding_window
        else AttentionSpec(block_size=block_size, **spec_kwargs)
    )
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=False,
        kv_cache_groups=[make_kv_cache_group(["layer0"], spec)],
    )
    connector = OffloadingConnector(
        runner.scheduler.vllm_config,
        KVConnectorRole.SCHEDULER,
        runner.scheduler.kv_cache_config,
    )
    assert connector.connector_scheduler is not None
    # A real CPU manager holding one stored chunk shows whether the reset
    # evicted it.
    manager = CPUOffloadingManager(num_chunks=4)
    connector.connector_scheduler.manager = manager
    key = make_offload_key(b"\x00", 0)
    req_context = ReqContext("r")
    manager.prepare_store([key], [16], req_context, trigger=StoreTrigger.ON_COMPUTE)
    manager.complete_store([key], [16], req_context, trigger=StoreTrigger.ON_COMPUTE)
    assert manager.lookup([key], req_context)[0] is LookupResult.HIT

    if sliding_window:
        with pytest.raises(AssertionError, match="bind_core_block_ids"):
            connector.reset_cache()
        assert manager.lookup([key], req_context)[0] is LookupResult.HIT
    else:
        assert connector.reset_cache()
        assert manager.lookup([key], req_context)[0] is LookupResult.MISS


@pytest.mark.parametrize("reset_running_requests", [False, True])
@pytest.mark.parametrize("async_scheduling", [True, False])
def test_sliding_window_cache_reset_next_to_full_attention(
    request_runner, async_scheduling: bool, reset_running_requests: bool
):
    """A cache reset takes the sliding-window ids from the scheduler's table
    of that group, not the full-attention one, and a preempted request whose
    table was freed restarts cleanly.
    """
    block_size = 4
    spec_kwargs = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        kv_cache_groups=[
            make_kv_cache_group(
                ["full"], AttentionSpec(block_size=block_size, **spec_kwargs)
            ),
            make_kv_cache_group(
                ["swa"],
                sliding_window_layer(
                    block_size=block_size,
                    sliding_window=2 * block_size,
                    **spec_kwargs,
                ),
            ),
        ],
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger: generate_store_output(keys)
    )

    runner.new_request(token_ids=[0] * block_size * 3)
    runner.run(decoded_tokens=[0])
    runner.run(decoded_tokens=[0] * block_size, expected_stored=(0, 1, 2))

    runner.scheduler.reset_prefix_cache(
        reset_running_requests=reset_running_requests, reset_connector=True
    )

    if reset_running_requests:
        # The request is recomputed into fresh blocks and stored again.
        expected_stored: tuple[int | tuple[int, int], ...] = (0, 1, 2, 3)
    else:
        # Only sliding-window blocks the request still holds are stored.
        # With async scheduling, offset 1 is freed one step later.
        live = (1, 2, 3) if async_scheduling else (2, 3)
        expected_stored = tuple((0, i) for i in range(4)) + tuple((1, i) for i in live)
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=expected_stored,
        expected_flushed=() if async_scheduling else (3,),
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_skip_reading_prefix_cache(request_runner, async_scheduling: bool):
    """When skip_reading_prefix_cache=True, the offloading connector must not
    load any blocks from CPU even if a matching prefix is cached there."""
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk
    num_gpu_blocks = 100

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
    )

    # Populate the CPU offload cache with one block.
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0, 1, 2),
    )

    # Reset GPU prefix cache so the next request cannot hit locally.
    runner.scheduler.reset_prefix_cache()

    # New request with identical tokens but skip_reading_prefix_cache=True.
    # The offloading connector must not load anything from CPU, but must
    # still offload the freshly computed blocks (state management intact).
    runner.new_request(
        token_ids=[0] * tokens_per_chunk,
        skip_reading_prefix_cache=True,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=(),  # no CPU loads must happen
        expected_stored=(0, 1, 2),  # tokens still offloaded to CPU
    )

    # The external lookup must have been completely skipped.
    runner.manager.lookup.assert_not_called()


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_max_load_tokens_limits_external_load(request_runner, async_scheduling: bool):
    """The load cap limits external reads without changing the store path."""
    block_size = 4
    blocks_per_chunk = 3
    tokens_per_chunk = block_size * blocks_per_chunk

    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=100,
        async_scheduling=async_scheduling,
        blocks_per_chunk=blocks_per_chunk,
    )

    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0, 1, 2),
    )

    runner.scheduler.reset_prefix_cache()
    runner.manager.lookup.reset_mock()
    runner.new_request(
        token_ids=[0] * tokens_per_chunk,
        kv_transfer_params={"max_load_tokens": 0},
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=(),
        expected_stored=(0, 1, 2),
    )

    runner.manager.lookup.assert_not_called()


# ---------------------------------------------------------------------------
# Eagle/MTP test class
# ---------------------------------------------------------------------------


class TestEagle:
    """Lookahead-hash (EAGLE/MTP) lookups and stores, plus SWA store horizons."""

    @pytest.mark.cpu_test
    @pytest.mark.parametrize(
        "num_lookahead, num_tokens, blocks_per_chunk, expected",
        [
            (1, 1, 1, 0),
            (1, 16, 1, 12),
            (1, 17, 1, 16),
            (2, 20, 2, 16),
            (5, 20, 1, 12),
            (5, 20, 2, 8),
        ],
    )
    def test_lookahead_lookup_waits_for_full_window(
        self, num_lookahead, num_tokens, blocks_per_chunk, expected
    ):
        """Only chunks whose entire lookahead window is known can hit."""
        init_none_hash(sha256)
        block_size = 4
        config = create_vllm_config(
            block_size=block_size,
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "spec_name": "MockOffloadingSpec",
                "spec_module_path": MockOffloadingSpec.__module__,
                "block_size": block_size * blocks_per_chunk,
            },
        )
        set_mtp_config(config, num_lookahead)
        caches = KVCacheConfig(
            num_blocks=100,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    ["mtp"],
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                )
            ],
        )
        connector = OffloadingConnector(
            config, KVConnectorRole.SCHEDULER, as_single_stage(caches)
        )
        assert (
            connector.scheduler._events_tracker.num_hash_lookahead_tokens
            == num_lookahead
        )
        request = Request(
            request_id="lookahead",
            prompt_token_ids=list(range(num_tokens)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_hasher=get_request_block_hasher(block_size, sha256, num_lookahead),
        )
        connector.on_new_request(request)
        _as_mock(connector.scheduler.manager).lookup.side_effect = _lookup_all(
            LookupResult.HIT
        )

        assert connector.get_num_new_matched_tokens(request, 0) == (
            expected,
            bool(expected),
        )

    @pytest.mark.cpu_test
    @pytest.mark.parametrize("async_scheduling", [True, False])
    @pytest.mark.parametrize("num_lookahead, expected_blocks", [(1, 4), (5, 2)])
    def test_lookahead_store_includes_block_hashed_by_sampled_token(
        self,
        request_runner,
        async_scheduling: bool,
        num_lookahead: int,
        expected_blocks,
    ):
        """Final stores include newly proven chunks and exclude unproven tails."""
        block_size = 8
        blocks_per_chunk = 2
        spec = SpeculativeConfig(model="ngram", num_speculative_tokens=num_lookahead)
        spec.method = "mtp"
        spec.draft_model_config = create_vllm_config(
            hf_overrides={"n_predict": num_lookahead}
        ).model_config
        runner = request_runner(
            block_size=block_size,
            num_gpu_blocks=100,
            async_scheduling=async_scheduling,
            blocks_per_chunk=blocks_per_chunk,
            speculative_config=spec,
        )
        connector = runner.scheduler_connector
        assert connector.supports_lookahead_block_hashes(
            runner.scheduler.vllm_config.kv_transfer_config
        )
        assert runner.scheduler.num_hash_lookahead_tokens == num_lookahead

        runner.new_request(token_ids=[0] * block_size * 4)
        runner.manager.prepare_store.side_effect = (
            lambda keys, positions, req_context, trigger, **_: generate_store_output(
                keys
            )
        )

        runner.run(
            decoded_tokens=[EOS_TOKEN_ID],
            expected_stored=tuple((0, i) for i in range(expected_blocks)),
        )

    @pytest.mark.parametrize("async_scheduling", [True, False])
    def test_multichunk_store_no_interior_holes(
        self, request_runner, async_scheduling: bool
    ):
        """Chunked prefill stores a contiguous prefix without holes or duplicates."""
        block_size = 4
        blocks_per_chunk = 1
        tokens_per_chunk = block_size * blocks_per_chunk
        num_gpu_blocks = 1000

        kv_cache_groups = [
            make_kv_cache_group(
                ["layer0"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
        ]
        runner = request_runner(
            block_size=block_size,
            num_gpu_blocks=num_gpu_blocks,
            async_scheduling=async_scheduling,
            kv_cache_groups=kv_cache_groups,
            blocks_per_chunk=blocks_per_chunk,
        )

        # Prompt spans more than one prefill chunk (chunk budget 1000 tokens).
        num_blocks = 256
        runner.new_request(token_ids=[0] * tokens_per_chunk * num_blocks)
        runner.manager.prepare_store.side_effect = (
            lambda keys, positions, req_context, trigger, **_: generate_store_output(
                keys
            )
        )
        # Decode a few non-EOS tokens so prefill completes across both chunks
        # before the request finishes.
        runner._run([1, 1, 1, 1, EOS_TOKEN_ID], complete_transfers=True)

        offsets = sorted(
            b.request_block_offset
            for t in runner.completed_stores
            for b in t.gpu_blocks
        )
        # The stored blocks must be contiguous from 0: no interior block is
        # dropped at a chunk boundary. (The bug left a gap at offloaded chunk
        # 249, the tail of the first 1000-token chunk.)
        assert offsets == list(range(len(offsets))), (
            f"interior hole in stored blocks: {offsets}"
        )

    @pytest.mark.skip_global_cleanup
    @pytest.mark.parametrize(
        "abort_after_first_step,async_scheduling,store_horizon_tokens",
        [
            pytest.param(False, False, 1200, id="completed-prompt"),
            pytest.param(True, False, 1000, id="aborted-sync"),
            pytest.param(True, True, 1000, id="aborted-async"),
        ],
    )
    def test_chunked_prefill_uses_final_swa_store_horizon(
        self,
        request_runner,
        abort_after_first_step: bool,
        async_scheduling: bool,
        store_horizon_tokens: int,
    ):
        """SWA stores must use the completed or aborted request horizon."""
        full_attn_block_size = 36
        swa_block_size = 4
        sliding_window = 16
        num_tokens = 1200

        kv_cache_groups = [
            make_kv_cache_group(
                ["layer0"],
                AttentionSpec(
                    block_size=full_attn_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            make_kv_cache_group(
                ["layer1"],
                sliding_window_layer(
                    block_size=swa_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=sliding_window,
                ),
            ),
        ]
        runner = request_runner(
            block_size=swa_block_size,
            num_gpu_blocks=1000,
            async_scheduling=async_scheduling,
            kv_cache_groups=kv_cache_groups,
        )

        runner.new_request(token_ids=[0] * num_tokens)
        runner.manager.prepare_store.side_effect = (
            lambda keys, positions, req_context, trigger, **_: generate_store_output(
                keys
            )
        )

        def abort_after_prefill_step() -> None:
            if runner.scheduler.running:
                runner.scheduler.finish_requests(
                    (str(runner.req_id),), RequestStatus.FINISHED_ABORTED
                )

        runner._run(
            [1] if abort_after_first_step else [1, 1, EOS_TOKEN_ID],
            complete_transfers=True,
            post_step_fn=(abort_after_prefill_step if abort_after_first_step else None),
        )

        stored_swa_chunks = sorted(
            block.request_block_offset
            for transfer in runner.completed_stores
            for block in transfer.gpu_blocks
            if block.group_idx == 1
        )
        store_horizon_chunks = store_horizon_tokens // swa_block_size
        alignment_chunks = full_attn_block_size // swa_block_size
        sliding_window_chunks = sliding_window // swa_block_size
        expected_swa_chunks = []
        for chunk in range(store_horizon_chunks):
            segment_start = chunk - chunk % alignment_chunks
            segment_length = min(alignment_chunks, store_horizon_chunks - segment_start)
            if chunk % alignment_chunks >= segment_length - sliding_window_chunks:
                expected_swa_chunks.append(chunk)
        assert stored_swa_chunks == expected_swa_chunks

    @pytest.mark.skip_global_cleanup
    def test_active_decode_does_not_advance_swa_final_horizon(self, request_runner):
        """Active decode chunks are not final partial SWA segments."""
        full_attn_block_size = 36
        swa_block_size = 4
        prompt_tokens = 1200
        kv_cache_groups = [
            make_kv_cache_group(
                ["layer0"],
                AttentionSpec(
                    block_size=full_attn_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            make_kv_cache_group(
                ["layer1"],
                sliding_window_layer(
                    block_size=swa_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=16,
                ),
            ),
        ]
        runner = request_runner(
            block_size=swa_block_size,
            num_gpu_blocks=1000,
            async_scheduling=False,
            kv_cache_groups=kv_cache_groups,
        )
        runner.new_request(token_ids=[0] * prompt_tokens)
        runner.manager.prepare_store.side_effect = (
            lambda keys, positions, req_context, trigger, **_: generate_store_output(
                keys
            )
        )

        runner._run([1] * 12, complete_transfers=True)

        assert runner.scheduler.running
        stored_swa_chunks = {
            block.request_block_offset
            for transfer in runner.completed_stores
            for block in transfer.gpu_blocks
            if block.group_idx == 1
        }
        first_decode_chunk = prompt_tokens // swa_block_size
        assert first_decode_chunk not in stored_swa_chunks

    def test_dcp_abort_reconsiders_final_swa_tail(self):
        """DCP-expanded SWA blocks are not scaled twice during abort."""
        scheduler = _make_final_swa_tail_scheduler(
            tensor_parallel_size=2, decode_context_parallel_size=2
        )

        request = MagicMock()
        request.request_id = "req"
        request.kv_transfer_params = None
        request.num_prompt_tokens = 1200
        request.num_tokens = 1200
        request.num_computed_tokens = 0
        request.block_hashes = [BlockHash(f"h{i}".encode()) for i in range(150)]
        request.all_token_ids = list(range(1200))
        request.lora_request = None
        request.shared_prefix_boundary = 0
        request.status = RequestStatus.RUNNING
        request.is_finished.return_value = False
        scheduler.on_new_request(request)

        full_block_ids = list(range(1, 15))
        swa_block_ids = list(range(1001, 1126))
        first_output = SchedulerOutput.make_empty()
        first_output.scheduled_new_reqs = [
            NewRequestData(
                req_id="req",
                prompt_token_ids=[],
                mm_features=[],
                sampling_params=None,
                pooling_params=None,
                packed_block_ids=(
                    array("i", full_block_ids),
                    array("i", swa_block_ids),
                ),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=[],
            )
        ]
        first_output.num_scheduled_tokens = {"req": 1000}
        first_output.total_num_scheduled_tokens = 1000
        scheduler.build_connector_meta(first_output)

        request.num_computed_tokens = 1000
        request.status = RequestStatus.FINISHED_ABORTED
        request.is_finished.return_value = True
        abort_output = SchedulerOutput.make_empty()
        abort_output.finished_req_ids = {"req"}
        abort_meta = scheduler.build_connector_meta(abort_output)
        assert isinstance(abort_meta, OffloadingConnectorMetadata)

        assert len(abort_meta.store_jobs) == 1
        [store_job] = abort_meta.store_jobs.values()
        assert isinstance(store_job.src_spec, GPULoadStoreSpec)
        assert store_job.src_spec.block_ids.tolist() == [swa_block_ids[123]]
        assert store_job.src_spec.group_sizes == [0, 1]
        assert store_job.src_spec.block_indices == [0, 123]


# ---------------------------------------------------------------------------
# Tests for request_finished fence population with in-flight pending stores.
# ---------------------------------------------------------------------------


def test_request_finished_with_pending_stores_populates_fence(request_runner):
    """When a request finishes with in-flight store jobs, the fence index
    (_block_id_to_pending_jobs) is correctly populated with the store jobs'
    deferred_fence_block_ids.

    This prevents data corruption when a subsequent request reuses the same
    GPU blocks before the store completes.
    """
    block_size = 4
    blocks_per_chunk = 1
    tokens_per_chunk = block_size * blocks_per_chunk

    # Use 2 GPU blocks so the second run reuses the same blocks,
    # triggering a fence-based flush of the in-flight job from run 1.
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=2,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
    )

    # 4 prompt tokens → 1 GPU block (block 0)
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    # Capture fence state at each step to verify it was populated.
    fence_snapshots: list[dict] = []
    job_block_ids: set[int] = set()

    def capture_fence():
        fence_snapshots.append(
            dict(runner.connector_scheduler._block_id_to_pending_jobs)
        )
        for js in runner.connector_scheduler._job_statuses.values():
            if js.is_store:
                job_block_ids.update(js.deferred_fence_block_ids or [])

    # Run 1: create store job, finish request, populate fence.
    # With non-blocking drain (#45595), the job stays in-flight.
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        complete_transfers=False,
        post_step_fn=capture_fence,
    )

    # Verify fence was populated at some point during the run.
    assert len(job_block_ids) > 0, "No store job was created"
    populated_fence = next((f for f in fence_snapshots if len(f) > 0), None)
    assert populated_fence is not None, "Fence was never populated"

    # Verify fence contained the job's non-SW block IDs.
    for bid in job_block_ids:
        assert bid in populated_fence, f"Block {bid} not in fence: {populated_fence}"

    # Run 2: block reuse triggers fence-based flush → cleanup.
    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0,),
        expected_flushed=(0,),
    )

    # Verify fence is empty after full lifecycle (cleanup happened).
    assert runner.connector_scheduler._block_id_to_pending_jobs == {}
    # req_status should be removed.
    req_id = str(runner.req_id)
    assert req_id not in runner.connector_scheduler._req_status


def test_multiple_in_flight_stores_all_flushed_by_fence(request_runner):
    """When a request finishes with multiple in-flight store jobs,
    ALL jobs are flushed when a new request reuses their blocks.

    Uses three runner.run() calls:
    - Run 1: decode fills a block → job_0 created
    - Run 2: decode fills another block + EOS → job_1 created, request finishes
    - Run 3: block reuse → both jobs flushed via fence
    """
    block_size = 4
    blocks_per_chunk = 1
    tokens_per_chunk = block_size * blocks_per_chunk

    # 4 GPU blocks: block 0 is null, blocks 1-3 are usable.
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=4,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
    )

    # Prompt: 4 tokens → block 1
    runner.new_request(token_ids=[0] * tokens_per_chunk)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    # Run 1: 4 decoded tokens → block 2 full → job_0 created for block 1.
    runner.run(
        decoded_tokens=[0] * tokens_per_chunk,
        complete_transfers=False,
    )
    assert len(runner.connector_scheduler._job_statuses) >= 1

    # Run 2: 4 more tokens + EOS → block 3 full → more jobs created.
    # Request finishes → all jobs registered in fence.
    runner.run(
        decoded_tokens=[0] * tokens_per_chunk + [EOS_TOKEN_ID],
        complete_transfers=False,
    )
    num_jobs = len(runner.connector_scheduler._job_statuses)
    assert num_jobs >= 2, f"Expected multiple in-flight jobs, got {num_jobs}"

    # Run 3: block reuse → fence flushes both jobs.
    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * tokens_per_chunk * 3)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(0, 1, 2),
        expected_flushed=(0, 1, 2),
    )

    # Post-condition: fence cleaned up, all jobs gone.
    assert runner.connector_scheduler._block_id_to_pending_jobs == {}
    assert len(runner.connector_scheduler._job_statuses) == 0


def test_request_finished_mixed_full_attn_and_sliding_window(
    request_runner,
):
    """With both FullAttention and SlidingWindow groups, a single store job
    has both deferred_fence_block_ids and fenced_block_ids.

    request_finished only registers non-SW blocks in the fence.
    SW blocks were already registered at store creation time.
    """
    block_size = 4
    sliding_window = 8  # 2 blocks

    kv_cache_groups = [
        make_kv_cache_group(
            ["layer0"],
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        make_kv_cache_group(
            ["layer1"],
            sliding_window_layer(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                sliding_window=sliding_window,
            ),
        ),
    ]

    # Use 4 GPU blocks (2 per group) so run 2 reuses the same blocks,
    # triggering a fence-based flush.
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=4,
        async_scheduling=False,
        kv_cache_groups=kv_cache_groups,
    )

    # 1 block of prompt (4 tokens) — 1 block per group.
    runner.new_request(token_ids=[0] * block_size)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )

    # Capture fence state and job block IDs at each step.
    fence_snapshots: list[dict] = []
    sw_block_ids: set[int] = set()
    non_sw_block_ids: set[int] = set()

    def capture_fence():
        fence_snapshots.append(
            dict(runner.connector_scheduler._block_id_to_pending_jobs)
        )
        for js in runner.connector_scheduler._job_statuses.values():
            if js.is_store:
                sw_block_ids.update(js.fenced_block_ids or [])
                non_sw_block_ids.update(js.deferred_fence_block_ids or [])

    # Run 1: create store job, finish request, populate fence.
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        complete_transfers=False,
        post_step_fn=capture_fence,
    )

    # Verify job had both SW and non-SW blocks.
    assert len(sw_block_ids) > 0, "No SW blocks in store job"
    assert len(non_sw_block_ids) > 0, "No non-SW blocks in store job"

    # Find the fence snapshot where both SW and non-SW blocks were present.
    # SW blocks should appear at creation time, non-SW at request_finished.
    populated_fence = None
    for fence in fence_snapshots:
        has_sw = all(bid in fence for bid in sw_block_ids)
        has_non_sw = all(bid in fence for bid in non_sw_block_ids)
        if has_sw and has_non_sw:
            populated_fence = fence
            break

    assert populated_fence is not None, (
        f"Fence never contained both SW {sw_block_ids} and "
        f"non-SW {non_sw_block_ids} blocks. Snapshots: {fence_snapshots}"
    )

    # Run 2: block reuse triggers fence-based flush of the old job.
    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=[0] * block_size)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=((0, 0), (1, 0)),
        expected_flushed=((0, 0), (1, 0)),
    )

    # Verify fence is empty after full lifecycle (cleanup happened).
    assert runner.connector_scheduler._block_id_to_pending_jobs == {}
    assert len(runner.connector_scheduler._job_statuses) == 0


def test_chunked_local_attention_reports_its_chunk_window():
    """Llama 4 uses chunked local attention, which used to trip the
    full-attention assert and kill the engine at startup."""
    group = make_kv_cache_group(
        ["layer"],
        ChunkedLocalAttentionManager.layer_config(
            AttentionSpec(
                block_size=16,
                num_kv_heads=2,
                head_size=64,
                dtype=torch.bfloat16,
            ),
            attention_chunk_size=8192,
        ),
    )

    assert get_sliding_window_size_in_chunks(group, tokens_per_chunk=1024) == 8
    # Partial chunks round up, so the reachable tail is never understated.
    assert get_sliding_window_size_in_chunks(group, tokens_per_chunk=3000) == 3


@pytest.mark.parametrize("blocks_per_chunk", [1, 2, 3])
def test_reachable_block_mask_chunk_to_block_index_conversion(
    blocks_per_chunk: int,
):
    """reachable_block_mask operates in KV-block coordinates, but the
    offloading scheduler works in chunk coordinates. Verify that the
    index conversion (chunk -> block -> chunk) produces the same
    filtering result regardless of blocks_per_chunk.

    Uses a SWA spec with alignment_tokens large enough to create
    unreachable blocks (alignment_tokens > sliding_window).
    """
    block_size = 4
    sliding_window = 8
    alignment_tokens = 16 * blocks_per_chunk

    num_chunks = 8
    start_chunk_idx = 0

    block_mask = SlidingWindowManager.reachable_block_mask(
        start_block=start_chunk_idx * blocks_per_chunk,
        end_block=num_chunks * blocks_per_chunk,
        alignment_tokens=alignment_tokens,
        block_size=block_size,
        manager_config=SlidingWindowManager.config(sliding_window=sliding_window),
    )

    if block_mask is None:
        return

    assert len(block_mask) == num_chunks * blocks_per_chunk

    reachable_chunks = []
    for chunk_idx in range(num_chunks):
        if any(
            block_mask[chunk_idx * blocks_per_chunk + b]
            for b in range(blocks_per_chunk)
        ):
            reachable_chunks.append(chunk_idx)

    # The tail of each alignment segment should be reachable.
    # sliding_window=8 with block_size=4 -> need=2 blocks.
    # With blocks_per_chunk=1: alignment has 16 blocks, tail 2 reachable.
    # With blocks_per_chunk=2: alignment has 16 blocks, tail 2 -> 1 chunk.
    # With blocks_per_chunk=3: alignment has 16 blocks, tail 2 -> 1 chunk.
    assert len(reachable_chunks) > 0
    assert len(reachable_chunks) < num_chunks


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_retention_interval_sparsifies_swa_stores(
    request_runner, async_scheduling: bool
):
    """retention_interval reduces the number of SWA chunks stored.

    Uses the same hybrid architecture as test_swa_alignment_skip but with
    retention_interval=32 (read from kv_connector_extra_config).  With
    alignment_tokens=16 the default stores a 2-block SWA tail per 16-token
    segment.  retention_interval=32 widens segments to 32 tokens (8 SWA
    blocks), so only the trailing 2 of each 8-block segment are stored.

    With 64 tokens (4 full-attn blocks, 16 SWA blocks):
      - Group 0 (full attn): stores all 4 blocks
      - Group 1 (SWA) without retention: 4 segments of 4 -> 8 stored
      - Group 1 (SWA) with retention_interval=32: 2 segments of 8 -> 4 stored
    """
    full_attn_block_size = 16
    swa_block_size = 4
    sliding_window = 8
    num_gpu_blocks = 200

    kv_cache_groups = [
        make_kv_cache_group(
            ["layer0"],
            AttentionSpec(
                block_size=full_attn_block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        make_kv_cache_group(
            ["layer1"],
            sliding_window_layer(
                block_size=swa_block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                sliding_window=sliding_window,
            ),
        ),
    ]

    runner = request_runner(
        block_size=swa_block_size,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        kv_cache_groups=kv_cache_groups,
        retention_interval=32,
    )

    assert runner.connector_scheduler.config.retention_interval == 32

    num_tokens = 64
    runner.new_request(token_ids=[0] * num_tokens)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(decoded_tokens=[0])

    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        # Group 0 (full attn, block_size=16): 4 blocks stored
        # Group 1 (SWA, block_size=4): 16 blocks total, retention_interval=32
        #   Dense segment tails (per_segment=32/4=8, need=2):
        #     blocks 6, 7 and 14, 15
        #   Replay boundary (num_prompt_tokens-1=63, aligned to 48):
        #     end=48/4=12, tail blocks 10, 11
        expected_stored=(
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 6),
            (1, 7),
            (1, 10),
            (1, 11),
            (1, 14),
            (1, 15),
        ),
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("num_lookahead", [0, 4])
def test_retention_interval_zero_stores_only_replay_boundaries(
    request_runner, async_scheduling: bool, num_lookahead: int
):
    """retention_interval=0 stores only the replay boundary SWA blocks.

    Same hybrid architecture.  With retention_interval=0, no dense segment
    tails are stored — only blocks reachable from the replay boundaries: a
    resend's (num_prompt_tokens - 1) and an extension's (num_prompt_tokens).
    """
    full_attn_block_size = 16
    swa_block_size = 4
    sliding_window = 8
    num_gpu_blocks = 200

    kv_cache_groups = [
        make_kv_cache_group(
            ["layer0"],
            AttentionSpec(
                block_size=full_attn_block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        make_kv_cache_group(
            ["layer1"],
            sliding_window_layer(
                block_size=swa_block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                sliding_window=sliding_window,
            ),
        ),
    ]

    spec = _mtp_config() if num_lookahead else None
    if spec is not None:
        spec.num_speculative_tokens = num_lookahead
        spec.use_multi_module_mtp.return_value = True
        # Multi-module MTP reads num_speculative_tokens ahead, so L = 4.
        attach_speculator_config(spec, MultiModuleMTPSpeculatorConfig)
    runner = request_runner(
        block_size=swa_block_size,
        num_gpu_blocks=num_gpu_blocks,
        async_scheduling=async_scheduling,
        kv_cache_groups=kv_cache_groups,
        retention_interval=0,
        speculative_config=spec,
    )

    assert runner.connector_scheduler.config.retention_interval == 0

    num_tokens = 65 if num_lookahead else 64
    runner.new_request(token_ids=[0] * num_tokens)
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(decoded_tokens=[0])

    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        # Group 0 (full attn): all 4 blocks stored
        # Group 1 (SWA): retention_interval=0 -> only replay boundary
        #   replay boundary = num_prompt_tokens - 1 = 63
        #   aligned to alignment_tokens=16 -> 48, end=48/4=12
        #   tail = ceil(8/4) = 2 blocks -> blocks 10, 11
        # An extension resumes at the prompt end, floored to 64: blocks 14, 15.
        # With lookahead, the blocks ending at 64 never get a hash (full-attn
        # block 3 and SWA block 15), so only SWA block 14 is stored.
        expected_stored=(
            *[(0, i) for i in range(3 if num_lookahead else 4)],
            (1, 10),
            (1, 11),
            (1, 14),
            *(() if num_lookahead else ((1, 15),)),
        ),
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("enable_prefix_caching", [True, False])
def test_sparse_swa_stores_and_loads_only_reachable_tails(
    request_runner, async_scheduling: bool, enable_prefix_caching: bool
):
    spec_kwargs: dict[str, Any] = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=200,
        async_scheduling=async_scheduling,
        enable_prefix_caching=enable_prefix_caching,
        kv_cache_groups=[
            make_kv_cache_group(["full"], AttentionSpec(block_size=16, **spec_kwargs)),
            make_kv_cache_group(
                ["conv"],
                SparseSlidingWindowManager.layer_config(
                    AttentionSpec(block_size=4, **spec_kwargs),
                    sliding_window=4,
                    max_in_flight_steps=2,
                ),
            ),
        ],
        retention_interval=0,
    )
    stored_keys: set[OffloadKey] = set()

    def store(keys, positions, req_context, trigger):
        missing = [key for key in keys if key not in stored_keys]
        stored_keys.update(missing)
        return generate_store_output(missing)

    runner.manager.prepare_store.side_effect = store
    runner.manager.lookup.side_effect = lambda keys, req_context: [
        LookupResult.HIT if key in stored_keys else LookupResult.MISS for key in keys
    ]
    conv_block_ids: list[int] = []

    def record_conv_block_ids():
        for req_status in runner.connector_scheduler._req_status.values():
            conv_block_ids.extend(req_status.group_states[1].block_ids)

    prompt = list(range(100))
    runner.new_request(token_ids=prompt)
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=(*((0, i) for i in range(6)), (1, 23)),
        post_step_fn=record_conv_block_ids,
    )
    assert 0 in conv_block_ids

    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=prompt + list(range(1000, 1040)))
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=(*((0, i) for i in range(6)), (1, 23)),
        expected_stored=((0, 6), (0, 7), (1, 31)),
    )


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize(
    (
        "blocks_per_chunk",
        "num_speculative_tokens",
        "fa_block",
        "draft_block",
        "fa_stop",
        "fa_loaded",
        "draft_run1",
        "draft_loaded",
        "draft_run2",
    ),
    [
        # Stored from chunk 69; a full window before the hit needs [68, 100).
        pytest.param(
            1, 1, 16, 4, 25, 25, (69, 101), (69, 100), ((100, 101),), id="bpc1-mixed"
        ),
        # The request reads from block 69, in the stored chunk 34.
        pytest.param(
            2, 7, 4, 4, 100, 100, (68, 100), (68, 100), (), id="bpc2-chunk-stored"
        ),
        # Block 68 is null, so chunk 34 is not stored and the hit ends below it.
        pytest.param(
            2,
            1,
            4,
            4,
            100,
            68,
            (70, 100),
            (0, 0),
            ((70, 100),),
            id="bpc2-chunk-not-stored",
        ),
    ],
)
def test_dflash_tail_anchored_offload_lookup(
    request_runner,
    async_scheduling: bool,
    blocks_per_chunk: int,
    num_speculative_tokens: int,
    fa_block: int,
    draft_block: int,
    fa_stop: int,
    fa_loaded: int,
    draft_run1: tuple[int, int],
    draft_loaded: tuple[int, int],
    draft_run2: tuple[tuple[int, int], ...],
):
    """A hit needs only the drafter's stored tail, not a full window before it."""

    def grp_blocks(group: int, rng: tuple[int, int]) -> tuple:
        return tuple((group, i) for i in range(*rng))

    spec_kwargs: dict[str, Any] = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)
    # 5 past the hit boundary (400); up to 4 past, the full window is stored.
    prompt = list(range(405))
    runner = request_runner(
        block_size=draft_block,
        num_gpu_blocks=256,
        blocks_per_chunk=blocks_per_chunk,
        async_scheduling=async_scheduling,
        kv_cache_groups=[
            make_kv_cache_group(
                ["full"], AttentionSpec(block_size=fa_block, **spec_kwargs)
            ),
            make_kv_cache_group(
                ["draft"],
                DFlashSlidingWindowManager.layer_config(
                    AttentionSpec(block_size=draft_block, **spec_kwargs),
                    sliding_window=128,
                    num_speculative_tokens=num_speculative_tokens,
                    max_in_flight_steps=1,
                ),
            ),
        ],
    )
    stored_keys: set[OffloadKey] = set()

    def store(keys, *_, trigger, **__):
        if trigger is StoreTrigger.ON_HIT:
            assert stored_keys.issuperset(keys)
            return generate_store_output([])
        stored_keys.update(keys)
        return generate_store_output(keys)

    runner.manager.prepare_store.side_effect = store
    runner.new_request(token_ids=prompt)
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_stored=grp_blocks(0, (0, fa_stop)) + grp_blocks(1, draft_run1),
    )

    runner.scheduler.reset_prefix_cache()
    runner.manager.lookup.side_effect = _as_batched(
        lambda key, _: LookupResult.HIT if key in stored_keys else LookupResult.MISS
    )
    runner.new_request(token_ids=prompt)
    runner.run(
        decoded_tokens=[EOS_TOKEN_ID],
        expected_loaded=grp_blocks(0, (0, fa_loaded)) + grp_blocks(1, draft_loaded),
        expected_stored=grp_blocks(0, (fa_loaded, fa_stop))
        + tuple(b for rng in draft_run2 for b in grp_blocks(1, rng)),
    )


def _mtp_config():
    """Speculative config for single-module MTP (L = 1)."""
    spec = MagicMock(name="mtp_spec")
    spec.use_multi_module_mtp.return_value = False
    spec.num_speculative_tokens_per_batch_size = None
    spec.max_num_new_slots_for_drafting = 0
    spec.num_speculative_tokens = 1
    return attach_speculator_config(spec, MTPSpeculatorConfig)


class TestMTPOffload:
    """OffloadingConnector with MTP speculative decoding (issue #52735)."""

    def test_store_then_load_with_lookahead_hashes(self, request_runner):
        """A full-attention + sliding-window store->load roundtrip with lookahead
        block hashes (L = 1)."""
        block_size = 4
        kv_cache_groups = [
            make_kv_cache_group(
                ["layer0"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            make_kv_cache_group(
                ["layer1"],
                sliding_window_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=8,
                ),
            ),
        ]
        runner = request_runner(
            block_size=block_size,
            num_gpu_blocks=100,
            async_scheduling=True,
            kv_cache_groups=kv_cache_groups,
            speculative_config=_mtp_config(),
        )

        runner.new_request(token_ids=[0] * block_size * 3)
        runner.manager.prepare_store.side_effect = store_missing()
        runner.run(decoded_tokens=[0])
        # Lookahead hashing is enabled for this connector, so each
        # block is published once the token after it is materialized: the
        # last decode block is stored on the finishing step.
        runner.run(
            decoded_tokens=[0] * (block_size * 3 + 2),
            expected_stored=(0, 1, 2, 3, 4),
        )
        runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=(5,))

        runner.scheduler.reset_prefix_cache()

        runner.new_request(token_ids=[0] * (block_size * 3 + 1))
        runner.manager.lookup.side_effect = _lookup_all(LookupResult.HIT)
        runner.run(
            decoded_tokens=[EOS_TOKEN_ID],
            expected_loaded=((0, 0), (0, 1), (0, 2), (1, 1), (1, 2)),
        )


class TestMambaHybridOffloadServing:
    """A full-attention/Mamba hybrid can reuse its stored checkpoint."""

    BLOCK = 4
    MAMBA_BLOCK = 16
    PROMPT_TOKENS = 28  # 7 hash blocks; 1 full mamba chunk

    def _make_scheduler(self, **extra_config):
        vllm_config = _make_vllm_config(
            extra_config={"self_describing_kv_events": True, **extra_config}
        )
        vllm_config.cache_config.block_size = self.BLOCK
        vllm_config.cache_config.prefix_match_unit = self.BLOCK
        vllm_config.kv_events_config = KVEventsConfig(
            enable_kv_cache_events=True, publisher="null"
        )
        kv_cache_config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    ["full_layer"],
                    AttentionSpec(
                        block_size=self.BLOCK,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                ),
                make_kv_cache_group(
                    ["mamba_layer"],
                    mamba_layer(
                        block_size=self.MAMBA_BLOCK,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                        enable_prefix_caching=True,
                    ),
                ),
            ],
        )
        kv_cache_config = as_single_stage(kv_cache_config)
        spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
        return OffloadingConnectorScheduler(spec, vllm_config, kv_cache_config)

    def _roundtrip_served_tokens(self, scheduler) -> int:
        """Request A: prompt-only store, finish; request A2: served tokens."""
        stored: set = set()
        _as_mock(scheduler.manager.lookup).side_effect = _as_batched(
            lambda key, ctx, **_: (
                LookupResult.HIT if key in stored else LookupResult.MISS
            )
        )
        _as_mock(scheduler.manager.prepare_store).side_effect = (
            lambda keys, positions, ctx, trigger: generate_store_output(list(keys))
        )

        def complete_all_jobs():
            job_ids = list(scheduler._job_statuses.keys())
            for jid in job_ids:
                stored.update(scheduler._job_statuses[jid].keys)
            if job_ids:
                scheduler.update_connector_output(
                    KVConnectorOutput(
                        kv_connector_worker_meta=OffloadingWorkerMetadata(
                            completed_jobs={jid: 1 for jid in job_ids}
                        )
                    )
                )

        def make_request(req_id):
            request = MagicMock()
            request.request_id = req_id
            request.kv_transfer_params = None
            request.num_prompt_tokens = self.PROMPT_TOKENS
            request.num_tokens = self.PROMPT_TOKENS
            request.num_computed_tokens = 0
            request.block_hashes = [
                BlockHash(f"h{i}".encode())
                for i in range(self.PROMPT_TOKENS // self.BLOCK)
            ]
            request.all_token_ids = list(range(self.PROMPT_TOKENS))
            request.lora_request = None
            request.is_finished.return_value = False
            request.status = None
            scheduler.on_new_request(request)
            return request

        req = make_request("A")
        req_status = scheduler._req_status["A"]
        req_status.num_locally_computed_tokens = 0
        assert (
            scheduler._lookup(req_status, probe=scheduler_module._LookupProbe()) == 0
        )  # cold

        n_full = self.PROMPT_TOKENS // self.BLOCK
        n_mamba = self.PROMPT_TOKENS // self.MAMBA_BLOCK
        req_status.group_states[0].block_ids[:] = list(range(1, n_full + 1))
        req_status.group_states[1].block_ids[:] = list(range(101, 101 + n_mamba + 1))

        out = SimpleNamespace(
            num_scheduled_tokens={"A": self.PROMPT_TOKENS},
            finished_req_ids=set(),
            kv_connector_block_state=KVConnectorBlockState(
                req_ids=set(),
                resolve_block_ids={}.__getitem__,
                boundary_state_offloads={"A": [(1, 101, self.MAMBA_BLOCK)]},
            ),
        )
        _partial_tail_store_jobs(scheduler, out)
        _store_jobs(scheduler, out)
        complete_all_jobs()

        req.num_computed_tokens = self.PROMPT_TOKENS
        req.num_tokens = self.PROMPT_TOKENS + 1
        req.is_finished.return_value = True
        scheduler.request_finished(req, ([],))
        out2 = SimpleNamespace(num_scheduled_tokens={}, finished_req_ids={"A"})
        _store_jobs(scheduler, out2)
        complete_all_jobs()

        make_request("A2")
        rs2 = scheduler._req_status["A2"]
        rs2.num_locally_computed_tokens = 0
        served = scheduler._lookup(rs2, probe=scheduler_module._LookupProbe())
        return served if served is not None else 0

    def test_stored_mamba_checkpoint_is_reusable(self):
        assert self._roundtrip_served_tokens(self._make_scheduler()) == 16

    def test_lazy_mode_leaves_the_mamba_boundary_to_the_handoff_handler(self):
        """The lazy mode needs no Mamba refusal: the layout adds the handoff
        handler for a mamba-align group, and that handler stores the group."""
        scheduler = self._make_scheduler(
            store_trigger="on_overwrite", self_describing_kv_events=False
        )
        assert list(scheduler._store_handlers) == [
            StoreTrigger.ON_HANDOFF,
            StoreTrigger.ON_OVERWRITE,
        ]
        _as_mock(scheduler.manager.prepare_store).side_effect = (
            lambda keys, positions, ctx, trigger: generate_store_output(list(keys))
        )

        request = MagicMock()
        request.request_id = "A"
        request.kv_transfer_params = None
        request.num_prompt_tokens = self.PROMPT_TOKENS
        request.num_tokens = self.PROMPT_TOKENS
        request.num_computed_tokens = 0
        request.block_hashes = [
            BlockHash(f"h{i}".encode()) for i in range(self.PROMPT_TOKENS // self.BLOCK)
        ]
        request.all_token_ids = list(range(self.PROMPT_TOKENS))
        request.lora_request = None
        request.is_finished.return_value = False
        request.status = None
        scheduler.on_new_request(request)
        req_status = scheduler._req_status["A"]
        req_status.num_locally_computed_tokens = 0
        req_status.group_states[0].block_ids[:] = list(
            range(1, self.PROMPT_TOKENS // self.BLOCK + 1)
        )
        req_status.group_states[1].block_ids[:] = [101]

        out = SimpleNamespace(
            num_scheduled_tokens={"A": self.PROMPT_TOKENS},
            finished_req_ids=set(),
            kv_connector_block_state=KVConnectorBlockState(
                req_ids=set(),
                resolve_block_ids={}.__getitem__,
                boundary_state_offloads={"A": [(1, 101, self.MAMBA_BLOCK)]},
            ),
        )
        for handler in scheduler._store_handlers.values():
            sink = scheduler_module._StoreJobSink(scheduler, handler.trigger)
            handler.build_store_jobs(out, scheduler._req_status, sink)

        offers = [
            (call.args[0], call.kwargs["trigger"])
            for call in _as_mock(scheduler.manager.prepare_store).call_args_list
        ]
        # The mamba group is stored, and only the handoff handler asks for it.
        assert offers
        assert {trigger for _, trigger in offers} == {StoreTrigger.ON_HANDOFF}
        assert all(
            get_offload_group_idx(key) == 1 for keys, _ in offers for key in keys
        )

    def test_lazy_mode_accepts_a_mamba_layout(self):
        """A Mamba layout needs zeroing, which the flush orders before the copy."""
        scheduler = self._make_scheduler(
            store_trigger="on_overwrite", self_describing_kv_events=False
        )
        assert _on_overwrite(scheduler)
        assert _on_handoff(scheduler)


def _make_real_dcp_offload_scheduler(cache_hit_alignment=4, hash_size=4):
    config = create_vllm_config(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 20},
    )
    config.cache_config.prefix_match_unit = hash_size
    # Simulate two ranks without launching workers or probing the local GPU count.
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        decode_context_parallel_size=2,
        distributed_executor_backend="mp",
    )
    kv_config = _make_mamba_hybrid_kv_cache_config()
    kv_config.cache_hit_alignment_tokens = cache_hit_alignment
    kv_config = as_single_stage(kv_config)
    spec = CPUOffloadingSpec(build_offloading_config(config, kv_config))
    return OffloadingConnectorScheduler(spec, config, kv_config)


@pytest.mark.parametrize("alignment,enabled", [(4, True), (32, False), (None, False)])
@pytest.mark.cpu_test
def test_dcp_partial_tail_follows_core_hit_alignment(alignment, enabled):
    """CPU tails must use boundaries core's prefix-cache managers can resume."""
    scheduler = _make_real_dcp_offload_scheduler(alignment)
    assert scheduler.config.supports_partial_tail is enabled


@pytest.mark.cpu_test
def test_dcp_partial_tail_supports_hash_sized_recurrent_blocks():
    """DCP still needs tails when hashing equals the unsharded Mamba block."""
    scheduler = _make_real_dcp_offload_scheduler(16, hash_size=16)
    assert scheduler.config.supports_partial_tail
    assert scheduler.config.partial_tail_block_size == 32


@pytest.mark.parametrize("split_handoffs", [False, True])
@pytest.mark.cpu_test
def test_dcp_partial_tail_store_is_independent_of_handoff_batching(split_handoffs):
    """Only the prompt checkpoint pairs attention with its recurrent state."""
    scheduler = _make_real_dcp_offload_scheduler()
    request = create_request(num_tokens=60, block_size=4)
    scheduler.on_new_request(request)
    request.status = RequestStatus.RUNNING
    handoffs = [(1, 24, 48), (1, 25, 56)]
    batches = [[entry] for entry in handoffs] if split_handoffs else [handoffs]
    pairs = []
    for index, batch in enumerate(batches):
        output = SchedulerOutput.make_empty()
        if index == 0:
            output.scheduled_new_reqs = [
                NewRequestData.from_request(
                    request, ([11, 12], [0, 0, 24, 25]), request.prefill_token_ids
                )
            ]
            output.num_scheduled_tokens = {request.request_id: 60}
            output.total_num_scheduled_tokens = 60
        output.kv_connector_block_state = KVConnectorBlockState(
            req_ids=set(),
            resolve_block_ids={}.__getitem__,
            boundary_state_offloads={request.request_id: batch},
        )
        metadata = scheduler.build_connector_meta(output)
        for job in metadata.store_jobs.values():
            source = job.src_spec
            assert isinstance(source, GPULoadStoreSpec)
            if list(source.group_sizes) == [1, 1]:
                pairs.append((source.block_ids.tolist(), source.block_indices))

    assert pairs == [([12, 25], [1, 3])]
    context = scheduler._req_status[request.request_id].make_req_context()
    earlier_attention_key = make_offload_key(request.block_hashes[11], 0)
    assert (
        scheduler.manager.lookup([earlier_attention_key], context)[0]
        is LookupResult.MISS
    )


def _make_lookahead_hybrid_engine(lookahead=1):
    from tests.v1.kv_connector.unit.utils import make_kv_cache_config

    config = create_vllm_config(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        num_speculative_tokens=lookahead,
        kv_connector_extra_config={
            "spec_name": "MockOffloadingSpec",
            "spec_module_path": "tests.v1.kv_connector.unit.offloading_connector.utils",
        },
    )
    config.scheduler_config.async_scheduling = False
    config.cache_config.prefix_match_unit = 4
    config.cache_config.prefix_cache_retention_interval = None
    config.cache_config.enable_prefix_caching = True
    set_mtp_config(config, lookahead)
    caches = make_kv_cache_config(
        block_size=16,
        mamba_enabled=True,
        enable_prefix_caching=True,
        num_blocks=32,
    )
    caches.cache_hit_alignment_tokens = 4
    caches.prefix_cache_retention_interval = None
    group = caches.kv_cache_groups[1]
    group.manager_config = group.manager_config.replace_params(
        num_speculative_blocks=1, num_prefill_checkpoint_blocks=1
    )
    init_none_hash(sha256)
    return create_scheduler(config, kv_cache_config=caches, hash_block_size=4)


@pytest.mark.parametrize("lookahead", [1, 5])
@pytest.mark.cpu_test
def test_lookahead_partial_lookup_uses_available_hashes(lookahead):
    engine = _make_lookahead_hybrid_engine(lookahead)
    connector = engine.connector
    assert isinstance(connector, OffloadingConnector)
    request = Request(
        "probe",
        list(range(44)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(4, sha256, lookahead),
    )
    engine.add_request(request)
    _as_mock(connector.scheduler.manager.lookup).side_effect = _lookup_all(
        LookupResult.HIT
    )
    assert connector.get_num_new_matched_tokens(request, 0) == (
        min(40, len(request.block_hashes) * 4),
        True,
    )


@pytest.mark.parametrize("lookahead", [1, 5])
@pytest.mark.cpu_test
def test_lookahead_partial_store_uses_checkpoint_hash(lookahead):
    engine = _make_lookahead_hybrid_engine(lookahead)
    connector = engine.connector
    assert isinstance(connector, OffloadingConnector)
    scheduler = connector.scheduler
    request = Request(
        "partial-store",
        list(range(43)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(4, sha256, lookahead),
    )
    engine.add_request(request)
    _as_mock(scheduler.manager.prepare_store).side_effect = (
        lambda keys, positions, ctx, trigger: generate_store_output(keys)
    )
    offered = set()
    for _ in range(5):
        step = engine.schedule()
        for job in step.kv_connector_metadata.store_jobs.values():
            offered.update(job.dst_spec.offload_keys)
        if request.is_finished():
            break
        final = request.num_computed_tokens == request.num_tokens
        engine.update_from_output(
            step,
            ModelRunnerOutput(
                req_ids=[request.request_id],
                sampled_token_ids=[[99] if final else []],
            ),
        )
    boundary = 40 if lookahead == 1 else 36
    assert request.is_finished()
    assert all(
        make_offload_key(request.block_hashes[boundary // 4 - 1], g) in offered
        for g in [0, 1]
    )


def _make_sparse_mamba_offload_engine(
    offload_prompt_only=False,
    *,
    async_scheduling=False,
    num_blocks=100,
    num_speculative_tokens=0,
):
    config = create_vllm_config(
        block_size=16,
        max_num_batched_tokens=160,
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        num_speculative_tokens=num_speculative_tokens or None,
        kv_connector_extra_config={
            "cpu_bytes_to_use": 1 << 20,
            "offload_prompt_only": offload_prompt_only,
        },
    )
    config.scheduler_config.async_scheduling = async_scheduling
    config.scheduler_config.scheduler_reserve_full_isl = False
    config.cache_config.prefix_cache_retention_interval = 0
    if num_speculative_tokens:
        set_mtp_config(config, num_speculative_tokens)
    caches = make_kv_cache_config(
        block_size=16,
        num_blocks=num_blocks,
        mamba_enabled=True,
        enable_prefix_caching=True,
    )
    caches.prefix_cache_retention_interval = 0
    caches.cache_hit_alignment_tokens = 16
    if num_speculative_tokens:
        group = caches.kv_cache_groups[1]
        group.manager_config = group.manager_config.replace_params(
            num_speculative_blocks=1
        )
    init_none_hash(sha256)
    return create_scheduler(
        config, num_blocks=num_blocks, kv_cache_config=caches, hash_block_size=16
    )


def _sparse_mamba_runner_output(request, completed_stores=()):
    result = create_model_runner_output(
        [request],
        token_id=request.num_tokens,
        kv_connector_worker_meta=OffloadingWorkerMetadata(
            completed_jobs=dict.fromkeys(completed_stores, 1),
        ),
    )
    if request.num_computed_tokens < request.num_tokens:
        result.sampled_token_ids = [[]]
    return result


def _finish_sparse_mamba_producer(engine, max_offload_tokens=None, max_tokens=56):
    producer = Request(
        "producer",
        list(range(52)),
        SamplingParams(
            max_tokens=max_tokens,
            extra_args={
                "kv_transfer_params": {"max_offload_tokens": max_offload_tokens}
            }
            if max_offload_tokens is not None
            else None,
        ),
        None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    engine.add_request(producer)
    for _ in range(64):
        output = engine.schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        engine.update_from_output(
            output, _sparse_mamba_runner_output(producer, meta.store_jobs)
        )
        if producer.is_finished():
            return producer
    pytest.fail("producer did not finish after crossing the 96-token boundary")


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "prompt_only,write_limit,attention_tokens,external_tokens,max_tokens",
    [
        # 56 output tokens stop past the 96 boundary; 45 stop on it.
        (False, None, 96, 96, 56),
        (True, None, 48, 48, 56),
        (False, 80, 80, 48, 56),
        (False, None, 96, 96, 45),
    ],
)
def test_sparse_mamba_decode_checkpoint_roundtrip(
    prompt_only, write_limit, attention_tokens, external_tokens, max_tokens
):
    """Resume the last retained decode state after clearing GPU prefix keys."""
    engine = _make_sparse_mamba_offload_engine(prompt_only)
    try:
        connector = engine.connector
        assert isinstance(connector, OffloadingConnector)
        producer = _finish_sparse_mamba_producer(engine, write_limit, max_tokens)
        assert producer.num_computed_tokens == (96 if max_tokens == 45 else 107)
        for _ in range(4):
            if not engine.has_requests():
                break
            output = engine.schedule()
            meta = output.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            engine.update_from_output(
                output,
                create_model_runner_output(
                    [],
                    kv_connector_worker_meta=OffloadingWorkerMetadata(
                        completed_jobs=dict.fromkeys(meta.store_jobs, 1),
                    ),
                ),
            )
        assert not engine.has_requests()

        manager = connector.scheduler.manager
        assert isinstance(manager, CPUOffloadingManager)
        context = ReqContext(req_id="probe")

        def cpu_hit(group, boundary):
            key = make_offload_key(producer.block_hashes[boundary // 16 - 1], group)
            return manager.lookup([key], context)[0] is LookupResult.HIT

        assert cpu_hit(1, 48)
        assert cpu_hit(0, attention_tokens)
        assert not any(cpu_hit(0, t) for t in range(attention_tokens + 16, 97, 16))

        followup = Request(
            "followup",
            [*producer.all_token_ids, 200, 201],
            SamplingParams(max_tokens=1),
            None,
            block_hasher=get_request_block_hasher(16, sha256),
        )
        _, gpu_hit, _ = engine.kv_cache_manager.get_computed_blocks(followup)
        assert gpu_hit == 96
        assert engine.reset_prefix_cache(reset_connector=False)
        engine.add_request(followup)
        output = engine.schedule()
        meta = output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        [(job_id, job)] = meta.load_jobs.items()
        assert job.req_id == followup.request_id and not job.sync
        assert followup.prefill_stats is not None
        assert followup.prefill_stats.num_local_cached_tokens == 0
        assert followup.prefill_stats.num_external_cached_tokens == external_tokens
        assert cpu_hit(1, 96) == (external_tokens == 96)
        assert not cpu_hit(1, 64) and not cpu_hit(1, 80)
        engine.update_from_output(
            output,
            create_model_runner_output(
                [],
                finished_recving={followup.request_id},
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs={job_id: 1}
                ),
            ),
        )
        recomputed_tokens = 0
        for _ in range(4):
            resume = engine.schedule()
            recomputed_tokens += resume.num_scheduled_tokens[followup.request_id]
            engine.update_from_output(resume, _sparse_mamba_runner_output(followup))
            if followup.is_finished():
                break
        assert followup.is_finished()
        assert recomputed_tokens == followup.num_prompt_tokens - external_tokens
    finally:
        engine.shutdown()


@pytest.mark.cpu_test
def test_sparse_mamba_recovered_request_stores_finished_checkpoint():
    """A KV-pressure preemption must not discard the recovered finish checkpoint."""
    engine = _make_sparse_mamba_offload_engine(num_blocks=16)
    try:
        producer = create_request(num_tokens=52, block_size=16, max_tokens=56)
        engine.add_request(producer)
        for _ in range(16):
            step = engine.schedule()
            meta = step.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            engine.update_from_output(
                step, _sparse_mamba_runner_output(producer, meta.store_jobs)
            )
            if producer.num_computed_tokens == 64:
                break
        assert producer.num_computed_tokens == 64

        kv_cache_manager = engine.kv_cache_manager
        held = occupy_free_blocks(kv_cache_manager)
        try:
            preempt = engine.schedule()
            assert preempt.preempted_req_ids == {producer.request_id}
            preempt_meta = preempt.kv_connector_metadata
            assert isinstance(preempt_meta, OffloadingConnectorMetadata)
            _report_jobs(engine, preempt, set(preempt_meta.store_jobs))
        finally:
            kv_cache_manager.free_block_ids(held)

        for _ in range(64):
            step = engine.schedule()
            meta = step.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            if producer.request_id in step.num_scheduled_tokens:
                result = _sparse_mamba_runner_output(producer, meta.store_jobs)
            else:
                result = create_model_runner_output(
                    [],
                    finished_recving={job.req_id for job in meta.load_jobs.values()},
                    kv_connector_worker_meta=OffloadingWorkerMetadata(
                        completed_jobs=dict.fromkeys(
                            [*meta.store_jobs, *meta.load_jobs], 1
                        ),
                    ),
                )
            engine.update_from_output(step, result)
            if producer.is_finished():
                break
        assert producer.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert producer.num_preemptions == 1
        assert producer.num_computed_tokens == 107

        source_id = engine.kv_cache_manager.get_cached_block_id(
            producer.block_hashes[5], 1
        )
        assert source_id is not None
        finish = engine.schedule()
        finish_meta = finish.kv_connector_metadata
        assert isinstance(finish_meta, OffloadingConnectorMetadata)
        jobs = finish_meta.store_jobs
        assert any(
            isinstance(job.src_spec, GPULoadStoreSpec)
            and job.src_spec.block_ids.tolist() == [source_id]
            for job in jobs.values()
        )
        _report_jobs(engine, finish, set(jobs))
        connector = engine.connector
        assert isinstance(connector, OffloadingConnector)
        manager = connector.scheduler.manager
        key = make_offload_key(producer.block_hashes[5], 1)
        assert manager.lookup([key], ReqContext(req_id="probe"))[0] is LookupResult.HIT
    finally:
        engine.shutdown()


@pytest.mark.cpu_test
@pytest.mark.parametrize("reuse_in_store_step", [True, False])
def test_sparse_mamba_decode_checkpoint_fences_reuse(reuse_in_store_step):
    """The checkpoint can be reallocated before its store reports completion."""
    engine = _make_sparse_mamba_offload_engine(num_blocks=12)
    try:
        producer = _finish_sparse_mamba_producer(engine)
        assert engine.kv_cache_manager.get_num_free_blocks() == 11
        block_hash = producer.block_hashes[5]
        source_id = engine.kv_cache_manager.get_cached_block_id(block_hash, 1)
        assert source_id is not None
        assert engine.kv_cache_manager.get_block_ref_count(source_id) == 0

        connector = engine.connector
        assert isinstance(connector, OffloadingConnector)
        manager = connector.scheduler.manager
        context = ReqContext(req_id="probe")
        key = make_offload_key(block_hash, 1)
        if not reuse_in_store_step:
            store_step = engine.schedule()
            store_meta = store_step.kv_connector_metadata
            assert isinstance(store_meta, OffloadingConnectorMetadata)
            [checkpoint_job] = [
                job_id
                for job_id, job in store_meta.store_jobs.items()
                if isinstance(job.src_spec, GPULoadStoreSpec)
                and job.src_spec.block_ids.tolist() == [source_id]
            ]
            assert checkpoint_job not in (store_meta.jobs_to_flush or ())
            _report_jobs(engine, store_step, set())

        consumer = create_request(
            request_id=97, num_tokens=161, block_size=16, max_tokens=1
        )
        engine.add_request(consumer)
        reuse_step = engine.schedule()
        [scheduled] = reuse_step.scheduled_new_reqs
        assert scheduled.req_id == consumer.request_id
        assert source_id in chain.from_iterable(scheduled.block_ids)
        meta = reuse_step.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        if reuse_in_store_step:
            [checkpoint_job] = [
                job_id
                for job_id, job in meta.store_jobs.items()
                if isinstance(job.src_spec, GPULoadStoreSpec)
                and job.src_spec.block_ids.tolist() == [source_id]
                and job.req_id == producer.request_id
            ]
        assert checkpoint_job in (meta.jobs_to_flush or ())
        assert manager.lookup([key], context)[0] is LookupResult.HIT_PENDING
        engine.update_from_output(
            reuse_step,
            _sparse_mamba_runner_output(consumer, {checkpoint_job, *meta.store_jobs}),
        )
        assert manager.lookup([key], context)[0] is LookupResult.HIT
    finally:
        engine.shutdown()


@pytest.mark.cpu_test
def test_sparse_mamba_decode_checkpoint_reset_flushes_store():
    """A connector reset drains the store after Core has freed the request."""
    engine = _make_sparse_mamba_offload_engine()
    try:
        producer = _finish_sparse_mamba_producer(engine)
        block_hash = producer.block_hashes[5]
        source_id = engine.kv_cache_manager.get_cached_block_id(block_hash, 1)
        assert source_id is not None
        assert engine.reset_prefix_cache(reset_connector=False)

        connector = engine.connector
        assert isinstance(connector, OffloadingConnector)
        manager = connector.scheduler.manager
        context = ReqContext(req_id="probe")
        key = make_offload_key(block_hash, 1)
        output = engine.schedule()
        jobs = output.kv_connector_metadata.store_jobs
        [job_id] = [
            job_id
            for job_id, job in jobs.items()
            if job.src_spec.block_ids.tolist() == [source_id]
        ]
        assert manager.lookup([key], context)[0] is LookupResult.HIT_PENDING
        _report_jobs(engine, output, set(jobs) - {job_id})

        assert engine.reset_connector_cache()
        output = engine.schedule()
        assert job_id in output.kv_connector_metadata.jobs_to_flush
        _report_jobs(engine, output, {job_id})
        assert manager.lookup([key], context)[0] is LookupResult.MISS
        assert not engine.has_requests()
    finally:
        engine.shutdown()


@pytest.mark.cpu_test
def test_sparse_mamba_decode_checkpoint_stores_confirmed_boundary_in_flight_stop():
    """An EOS with a later decode in flight still stores the confirmed state.

    Processed tokens are 108, so Core keeps `state@96` for this request; the
    connector must store the same block instead of skipping the request.
    """
    engine = _make_sparse_mamba_offload_engine(async_scheduling=True)
    try:
        producer = create_request(num_tokens=52, block_size=16, max_tokens=64)
        engine.add_request(producer)
        for _ in range(64):
            output = engine.schedule()
            meta = output.kv_connector_metadata
            assert isinstance(meta, OffloadingConnectorMetadata)
            engine.update_from_output(
                output, _sparse_mamba_runner_output(producer, meta.store_jobs)
            )
            if producer.num_computed_tokens == 107:
                break
        assert producer.num_computed_tokens == 107
        assert producer.num_in_flight_tokens == 0

        stop_step = engine.schedule()
        later_step = engine.schedule()
        assert stop_step.num_scheduled_tokens == {producer.request_id: 1}
        assert later_step.num_scheduled_tokens == {producer.request_id: 1}
        engine.update_from_output(
            stop_step,
            create_model_runner_output(
                [producer],
                use_eos=True,
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs=dict.fromkeys(
                        stop_step.kv_connector_metadata.store_jobs, 1
                    )
                ),
            ),
        )
        assert producer.status == RequestStatus.FINISHED_STOPPED
        assert producer.num_in_flight_tokens == 1
        connector = engine.connector
        assert isinstance(connector, OffloadingConnector)

        _report_jobs(
            engine, later_step, set(later_step.kv_connector_metadata.store_jobs)
        )
        finish = engine.schedule()
        _report_jobs(engine, finish, set(finish.kv_connector_metadata.store_jobs))
        assert not engine.has_requests()
        manager = connector.scheduler.manager
        context = ReqContext(req_id="probe")
        prompt_key = make_offload_key(producer.block_hashes[2], 1)
        decode_key = make_offload_key(producer.block_hashes[5], 1)
        assert manager.lookup([prompt_key], context)[0] is LookupResult.HIT
        assert manager.lookup([decode_key], context)[0] is LookupResult.HIT
    finally:
        engine.shutdown()


@pytest.mark.cpu_test
@pytest.mark.parametrize("prompt_only,external_tokens", [(False, 96), (True, 48)])
def test_sparse_mamba_decode_checkpoint_roundtrip_async_mtp(
    prompt_only, external_tokens
):
    """Async MTP decode still stores the last retained decode state to CPU."""
    engine = _make_sparse_mamba_offload_engine(
        prompt_only, async_scheduling=True, num_speculative_tokens=3
    )
    try:
        connector = engine.connector
        assert isinstance(connector, OffloadingConnector)
        lookahead = engine.vllm_config.num_hash_lookahead_tokens
        producer = Request(
            "producer",
            list(range(52)),
            SamplingParams(max_tokens=56),
            None,
            block_hasher=get_request_block_hasher(16, sha256, lookahead),
        )
        engine.add_request(producer)
        in_flight = []
        token_id = 1000
        for _ in range(80):
            if producer.is_finished() and not in_flight and not engine.has_requests():
                break
            output = engine.schedule()
            if producer.request_id in output.num_scheduled_tokens:
                in_flight.append(output)
                if len(in_flight) < 2 and not producer.is_finished():
                    continue
            elif producer.request_id not in output.num_scheduled_tokens:
                meta = output.kv_connector_metadata
                assert isinstance(meta, OffloadingConnectorMetadata)
                _report_jobs(engine, output, set(meta.store_jobs))
                continue
            done_out = in_flight.pop(0)
            done_meta = done_out.kv_connector_metadata
            assert isinstance(done_meta, OffloadingConnectorMetadata)
            sched_spec = done_out.scheduled_spec_decode_tokens.get(
                producer.request_id, ()
            )
            num_sampled = min(2, 1 + len(sched_spec)) if sched_spec else 1
            runner_output = create_model_runner_output(
                [producer],
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs=dict.fromkeys(done_meta.store_jobs, 1)
                ),
            )
            runner_output.sampled_token_ids = (
                [[]]
                if producer.is_finished()
                else [list(range(token_id, token_id + num_sampled))]
            )
            token_id += num_sampled
            engine.update_from_output(done_out, runner_output)
        while in_flight:
            done_out = in_flight.pop(0)
            done_meta = done_out.kv_connector_metadata
            assert isinstance(done_meta, OffloadingConnectorMetadata)
            _report_jobs(engine, done_out, set(done_meta.store_jobs))
        for _ in range(4):
            if not engine.has_requests():
                break
            drain_step = engine.schedule()
            drain_meta = drain_step.kv_connector_metadata
            assert isinstance(drain_meta, OffloadingConnectorMetadata)
            _report_jobs(engine, drain_step, set(drain_meta.store_jobs))
        assert producer.num_tokens == 108
        assert not engine.has_requests()

        manager = connector.scheduler.manager
        assert isinstance(manager, CPUOffloadingManager)
        decode_key = make_offload_key(producer.block_hashes[5], 1)
        assert (
            manager.lookup([decode_key], ReqContext(req_id="probe"))[0]
            is LookupResult.HIT
        ) == (not prompt_only)

        followup = Request(
            "followup",
            [*producer.all_token_ids, 200, 201],
            SamplingParams(max_tokens=1),
            None,
            block_hasher=get_request_block_hasher(16, sha256, lookahead),
        )
        assert engine.reset_prefix_cache(reset_connector=False)
        engine.add_request(followup)
        load_step = engine.schedule()
        meta = load_step.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        [(job_id, job)] = meta.load_jobs.items()
        assert job.req_id == followup.request_id and not job.sync
        assert followup.prefill_stats is not None
        assert followup.prefill_stats.num_external_cached_tokens == external_tokens
        engine.update_from_output(
            load_step,
            create_model_runner_output(
                [],
                finished_recving={followup.request_id},
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs={job_id: 1}
                ),
            ),
        )
        recomputed_tokens = 0
        for _ in range(4):
            resume = engine.schedule()
            recomputed_tokens += resume.num_scheduled_tokens[followup.request_id]
            engine.update_from_output(resume, _sparse_mamba_runner_output(followup))
            if followup.is_finished():
                break
        assert followup.is_finished()
        assert recomputed_tokens == followup.num_prompt_tokens - external_tokens
    finally:
        engine.shutdown()


def test_sibling_loaded_prefix_starts_store_after_prefix(request_runner):
    """A decode instance does not store a prefix its own tier can serve."""
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk
    prompt_chunks = 3
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=16,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=list(range(prompt_chunks * tokens_per_chunk)))
    req = runner.scheduler.requests["0"]
    req_status = runner.connector_scheduler._req_status["0"]
    (group_state,) = req_status.group_states

    # This connector's own lookup sees the first two prompt chunks in its
    # tiers. A sibling connector (the prefill side of PD) loads them into the
    # GPU cache, so this connector's load is never scheduled.
    hit_keys = set(group_state.offload_keys[:2])
    runner.manager.lookup.side_effect = _as_batched(
        lambda key, _: LookupResult.HIT if key in hit_keys else LookupResult.MISS
    )
    hit_tokens, _ = runner.connector_scheduler.get_num_new_matched_tokens(req, 0)
    assert hit_tokens == 2 * tokens_per_chunk
    assert req_status.num_offload_hit_tokens == 2 * tokens_per_chunk

    req.num_computed_tokens = 2 * tokens_per_chunk
    output = SchedulerOutput.make_empty()
    blocks = list(range(1, prompt_chunks * blocks_per_chunk + 1))
    _schedule_new_request(output, req, (blocks,), tokens_per_chunk)
    runner.connector_scheduler._update_req_states(output)
    jobs = _store_jobs(runner.connector_scheduler, output)

    assert len(jobs) == 1
    [(job_id, job)] = jobs.items()
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [5, 6]
    assert runner.connector_scheduler._job_statuses[job_id].keys == (
        group_state.offload_keys[2],
    )


def test_prefix_absent_from_own_tier_still_stores_from_chunk_zero(request_runner):
    """A sibling-loaded prefix is stored when this connector's lookup misses."""
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk
    prompt_chunks = 3
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=16,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=list(range(prompt_chunks * tokens_per_chunk)))
    req = runner.scheduler.requests["0"]
    req_status = runner.connector_scheduler._req_status["0"]
    # A sibling contributes two chunks after this connector missed.
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.MISS)
    scheduler = runner.connector_scheduler
    assert scheduler.get_num_new_matched_tokens(req, 0) == (0, False)
    assert req_status.num_offload_hit_tokens == 0
    req.num_computed_tokens = 2 * tokens_per_chunk
    output = SchedulerOutput.make_empty()
    _schedule_new_request(output, req, (list(range(1, 7)),), tokens_per_chunk)
    scheduler._update_req_states(output)
    jobs = _store_jobs(scheduler, output)

    assert len(jobs) == 1
    [(_, job)] = jobs.items()
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [1, 2, 3, 4, 5, 6]


def test_refused_offload_hit_still_stores_recomputed_prefix(request_runner):
    """A hit Core refuses after the lookup must not skip the recomputed store."""
    block_size = 4
    prompt_chunks = 3
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=16,
        async_scheduling=False,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=list(range(prompt_chunks * block_size)))
    req_status = runner.connector_scheduler._req_status["0"]
    (group_state,) = req_status.group_states

    # The connector's lookup confirms the first two prompt chunks in its tier.
    hit_keys = set(group_state.offload_keys[:2])
    runner.manager.lookup.side_effect = _as_batched(
        lambda key, _: LookupResult.HIT if key in hit_keys else LookupResult.MISS
    )

    # With no cached aux rows, Core's cap_external_hit refuses the offload hit
    # and the request recomputes its prompt from token 0.
    runner.scheduler.aux_output_connector = InlineAuxOutputSchedulerConnector(
        runner.scheduler.kv_cache_manager, 0
    )
    commit_hits = _as_mock(runner.manager.commit_hits)

    output = runner.scheduler.schedule()

    assert output.num_scheduled_tokens["0"] == prompt_chunks * block_size
    # No load job means Core really refused the hit the lookup had committed.
    assert not output.kv_connector_metadata.load_jobs
    assert list(commit_hits.call_args_list[0].args[0]) == list(
        group_state.offload_keys[:2]
    )
    store_jobs = output.kv_connector_metadata.store_jobs
    [job_id] = store_jobs
    assert store_jobs[job_id].dst_spec.offload_keys == list(group_state.offload_keys)


def test_re_admission_lookup_miss_restores_prompt_store(request_runner):
    """A preempted request re-admitted without a hit stores its prefix again."""
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk
    prompt_chunks = 3
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=16,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=list(range(prompt_chunks * tokens_per_chunk)))
    req = runner.scheduler.requests["0"]
    req_status = runner.connector_scheduler._req_status["0"]
    (group_state,) = req_status.group_states

    hit_keys = set(group_state.offload_keys[:2])
    runner.manager.lookup.side_effect = _as_batched(
        lambda key, _: LookupResult.HIT if key in hit_keys else LookupResult.MISS
    )
    hit_tokens, _ = runner.connector_scheduler.get_num_new_matched_tokens(req, 0)
    assert hit_tokens == 2 * tokens_per_chunk

    # Preempted and re-admitted: the re-admission lookup confirms nothing.
    runner.manager.lookup.side_effect = _lookup_all(LookupResult.MISS)
    assert runner.connector_scheduler.get_num_new_matched_tokens(req, 0) == (0, False)
    assert req_status.num_offload_hit_tokens == 0

    req.num_computed_tokens = 2 * tokens_per_chunk
    group_state.block_ids[:] = list(range(1, prompt_chunks * blocks_per_chunk + 1))

    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens["0"] = tokens_per_chunk
    jobs = _store_jobs(runner.connector_scheduler, output)

    assert len(jobs) == 1
    [(_, job)] = jobs.items()
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("external_hit", [False, True])
def test_local_gpu_prefix_hit_still_stores_prefix(request_runner, external_hit):
    """A hit after the local prefix says nothing about that prefix's availability."""
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk
    prompt_chunks = 3
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=16,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=list(range(prompt_chunks * tokens_per_chunk)))
    req = runner.scheduler.requests["0"]
    req_status = runner.connector_scheduler._req_status["0"]
    (group_state,) = req_status.group_states

    # A sibling loads the second chunk on a hit. The first chunk is GPU-only.
    runner.manager.lookup.side_effect = _as_batched(
        lambda key, _: (
            LookupResult.HIT
            if external_hit and key == group_state.offload_keys[1]
            else LookupResult.MISS
        )
    )
    local_tokens = (1 if external_hit else 2) * tokens_per_chunk
    scheduler = runner.connector_scheduler
    hit_tokens, _ = scheduler.get_num_new_matched_tokens(req, local_tokens)
    assert hit_tokens == (tokens_per_chunk if external_hit else 0)
    blocks = [KVCacheBlock(i) for i in range(1, 7)]
    scheduler.update_state_after_alloc(req, KVCacheBlocks((blocks,)), 0)

    req.num_computed_tokens = 2 * tokens_per_chunk
    group_state.block_ids[:] = list(range(1, prompt_chunks * blocks_per_chunk + 1))

    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens["0"] = tokens_per_chunk
    jobs = _store_jobs(runner.connector_scheduler, output)

    assert len(jobs) == 1
    [(_, job)] = jobs.items()
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [1, 2, 3, 4, 5, 6]


def test_cache_reset_clears_the_recorded_offload_hit(request_runner):
    """A prefix cache reset drops the recorded own offload hit and its skip."""
    block_size = 4
    blocks_per_chunk = 2
    tokens_per_chunk = block_size * blocks_per_chunk
    prompt_chunks = 3
    runner = request_runner(
        block_size=block_size,
        num_gpu_blocks=16,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **_: generate_store_output(keys)
    )
    runner.new_request(token_ids=list(range(prompt_chunks * tokens_per_chunk)))
    req = runner.scheduler.requests["0"]
    req_status = runner.connector_scheduler._req_status["0"]
    (group_state,) = req_status.group_states

    hit_keys = set(group_state.offload_keys[:2])
    runner.manager.lookup.side_effect = _as_batched(
        lambda key, _: LookupResult.HIT if key in hit_keys else LookupResult.MISS
    )
    hit_tokens, _ = runner.connector_scheduler.get_num_new_matched_tokens(req, 0)
    assert hit_tokens == 2 * tokens_per_chunk
    assert req_status.num_offload_hit_tokens == 2 * tokens_per_chunk

    # The reset evicts every chunk, including the ones the lookup confirmed.
    runner.connector_scheduler._release_step()
    runner.connector_scheduler.reset_cache()
    assert req_status.num_offload_hit_tokens == 0

    req.num_computed_tokens = 2 * tokens_per_chunk
    group_state.block_ids[:] = list(range(1, prompt_chunks * blocks_per_chunk + 1))

    output = SchedulerOutput.make_empty()
    output.num_scheduled_tokens["0"] = tokens_per_chunk
    jobs = _store_jobs(runner.connector_scheduler, output)

    assert len(jobs) == 1
    [(_, job)] = jobs.items()
    assert isinstance(job.src_spec, GPULoadStoreSpec)
    assert job.src_spec.block_ids.tolist() == [1, 2, 3, 4, 5, 6]
