# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the with and without prefix caching."""

import copy
import gc
import weakref
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from math import lcm
from types import MethodType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

import vllm.v1.core.kv_cache_manager as kv_cache_manager
import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_events import (
    MEDIUM_CPU,
    MEDIUM_GPU,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnector,
    HiSparseConnectorScheduler,
    HiSparseConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256, sha256_cbor
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager, Request
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    get_request_block_hasher,
    hash_block_tokens,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    HiSparseDeviceManager,
    HiSparseHostManager,
    HiSparseHotManager,
    MambaManager,
    SparseSlidingWindowManager,
)
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.hisparse.types import HiSparsePageTransfer, HiSparseTransferCommand
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiSparsePageSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    KVCacheLayerConfig,
    KVCacheSpecKind,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import mamba_layer, new_kv_cache_group, sliding_window_layer

pytestmark = pytest.mark.cpu_test


def _swa_layer(sliding_window: int, **spec_kwargs) -> KVCacheLayerConfig:
    return sliding_window_layer(AttentionSpec(**spec_kwargs), sliding_window)


def _dflash_layer(
    sliding_window: int, num_speculative_tokens: int, **spec_kwargs
) -> KVCacheLayerConfig:
    return DFlashSlidingWindowManager.layer_config(
        AttentionSpec(**spec_kwargs),
        sliding_window=sliding_window,
        num_speculative_tokens=num_speculative_tokens,
    )


def _mamba_layer(
    enable_prefix_caching: bool = False, num_speculative_blocks: int = 0, **spec_kwargs
) -> KVCacheLayerConfig:
    return mamba_layer(
        MambaSpec(**spec_kwargs),
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_blocks=num_speculative_blocks,
    )


@pytest.fixture(autouse=True)
def _auto_init_hash_fn(request):
    hash_fn: Callable
    if "hash_fn" in request.fixturenames:
        hash_fn = request.getfixturevalue("hash_fn")
    else:
        hash_fn = sha256
    init_none_hash(hash_fn)


def make_request(
    request_id: str,
    prompt_token_ids: list[int],
    block_size: int,
    hash_fn: Callable,
    mm_positions: list[PlaceholderRange] | None = None,
    mm_hashes: list[str] | None = None,
    prompt_logprobs: int | None = None,
    cache_salt: str | None = None,
    lora_request: LoRARequest | None = None,
    num_hash_lookahead_tokens: int = 0,
    session_id: str | None = None,
    sampling_params: SamplingParams | None = None,
):
    mm_features = []
    if mm_positions is not None:
        for j, position in enumerate(mm_positions):
            identifier = mm_hashes[j] if mm_hashes else f"hash_{j}"
            mm_feature = MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                mm_position=position,
                identifier=identifier,
                modality="image",
            )
            mm_features.append(mm_feature)

    if sampling_params is None:
        sampling_params = SamplingParams(max_tokens=17, prompt_logprobs=prompt_logprobs)
    sampling_params.update_from_generation_config({}, eos_token_id=100)

    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        mm_features=mm_features if mm_features else None,
        sampling_params=sampling_params,
        pooling_params=None,
        lora_request=lora_request,
        cache_salt=cache_salt,
        block_hasher=get_request_block_hasher(
            block_size, hash_fn, num_hash_lookahead_tokens
        ),
        session_id=session_id,
    )


def make_kv_cache_manager(
    kv_cache_config: KVCacheConfig, vllm_config: VllmConfig | None = None, **kwargs
) -> KVCacheManager:
    """Build a `KVCacheManager`, deriving `scheduler_block_size` from the
    config (LCM of group block sizes) unless explicitly provided. This mirrors
    `resolve_kv_cache_block_sizes` for the non-context-parallel case used by
    these tests, so callers don't have to pass it at every site. With
    `vllm_config`, a HiSparseConnector builds the HiSparse coordinator."""
    kwargs.setdefault(
        "scheduler_block_size",
        lcm(*(g.block_size for g in kv_cache_config.kv_cache_groups)),
    )
    if "retention_interval" in kwargs:
        kv_cache_config = replace(
            kv_cache_config,
            prefix_cache_retention_interval=kwargs.pop("retention_interval"),
        )
    num_reprefillable_tokens = kwargs.pop("num_reprefillable_tokens", None)
    manager = KVCacheManager(kv_cache_config, **kwargs)
    if kv_cache_config.hisparse_host_num_blocks is not None:
        if vllm_config is not None:
            HiSparseConnector(
                vllm_config, KVConnectorRole.SCHEDULER, kv_cache_config
            ).bind_kv_cache_manager(manager)
        else:
            get_hisparse_coordinator(
                manager, num_reprefillable_tokens=num_reprefillable_tokens
            )
    return manager


def make_kv_cache_config(block_size: int, num_blocks: int) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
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


HISPARSE_BLOCK_SIZE = 16


def make_hisparse_kv_cache_config(
    num_blocks: int,
    host_num_blocks: int,
    *,
    transfer_device_cache: bool = False,
    num_device_groups: int = 1,
) -> KVCacheConfig:
    source_spec = AttentionSpec(
        block_size=HISPARSE_BLOCK_SIZE,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    groups = [
        new_kv_cache_group(
            ["source"],
            source_spec,
            HiSparseHostManager.config(),
            host_resident=True,
        ),
        new_kv_cache_group(
            ["indexer"],
            source_spec,
            enable_kv_transfer=transfer_device_cache,
            role=KVCacheGroupRole.HISPARSE_INDEXER,
        ),
    ]
    groups.append(
        new_kv_cache_group(
            ["device"],
            HiSparsePageSpec(
                block_size=HISPARSE_BLOCK_SIZE,
                page_size=HISPARSE_BLOCK_SIZE * 4,
            ),
            HiSparseDeviceManager.config(),
            enable_kv_transfer=transfer_device_cache,
        )
    )
    groups.append(
        new_kv_cache_group(
            ["hot"],
            HiSparsePageSpec(
                block_size=HISPARSE_BLOCK_SIZE,
                page_size=HISPARSE_BLOCK_SIZE * 4,
            ),
            HiSparseHotManager.config(blocks_per_request=2),
            enable_kv_transfer=False,
        )
    )
    for group_idx in range(1, num_device_groups):
        groups.extend(
            replace(
                group,
                kv_cache_specs={
                    f"{name}_{group_idx}": spec
                    for name, spec in group.kv_cache_specs.items()
                },
            )
            for group in groups[2:4]
        )
    return KVCacheConfig(
        num_blocks=num_blocks,
        hisparse_host_num_blocks=host_num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )


def make_hisparse_kv_cache_manager(
    num_blocks: int,
    host_num_blocks: int,
    *,
    max_model_len: int = 128,
    max_in_flight_tokens: int | None = None,
    enable_caching: bool = False,
    num_reprefillable_tokens: int = 0,
    num_hash_lookahead_tokens: int = 0,
    vllm_config: VllmConfig | None = None,
    **config_kwargs,
) -> KVCacheManager:
    config = make_hisparse_kv_cache_config(num_blocks, host_num_blocks, **config_kwargs)
    return make_kv_cache_manager(
        config,
        vllm_config,
        max_model_len=max_model_len,
        max_in_flight_tokens=max_in_flight_tokens,
        enable_caching=enable_caching,
        hash_block_size=HISPARSE_BLOCK_SIZE,
        num_reprefillable_tokens=num_reprefillable_tokens,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
    )


def _allocate_scheduled(
    manager: KVCacheManager,
    request: Request,
    num_new_tokens: int,
    *,
    num_new_computed_tokens: int = 0,
    num_external_computed_tokens: int = 0,
    **kwargs,
) -> KVCacheBlocks | None:
    """`allocate_slots` plus the per-step residency work the connector runs."""
    blocks = manager.allocate_slots(
        request,
        num_new_tokens,
        num_new_computed_tokens=num_new_computed_tokens,
        num_external_computed_tokens=num_external_computed_tokens,
        **kwargs,
    )
    if blocks is None or kwargs.get("delay_cache_blocks"):
        return blocks
    num_computed_tokens = min(
        request.num_computed_tokens
        + num_new_computed_tokens
        + num_external_computed_tokens,
        manager.max_model_len,
    )
    num_tokens = min(num_computed_tokens + num_new_tokens, request.num_tokens)
    get_hisparse_coordinator(manager).advance_scheduled(
        [(request.request_id, num_tokens)]
    )
    return blocks


def _device_block_ids(manager: KVCacheManager, request_id: str) -> list[int]:
    """The GPU block HiSparse reads each device page from; 0 if host-only."""
    device_manager = get_hisparse_coordinator(manager).device_managers[0]
    return [block.block_id for block in device_manager.get_residency_row(request_id)]


def _build_transfer_command(manager: KVCacheManager) -> HiSparseTransferCommand:
    command = get_hisparse_coordinator(manager).build_transfer_command()
    assert command is not None
    return command


def _host_manager(manager: KVCacheManager) -> HiSparseHostManager:
    host_manager = get_hisparse_coordinator(manager).host_manager
    assert host_manager is not None
    return host_manager


def test_hisparse_does_not_write_back_reprefillable_tokens():
    """Multi-module MTP re-prefills the last tokens, so they are not final."""
    manager = make_hisparse_kv_cache_manager(32, 16, num_reprefillable_tokens=2)
    request = make_request(
        "request", list(range(2 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256
    )
    assert _allocate_scheduled(manager, request, 2 * HISPARSE_BLOCK_SIZE)
    transfers = _build_transfer_command(manager).page_transfers
    assert len(transfers) == 1


def test_hisparse_builds_dma_row_mirrors_across_pages():
    manager = make_hisparse_kv_cache_manager(32, 16)
    request = make_request(
        "request",
        list(range(2 * HISPARSE_BLOCK_SIZE)),
        HISPARSE_BLOCK_SIZE,
        sha256,
    )
    assert _allocate_scheduled(manager, request, num_new_tokens=32) is not None
    coordinator = get_hisparse_coordinator(manager)
    device_blocks = coordinator.device_managers[0].req_to_blocks[request.request_id]
    assert coordinator.host_manager is not None
    host_blocks = coordinator.host_manager.req_to_blocks[request.request_id]

    mirrors = coordinator.build_row_mirrors([(request.request_id, 14, 4)])

    assert [mirror.source_starts for mirror in mirrors] == [
        (device_blocks[0].block_id * HISPARSE_BLOCK_SIZE + 14,),
        (device_blocks[1].block_id * HISPARSE_BLOCK_SIZE,),
    ]
    assert [mirror.destination_start for mirror in mirrors] == [
        host_blocks[0].block_id * HISPARSE_BLOCK_SIZE + 14,
        host_blocks[1].block_id * HISPARSE_BLOCK_SIZE,
    ]
    assert [mirror.num_rows for mirror in mirrors] == [2, 2]


def test_hisparse_async_speculation_mirrors_uncertain_position_range():
    """Unresolved drafts must not leave gaps in the eager host mirror."""
    coordinator = MagicMock(host_group_id=0)
    coordinator.take_residency_updates.return_value = {}
    coordinator.build_transfer_command.return_value = None
    coordinator.build_row_mirrors.return_value = ()
    scheduler = HiSparseConnectorScheduler(
        async_speculative=True,
        draft_kv_lookahead=4,
    )
    scheduler.bind_coordinator(coordinator)
    request = SimpleNamespace(request_id="request", num_output_placeholders=3)
    connector = object.__new__(HiSparseConnector)
    connector.connector_scheduler = scheduler
    connector.update_state_after_alloc(request, None, 0)
    scheduler_output = SimpleNamespace(
        kv_cache_block_copies=None,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            new_block_ids=[],
            req_ids=["request"],
            num_computed_tokens=[103],
        ),
        num_scheduled_tokens={"request": 4},
    )

    scheduler.build_connector_meta(scheduler_output)

    coordinator.build_row_mirrors.assert_called_once_with((("request", 100, 11),))

    # Acceptance arrives between steps; the connector must read the live count.
    request.num_output_placeholders = 1
    scheduler.build_connector_meta(scheduler_output)
    coordinator.build_row_mirrors.assert_called_with((("request", 102, 9),))

    connector.request_finished_all_groups(request, ())
    assert not scheduler.requests


def test_hisparse_reports_when_context_is_fully_on_device():
    """A page the pool evicts under a host-reading request stops being on device."""
    manager = make_hisparse_kv_cache_manager(32, 16)
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    request = make_request("request", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, num_new_tokens=len(tokens)) is not None
    coordinator = get_hisparse_coordinator(manager)
    scheduled = ((request.request_id, len(tokens) - 1, 1),)
    assert coordinator.all_context_pages_on_device(scheduled)

    for hot_manager in coordinator.hot_managers:
        hot_manager.request_hot_buffer(request.request_id)
    assert _allocate_scheduled(manager, request, num_new_tokens=len(tokens)) is not None
    _publish_hisparse_pages(manager)
    coordinator.take_residency_updates([request.request_id])
    core_row = manager.get_block_ids(request.request_id)[2]
    pool = manager.block_pool
    pool.get_new_blocks(pool.get_num_free_blocks())

    assert not coordinator.all_context_pages_on_device(scheduled)
    # The block-table row stays append-only; the worker learns of the lost
    # pages from the residency update instead.
    assert manager.get_block_ids(request.request_id)[2] == core_row
    device_ids = _device_block_ids(manager, request.request_id)
    lost = [page for page, block_id in enumerate(device_ids) if block_id == 0]
    assert lost
    update = coordinator.take_residency_updates([request.request_id])
    assert update[request.request_id].pages == lost
    assert update[request.request_id].block_ids[0] == [0] * len(lost)


def test_hisparse_residency_update_sends_only_changed_pages():
    """Losing one early page must not resend the pages after it: per-step
    residency updates would otherwise grow with the context length."""
    manager = make_hisparse_kv_cache_manager(32, 16)
    tokens = list(range(6 * HISPARSE_BLOCK_SIZE))
    request = make_request("request", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, num_new_tokens=len(tokens))
    coordinator = get_hisparse_coordinator(manager)
    for hot_manager in coordinator.hot_managers:
        hot_manager.request_hot_buffer(request.request_id)
    assert _allocate_scheduled(manager, request, num_new_tokens=len(tokens))
    coordinator.take_residency_updates([request.request_id])
    pool = manager.block_pool
    num_never_used = pool.get_num_free_blocks()
    # Pages are released as their host copies complete, so page 0 is evicted first.
    _publish_hisparse_pages(manager)
    pool.get_new_blocks(num_never_used + 1)

    update = coordinator.take_residency_updates([request.request_id])

    assert update[request.request_id].pages == [0]
    assert update[request.request_id].block_ids == ([0],)


def test_hisparse_teardown_with_live_request_frees_pools():
    """Untracked request block lists must not keep the pools alive through
    block -> pool -> reuse watcher -> coordinator -> manager -> list."""
    manager = make_hisparse_kv_cache_manager(32, 16)
    tokens = list(range(6 * HISPARSE_BLOCK_SIZE))
    request = make_request("request", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, num_new_tokens=len(tokens))
    coordinator = get_hisparse_coordinator(manager)
    for hot_manager in coordinator.hot_managers:
        hot_manager.request_hot_buffer(request.request_id)
    assert _allocate_scheduled(manager, request, num_new_tokens=len(tokens))
    coordinator.take_residency_updates([request.request_id])
    _publish_hisparse_pages(manager)
    pool = manager.block_pool
    host_pool = coordinator.get_host_block_pool()
    assert host_pool is not None
    # The request is never freed, so its lists are alive at teardown.
    assert pool._reuse_watchers
    assert not gc.is_tracked(
        coordinator.device_managers[0].req_to_blocks[request.request_id]
    )
    host_manager = coordinator.host_manager
    assert host_manager is not None
    assert not gc.is_tracked(host_manager.req_to_blocks[request.request_id])

    refs = [weakref.ref(obj) for obj in (coordinator, pool, host_pool)]
    del coordinator, host_manager, hot_manager, host_pool, manager, pool
    gc.collect()
    assert [ref() for ref in refs] == [None, None, None]


def test_hisparse_readmitted_request_resends_its_full_residency():
    """A preempted request may resume in a worker state row holding another
    request's residency, so its first update must cover every page again."""
    manager = make_hisparse_kv_cache_manager(32, 16)
    coordinator = get_hisparse_coordinator(manager)
    tokens = list(range(2 * HISPARSE_BLOCK_SIZE))
    request = make_request("request", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, len(tokens)) is not None
    assert request.request_id in coordinator.take_residency_updates(
        [request.request_id]
    )
    manager.free(request)

    assert _allocate_scheduled(manager, request, len(tokens)) is not None
    update = coordinator.take_residency_updates([request.request_id])
    assert update[request.request_id].pages == [0, 1]
    assert update[request.request_id].block_ids[0] == _device_block_ids(
        manager, request.request_id
    )


def test_hisparse_host_prefix_can_be_completed_by_indexer_offload():
    """Restore the final host page when completing an indexer-only import."""
    manager = make_hisparse_kv_cache_manager(
        32,
        16,
        enable_caching=True,
    )
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    original = make_request("original", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert (
        _allocate_scheduled(manager, original, num_new_tokens=len(tokens)) is not None
    )
    transfers = _build_transfer_command(manager).page_transfers
    transfer_counts = {transfer.transfer_id: 1 for transfer in transfers}
    get_hisparse_coordinator(manager).update_transfers(transfer_counts, transfer_counts)
    _, indexer_blocks, _, _ = manager.get_blocks(original.request_id).blocks
    evicted_indexer_id = indexer_blocks[2].block_id
    manager.free(original)
    manager.block_pool.evict_blocks({evicted_indexer_id})

    resumed = make_request("resumed", tokens, HISPARSE_BLOCK_SIZE, sha256)
    blocks, num_local, _ = manager.get_computed_blocks(resumed)
    max_completion = HISPARSE_BLOCK_SIZE
    assert num_local == 2 * HISPARSE_BLOCK_SIZE
    assert [len(group_blocks) for group_blocks in blocks.blocks] == [3, 2, 0, 0]

    allocated = _allocate_scheduled(
        manager,
        resumed,
        num_new_tokens=1,
        num_new_computed_tokens=num_local,
        new_computed_blocks=blocks,
        num_external_computed_tokens=max_completion,
    )

    assert allocated is not None
    host, indexer, device_blocks, hot = manager.get_blocks(resumed.request_id).blocks
    assert len(host) == len(indexer) == len(device_blocks) == 4
    assert len(hot) == 2
    assert 0 not in _device_block_ids(manager, resumed.request_id)
    coordinator = get_hisparse_coordinator(manager)
    assert not _build_transfer_command(manager).page_transfers
    coordinator.finish_host_import(resumed.request_id, failed=False)
    transfers = _build_transfer_command(manager).page_transfers
    assert len(transfers) == 1 and transfers[0].is_restore
    assert transfers[0].device_block_ids == (device_blocks[2].block_id,)


def test_hisparse_indexer_offload_is_capped_by_missing_host_prefix():
    manager = make_hisparse_kv_cache_manager(
        32,
        16,
        enable_caching=True,
    )
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    original = make_request("original", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert (
        _allocate_scheduled(manager, original, num_new_tokens=len(tokens)) is not None
    )
    transfers = _build_transfer_command(manager).page_transfers
    transfer_counts = {transfer.transfer_id: 1 for transfer in transfers}
    get_hisparse_coordinator(manager).update_transfers(transfer_counts, transfer_counts)
    host_blocks, _, _, _ = manager.get_blocks(original.request_id).blocks
    evicted_host_id = host_blocks[0].block_id
    manager.free(original)
    _host_manager(manager).block_pool.evict_blocks({evicted_host_id})

    resumed = make_request("resumed", tokens, HISPARSE_BLOCK_SIZE, sha256)
    _, num_local, _ = manager.get_computed_blocks(resumed)
    connector = object.__new__(OffloadingConnector)
    connector._kv_cache_config = manager.kv_cache_config
    connector.connector_scheduler = None
    connector.bind_kv_cache_manager(manager)
    assert num_local == 0
    assert connector._max_loadable_tokens(resumed, num_local) == 0


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "available_tokens,imported_tokens,host_blocks",
    [(0, 0, 2), (16, 16, 2), (64, 32, 3)],
)
def test_connector_completes_partial_prefix_without_importing_missing_host_kv(
    nested, available_tokens, imported_tokens, host_blocks
):
    from tests.v1.kv_connector.unit.utils import as_single_stage, create_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.v1.kv_offload.base import (
        CompletedTransfer,
        LookupResult,
        ReqContext,
        StepEndContext,
        StoreTrigger,
        make_offload_key,
    )

    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    tokens = list(range(64))
    original = make_request("original", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, original, num_new_tokens=64) is not None
    _publish_hisparse_pages(manager)
    host, indexer, _, _ = manager.get_blocks(original.request_id).blocks
    missing_indexer = indexer[1].block_id
    missing_host = host[0].block_id
    manager.free(original)
    manager.block_pool.evict_blocks({missing_indexer})

    options: dict[str, Any] = dict(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": 1 << 20},
    )
    if nested:
        for _ in range(2):
            options = dict(
                kv_connector="MultiConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"connectors": [options]},
            )
    config = create_vllm_config(block_size=HISPARSE_BLOCK_SIZE, **options)
    connector = KVConnectorFactory.create_connector(
        config, KVConnectorRole.SCHEDULER, as_single_stage(manager.kv_cache_config)
    )
    connector.bind_kv_cache_manager(manager)
    scheduler = SimpleNamespace(connector=connector, kv_cache_manager=manager)
    resumed = make_request("resumed", tokens, HISPARSE_BLOCK_SIZE, sha256)
    connector.on_new_request(resumed)

    # Include the local block too: the retry starts at zero after host eviction.
    leaf = connector
    while isinstance(leaf, MultiConnector):
        (leaf,) = leaf.sub_connectors
    assert isinstance(leaf, OffloadingConnector)
    store = leaf.scheduler.manager
    ctx = ReqContext(original.request_id)
    end = 1 + max(1, available_tokens // HISPARSE_BLOCK_SIZE)
    keys = [make_offload_key(h, 1) for h in original.block_hashes[:end]]
    positions = [i * HISPARSE_BLOCK_SIZE for i in range(1, len(keys) + 1)]
    trigger = StoreTrigger.ON_COMPUTE
    assert store.prepare_store(keys, positions, ctx, trigger=trigger) is not None

    blocks, local, _, diverged = Scheduler._get_local_prefix_cache_hit(
        scheduler, resumed
    )
    assert local == 16 and not diverged
    assert connector.get_num_new_matched_tokens(resumed, local) == (None, False)
    transfer = CompletedTransfer(
        keys, positions, ctx, trigger, success=available_tokens > 0
    )
    store.on_step_end(StepEndContext(transfers=[transfer]))

    blocks, local, _, diverged = Scheduler._get_local_prefix_cache_hit(
        scheduler, resumed
    )
    external, asynchronous = connector.get_num_new_matched_tokens(resumed, local)
    assert external == imported_tokens
    assert external is not None
    assert asynchronous == (external > 0)
    assert [len(group) for group in blocks.blocks] == [3, 1, 0, 0]
    assert (
        _allocate_scheduled(
            manager,
            resumed,
            int(external == 0),
            delay_cache_blocks=True,
            num_new_computed_tokens=local,
            new_computed_blocks=blocks,
            num_external_computed_tokens=external,
        )
        is not None
    )
    allocated = manager.get_blocks(resumed.request_id).blocks
    assert len(allocated[0]) == host_blocks
    assert allocated[2][1].is_null == (host_blocks > 2)
    assert not allocated[2][-1].is_null
    manager.free(resumed)

    # A surviving indexer offload must not make absent host KV look computed.
    _host_manager(manager).block_pool.evict_blocks({missing_host})
    retry = make_request("retry", tokens, HISPARSE_BLOCK_SIZE, sha256)
    connector.on_new_request(retry)
    if available_tokens:
        assert store.lookup(keys[0], ReqContext(retry.request_id)) is LookupResult.HIT
    _, local, _, _ = Scheduler._get_local_prefix_cache_hit(scheduler, retry)
    assert local == 0
    assert connector.get_num_new_matched_tokens(retry, local) == (0, False)


def allocate_external_prefix(
    manager: KVCacheManager, request: Request, num_tokens: int
) -> KVCacheBlocks | None:
    return _allocate_scheduled(
        manager,
        request,
        num_new_tokens=0,
        num_external_computed_tokens=num_tokens,
        delay_cache_blocks=True,
        full_sequence_must_fit=True,
    )


@pytest.mark.parametrize("num_tokens", [1, 15, 16, 17, 31, 32, 33, 127])
def test_nixl_hisparse_full_block_import_keeps_a_writable_tail(num_tokens):
    """Import every real token and restore the page used by last-token replay."""
    from tests.v1.kv_connector.unit.utils import create_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
        NixlPullConnector,
    )

    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    config = create_vllm_config(block_size=HISPARSE_BLOCK_SIZE)
    connector = NixlPullConnector(
        config, KVConnectorRole.SCHEDULER, manager.kv_cache_config
    )
    connector.bind_kv_cache_manager(manager)
    request = make_request(
        "import", list(range(num_tokens)), HISPARSE_BLOCK_SIZE, sha256
    )
    request.kv_transfer_params = {"do_remote_prefill": True}
    count, is_async = connector.get_num_new_matched_tokens(request, 0)
    assert count == num_tokens and is_async
    assert allocate_external_prefix(manager, request, count) is not None
    host, _, device_blocks, _ = manager.get_blocks(request.request_id).blocks
    assert len(host) == len(device_blocks) == (num_tokens + 15) // 16
    assert all(block.is_null for block in device_blocks[:-1])
    assert not device_blocks[-1].is_null
    coordinator = get_hisparse_coordinator(manager)
    assert not _build_transfer_command(manager).page_transfers

    coordinator.finish_host_import(request.request_id, failed=False)
    # The tail comes first; the pool has room to promote the rest.
    restore, *promotions = _build_transfer_command(manager).page_transfers
    assert len(promotions) == len(host) - 1
    assert all(promotion.is_restore for promotion in promotions)
    assert restore.is_restore
    assert restore.host_block_id == host[-1].block_id
    assert restore.device_block_ids == (device_blocks[-1].block_id,)
    request.num_computed_tokens = count
    scheduler = SimpleNamespace(
        connector=connector,
        kv_cache_manager=manager,
        failed_recving_kv_req_ids=set(),
        finished_recving_kv_req_ids={request.request_id},
        prefix_replay_tokens=0,
        prefix_replay_group_ids=(),
    )
    scheduler._mark_prefix_replay = MethodType(Scheduler._mark_prefix_replay, scheduler)
    scheduler._load_restores_replay_window = MethodType(
        Scheduler._load_restores_replay_window, scheduler
    )
    Scheduler._update_waiting_for_remote_kv(scheduler, request)
    assert request.num_tokens - request.num_computed_tokens == 1
    assert _allocate_scheduled(manager, request, num_new_tokens=1) is not None
    assert coordinator.build_row_mirrors([(request.request_id, num_tokens - 1, 1)])
    # A pending restore must not expose uninitialized GPU copies to prefix hits.
    assert all(
        device_blocks[-1] not in copies for copies in coordinator.gpu_copies.values()
    )

    coordinator.update_transfers({restore.transfer_id: 2}, {restore.transfer_id: 1})
    assert device_blocks[-1].ref_cnt == 2
    assert all(
        device_blocks[-1] not in copies for copies in coordinator.gpu_copies.values()
    )
    coordinator.update_transfers({}, {restore.transfer_id: 1})
    assert device_blocks[-1].ref_cnt == 1
    assert coordinator.request_states[request.request_id].host_synced_pages == set(
        range(num_tokens // HISPARSE_BLOCK_SIZE)
    )
    if num_tokens % HISPARSE_BLOCK_SIZE:
        assert host[-1].block_hash is None
    else:
        block_hash = host[-1].block_hash
        assert block_hash is not None
        assert coordinator.gpu_copies[block_hash] == (device_blocks[-1],)


def test_hisparse_aborted_tail_restore_retains_both_endpoints():
    """An abort cannot recycle storage still used by a queued tail restore."""
    manager = make_hisparse_kv_cache_manager(16, 16)
    request = make_request("import", list(range(17)), HISPARSE_BLOCK_SIZE, sha256)
    assert allocate_external_prefix(manager, request, 17) is not None
    host, _, device_blocks, _ = manager.get_blocks(request.request_id).blocks
    host_tail, gpu_tail = host[-1], device_blocks[-1]
    coordinator = get_hisparse_coordinator(manager)
    coordinator.finish_host_import(request.request_id, failed=False)
    transfers = _build_transfer_command(manager).page_transfers
    manager.free(request)
    assert host_tail.ref_cnt == gpu_tail.ref_cnt == 1
    coordinator.update_transfers(
        {t.transfer_id: 2 for t in transfers}, {t.transfer_id: 1 for t in transfers}
    )
    assert host_tail.ref_cnt == gpu_tail.ref_cnt == 1
    coordinator.update_transfers({}, {t.transfer_id: 1 for t in transfers})
    assert host_tail.ref_cnt == gpu_tail.ref_cnt == 0
    assert not coordinator.has_pending_work()


@pytest.mark.parametrize("has_room", [True, False])
def test_hisparse_import_promotes_host_pages_when_pool_has_room(has_room):
    """An import lands on host; spare GPU pages bring its whole prefix back."""
    manager = make_hisparse_kv_cache_manager(256, 16)
    num_tokens = 4 * HISPARSE_BLOCK_SIZE + 1
    request = make_request(
        "import", list(range(num_tokens)), HISPARSE_BLOCK_SIZE, sha256
    )
    assert allocate_external_prefix(manager, request, num_tokens) is not None
    host, _, device_blocks, _ = manager.get_blocks(request.request_id).blocks
    coordinator = get_hisparse_coordinator(manager)
    pool = coordinator.gpu_pool
    assert pool is not None
    if not has_room:
        # Other requests hold everything above the read-from-host watermark.
        pool.get_new_blocks(
            pool.get_num_free_blocks() - coordinator.read_from_host_watermark
        )

    coordinator.finish_host_import(request.request_id, failed=False)
    transfers = _build_transfer_command(manager).page_transfers
    assert all(transfer.is_restore for transfer in transfers)
    promoted = range(4) if has_room else range(0)
    assert [t.host_block_id for t in transfers] == [
        host[-1].block_id,
        *(host[page].block_id for page in promoted),
    ]
    row = _device_block_ids(manager, request.request_id)
    assert [block_id != 0 for block_id in row] == [has_room] * 4 + [True]
    assert [t.device_block_ids for t in transfers[1:]] == [
        (row[page],) for page in promoted
    ]
    # The worker reads promoted pages only once the residency update ships with
    # the restores that fill them.
    updates = coordinator.take_residency_updates([request.request_id])
    assert updates[request.request_id].block_ids == (row,)

    gpu_blocks = [pool.blocks[block_id] for block_id in row]
    counts = {t.transfer_id: 1 for t in transfers}
    coordinator.update_transfers(counts, counts)
    # Promoted pages are host-synced GPU copies of host pages, so the residency
    # policy treats them like any other host-synced page: readable, but releasable.
    state = coordinator.request_states[request.request_id]
    assert state.pinned_host_synced_pages | state.released_pages == set(promoted)

    manager.free(request)
    assert all(block.ref_cnt == 0 for block in gpu_blocks if not block.is_null)
    assert not coordinator.has_pending_work()


def test_hisparse_import_promotion_keeps_cached_prefixes():
    """Promoting an import takes no block that holds a cached prefix.

    A promoted page only spares decode a host read; the prefix-cached indexer
    blocks it would evict are what a later host prefix hit needs.
    """
    manager = make_hisparse_kv_cache_manager(
        64, 64, max_model_len=1024, enable_caching=True
    )
    num_tokens = 8 * HISPARSE_BLOCK_SIZE
    prefix = make_request(
        "prefix", list(range(num_tokens)), HISPARSE_BLOCK_SIZE, sha256
    )
    assert _allocate_scheduled(manager, prefix, num_tokens) is not None
    _publish_hisparse_pages(manager)
    manager.free(prefix)
    imported = make_request(
        "import",
        list(range(num_tokens, 2 * num_tokens + 1)),
        HISPARSE_BLOCK_SIZE,
        sha256,
    )
    assert allocate_external_prefix(manager, imported, num_tokens + 1) is not None
    coordinator = get_hisparse_coordinator(manager)
    pool = coordinator.gpu_pool
    num_cached = sum(
        block.block_hash is not None
        for block in pool.free_block_queue.get_all_free_blocks()
    )
    assert num_cached > coordinator.read_from_host_watermark
    # Other requests hold every uncached block above the read-from-host watermark.
    pool.get_new_blocks(
        pool.get_num_free_blocks() - num_cached - coordinator.read_from_host_watermark
    )

    coordinator.finish_host_import(imported.request_id, failed=False)
    command = coordinator.build_transfer_command()
    assert command is not None and command.page_transfers

    again = make_request("again", list(range(num_tokens)), HISPARSE_BLOCK_SIZE, sha256)
    _, num_computed, _ = manager.get_computed_blocks(again)
    assert num_computed == num_tokens - HISPARSE_BLOCK_SIZE


def test_hisparse_aborted_promotion_keeps_pages_until_restored():
    """An abort cannot recycle GPU pages a queued promotion still writes."""
    manager = make_hisparse_kv_cache_manager(256, 16)
    num_tokens = 2 * HISPARSE_BLOCK_SIZE + 1
    request = make_request(
        "import", list(range(num_tokens)), HISPARSE_BLOCK_SIZE, sha256
    )
    assert allocate_external_prefix(manager, request, num_tokens) is not None
    coordinator = get_hisparse_coordinator(manager)
    coordinator.finish_host_import(request.request_id, failed=False)
    transfers = _build_transfer_command(manager).page_transfers
    assert len(transfers) == 3
    row = _device_block_ids(manager, request.request_id)
    pool = coordinator.gpu_pool
    assert pool is not None
    gpu_blocks = [pool.blocks[block_id] for block_id in row]
    manager.free(request)
    assert all(block.ref_cnt == 1 for block in gpu_blocks)
    counts = {t.transfer_id: 1 for t in transfers}
    coordinator.update_transfers(counts, counts)
    assert all(block.ref_cnt == 0 for block in gpu_blocks)
    assert not coordinator.has_pending_work()


@pytest.mark.parametrize("enable_caching", [False, True])
def test_hisparse_keeps_device_pages_until_hot_buffer_is_allocated(enable_caching):
    """Later admissions must not remove a scheduled request's only readable tier."""
    manager = make_hisparse_kv_cache_manager(
        32, 32, max_model_len=256, enable_caching=enable_caching
    )
    first = make_request("first", list(range(160)), HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, first, num_new_tokens=128) is not None
    _publish_hisparse_pages(manager)
    first.num_computed_tokens = 128
    pool = manager.block_pool
    held = pool.get_new_blocks(pool.get_num_free_blocks() - 3)

    assert _allocate_scheduled(manager, first, num_new_tokens=1) is not None
    second = make_request("second", [1000] * 16, HISPARSE_BLOCK_SIZE, sha256)
    _allocate_scheduled(manager, second, num_new_tokens=16)
    coordinator = get_hisparse_coordinator(manager)
    scheduled = (("first", 128, 1),)
    assert coordinator.all_context_pages_on_device(scheduled)
    assert all(not m.has_hot_buffer("first") for m in coordinator.hot_managers)

    # Once another allocation finishes, A can acquire its hot buffer and
    # safely release its host-synced pages for other requests to reuse.
    pool.free_blocks(held)
    assert _allocate_scheduled(manager, first, num_new_tokens=1) is not None
    assert all(m.has_hot_buffer("first") for m in coordinator.hot_managers)
    coordinator.take_residency_updates(["first"])
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert not coordinator.all_context_pages_on_device(scheduled)
    assert "first" in coordinator.take_residency_updates(["first"])


def test_hisparse_hot_transition_releases_pages_before_next_prefill_chunk():
    """A hot buffer fits even when hot plus the next chunk do not fit together.

    Every page is written back, the two newest stay pinned as the active tail,
    and page 0 has a second owner, so only pages 1-3 return to the free queue.
    """
    num_device_groups = 3
    shared_pages = (0,)
    manager = make_hisparse_kv_cache_manager(
        8 + 10 * num_device_groups,
        32,
        max_model_len=256,
        max_in_flight_tokens=8 * HISPARSE_BLOCK_SIZE,
        num_device_groups=num_device_groups,
        enable_caching=True,
    )
    request = make_request(
        "transition", list(range(8 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256
    )
    assert (
        _allocate_scheduled(
            manager, request, 6 * HISPARSE_BLOCK_SIZE, full_sequence_must_fit=True
        )
        is not None
    )
    request.num_computed_tokens = 6 * HISPARSE_BLOCK_SIZE
    coordinator = get_hisparse_coordinator(manager)
    _publish_hisparse_pages(manager)
    for device_manager in coordinator.device_managers:
        manager.block_pool.touch(
            device_manager.get_residency_pages(request.request_id, shared_pages)
        )
    for hot in coordinator.hot_managers:
        hot.request_hot_buffer(request.request_id)
    free = manager.block_pool.get_num_free_blocks()
    # Two new indexer blocks, plus two device and two hot blocks per group.
    gross_budget = 2 + 4 * num_device_groups
    assert 2 * num_device_groups <= free < gross_budget
    releasable = (4 - len(shared_pages)) * num_device_groups
    assert coordinator.get_num_releasable_blocks(request.request_id) == releasable

    blocks = manager.allocate_slots(request, 2 * HISPARSE_BLOCK_SIZE)

    assert blocks is not None
    assert manager.block_pool.get_num_free_blocks() == (
        free + releasable - gross_budget
    )
    assert not coordinator.request_states[
        request.request_id
    ].pinned_host_synced_pages & set(range(4))
    assert all(
        hot.has_hot_buffer(request.request_id) for hot in coordinator.hot_managers
    )
    assert all(
        len(blocks.blocks[hot.kv_cache_group_id]) == 2
        for hot in coordinator.hot_managers
    )
    assert {4, 5} <= coordinator.request_states[
        request.request_id
    ].pinned_host_synced_pages


@pytest.mark.parametrize("shared_pages,admitted", [((), True), ((0,), False)])
def test_hisparse_release_must_fund_full_sequence(shared_pages, admitted):
    """Reclaim must cover the full-sequence deficit, not just the next chunk.

    With 10 blocks free, the next chunk is 4 blocks short and the full sequence
    12. Sharing page 0 leaves 9 releasable blocks, enough for the chunk only.
    """
    manager = make_hisparse_kv_cache_manager(
        35,
        64,
        max_model_len=512,
        max_in_flight_tokens=8 * HISPARSE_BLOCK_SIZE,
        num_device_groups=3,
    )
    request = make_request(
        "full", list(range(16 * HISPARSE_BLOCK_SIZE)), HISPARSE_BLOCK_SIZE, sha256
    )
    assert _allocate_scheduled(manager, request, 6 * HISPARSE_BLOCK_SIZE) is not None
    request.num_computed_tokens = 6 * HISPARSE_BLOCK_SIZE
    _publish_hisparse_pages(manager)
    coordinator = get_hisparse_coordinator(manager)
    for device_manager in coordinator.device_managers:
        manager.block_pool.touch(
            device_manager.get_residency_pages(request.request_id, shared_pages)
        )
    for hot in coordinator.hot_managers:
        hot.request_hot_buffer(request.request_id)
    assert manager.block_pool.get_num_free_blocks() == 10
    assert coordinator.get_num_releasable_blocks(request.request_id) == 12 - 3 * len(
        shared_pages
    )

    blocks = manager.allocate_slots(
        request, 2 * HISPARSE_BLOCK_SIZE, full_sequence_must_fit=True
    )

    assert (blocks is not None) == admitted
    assert (
        all(hot.has_hot_buffer(request.request_id) for hot in coordinator.hot_managers)
        == admitted
    )
    if not admitted:
        assert manager.block_pool.get_num_free_blocks() == 10


def test_hisparse_full_pool_keeps_pages_pinned_until_preemption():
    """Without room for a hot buffer, admission must defer instead of losing KV."""
    manager = make_hisparse_kv_cache_manager(18, 18, max_model_len=160)
    first = make_request("first", list(range(128)), HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, first, num_new_tokens=128) is not None
    _publish_hisparse_pages(manager)
    assert manager.block_pool.get_num_free_blocks() == 1
    first.num_computed_tokens = 128
    assert _allocate_scheduled(manager, first, num_new_tokens=1) is None
    assert get_hisparse_coordinator(manager).all_context_pages_on_device(
        (("first", 127, 1),)
    )

    manager.free(first)
    second = make_request("second", [1000] * 16, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, second, num_new_tokens=16) is not None


@pytest.mark.parametrize("num_device_groups", [1, 3])
def test_hisparse_writes_back_prefix_without_allocating_hot_blocks(
    num_device_groups,
):
    """A host prefix becomes visible only when every page is host-synced.

    Completing a later page first must not expose a prefix with a hole.
    """
    manager = make_hisparse_kv_cache_manager(
        32,
        16,
        enable_caching=True,
        num_device_groups=num_device_groups,
    )
    tokens = list(range(2 * HISPARSE_BLOCK_SIZE))
    request = make_request("device", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, num_new_tokens=len(tokens)) is not None
    blocks = manager.get_block_ids(request.request_id)
    assert len(blocks[2]) == 2
    assert blocks[3] == []

    transfers = _build_transfer_command(manager).page_transfers
    assert len(transfers) == 2
    assert not any(transfer.is_restore for transfer in transfers)
    device_blocks = manager.get_blocks(request.request_id).blocks[2]
    assert [block.ref_cnt for block in device_blocks] == [2, 2]
    transfer_counts = {transfer.transfer_id: 1 for transfer in transfers}
    duplicate = make_request(
        "duplicate",
        list(range(3 * HISPARSE_BLOCK_SIZE)),
        HISPARSE_BLOCK_SIZE,
        sha256,
    )
    _, num_computed, _ = manager.get_computed_blocks(duplicate)
    assert num_computed == 0

    get_hisparse_coordinator(manager).update_transfers(transfer_counts, {})
    assert [block.ref_cnt for block in device_blocks] == [2, 2]
    _, num_computed, _ = manager.get_computed_blocks(duplicate)
    assert num_computed == 0

    get_hisparse_coordinator(manager).update_transfers(
        {}, {transfers[1].transfer_id: 1}
    )
    assert [block.ref_cnt for block in device_blocks] == [2, 1]
    _, num_computed, _ = manager.get_computed_blocks(duplicate)
    assert num_computed == 0

    get_hisparse_coordinator(manager).update_transfers(
        {}, {transfers[0].transfer_id: 1}
    )
    _, num_computed, _ = manager.get_computed_blocks(duplicate)
    assert num_computed == 2 * HISPARSE_BLOCK_SIZE
    blocks = manager.get_block_ids(request.request_id)
    assert len(blocks[2]) == 2
    assert blocks[3] == []


@pytest.mark.parametrize("num_device_groups", [1, 3])
def test_hisparse_prefix_write_backs_respect_per_step_budget(num_device_groups):
    """Prefix publication must not bypass the configured transfer batch limit."""
    manager = make_hisparse_kv_cache_manager(
        32,
        16,
        enable_caching=True,
        num_device_groups=num_device_groups,
    )
    coordinator = get_hisparse_coordinator(manager)
    coordinator.max_transfers_per_step = 1
    tokens = list(range(2 * HISPARSE_BLOCK_SIZE))
    request = make_request("bounded", tokens, HISPARSE_BLOCK_SIZE, sha256)

    assert _allocate_scheduled(manager, request, num_new_tokens=len(tokens)) is not None
    first = _build_transfer_command(manager).page_transfers
    assert len(first) == 1

    coordinator.plan_write_backs(request.request_id, len(tokens))
    second = _build_transfer_command(manager).page_transfers
    assert len(second) == 1
    assert first[0].transfer_id != second[0].transfer_id


def test_hisparse_deferred_free_retains_host_blocks_until_fence():
    """Detaching a request must not make in-flight host pages reusable."""
    manager = make_hisparse_kv_cache_manager(16, 16)
    host_pool = get_hisparse_coordinator(manager).get_host_block_pool()
    assert host_pool is not None
    host_free = host_pool.get_num_free_blocks()
    device_free = manager.block_pool.get_num_free_blocks()
    request = make_request("free", list(range(16)), HISPARSE_BLOCK_SIZE, sha256)
    assert (
        _allocate_scheduled(manager, request, 16, delay_cache_blocks=True) is not None
    )
    blocks = manager.pop_blocks_for_free(request)
    assert host_pool.get_num_free_blocks() < host_free
    assert blocks and any(host_pool.blocks[b.block_id] is b for b in blocks)
    manager.block_pool.free_blocks(blocks)
    assert host_pool.get_num_free_blocks() == host_free
    assert manager.block_pool.get_num_free_blocks() == device_free


def test_hisparse_host_cow_copy_is_drained_without_a_gpu_pool():
    """Host-only copy-on-write work must reach the worker copy queue."""
    manager = make_hisparse_kv_cache_manager(16, 16)
    source_manager = manager.coordinator.single_type_managers[0]
    source_block = source_manager.block_pool.get_new_blocks(1)[0]
    source_manager.req_to_blocks["cow"] = [source_block]
    source_manager._partial_hit_reqs["cow"] = (0, source_block)

    new_blocks = source_manager.allocate_new_blocks(
        "cow", HISPARSE_BLOCK_SIZE, HISPARSE_BLOCK_SIZE
    )
    new_block_ids = manager.take_new_block_ids()
    coordinator = get_hisparse_coordinator(manager)
    assert manager.take_kv_cache_block_copies() == ([], [])
    connector = HiSparseConnectorScheduler(async_speculative=False)
    connector.bind_coordinator(coordinator)
    output = SchedulerOutput.make_empty()
    copies = connector.build_connector_meta(output).host_cow_copies
    assert output.has_sync_kv_loads

    assert new_blocks and new_block_ids == []
    assert len(copies) == 1
    assert copies[0].src_block_id == source_block.block_id
    assert copies[0].dst_block_id == new_blocks[0].block_id
    source_manager.block_pool.free_blocks(source_manager.pop_blocks_for_free("cow"))
    assert source_block.ref_cnt > 0 and new_blocks[0].ref_cnt > 0
    assert coordinator.has_pending_work()
    connector.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=HiSparseConnectorWorkerMetadata(
                {}, {}, completed_host_cow_dst_ids=(copies[0].dst_block_id,)
            )
        )
    )
    assert source_block.ref_cnt == new_blocks[0].ref_cnt == 0
    assert not coordinator.has_pending_work()


def test_hisparse_inflight_host_import_reserves_remaining_gpu_pages():
    """An in-flight host import must reserve its unwritten device pages."""
    manager = make_hisparse_kv_cache_manager(
        12,
        16,
        transfer_device_cache=True,
    )
    request = make_request(
        "partial-import",
        list(range(6 * HISPARSE_BLOCK_SIZE)),
        HISPARSE_BLOCK_SIZE,
        sha256,
    )
    imported_tokens = 4 * HISPARSE_BLOCK_SIZE

    assert allocate_external_prefix(manager, request, imported_tokens) is not None
    required = manager.coordinator.get_num_blocks_to_allocate(
        request_id=request.request_id,
        num_tokens=request.num_tokens,
        new_computed_blocks=manager.empty_kv_cache_blocks.blocks,
        num_encoder_tokens=0,
        total_computed_tokens=imported_tokens,
        num_local_computed_tokens=0,
        num_tokens_main_model=request.num_tokens,
        apply_admission_cap=True,
    )

    assert required == 4


def _make_hisparse_scheduler(
    tmp_path,
    host_num_blocks: int,
    matched_tokens: int,
    *,
    num_gpu_blocks: int = 32,
    num_device_groups: int = 1,
    **kwargs,
) -> tuple[Scheduler, KVCacheManager]:
    """A scheduler over a HiSparse manager whose async mock connector matches
    `matched_tokens`."""
    from .utils import create_scheduler, mock_kv

    (tmp_path / "config.json").write_text(
        '{"architectures": ["OPTForCausalLM"], "model_type": "opt"}'
    )
    scheduler = create_scheduler(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=128,
        use_kv_connector=mock_kv(matched_tokens=matched_tokens, is_async=True),
        **kwargs,
    )
    manager = make_hisparse_kv_cache_manager(
        num_gpu_blocks,
        host_num_blocks,
        num_device_groups=num_device_groups,
        vllm_config=scheduler.vllm_config,
    )
    scheduler.kv_cache_manager = manager
    scheduler.kv_cache_config = manager.kv_cache_config
    assert scheduler.scheduler_reserve_full_isl
    return scheduler, manager


def _add_hisparse_request(
    scheduler: Scheduler, request_id: str, num_pages: int, offset: int = 0
) -> Request:
    request = make_request(
        request_id,
        list(range(offset, offset + num_pages * HISPARSE_BLOCK_SIZE)),
        HISPARSE_BLOCK_SIZE,
        sha256,
    )
    scheduler.add_request(request)
    scheduler.schedule()
    return request


def test_hisparse_async_import_preserves_hot_transition_reservation(tmp_path):
    """An async import must not take the blocks a parked request needs for its
    hot buffer.

    Without that reservation the import fills the pool, and the parked request
    can never fund its hot buffer to release its device pages.
    """
    block = HISPARSE_BLOCK_SIZE
    scheduler, manager = _make_hisparse_scheduler(
        tmp_path, 64, 2 * block, num_gpu_blocks=38, num_device_groups=3
    )
    first = make_request("first", list(range(8 * block)), block, sha256)
    assert _allocate_scheduled(manager, first, 6 * block) is not None
    first.num_computed_tokens = 6 * block
    _publish_hisparse_pages(manager)
    coordinator = get_hisparse_coordinator(manager)
    for hot in coordinator.hot_managers:
        hot.request_hot_buffer(first.request_id)
    scheduler._reserve_parked(first)

    # Thirteen blocks are free. The import would take eleven; the first
    # request needs six for its hot buffer before it can release twelve device blocks.
    assert manager.block_pool.get_num_free_blocks() == 13
    second = _add_hisparse_request(scheduler, "second", 2, offset=1000)
    assert second.status == RequestStatus.WAITING
    assert scheduler._request_remaining_blocks(first) == 14
    assert manager.block_pool.get_num_free_blocks() == 13
    assert manager.allocate_slots(first, 2 * block, reserved_blocks=8) is None
    assert manager.block_pool.get_num_free_blocks() == 13
    assert manager.allocate_slots(first, 2 * block) is not None


def _hot_transition_scheduler(tmp_path, max_num_batched_tokens):
    from .utils import create_scheduler

    (tmp_path / "config.json").write_text(
        '{"architectures": ["OPTForCausalLM"], "model_type": "opt"}'
    )
    template = create_scheduler(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=256,
        max_num_batched_tokens=max_num_batched_tokens,
        long_prefill_token_threshold=96,
        max_num_seqs=2,
        num_blocks=38,
    )
    config = template.vllm_config
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="HiSparseConnector", kv_role="kv_both"
    )
    return Scheduler(
        vllm_config=config,
        kv_cache_config=make_hisparse_kv_cache_config(38, 64, num_device_groups=3),
        block_size=HISPARSE_BLOCK_SIZE,
        collect_stats=True,
        structured_output_manager=template.structured_output_manager,
    )


def _finish_hisparse_step(scheduler, output, sampled_tokens):
    command = output.kv_connector_metadata.command
    completed = {t.transfer_id: 1 for t in command.page_transfers}
    ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=ids,
            sampled_token_ids=[sampled_tokens.get(req_id, []) for req_id in ids],
            kv_connector_output=KVConnectorOutput(
                kv_connector_worker_meta=HiSparseConnectorWorkerMetadata(
                    completed, completed
                )
            ),
        ),
    )


@pytest.mark.parametrize("resume_tokens", [64, 80])
def test_hisparse_streaming_resume_under_pressure(tmp_path, resume_tokens):
    """A resumed streaming chunk funds its hot buffer by releasing its own device pages.

    Without releasing them the chunk waits for free blocks that only its own pinned
    pages can provide, and the request stalls.
    """
    scheduler = _hot_transition_scheduler(tmp_path, max_num_batched_tokens=160)

    def chunk(tokens):
        request = make_request(
            "A",
            tokens,
            HISPARSE_BLOCK_SIZE,
            sha256,
            sampling_params=SamplingParams(max_tokens=1),
        )
        request.resumable = True
        return request

    first = chunk(list(range(96)))
    scheduler.add_request(first)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"A": 96}
    _finish_hisparse_step(scheduler, output, {"A": [7]})
    assert first.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 13

    scheduler.add_request(chunk(list(range(1000, 1000 + resume_tokens))))
    scheduler.add_request(make_request("B", [2000], HISPARSE_BLOCK_SIZE, sha256))
    output = scheduler.schedule()
    if resume_tokens == 80:
        # Twenty new blocks plus six hot blocks exceed thirteen free plus twelve
        # releasable. A rejected admission must not allocate or request a hot buffer.
        assert not output.num_scheduled_tokens
        manager = scheduler.kv_cache_manager
        assert manager.block_pool.get_num_free_blocks() == 13
        assert all(
            "A" not in hot.hot_buffer_requests
            for hot in get_hisparse_coordinator(manager).hot_managers
        )
        return

    assert output.num_scheduled_tokens["A"] == resume_tokens
    _finish_hisparse_step(
        scheduler, output, {req_id: [7] for req_id in output.num_scheduled_tokens}
    )
    assert "B" not in output.num_scheduled_tokens
    assert scheduler.schedule().num_scheduled_tokens["B"] == 1


def test_hisparse_async_admission_fits_beside_inflight_import(tmp_path):
    """The in-flight import's three prompt pages stay reserved, so the waiting
    request's four prompt pages fit in eight host blocks including the null
    block."""
    scheduler, manager = _make_hisparse_scheduler(tmp_path, 8, HISPARSE_BLOCK_SIZE)
    inflight = _add_hisparse_request(scheduler, "inflight", 3)
    assert inflight in scheduler._inflight_prefills

    request = _add_hisparse_request(scheduler, "waiting", 4)
    assert request in scheduler._inflight_prefills
    assert manager.get_blocks(request.request_id).blocks[0]


@pytest.mark.parametrize("release,second_pages", [("free", 6), ("resume", 4)])
def test_hisparse_import_reservation_released(release, second_pages, tmp_path):
    """An import stops reserving host pages once it allocates them or is freed.

    Seven usable host blocks: the first import holds one page and reserves two.
    Once it is released, the second import fits only if nothing is still
    reserved for the first.
    """
    scheduler, manager = _make_hisparse_scheduler(tmp_path, 8, HISPARSE_BLOCK_SIZE)
    first = _add_hisparse_request(scheduler, "first", 3)
    assert first in scheduler._inflight_prefills
    if release == "free":
        # What abort and preemption run; the mock connector cannot finish a
        # request over several cache groups.
        manager.free(first)
    else:
        scheduler.finished_recving_kv_req_ids.add(first.request_id)
        assert scheduler.schedule().num_scheduled_tokens[first.request_id] > 0

    second = _add_hisparse_request(scheduler, "second", second_pages, offset=1000)
    assert second in scheduler._inflight_prefills


@pytest.mark.parametrize(
    "host_num_blocks,first_pages,matched_tokens,num_speculative_tokens",
    [
        # Once first imports one page, three are free: enough for second's
        # prompt but not beside first's remaining three.
        (5, 4, HISPARSE_BLOCK_SIZE, None),
        # Both prompts are fully imported; first's draft tokens need a fourth
        # page on resume.
        (7, 3, 3 * HISPARSE_BLOCK_SIZE - 1, 4),
    ],
)
def test_hisparse_admitted_async_loads_can_finish_with_nothing_running(
    tmp_path, host_num_blocks, first_pages, matched_tokens, num_speculative_tokens
):
    """Admitted async loads must not strand each other on host capacity.

    Waiting requests keep their blocks and are never preempted, so two imports
    that each hold host pages while together needing more than the pool has
    left would never be scheduled again. A load is admitted only if its whole
    sequence, including the spec decode step, fits beside the pages earlier
    imports still need.
    """
    scheduler, _ = _make_hisparse_scheduler(
        tmp_path,
        host_num_blocks,
        matched_tokens,
        num_speculative_tokens=num_speculative_tokens,
    )
    _add_hisparse_request(scheduler, "first", first_pages)
    _add_hisparse_request(scheduler, "second", 3, offset=1000)
    admitted = {r.request_id for r in scheduler._inflight_prefills}
    assert admitted == {"first"}

    scheduler.finished_recving_kv_req_ids.update(admitted)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens.get("first", 0) > 0


@pytest.mark.parametrize(
    ("host_num_blocks", "num_tokens"),
    # 40 tokens + a 5-token step fill 3 pages; 124 + 5 is capped at
    # max_model_len (128), filling 8.
    [(4, 40), (9, 124)],
    ids=["room-in-last-page", "capped-at-max-model-len"],
)
def test_hisparse_import_counts_the_decode_step_once(
    tmp_path, host_num_blocks, num_tokens
):
    """An import whose prompt and first spec decode step exactly fill the host
    pool is admitted: the step is counted once, within max_model_len."""
    matched_tokens = num_tokens - num_tokens % HISPARSE_BLOCK_SIZE
    scheduler, _ = _make_hisparse_scheduler(
        tmp_path, host_num_blocks, matched_tokens, num_speculative_tokens=4
    )
    request = make_request(
        "import", list(range(num_tokens)), HISPARSE_BLOCK_SIZE, sha256
    )
    scheduler.add_request(request)
    scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_hisparse_import_reservation_does_not_gate_local_admissions(tmp_path):
    """Like the GPU pool's, the host reservation only gates async loads; a
    local admission runs and can be preempted, so it cannot strand an import."""
    # Seven usable host blocks: the import holds one and reserves five, leaving
    # one, so gating the local request's two pages on the reservation fails.
    scheduler, _ = _make_hisparse_scheduler(tmp_path, 8, HISPARSE_BLOCK_SIZE)
    _add_hisparse_request(scheduler, "import", 6)
    connector = scheduler.connector
    assert connector is not None
    match_external = connector.get_num_new_matched_tokens
    connector.get_num_new_matched_tokens = (  # type: ignore[method-assign]
        lambda request, num_computed: (
            (0, False)
            if request.request_id == "local"
            else match_external(request, num_computed)
        )
    )
    local = _add_hisparse_request(scheduler, "local", 2, offset=1000)
    assert local in scheduler.running


@pytest.mark.parametrize(
    "evictable,local_tokens,free_blocks,admitted",
    [
        (False, HISPARSE_BLOCK_SIZE, 1, True),
        (True, HISPARSE_BLOCK_SIZE, 1, False),
        (False, HISPARSE_BLOCK_SIZE - 1, 1, False),
        (False, HISPARSE_BLOCK_SIZE - 1, 2, True),
    ],
)
def test_hisparse_import_capacity_includes_hits_and_cow(
    evictable, local_tokens, free_blocks, admitted
):
    """Touching an evictable hit and copying a partial hit consume capacity."""
    manager = make_hisparse_kv_cache_manager(32, free_blocks + 2 - int(evictable))
    coordinator = get_hisparse_coordinator(manager)
    host_pool = coordinator.get_host_block_pool()
    assert host_pool is not None
    hit = host_pool.get_new_blocks(1)[0]
    if evictable:
        host_pool.free_blocks([hit])
    assert host_pool.get_num_free_blocks() == free_blocks
    assert coordinator.host_manager is not None
    assert (
        coordinator.host_manager.get_num_blocks_to_allocate(
            "waiting", 32, [hit], 32, local_tokens, 32
        )
        <= host_pool.get_num_free_blocks()
    ) == admitted


@pytest.mark.parametrize("enable_caching", [False, True])
def test_hisparse_host_exhaustion_defers_allocation(enable_caching):
    """Pages are only allocated with host backing, so every one can be released."""
    manager = make_hisparse_kv_cache_manager(32, 5, enable_caching=enable_caching)
    donor = make_request("donor", [99] * 16, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, donor, 16) is not None
    request = make_request("device", list(range(64)), HISPARSE_BLOCK_SIZE, sha256)
    free_gpu = manager.block_pool.get_num_free_blocks()
    assert manager.allocate_slots(request, 64) is None
    assert manager.block_pool.get_num_free_blocks() == free_gpu

    # The donor's in-flight write-back holds its host block until acked.
    manager.free(donor)
    coordinator = get_hisparse_coordinator(manager)
    assert coordinator.has_pending_block_frees()
    assert manager.allocate_slots(request, 64) is None
    _publish_hisparse_pages(manager)
    assert not coordinator.has_pending_block_frees()
    assert _allocate_scheduled(manager, request, 64) is not None
    host = coordinator.host_manager
    assert host is not None
    assert not any(b.is_null for b in host.req_to_blocks[request.request_id])
    _publish_hisparse_pages(manager)
    for hot in coordinator.hot_managers:
        hot.request_hot_buffer(request.request_id)
        hot.allocate_new_blocks(request.request_id, 64, 64)
    coordinator.update_residency(request.request_id)
    assert coordinator.request_states[request.request_id].released_pages == {0, 1}
    for device_manager in coordinator.device_managers:
        assert [
            b.ref_cnt for b in device_manager.req_to_blocks[request.request_id]
        ] == [
            0,
            0,
            1,
            1,
        ]


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("cancelled", [False, True])
def test_host_receive_completion_without_transfer_metadata(failed, cancelled):
    """Only successful external receives make host pages readable."""
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    request = make_request("import", list(range(32)), HISPARSE_BLOCK_SIZE, sha256)
    assert allocate_external_prefix(manager, request, 32) is not None
    request.num_computed_tokens = 32
    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler = HiSparseConnectorScheduler(async_speculative=False)
    scheduler.bind_coordinator(get_hisparse_coordinator(manager))
    scheduler.requests[request.request_id] = request
    connector = object.__new__(HiSparseConnector)
    connector.connector_scheduler = scheduler
    composite = object.__new__(MultiConnector)
    composite._connectors = (connector,)
    if cancelled:
        # A publication awaiting the receive may cache the host prefix, but its
        # allocated GPU tail has never been filled.
        manager.cache_blocks(request, request.num_computed_tokens)
        request.status = RequestStatus.FINISHED_ABORTED
        connector.request_finished_all_groups(
            request, manager.get_block_ids(request.request_id)
        )
    composite.update_connector_output(
        KVConnectorOutput(
            finished_recving={request.request_id},
            failed_recving={request.request_id} if failed else set(),
        )
    )
    state = get_hisparse_coordinator(manager).request_states.get(request.request_id)
    if failed:
        assert state is None or not state.host_synced_pages
    else:
        assert state is not None and state.host_synced_pages == {0, 1}
    coordinator = get_hisparse_coordinator(manager)
    command = coordinator.build_transfer_command()
    assert command is not None
    assert bool(command.page_transfers) == (not failed and not cancelled)
    if cancelled:
        host = manager.get_blocks(request.request_id).blocks[0]
        assert all((block.block_hash is None) == failed for block in host)
        assert not coordinator.gpu_copies
        manager.free(request)
        assert not coordinator.has_pending_work()


def test_hisparse_recomputation_does_not_complete_failed_host_import():
    """Allocating recomputation is not evidence that imported host KV is valid."""
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    request = make_request(
        "partial-failure", list(range(48)), HISPARSE_BLOCK_SIZE, sha256
    )
    assert allocate_external_prefix(manager, request, 32) is not None
    # A partial load failure leaves only the first page computed. The next
    # allocation reaches the original import boundary before the worker runs.
    request.num_computed_tokens = 16
    manager.cache_blocks(request, 16)
    assert _allocate_scheduled(manager, request, 16) is not None
    state = get_hisparse_coordinator(manager).request_states.get(request.request_id)
    assert state is None or 1 not in state.host_synced_pages


def test_hisparse_host_import_ignores_unsealed_tail():
    """A partial imported page must not become readable from stale host data."""
    manager = make_hisparse_kv_cache_manager(16, 16)
    coordinator = get_hisparse_coordinator(manager)

    coordinator.record_pending_host_import("partial", HISPARSE_BLOCK_SIZE + 1)
    coordinator.finish_host_import("partial", failed=False)

    state = coordinator.request_states["partial"]
    assert state.host_synced_pages == {0}
    assert state.num_host_synced_prefix_pages == 1


def test_hisparse_device_request_can_grow_without_hot_capacity():
    """Running device history must not be mistaken for a new host-prefix hit."""
    manager = make_hisparse_kv_cache_manager(8, 16)
    request = make_request("device", list(range(48)), HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, num_new_tokens=32) is not None
    request.num_computed_tokens = 32

    # Three free blocks fit the next indexer/device pages, but not a hot buffer.
    assert manager.block_pool.get_num_free_blocks() == 3
    assert _allocate_scheduled(manager, request, num_new_tokens=1) is not None
    assert manager.get_block_ids(request.request_id)[3] == []


def test_hisparse_capacity_query_does_not_require_hot_blocks():
    """A read-only capacity query must not mutate hot-block requirements."""
    manager = make_hisparse_kv_cache_manager(16, 16)
    coordinator = get_hisparse_coordinator(manager)
    host_pool = coordinator.get_host_block_pool()
    assert host_pool is not None
    computed: tuple[list[KVCacheBlock], ...] = (
        [host_pool.blocks[1]],
        [],
        [],
        [],
    )

    manager.coordinator.get_num_blocks_to_allocate(
        request_id="query-only",
        num_tokens=HISPARSE_BLOCK_SIZE,
        new_computed_blocks=computed,
        num_encoder_tokens=0,
        total_computed_tokens=HISPARSE_BLOCK_SIZE,
        num_local_computed_tokens=HISPARSE_BLOCK_SIZE,
        num_tokens_main_model=HISPARSE_BLOCK_SIZE,
    )

    assert all(
        "query-only" not in hot_manager.hot_buffer_requests
        for hot_manager in coordinator.hot_managers
    )


def _publish_hisparse_pages(manager: KVCacheManager) -> None:
    """Ack all planned transfers so host pages publish to the prefix cache."""
    command = _build_transfer_command(manager)
    counts = {transfer.transfer_id: 1 for transfer in command.page_transfers}
    get_hisparse_coordinator(manager).update_transfers(counts, counts)


def test_hisparse_mamba_prefix_hit_leaves_a_writable_tail():
    """Publishing a later host page must not expose an unwritable partial hit."""
    config = make_hisparse_kv_cache_config(64, 32, num_device_groups=2)
    config.kv_cache_groups.append(
        new_kv_cache_group(
            ["mamba"],
            _mamba_layer(
                block_size=16,
                shapes=((1,),),
                dtypes=(torch.float32,),
                enable_prefix_caching=True,
            ),
        )
    )
    manager = make_kv_cache_manager(
        config, max_model_len=128, enable_caching=True, hash_block_size=4
    )
    producer = make_request("producer", list(range(21)), 4, sha256)
    for count in (16, 4, 1, *[1] * 12):
        if producer.num_computed_tokens >= 21:
            producer.append_output_token_ids([1000 + producer.num_computed_tokens])
        manager.new_step_starts()
        assert _allocate_scheduled(manager, producer, count) is not None
        _, retained = manager.take_kv_cache_block_copies()
        manager.block_pool.free_blocks(retained)
        _publish_hisparse_pages(manager)
        producer.num_computed_tokens += count

    consumer = make_request("consumer", list(range(20)) + [2000] * 5, 4, sha256)
    manager.new_step_starts()
    _, hit_tokens, _ = manager.get_computed_blocks(consumer)
    assert hit_tokens == 16


@pytest.mark.parametrize("lookahead", [0, 1])
def test_hisparse_events_report_host_and_device_placement(lookahead):
    """Host publication and eviction must not advertise device KV."""
    manager = make_kv_cache_manager(
        make_hisparse_kv_cache_config(32, 16),
        max_model_len=128,
        enable_caching=True,
        hash_block_size=HISPARSE_BLOCK_SIZE,
        enable_kv_cache_events=True,
        num_hash_lookahead_tokens=lookahead,
    )
    tokens = list(range(64 + lookahead))
    request = make_request(
        "request",
        tokens,
        HISPARSE_BLOCK_SIZE,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    assert _allocate_scheduled(manager, request, 64) is not None
    _publish_hisparse_pages(manager)

    stored = [
        event for event in manager.take_events() if isinstance(event, BlockStored)
    ]
    assert {(event.group_idx, event.medium) for event in stored} == {
        (0, MEDIUM_CPU),
        (1, MEDIUM_GPU),
    }

    for event in stored:
        assert event.lookahead_token_ids == (
            [
                tokens[end : end + lookahead]
                for end in range(HISPARSE_BLOCK_SIZE, 65, HISPARSE_BLOCK_SIZE)
            ]
            if lookahead
            else None
        )

    host_block = manager.get_blocks(request.request_id).blocks[0][0]
    _host_manager(manager).block_pool.evict_blocks({host_block.block_id})
    [removed] = manager.take_events()
    assert isinstance(removed, BlockRemoved)
    assert removed.medium == MEDIUM_CPU
    assert removed.group_idx == 0


def test_mamba_boundary_handoffs_do_not_pin_obsolete_blocks():
    """Draining unused connector offers must not retain old recurrent states."""
    manager = make_kv_cache_manager(
        KVCacheConfig(
            num_blocks=16,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["mamba"],
                    _mamba_layer(
                        block_size=16,
                        shapes=((1,),),
                        dtypes=(torch.float32,),
                        enable_prefix_caching=True,
                    ),
                )
            ],
        ),
        max_model_len=128,
        enable_caching=True,
        hash_block_size=16,
    )
    request = make_request("request", list(range(64)), 16, sha256)
    old_blocks = []
    for end in (16, 32, 48):
        assert manager.allocate_slots(request, 16) is not None
        request.num_computed_tokens = end
        offers = manager.take_boundary_state_offloads()
        [(_, block_id, boundary)] = offers[request.request_id]
        assert boundary == end
        old_blocks.append(manager.block_pool.blocks[block_id])
        manager.remove_skipped_blocks(request.request_id, end, 64)
        manager.new_step_starts()

    assert all(block.ref_cnt == 0 for block in old_blocks[:-1])


def test_hisparse_prefix_hit_revives_gpu_copies():
    """A host prefix hit must come back on device while its GPU copies survive."""
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    original = make_request("original", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert (
        _allocate_scheduled(manager, original, num_new_tokens=len(tokens)) is not None
    )
    _publish_hisparse_pages(manager)
    original_device_ids = [
        block.block_id for block in manager.get_blocks("original").blocks[2]
    ]
    manager.free(original)

    resumed = make_request("resumed", tokens, HISPARSE_BLOCK_SIZE, sha256)
    computed, num_computed, _ = manager.get_computed_blocks(resumed)
    assert num_computed == 3 * HISPARSE_BLOCK_SIZE
    assert _allocate_scheduled(
        manager,
        resumed,
        num_new_tokens=len(tokens) - num_computed,
        num_new_computed_tokens=num_computed,
        new_computed_blocks=computed,
    )
    assert _device_block_ids(manager, "resumed")[:3] == original_device_ids[:3]
    assert get_hisparse_coordinator(manager).all_context_pages_on_device(
        ((resumed.request_id, num_computed, len(tokens) - num_computed),)
    )
    # Reviving a copy took it out of the free blocks; the rest stay allocatable.
    pool = manager.block_pool
    taken = pool.get_new_blocks(pool.get_num_free_blocks())
    assert len({block.block_id for block in taken}) == len(taken)
    assert all(block.ref_cnt == 1 for block in taken)


@pytest.mark.parametrize("free_blocks,revived_pages", [(7, []), (10, [0, 1])])
def test_hisparse_prefix_hit_under_pressure_revives_surviving_copies(
    free_blocks, revived_pages
):
    """A host prefix hit must not starve its own allocation of free blocks.

    Admission counts free GPU copies as free, but reviving a copy pins it. When
    reviving ran before the hit's allocation, it took blocks the allocation was
    promised and the pool ran dry (`Cannot get N free blocks`). The allocation
    now goes first, evicting a prefix's copies tail first; the copies it leaves
    are revived.
    """
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    original = make_request("original", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert (
        _allocate_scheduled(manager, original, num_new_tokens=len(tokens)) is not None
    )
    _publish_hisparse_pages(manager)
    copy_ids = [block.block_id for block in manager.get_blocks("original").blocks[2]]
    manager.free(original)
    pool = manager.block_pool
    pool.get_new_blocks(pool.get_num_free_blocks() - free_blocks)

    resumed = make_request("resumed", tokens, HISPARSE_BLOCK_SIZE, sha256)
    computed, num_computed, _ = manager.get_computed_blocks(resumed)
    assert num_computed == 3 * HISPARSE_BLOCK_SIZE
    assert _allocate_scheduled(
        manager,
        resumed,
        num_new_tokens=len(tokens) - num_computed,
        num_new_computed_tokens=num_computed,
        new_computed_blocks=computed,
    )

    device_ids = _device_block_ids(manager, "resumed")
    assert device_ids[:3] == [
        copy_ids[page] if page in revived_pages else pool.null_block.block_id
        for page in range(3)
    ]
    _, indexer, _, hot = manager.get_block_ids("resumed")
    gpu_ids = [block_id for block_id in indexer + device_ids + hot if block_id]
    assert len(gpu_ids) == len(set(gpu_ids))


def test_hisparse_host_backed_request_accepts_local_prefix_hit():
    """Local group-completion hits need no external host import allocation."""
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    original = make_request("original", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert (
        _allocate_scheduled(manager, original, num_new_tokens=len(tokens)) is not None
    )
    _publish_hisparse_pages(manager)
    manager.free(original)

    resumed = make_request("resumed", tokens, HISPARSE_BLOCK_SIZE, sha256)
    computed, num_computed, _ = manager.get_computed_blocks(resumed)
    assert num_computed == 3 * HISPARSE_BLOCK_SIZE
    assert _allocate_scheduled(
        manager,
        resumed,
        num_new_tokens=len(tokens) - num_computed,
        num_new_computed_tokens=num_computed,
        new_computed_blocks=computed,
        num_external_computed_tokens=0,
    )


def test_hisparse_host_synced_pages_release_in_write_completion_order():
    """The pool reuses unpinned pages in the order their host writes completed."""
    manager = make_hisparse_kv_cache_manager(
        64, 32, enable_caching=True, num_device_groups=2
    )
    coordinator = get_hisparse_coordinator(manager)
    coordinator.max_transfers_per_step = 1
    num_tokens = 4 * HISPARSE_BLOCK_SIZE
    requests = [
        make_request(name, list(range(i, i + num_tokens)), HISPARSE_BLOCK_SIZE, sha256)
        for i, name in enumerate(("a", "b"))
    ]
    transfers: list[HiSparsePageTransfer] = []
    for request in requests:
        for hot in coordinator.hot_managers:
            hot.request_hot_buffer(request.request_id)
            hot.allocate_new_blocks(request.request_id, num_tokens, num_tokens)
        assert _allocate_scheduled(manager, request, num_tokens) is not None
        transfers += _build_transfer_command(manager).page_transfers
    for request in requests:
        coordinator.plan_write_backs(request.request_id, num_tokens)
        transfers += _build_transfer_command(manager).page_transfers
    pages = [
        coordinator.pending_transfers[transfer.transfer_id].page
        for transfer in transfers
    ]
    assert pages == [("a", 0), ("b", 0), ("a", 1), ("b", 1)]

    counts = {transfer.transfer_id: 1 for transfer in transfers}
    coordinator.update_transfers(counts, counts)

    expected = [
        device_manager.req_to_blocks[request_id][page_idx].block_id
        for request_id, page_idx in pages
        for device_manager in coordinator.device_managers
    ]
    free_ids = [
        block.block_id
        for block in manager.block_pool.free_block_queue.get_all_free_blocks()
    ]
    assert free_ids[-len(expected) :] == expected


def test_hisparse_freed_request_write_backs_are_reused_newest_first():
    """Acked transfers of a freed request free their blocks as if one at a time."""
    manager = make_hisparse_kv_cache_manager(
        64, 32, enable_caching=True, num_device_groups=2
    )
    coordinator = get_hisparse_coordinator(manager)
    num_tokens = 4 * HISPARSE_BLOCK_SIZE
    request = make_request("a", list(range(num_tokens)), HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, num_tokens) is not None
    transfers = _build_transfer_command(manager).page_transfers
    assert len(transfers) == 4
    manager.free(request)

    counts = {transfer.transfer_id: 1 for transfer in transfers}
    coordinator.update_transfers(counts, counts)

    written_back = [
        block_id for transfer in transfers for block_id in transfer.device_block_ids
    ]
    free_ids = [
        block.block_id
        for block in manager.block_pool.free_block_queue.get_all_free_blocks()
    ]
    assert free_ids[: len(written_back)] == written_back[::-1]


def test_hisparse_finished_request_leaves_free_copies():
    """Clean pages of a finished request are free-queue blocks, not pins."""
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    original = make_request("original", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert (
        _allocate_scheduled(manager, original, num_new_tokens=len(tokens)) is not None
    )
    _publish_hisparse_pages(manager)
    manager.free(original)

    coordinator = get_hisparse_coordinator(manager)
    assert coordinator.gpu_copies
    pool = manager.block_pool
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert not coordinator.gpu_copies
    assert not coordinator.transfers_to_send


def test_hisparse_finished_copies_do_not_evict_older_prefix():
    """A finished request's copies are reused before cached prefixes.

    A prefix hit needs the prefix-cached indexer blocks; a copy alone serves
    nothing. When copies shared the cached LRU order, a later request's copies
    outlived an earlier prefix's indexer blocks and the prefix was lost.
    """
    manager = make_hisparse_kv_cache_manager(64, 32, enable_caching=True)
    num_tokens = 4 * HISPARSE_BLOCK_SIZE
    num_cached = 0
    for i, name in enumerate(("prefix", "filler")):
        tokens = list(range(i * num_tokens, (i + 1) * num_tokens))
        request = make_request(name, tokens, HISPARSE_BLOCK_SIZE, sha256)
        assert _allocate_scheduled(manager, request, num_tokens) is not None
        _publish_hisparse_pages(manager)
        indexer = manager.get_blocks(name).blocks[1]
        num_cached += sum(block.block_hash is not None for block in indexer)
        manager.free(request)
    pool = manager.block_pool
    pool.get_new_blocks(pool.get_num_free_blocks() - num_cached)

    prefix = make_request("again", list(range(num_tokens)), HISPARSE_BLOCK_SIZE, sha256)
    _, num_computed, _ = manager.get_computed_blocks(prefix)
    assert num_computed == 3 * HISPARSE_BLOCK_SIZE


@pytest.mark.parametrize(
    "status,expected_cached_pages",
    [
        (RequestStatus.FINISHED_STOPPED, 2),
        (RequestStatus.FINISHED_ABORTED, 2),
        (RequestStatus.RUNNING, 0),
    ],
    ids=["stopped", "aborted", "running"],
)
@pytest.mark.parametrize("lookahead", [0, 3])
def test_hisparse_cleanup_publishes_only_finalized_terminal_pages(
    status, expected_cached_pages, lookahead
):
    """Only terminal cleanup may publish completed, finalized pages."""
    manager = make_hisparse_kv_cache_manager(
        32, 16, enable_caching=True, num_hash_lookahead_tokens=lookahead
    )
    coordinator = get_hisparse_coordinator(manager)
    request = make_request(
        "terminal",
        list(range(33)),
        HISPARSE_BLOCK_SIZE,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    expected_cached_pages = min(
        expected_cached_pages, (33 - lookahead) // HISPARSE_BLOCK_SIZE
    )
    request.spec_token_ids = list(range(33, 49))
    assert (
        _allocate_scheduled(manager, request, 49, num_lookahead_tokens=16) is not None
    )
    host_blocks = list(manager.get_blocks(request.request_id).blocks[0])
    command = _build_transfer_command(manager)
    counts = {transfer.transfer_id: 1 for transfer in command.page_transfers}
    assert len(counts) == 2
    request.status = status
    manager.free(request)
    coordinator.update_transfers(counts, counts)
    assert all(
        block.block_hash is not None for block in host_blocks[:expected_cached_pages]
    )
    assert all(
        block.block_hash is None for block in host_blocks[expected_cached_pages:]
    )
    assert all(block.ref_cnt == 0 for block in host_blocks)
    assert not coordinator.has_pending_work()


@pytest.mark.parametrize("num_pages,reads_host", [(4, True), (3, False)])
def test_hisparse_prefill_reads_host_once_it_fills_admission_window(
    num_pages, reads_host
):
    """A prefill switches to host reads once it fills its admission window.

    Admission caps each request's device pages at the in-flight window,
    assuming older pages move to host, but pinned pages were released only
    once free blocks fell below a fixed watermark. A chunked prefill larger
    than the watermark outgrew the pool first and was preempted.
    """
    window_pages = 4
    manager = make_hisparse_kv_cache_manager(
        32,
        16,
        enable_caching=True,
        max_in_flight_tokens=window_pages * HISPARSE_BLOCK_SIZE,
    )
    coordinator = get_hisparse_coordinator(manager)
    tokens = list(range(2 * window_pages * HISPARSE_BLOCK_SIZE))
    request = make_request("prefill", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert (
        _allocate_scheduled(manager, request, num_pages * HISPARSE_BLOCK_SIZE)
        is not None
    )
    pool = coordinator.gpu_pool
    assert pool is not None
    assert pool.get_num_free_blocks() >= coordinator.read_from_host_watermark

    hot_manager = coordinator.hot_managers[0]
    assert (request.request_id in hot_manager.hot_buffer_requests) == reads_host


def test_hisparse_preempted_prefill_resumes_from_host_synced_prefix():
    """A prefill preempted mid-way must resume from the pages already on host.

    Host writes trail a chunked prefill by a chunk, and host pages were only
    published once the whole computed prefix was host-synced. Each chunk moved
    that target past the finished writes, so nothing was published before the
    prefill ended: a prefill preempted each time it outgrew the GPU pool
    recomputed from the start forever.
    """
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    coordinator = get_hisparse_coordinator(manager)
    chunk = 2 * HISPARSE_BLOCK_SIZE
    tokens = list(range(3 * chunk))
    request = make_request("long", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, chunk) is not None
    request.num_computed_tokens = chunk
    first_chunk_writes = _build_transfer_command(manager).page_transfers
    assert _allocate_scheduled(manager, request, chunk) is not None
    request.num_computed_tokens = 2 * chunk
    acks = {transfer.transfer_id: 1 for transfer in first_chunk_writes}
    coordinator.update_transfers(acks, acks)
    manager.free(request)

    resumed = make_request("resumed", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert manager.get_computed_blocks(resumed)[1] == chunk


def test_hisparse_terminal_prefix_waits_for_all_workers_and_preserves_identity():
    """Old completions retain their pages through pressure and request-ID reuse."""
    manager = make_hisparse_kv_cache_manager(32, 8, enable_caching=True)
    coordinator = get_hisparse_coordinator(manager)
    host_pool = coordinator.get_host_block_pool()
    assert host_pool is not None
    tokens = list(range(2 * HISPARSE_BLOCK_SIZE + 1))
    request = make_request("reused", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, len(tokens)) is not None
    old_blocks = list(manager.get_blocks(request.request_id).blocks[0])
    command = _build_transfer_command(manager)
    counts = {transfer.transfer_id: 2 for transfer in command.page_transfers}
    partial = dict.fromkeys(counts, 1)
    first_completions = partial.copy()
    first_completions[next(iter(counts))] = 2
    coordinator.update_transfers(counts, first_completions)
    request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    manager.free(request)
    replacement = make_request(
        "reused", list(range(100, 117)), HISPARSE_BLOCK_SIZE, sha256
    )
    assert _allocate_scheduled(manager, replacement, 17) is not None
    new_blocks = list(manager.get_blocks(replacement.request_id).blocks[0])
    pressure = host_pool.get_new_blocks(host_pool.get_num_free_blocks())
    assert not {block.block_id for block in old_blocks[:2]} & {
        block.block_id for block in pressure + new_blocks
    }
    # Only the page every worker finished writing is published.
    assert old_blocks[0].block_hash is not None
    assert all(block.block_hash is None for block in old_blocks[1:])
    coordinator.update_transfers({}, partial)
    repeated = make_request("probe", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert manager.get_computed_blocks(repeated)[1] == 2 * HISPARSE_BLOCK_SIZE
    assert all(block.block_hash is None for block in new_blocks)
    assert all(block.ref_cnt == 0 for block in old_blocks[:2])
    coordinator.update_transfers({}, partial)
    assert all(block.ref_cnt == 0 for block in old_blocks[:2])
    host_pool.free_blocks(pressure)
    manager.free(replacement)
    _publish_hisparse_pages(manager)
    assert not coordinator.has_pending_work()


def test_hisparse_reset_prefix_cache_drops_copies():
    """Reset must forget GPU copies along with the host hashes they mirror."""
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    request = make_request("request", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, num_new_tokens=len(tokens)) is not None
    _publish_hisparse_pages(manager)
    manager.free(request)

    coordinator = get_hisparse_coordinator(manager)
    assert coordinator.gpu_copies
    assert manager.reset_prefix_cache()
    assert not coordinator.gpu_copies


def test_hisparse_evicted_copy_is_not_revived():
    """A host prefix hit must not revive a GPU copy the pool has handed out."""
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    original = make_request("original", tokens, HISPARSE_BLOCK_SIZE, sha256)
    assert (
        _allocate_scheduled(manager, original, num_new_tokens=len(tokens)) is not None
    )
    _publish_hisparse_pages(manager)
    indexer_blocks = list(manager.get_blocks("original").blocks[1])
    manager.free(original)
    pool = manager.block_pool
    pool.touch(indexer_blocks)
    reused = pool.get_new_blocks(pool.get_num_free_blocks())
    pool.free_blocks(reused)
    pool.free_blocks(indexer_blocks)

    resumed = make_request("resumed", tokens, HISPARSE_BLOCK_SIZE, sha256)
    computed, num_computed, _ = manager.get_computed_blocks(resumed)
    assert num_computed == 3 * HISPARSE_BLOCK_SIZE
    assert _allocate_scheduled(
        manager,
        resumed,
        num_new_tokens=len(tokens) - num_computed,
        num_new_computed_tokens=num_computed,
        new_computed_blocks=computed,
    )
    assert _device_block_ids(manager, "resumed")[:3] == [0, 0, 0]


def test_hisparse_external_import_uses_hard_gpu_footprint():
    """An external prefix larger than device capacity must remain admissible.

    This guards the admission boundary where indexer + one writable device
    page + the fixed hot allocation fit, but indexer + full device history do
    not. Requiring one more device page would silently strand long P/D inputs.
    """
    num_prompt_blocks = 4
    num_prompt_tokens = num_prompt_blocks * HISPARSE_BLOCK_SIZE
    manager = make_hisparse_kv_cache_manager(
        8,
        9,
        transfer_device_cache=True,
    )
    request = make_request(
        "host-import",
        list(range(num_prompt_tokens)),
        HISPARSE_BLOCK_SIZE,
        sha256,
    )

    allocated = allocate_external_prefix(manager, request, num_prompt_tokens)

    assert allocated is not None
    host, indexer, device_blocks, hot = manager.get_blocks(request.request_id).blocks
    assert len(host) == num_prompt_blocks
    assert len(indexer) == num_prompt_blocks
    assert len(device_blocks) == num_prompt_blocks
    assert all(block.is_null for block in device_blocks[:-1])
    assert not device_blocks[-1].is_null
    assert len(hot) == 2
    assert manager.block_pool.get_num_free_blocks() == 0


def test_hisparse_external_import_survives_capacity_retry():
    manager = make_hisparse_kv_cache_manager(
        9,
        7,
        transfer_device_cache=True,
    )
    tokens = list(range(4 * HISPARSE_BLOCK_SIZE))
    first = make_request("first", tokens, HISPARSE_BLOCK_SIZE, sha256)
    second = make_request("second", tokens, HISPARSE_BLOCK_SIZE, sha256)

    assert allocate_external_prefix(manager, first, len(tokens)) is not None

    assert allocate_external_prefix(manager, second, len(tokens)) is None

    manager.free(first)
    assert allocate_external_prefix(manager, second, len(tokens)) is not None
    _, _, device_blocks, hot = manager.get_blocks(second.request_id).blocks
    assert all(block.is_null for block in device_blocks[:-1])
    assert not device_blocks[-1].is_null
    assert len(hot) == 2


def make_kv_cache_config_hybrid_model(
    block_size: int,
    num_blocks: int,
    sliding_window_blocks: int,
    second_spec_type: str = "sliding_window",
) -> KVCacheConfig:
    if second_spec_type == "sliding_window":
        second_spec = _swa_layer(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            sliding_window=sliding_window_blocks * block_size,
        )
    elif second_spec_type == "mamba":
        second_spec = _mamba_layer(
            block_size=block_size,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            enable_prefix_caching=True,
        )

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer1"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["layer2"],
                second_spec,
            ),
            new_kv_cache_group(
                ["layer3"],
                second_spec,
            ),
        ],
    )


def make_kv_cache_config_three_types(
    block_size: int, num_blocks: int, third_spec_type: str = "mamba"
) -> KVCacheConfig:
    if third_spec_type == "mamba":
        third_spec = _mamba_layer(
            block_size=block_size,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            enable_prefix_caching=True,
        )
    elif third_spec_type == "sliding_window":
        third_spec = _swa_layer(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            sliding_window=4 * block_size,
        )

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer1"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["layer2"],
                _swa_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=2 * block_size,
                ),
            ),
            new_kv_cache_group(
                ["layer3"],
                third_spec,
            ),
        ],
    )


@pytest.mark.parametrize("draft_sharded", [True, False])
@pytest.mark.parametrize(
    "evicted_group", [None, 1, 2], ids=["intact", "draft", "mamba"]
)
def test_prefix_cache_hit_uses_per_group_dcp_geometry(draft_sharded, evicted_group):
    """Prefix lookup must use each group's DCP size, not the process-wide one.

    Target MLA is sharded; draft MLA can opt out and Mamba stays replicated.
    Hits must align to the target block in either case.
    """
    block_size = 16
    dcp = 8
    sharded_block = block_size * dcp
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["target_mla"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["draft_mla"],
                MLAAttentionSpec(
                    dcp_sharded=draft_sharded,
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                _mamba_layer(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                    enable_prefix_caching=True,
                ),
            ),
        ],
    )
    manager = KVCacheManager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        scheduler_block_size=sharded_block,
        dcp_world_size=dcp,
    )
    target_mgr, draft_mgr, mamba_mgr = manager.coordinator.single_type_managers
    assert target_mgr.dcp_world_size == dcp
    assert draft_mgr.dcp_world_size == (dcp if draft_sharded else 1)
    assert mamba_mgr.dcp_world_size == 1
    assert target_mgr.block_size == sharded_block
    assert draft_mgr.block_size == (sharded_block if draft_sharded else block_size)
    assert mamba_mgr.block_size == block_size

    hash_fn = sha256
    common_token_ids = [i for i in range(2) for _ in range(sharded_block)]
    req0 = make_request("0", common_token_ids + [99] * 7, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert num_computed_tokens == 0
    # Align-mode Mamba keeps a state only where a chunk ends, so end the first
    # chunk on the shared prefix.
    for num_new_tokens in (len(common_token_ids), 7):
        blocks = manager.allocate_slots(req0, num_new_tokens, 0, computed_blocks)
        assert blocks is not None
        req0.num_computed_tokens += num_new_tokens
        computed_blocks = None

    req1 = make_request("1", common_token_ids + [100] * 5, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert num_computed_tokens == 2 * sharded_block
    assert [len(group) for group in computed_blocks.blocks] == [
        2,
        2 if draft_sharded else 16,
        16,
    ]

    manager.free(req0)
    if evicted_group is not None:
        manager.block_pool.evict_blocks(
            {computed_blocks.blocks[evicted_group][-1].block_id}
        )
    connector_blocks, local_hit, _, hit_diverged = (
        manager.get_computed_blocks_for_connector(req1)
    )
    if evicted_group == 1:
        # Draft KV cannot be restored by the Mamba-only transfer fast path.
        assert local_hit == manager.get_computed_blocks(req1)[1] == 0
        assert not hit_diverged
    else:
        assert local_hit == len(common_token_ids)
        assert hit_diverged == (evicted_group == 2)
    manager.truncate_computed_blocks(connector_blocks, local_hit)
    manager.free(req1)


@pytest.mark.parametrize("dcp", [1, 2, 4])
def test_block_ids_for_computed_tokens_use_dcp_block_size(dcp):
    """The block ids handed to a KV connector cover the computed tokens in
    DCP-scaled blocks and leave out the lookahead block, which a receiver
    allocated without lookahead does not have."""
    block_size = 16 * dcp
    manager = KVCacheManager(
        make_kv_cache_config(16, 64),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        scheduler_block_size=block_size,
        dcp_world_size=dcp,
    )
    # 3 lookahead tokens push the 62 prompt tokens into one more block.
    req = make_request("0", list(range(62)), block_size, sha256)
    assert manager.allocate_slots(req, 62, num_lookahead_tokens=3) is not None
    (block_ids,) = manager.get_block_ids("0")
    num_computed_blocks = cdiv(62, block_size)
    assert len(block_ids) == num_computed_blocks + 1
    assert manager.get_block_ids_for_computed_tokens("0", 62) == (
        block_ids[:num_computed_blocks],
    )


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_prefill(hash_fn):
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    # Complete 3 blocks (48 tokens)
    common_token_ids = [i for i in range(3) for _ in range(16)]

    # Fully cache miss
    # Incomplete 1 block (7 tokens)
    unique_token_ids = [3] * 7
    all_token_ids = common_token_ids + unique_token_ids
    req0 = make_request("0", all_token_ids, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert len(req0.block_hashes) == 3
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req0, 55, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and blocks.get_block_ids() == ([1, 2, 3, 4],)

    # Check full block metadata
    parent_block_hash = None
    for block_id in (1, 2, 3):
        block_tokens = tuple(all_token_ids[(block_id - 1) * 16 : block_id * 16])
        block_hash = hash_block_tokens(hash_fn, parent_block_hash, block_tokens)
        blk_hash = manager.block_pool.blocks[block_id].block_hash
        assert blk_hash is not None
        assert get_block_hash(blk_hash) == block_hash
        assert get_group_id(blk_hash) == 0
        assert manager.block_pool.blocks[block_id].ref_cnt == 1
        parent_block_hash = block_hash

    # Check partial block metadata
    for block_id in (4,):
        assert manager.block_pool.blocks[block_id].block_hash is None
        assert manager.block_pool.blocks[block_id].ref_cnt == 1

    # Cache hit in the common prefix when the original block is still in use.
    # Incomplete 1 block (5 tokens)
    unique_token_ids = [3] * 5
    req1 = make_request("1", common_token_ids + unique_token_ids, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert len(req1.block_hashes) == 3
    assert computed_blocks.get_block_ids() == ([1, 2, 3],)
    assert num_computed_tokens == 3 * 16
    num_new_tokens = 53 - 3 * 16
    blocks = manager.allocate_slots(
        req1, num_new_tokens, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and blocks.get_block_ids() == ([5],)
    for block in computed_blocks.blocks[0]:
        assert block.ref_cnt == 2

    # At this point, we should have 5 free blocks left.
    free_block_queue = manager.block_pool.free_block_queue
    assert free_block_queue.num_free_blocks == 5

    manager.free(req0)
    manager.free(req1)

    # All blocks should be available.
    assert free_block_queue.num_free_blocks == 10
    # The order should be
    # [partial without hashes from req1 and req0 (5, 4) - prepended for immediate reuse]
    # [unallocated (6, 7, 8, 9, 10)]
    # [common (3, 2, 1)]
    assert [
        b.block_id for b in manager.block_pool.free_block_queue.get_all_free_blocks()
    ] == [5, 4, 6, 7, 8, 9, 10, 3, 2, 1]

    # Cache hit in the common prefix when the original block is already free.
    # Incomplete 1 block (6 tokens)
    unique_token_ids = [3] * 6
    req2 = make_request("2", common_token_ids + unique_token_ids, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req2)
    assert len(req2.block_hashes) == 3
    assert computed_blocks.get_block_ids() == ([1, 2, 3],)
    assert num_computed_tokens == 3 * 16
    num_new_tokens = 53 - 3 * 16
    blocks = manager.allocate_slots(
        req2, num_new_tokens, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and blocks.get_block_ids() == ([5],)  # reuse partial [5]

    # Although we only have 6 free blocks, we have 8 blocks in
    # the free block queue due to lazy removal.
    assert free_block_queue.num_free_blocks == 6
    assert all([b.ref_cnt == 0 for b in free_block_queue.get_all_free_blocks()])
    assert len([b for b in free_block_queue.get_all_free_blocks()]) == 6

    manager.free(req2)
    assert [b.block_id for b in free_block_queue.get_all_free_blocks()] == [
        5,
        4,
        6,
        7,
        8,
        9,
        10,
        3,
        2,
        1,
    ]

    # Cache miss and eviction.
    req3 = make_request("3", [99] * (16 * 10), block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req3)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req3, 16 * 10, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and blocks.get_block_ids() == (
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    )

    assert free_block_queue.num_free_blocks == 0
    assert (
        free_block_queue.fake_free_list_head.next_free_block
        is free_block_queue.fake_free_list_tail
    )
    assert (
        free_block_queue.fake_free_list_tail.prev_free_block
        is free_block_queue.fake_free_list_head
    )


def test_extend_cached_prefix():
    """Probes only the blocks after the given prefix, and stops before the last
    token, which is always recomputed."""
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 20),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )
    prompt = [i for i in range(4) for _ in range(block_size)] + [4]
    req = make_request("req", prompt, block_size, sha256)
    assert manager.extend_cached_prefix(req, 0) == 0

    def cache_prefix(req_id: str, num_tokens: int) -> None:
        writer = make_request(req_id, prompt[:num_tokens], block_size, sha256)
        assert manager.allocate_slots(writer, num_tokens) is not None

    cache_prefix("a", 33)
    assert manager.extend_cached_prefix(req, 0) == 32
    cache_prefix("b", 49)
    assert manager.extend_cached_prefix(req, 32) == 48
    assert manager.extend_cached_prefix(req, 48) == 48

    cache_prefix("c", 65)
    assert manager.extend_cached_prefix(req, 48) == 64
    req_64 = make_request("req_64", prompt[:64], block_size, sha256)
    assert manager.extend_cached_prefix(req_64, 0) == 48


def test_prefill_hybrid_model():
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config_hybrid_model(block_size, 21, 2),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    hash_fn = sha256

    # Complete 3 blocks (48 tokens)
    num_full_blocks = 3
    common_token_ids = [i for i in range(num_full_blocks) for _ in range(block_size)]

    # Fully cache miss
    # Incomplete 1 block (7 tokens)
    unique_token_ids = [3] * 7
    all_token_ids = common_token_ids + unique_token_ids
    req0 = make_request("0", all_token_ids, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert len(req0.block_hashes) == 3
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req0, 55, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and blocks.get_block_ids() == (
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
    )

    # Check full block metadata
    parent_block_hash = None
    for length, block_ids in zip((1, 2, 3), ((1, 5, 9), (2, 6, 10), (3, 7, 11))):
        block_tokens = tuple(all_token_ids[(length - 1) * 16 : length * 16])
        block_hash = hash_block_tokens(hash_fn, parent_block_hash, block_tokens)
        for group_id, block_id in enumerate(block_ids):
            blk_hash = manager.block_pool.blocks[block_id].block_hash
            assert blk_hash is not None
            assert get_block_hash(blk_hash) == block_hash
            assert get_group_id(blk_hash) == group_id
            assert manager.block_pool.blocks[block_id].ref_cnt == 1
        parent_block_hash = block_hash

    # Check partial block metadata
    for block_id in (4, 8, 12):
        assert manager.block_pool.blocks[block_id].block_hash is None
        assert manager.block_pool.blocks[block_id].ref_cnt == 1

    # Cache hit in the common prefix
    # Incomplete 1 block (5 tokens)
    unique_token_ids = [3] * 5
    all_token_ids = common_token_ids + unique_token_ids
    req1 = make_request("1", common_token_ids + unique_token_ids, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert len(req1.block_hashes) == 3
    assert computed_blocks.get_block_ids() == ([1, 2, 3], [0, 6, 7], [0, 10, 11])
    assert num_computed_tokens == 3 * 16
    num_new_tokens = 53 - 3 * 16
    blocks = manager.allocate_slots(
        req1, num_new_tokens, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and blocks.get_block_ids() == ([13], [14], [15])
    for block_per_group in computed_blocks.blocks:
        for block in block_per_group:
            if block != manager.block_pool.null_block:
                assert block.ref_cnt == 2

    block_hashes = req1.block_hashes
    manager.free(req0)
    manager.free(req1)

    # Evict the blocks outside sliding window, does not affect the hit length.
    _test_partial_request_hit(
        manager,
        block_size,
        num_full_blocks,
        "2",
        all_token_ids,
        [
            make_block_hash_with_group_id(block_hashes[0], 1),
            make_block_hash_with_group_id(block_hashes[0], 2),
        ],
        3,
    )

    # Evict the first block of full attention, makes total cache miss.
    _test_partial_request_hit(
        manager,
        block_size,
        num_full_blocks,
        "3",
        all_token_ids,
        [make_block_hash_with_group_id(block_hashes[0], 0)],
        0,
    )

    # Evict the last block of all layers, reduces the hit length to 2.
    _test_partial_request_hit(
        manager,
        block_size,
        num_full_blocks,
        "4",
        all_token_ids,
        [
            make_block_hash_with_group_id(block_hashes[2], 0),
            make_block_hash_with_group_id(block_hashes[2], 1),
            make_block_hash_with_group_id(block_hashes[2], 2),
        ],
        2,
    )

    # Evict the last block of full attention, reduces the hit length to 2.
    _test_partial_request_hit(
        manager,
        block_size,
        num_full_blocks,
        "5",
        all_token_ids,
        [make_block_hash_with_group_id(block_hashes[2], 0)],
        2,
    )

    # Evict the last block of sliding window, reduces the hit length to 2.
    _test_partial_request_hit(
        manager,
        block_size,
        num_full_blocks,
        "6",
        all_token_ids,
        [make_block_hash_with_group_id(block_hashes[2], 1)],
        2,
    )

    # Evict the last block of sliding window, reduces the hit length to 2.
    _test_partial_request_hit(
        manager,
        block_size,
        num_full_blocks,
        "7",
        all_token_ids,
        [make_block_hash_with_group_id(block_hashes[2], 2)],
        2,
    )

    # Evict different set of blocks for full attention and sliding window makes
    # total cache miss.
    # The cache hit length of full attention is 1 * block_size.
    # The cache hit length of sliding window is 2 * block_size.
    # Then it is cache miss as the two type of layers
    # have different hit length.
    _test_partial_request_hit(
        manager,
        block_size,
        num_full_blocks,
        "8",
        all_token_ids,
        [
            make_block_hash_with_group_id(block_hashes[2], 0),
            make_block_hash_with_group_id(block_hashes[0], 1),
            make_block_hash_with_group_id(block_hashes[0], 2),
        ],
        0,
    )


def test_prefill_hybrid_model_hash_lookahead():
    """All groups reuse only boundaries whose finalized lookahead matches."""
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config_hybrid_model(block_size, 31, 3),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        num_hash_lookahead_tokens=1,
    )
    prefix = [i for i in range(6) for _ in range(block_size)]
    prime = make_request(
        "prime", prefix + [6] * 7, block_size, sha256, num_hash_lookahead_tokens=1
    )
    assert manager.allocate_slots(prime, prime.num_tokens) is not None
    manager.free(prime)
    for suffix, expected in ((6, 96), (9, 80)):
        request = make_request(
            str(suffix),
            prefix + [suffix] * 5,
            block_size,
            sha256,
            num_hash_lookahead_tokens=1,
        )
        blocks, hit, _ = manager.get_computed_blocks(request)
        assert hit == expected
        assert all(len(group) == expected // block_size for group in blocks.blocks)
    # Losing a full-attention block still limits every group's shared hit.
    cached = manager.block_pool.get_cached_block(prime.block_hashes[4], [0])
    assert cached is not None
    (evicted,) = cached
    manager.block_pool.evict_blocks({evicted.block_id})
    _, hit, _ = manager.get_computed_blocks(prime)
    assert hit == 64


def _test_partial_request_hit(
    manager: KVCacheManager,
    block_size: int,
    num_full_blocks,
    request_id: str,
    prompt_token_ids: list[int],
    hash_to_evict: list[BlockHashWithGroupId],
    expect_hit_length: int,
):
    cached_block_hash_to_block_bak = copy.copy(
        manager.block_pool.cached_block_hash_to_block._cache
    )
    req = make_request(request_id, prompt_token_ids, block_size, sha256)
    for hash_with_group_id in hash_to_evict:
        manager.block_pool.cached_block_hash_to_block._cache.pop(hash_with_group_id)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req)
    assert len(req.block_hashes) == num_full_blocks
    assert num_computed_tokens == expect_hit_length * block_size
    for block_per_group in computed_blocks.blocks:
        assert len(block_per_group) == num_computed_tokens // block_size
    for hash_with_group_id in hash_to_evict:
        manager.block_pool.cached_block_hash_to_block._cache[hash_with_group_id] = (
            cached_block_hash_to_block_bak[hash_with_group_id]
        )
    manager.free(req)


def _replace_group(
    config: KVCacheConfig, group_id: int, block_size: int | None = None, **changes
) -> None:
    """Rebuild a group with a new block size and manager config fields."""
    group = config.kv_cache_groups[group_id]
    block_size = group.block_size if block_size is None else block_size
    config.kv_cache_groups[group_id] = replace(
        group,
        kv_cache_specs={
            name: replace(spec, block_size=block_size)
            for name, spec in group.kv_cache_specs.items()
        },
        manager_config=group.manager_config.replace_params(**changes),
        block_size=block_size,
    )


def _make_hybrid_kv_cache_config(
    block_size: int, num_blocks: int, spec_types: list[str]
) -> KVCacheConfig:
    """Create a KVCacheConfig with the specified spec types.

    Args:
        block_size: The block size for KV cache.
        num_blocks: The number of blocks in the KV cache.
        spec_types: List of spec type strings. Supported types:
            - "full": full attention
            - "sliding_window": sliding window with window=2*block_size
            - "sliding_window_large": sliding window with window=4*block_size
            - "mamba": MambaSpec in prefix-caching ("align") mode

    """
    spec_map = {
        "full": lambda: AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        ),
        "sliding_window": lambda: _swa_layer(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            sliding_window=2 * block_size,
        ),
        "sliding_window_large": lambda: _swa_layer(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            sliding_window=4 * block_size,
        ),
        "mamba": lambda: _mamba_layer(
            block_size=block_size,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            enable_prefix_caching=True,
        ),
    }

    kv_cache_groups = [
        new_kv_cache_group([f"layer{i}"], spec_map[spec_type]())
        for i, spec_type in enumerate(spec_types)
    ]

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=kv_cache_groups,
    )


# Test cases covering various combinations of KV cache spec types:
# - Varying number of groups (2, 3, or 4)
# - 0, 1, or 2 full attention groups
# - Sliding window with different window sizes
# - Interleaved group IDs (full attn and other types mixed)
# - Mamba spec combinations
_HYBRID_MODEL_TEST_CASES = [
    # 2 groups: 1 full + 1 other
    pytest.param(["full", "sliding_window"], id="2g-full+sw"),
    pytest.param(["full", "mamba"], id="2g-full+mamba"),
    # 2 groups: 0 full (all other types)
    pytest.param(["sliding_window", "mamba"], id="2g-sw+mamba"),
    pytest.param(["sliding_window", "sliding_window_large"], id="2g-sw+sw_large"),
    # 3 groups: 1 full + 2 others (same type)
    pytest.param(["full", "sliding_window", "sliding_window"], id="3g-full+2sw"),
    pytest.param(["full", "mamba", "mamba"], id="3g-full+2mamba"),
    # 3 groups: 1 full + 2 others (different types)
    pytest.param(["full", "sliding_window", "mamba"], id="3g-full+sw+mamba"),
    pytest.param(
        ["full", "sliding_window", "sliding_window_large"],
        id="3g-full+sw+sw_large",
    ),
    # 3 groups: 2 full + 1 other
    pytest.param(["full", "full", "sliding_window"], id="3g-2full+sw"),
    pytest.param(["full", "full", "mamba"], id="3g-2full+mamba"),
    # 4 groups: interleaved (full, other, full, other)
    pytest.param(
        ["full", "sliding_window", "full", "sliding_window_large"],
        id="4g-interleaved-full+sw+sw_large",
    ),
    pytest.param(
        ["full", "mamba", "full", "mamba"],
        id="4g-interleaved-full+mamba",
    ),
    # 4 groups: interleaved with different sliding windows
    pytest.param(
        ["full", "sliding_window", "full", "sliding_window_large"],
        id="4g-interleaved-full+sw_mixed",
    ),
    # 4 groups: 0 full (all other types)
    pytest.param(
        ["sliding_window", "mamba", "sliding_window_large", "mamba"],
        id="4g-sw+mamba+sw_large+mamba",
    ),
    # 4 groups: 2 full + 2 others (grouped)
    pytest.param(
        ["full", "full", "sliding_window", "mamba"],
        id="4g-2full+sw+mamba",
    ),
]


@pytest.mark.parametrize("spec_types", _HYBRID_MODEL_TEST_CASES)
def test_prefill_hybrid_model_combinations(spec_types: list[str]):
    """Test prefix caching with hybrid models containing various combinations of
    KV cache spec types.

    This unified test covers:
    - Various combinations (full attn + other attn types)
    - Varying number of groups (2, 3, or 4)
    - 0, 1, or 2 full attention groups in the combination
    - Two sliding_window attn groups with different window sizes
    - Interleaved group IDs (full attn and other types alternating)
    - Mamba spec with other attention types
    """
    block_size = 16
    num_groups = len(spec_types)
    # Allocate enough blocks for all groups
    num_blocks = 10 * num_groups

    kv_cache_config = _make_hybrid_kv_cache_config(block_size, num_blocks, spec_types)
    manager = make_kv_cache_manager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    hash_fn = sha256

    # Complete 3 blocks (48 tokens)
    common_token_ids = [i for i in range(3) for _ in range(block_size)]
    unique_token_ids = [3] * 7
    all_token_ids = common_token_ids + unique_token_ids

    # First request: no cache hit initially
    req0 = make_request("0", all_token_ids, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)

    assert len(req0.block_hashes) == 3
    assert not computed_blocks.blocks[0]  # No cache hit initially
    assert num_computed_tokens == 0

    # Align-mode Mamba keeps a state only where a chunk ends, so end the first
    # chunk on the common prefix.
    for num_new_tokens in (len(common_token_ids), len(unique_token_ids)):
        blocks = manager.allocate_slots(req0, num_new_tokens, 0, computed_blocks)
        assert blocks is not None
        # Should have blocks for all groups
        assert len(blocks.get_block_ids()) == num_groups
        req0.num_computed_tokens += num_new_tokens
        computed_blocks = None
        manager.new_step_starts()

    # Second request: should hit cached blocks for common prefix
    req1 = make_request("1", common_token_ids + [4] * 5, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)

    # Should hit cached blocks for all groups
    assert num_computed_tokens == 3 * block_size
    assert len(computed_blocks.blocks) == num_groups

    # Allocate and verify blocks for second request
    blocks = manager.allocate_slots(
        req1,
        len(common_token_ids) + 5 - num_computed_tokens,
        num_computed_tokens,
        computed_blocks,
    )
    assert blocks is not None
    assert len(blocks.get_block_ids()) == num_groups

    manager.free(req0)
    manager.free(req1)


def test_prefill_hybrid_model_mamba_align():
    """Test that MambaManager.cache_blocks() handles null blocks.

    Regression test for https://github.com/vllm-project/vllm/issues/34361.
    With prefix caching, allocate_new_blocks() pads req_to_blocks with
    null blocks. cache_full_blocks() correctly skips them, but
    MambaManager.cache_blocks() must also skip null blocks when tracking
    cached_blocks_this_step.
    """
    block_size = 16
    num_blocks = 30

    kv_cache_config = _make_hybrid_kv_cache_config(
        block_size, num_blocks, ["full", "mamba"]
    )
    manager = make_kv_cache_manager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    hash_fn = sha256

    # 3 full blocks (48 tokens) + 7 partial tokens = 55 tokens total
    all_token_ids = [i for i in range(3) for _ in range(block_size)] + [3] * 7

    # First request: allocate_slots should not crash with the assertion error
    # in MambaManager.cache_blocks() when null blocks are present.
    req0 = make_request("0", all_token_ids, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert num_computed_tokens == 0

    blocks = manager.allocate_slots(req0, 55, num_computed_tokens, computed_blocks)
    assert blocks is not None
    assert len(blocks.get_block_ids()) == 2  # full_attn + mamba groups

    manager.free(req0)


@pytest.mark.parametrize("same_step_hits", [True, False])
def test_sliding_window_same_step_hits(same_step_hits: bool):
    """A request whose prompt another request scheduled in the same step
    prefills hits that request's blocks before they are computed. Attention
    windows (the default) take the hit at once; a state one launch writes and
    reads (`same_step_hits=False`, Inkling's short conv) waits a step."""
    block_size = 16
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=30,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["attn"], spec),
            new_kv_cache_group(
                ["conv"],
                sliding_window_layer(spec, 4, same_step_hits=same_step_hits),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )
    prompt = list(range(3 * block_size + 5))
    first = make_request("0", prompt, block_size, sha256)
    copy = make_request("1", prompt, block_size, sha256)

    manager.new_step_starts()
    blocks, num_computed, _ = manager.get_computed_blocks(first)
    assert manager.allocate_slots(first, len(prompt), num_computed, blocks)
    blocks, num_computed, _ = manager.get_computed_blocks(copy)
    assert num_computed == 3 * block_size
    allocated = manager.allocate_slots(
        copy, len(prompt) - num_computed, num_computed, blocks
    )
    assert (allocated is not None) == same_step_hits

    if not same_step_hits:
        manager.new_step_starts()
        blocks, num_computed, _ = manager.get_computed_blocks(copy)
        assert num_computed == 3 * block_size
        assert manager.allocate_slots(
            copy, len(prompt) - num_computed, num_computed, blocks
        )


def test_sliding_window_same_step_duplicate_keeps_warm_hit():
    """Deferral tracks physical block_ids, not hashes: if a request skips cache
    reads and publishes a same-step duplicate with the same hash as an older
    warm block, a hit on the warm block still proceeds while a hit on the
    same-step duplicate waits a step."""
    block_size = 16
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=40,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["attn"], spec),
            new_kv_cache_group(
                ["conv"],
                sliding_window_layer(spec, 4, same_step_hits=False),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )
    prompt = list(range(3 * block_size + 5))

    # Step 1: publish a warm block.
    warm = make_request("warm", prompt, block_size, sha256)
    manager.new_step_starts()
    blocks, num_computed, _ = manager.get_computed_blocks(warm)
    assert manager.allocate_slots(warm, len(prompt), num_computed, blocks)
    warm_conv_block = manager.get_blocks(warm.request_id).blocks[1][2]
    assert warm_conv_block.block_hash is not None

    # Step 2: a request that skips cache reads publishes a duplicate physical
    # block under the same hash.
    manager.new_step_starts()
    skip_read = make_request(
        "skip_read",
        prompt,
        block_size,
        sha256,
        sampling_params=SamplingParams(skip_reading_prefix_cache=True),
    )
    blocks, num_computed, _ = manager.get_computed_blocks(skip_read)
    assert num_computed == 0
    assert manager.allocate_slots(skip_read, len(prompt), num_computed, blocks)
    dup_conv_block = manager.get_blocks(skip_read.request_id).blocks[1][2]
    assert dup_conv_block.block_id != warm_conv_block.block_id
    assert dup_conv_block.block_hash == warm_conv_block.block_hash

    # A reader hitting the original warm block is not deferred.
    reader = make_request("reader", prompt, block_size, sha256)
    blocks, num_computed, _ = manager.get_computed_blocks(reader)
    assert num_computed == 3 * block_size
    assert blocks.blocks[1][-1].block_id == warm_conv_block.block_id
    assert (
        manager.allocate_slots(reader, len(prompt) - num_computed, num_computed, blocks)
        is not None
    )

    # Evicting the warm block exposes the same-step duplicate, which must wait.
    manager.evict_blocks({warm_conv_block.block_id})
    deferred = make_request("deferred", prompt, block_size, sha256)
    blocks, num_computed, _ = manager.get_computed_blocks(deferred)
    assert num_computed == 3 * block_size
    assert blocks.blocks[1][-1].block_id == dup_conv_block.block_id
    assert (
        manager.allocate_slots(
            deferred, len(prompt) - num_computed, num_computed, blocks
        )
        is None
    )

    # Step 3: once the duplicate has been computed, it is safe to hit.
    manager.new_step_starts()
    blocks, num_computed, _ = manager.get_computed_blocks(deferred)
    assert num_computed == 3 * block_size
    assert blocks.blocks[1][-1].block_id == dup_conv_block.block_id
    assert (
        manager.allocate_slots(
            deferred, len(prompt) - num_computed, num_computed, blocks
        )
        is not None
    )


def test_hybrid_cache_mamba_align_shared_prefix_detection():
    """Test shared prefix detection heuristic for mamba align cache mode

    HybridKVCacheCoordinator returns num_uncached_common > 0 when a shared
    uncached prefix is detected. With mamba_align cache, _mamba_block_aligned_split
    enforces scheduling aligned with the common prefix.
    """
    block_size = 16
    manager = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(block_size, 30, ["full", "mamba"]),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )
    hash_fn = sha256

    # Request: 3 blocks
    prefix = [i for i in range(3) for _ in range(block_size)]
    req_0 = make_request("0", prefix, block_size, hash_fn)
    computed_blocks, num_computed, shared_prefix_boundary = manager.get_computed_blocks(
        req_0
    )
    assert num_computed == 0  # nothing cached yet
    assert shared_prefix_boundary == 0
    manager.allocate_slots(req_0, 3 * block_size, 0, computed_blocks)

    # Request: 3 blocks (shared with above) + 7 different tokens
    req_1 = make_request("1", prefix + [100] * 7, block_size, hash_fn)
    computed_blocks, num_computed, shared_prefix_boundary = manager.get_computed_blocks(
        req_1
    )
    assert num_computed == 3 * block_size  # we should observe a 3-block cache hit
    assert shared_prefix_boundary == 0
    manager.allocate_slots(req_1, 7, 3 * block_size, computed_blocks)

    # Request: 3 blocks, but only 2 blocks shared (replace the last token in 3rd block):
    req_2 = make_request("2", prefix[:-1] + [101], block_size, hash_fn)
    computed_blocks, num_computed, shared_prefix_boundary = manager.get_computed_blocks(
        req_2
    )
    assert num_computed == 0  # mamba_align doesn't cache intermediate blocks
    # boundary == junction: 2 shared blocks (num_computed 0 + 2 uncached blocks).
    assert shared_prefix_boundary == 2 * block_size

    # Next, validate the align-mode Marconi split. It takes the shared-prefix
    # junction (absolute) and stops the chunk there (req_2 has num_computed 0).
    # Create minimal mock with just the needed attributes
    mock = SimpleNamespace(
        block_size=block_size,
        cache_config=SimpleNamespace(block_size=block_size),
        max_num_scheduled_tokens=3 * block_size,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        num_hash_lookahead_tokens=0,
        hash_block_size=block_size,
        mamba_partial_cache_hit=False,
        mamba_shared_prefix_checkpoint=False,
        mamba_has_prefill_checkpoint_blocks=False,
    )
    req_2.shared_prefix_boundary = shared_prefix_boundary
    num_new_tokens_adjusted = Scheduler._mamba_block_aligned_split(
        self=mock,
        request=req_2,
        num_new_tokens=3 * block_size,
    )
    assert num_new_tokens_adjusted == 2 * block_size  # adjust to the common prefix

    manager.allocate_slots(req_2, 3 * block_size, 0, computed_blocks)
    # Cleanup
    manager.free(req_0)
    manager.free(req_1)
    manager.free(req_2)


def test_hybrid_model_mamba_align_with_dynamic_draft_tokens():
    """Regression test for https://github.com/vllm-project/vllm/issues/39271.

    With suffix decoding enabled, the number of proposed draft token may
    change dynamically each round, causing the MambaManager to crash during
    allocate_slots() as it originally assumes the `num_blocks` to increase.
    """
    block_size = 16
    num_blocks = 30

    kv_cache_config = _make_hybrid_kv_cache_config(
        block_size, num_blocks, ["full", "mamba"]
    )
    manager = KVCacheManager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        scheduler_block_size=block_size,
    )

    # the default hash function is sha256
    hash_fn = sha256

    all_token_ids = [i for i in range(3) for _ in range(block_size)] + [3] * 7
    req0 = make_request("0", all_token_ids, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req0, len(all_token_ids), num_computed_tokens, computed_blocks
    )
    assert blocks is not None

    # prefill forward finished
    req0.append_output_token_ids([1])
    req0.num_computed_tokens = len(all_token_ids)

    # Round1: propose 16 draft tokens, accept only one
    req0.spec_token_ids = [4] * 16
    blocks = manager.allocate_slots(req0, num_new_tokens=16, num_new_computed_tokens=0)
    assert blocks is not None
    req0.append_output_token_ids([4])
    req0.num_computed_tokens += 1

    # Round2: propose only one token, allocate should not crash
    req0.spec_token_ids = [5] * 1
    blocks = manager.allocate_slots(req0, num_new_tokens=1, num_new_computed_tokens=0)
    assert blocks is not None and all(len(group) == 0 for group in blocks.blocks)

    manager.free(req0)


def test_prefill_plp():
    """Test prefill with APC and some prompt logprobs (plp) requests.

    1. Schedule plp request and validate APC block allocation
    2. Schedule non-plp request and validate blocks
    3. Schedule plp request; no hit should occur; validate blocks
    """
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )
    # the default hash function is sha256
    hash_fn = sha256

    # Complete 3 blocks (48 tokens)
    common_token_ids = [i for i in range(3) for _ in range(16)]

    # Request #0 is a prompt logprobs request
    # Fully cache miss
    # Incomplete 1 block (7 tokens)
    unique_token_ids = [3] * 7
    all_token_ids = common_token_ids + unique_token_ids
    req0 = make_request("0", all_token_ids, block_size, hash_fn, prompt_logprobs=5)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert len(req0.block_hashes) == 3
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req0, 55, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and blocks.get_block_ids() == ([1, 2, 3, 4],)
    req0_block_hashes = [b.block_hash for b in blocks.blocks[0]]

    # Check full block metadata
    parent_block_hash = None
    for block_id in (1, 2, 3):
        block_tokens = tuple(all_token_ids[(block_id - 1) * 16 : block_id * 16])
        block_hash = hash_block_tokens(hash_fn, parent_block_hash, block_tokens)
        blk_hash = manager.block_pool.blocks[block_id].block_hash
        assert blk_hash is not None
        assert get_block_hash(blk_hash) == block_hash
        assert get_group_id(blk_hash) == 0
        assert manager.block_pool.blocks[block_id].ref_cnt == 1
        parent_block_hash = block_hash

    # Check partial block metadata
    for block_id in (4,):
        assert manager.block_pool.blocks[block_id].block_hash is None
        assert manager.block_pool.blocks[block_id].ref_cnt == 1

    # Request #1 is a non-prompt-logprobs request:
    # Cache hit in the common prefix when the original block is still in use.
    # Incomplete 1 block (5 tokens)
    unique_token_ids = [3] * 5
    req1 = make_request("1", common_token_ids + unique_token_ids, block_size, hash_fn)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert len(req1.block_hashes) == 3
    assert computed_blocks.get_block_ids() == ([1, 2, 3],)
    assert num_computed_tokens == 3 * 16
    num_new_tokens = 53 - 3 * 16
    blocks = manager.allocate_slots(
        req1, num_new_tokens, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and blocks.get_block_ids() == ([5],)
    for block in computed_blocks.blocks[0]:
        assert block.ref_cnt == 2

    # At this point, we should have 5 free blocks left.
    assert manager.block_pool.free_block_queue.num_free_blocks == 5

    manager.free(req0)
    manager.free(req1)

    # All blocks should be available.
    assert manager.block_pool.free_block_queue.num_free_blocks == 10
    # The order should be
    # [partial without hashes from req1 and req0 (5, 4) - prepended for immediate reuse]
    # [unallocated (6, 7, 8, 9, 10)]
    # [common (3, 2, 1)]
    assert [
        b.block_id for b in manager.block_pool.free_block_queue.get_all_free_blocks()
    ] == [5, 4, 6, 7, 8, 9, 10, 3, 2, 1]

    # Request #2 is a prompt-logprobs request:
    # NO cache hit in the common prefix; duplicates request #0 cached blocks
    unique_token_ids = [3] * 6
    req2 = make_request(
        "2", common_token_ids + unique_token_ids, block_size, hash_fn, prompt_logprobs=5
    )
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req2)
    assert len(req2.block_hashes) == 3
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req2, 55, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None
    block_ids = blocks.get_block_ids()
    # Duplicate cached blocks have different ids but same hashes vs request #0
    assert [b.block_hash for b in blocks.blocks[0]] == req0_block_hashes
    assert block_ids != ([1, 2, 3, 4],)

    # Request #2 block hashes are valid since request #0 hashes are.
    # Check block reference counts.
    for block_id in block_ids[0]:
        assert manager.block_pool.blocks[block_id].ref_cnt == 1

    manager.free(req2)


def test_decode():
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    # Complete 3 blocks (48 tokens)
    common_token_ids = [i for i in range(3) for _ in range(16)]

    # Fully cache miss
    # Incomplete 1 block (7 tokens)
    unique_token_ids = [3] * 7
    req0 = make_request("0", common_token_ids + unique_token_ids, block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req0, 55, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and blocks.get_block_ids() == ([1, 2, 3, 4],)

    # Append slots without allocating a new block.
    req0.num_computed_tokens = 55
    for _ in range(4):
        req0.append_output_token_ids(8)
    new_blocks = manager.allocate_slots(
        req0, 4, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert new_blocks is not None and len(new_blocks.blocks[0]) == 0
    assert (
        manager.coordinator.single_type_managers[0]
        .req_to_blocks[req0.request_id][-1]
        .block_hash
        is None
    )

    # Append slots with allocating a new block.
    req0.num_computed_tokens = 59
    # 9 tokens to fill the previous block, and 10 tokens to fill
    # the preallocated block.
    for _ in range(9 + 10):
        req0.append_output_token_ids(7)
    new_blocks = manager.allocate_slots(
        req0, 19, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert new_blocks is not None and len(new_blocks.blocks[0]) == 1
    assert (
        manager.coordinator.single_type_managers[0]
        .req_to_blocks[req0.request_id][-2]
        .block_hash
        is not None
    )
    assert (
        manager.coordinator.single_type_managers[0]
        .req_to_blocks[req0.request_id][-1]
        .block_hash
        is None
    )


def test_evict():
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    last_token_id = 5 * 16 + 7
    req0 = make_request("0", list(range(last_token_id)), block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req0, 5 * 16 + 7, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    # 5 full + 1 partial
    assert blocks is not None and len(blocks.blocks[0]) == 6

    # 3 blocks.
    req1 = make_request(
        "1", list(range(last_token_id, last_token_id + 3 * 16)), block_size, sha256
    )
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req1, 3 * 16, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and len(blocks.blocks[0]) == 3  # 3 full blocks
    last_token_id += 3 * 16

    # 10 - (6 + 3) == 1
    assert manager.block_pool.free_block_queue.num_free_blocks == 1

    manager.free(req0)
    # partial blocks (without hash) at head, other at tail (LRU policy):
    assert [
        b.block_id for b in manager.block_pool.free_block_queue.get_all_free_blocks()
    ] == [6, 10, 5, 4, 3, 2, 1]
    manager.free(req1)
    assert manager.block_pool.free_block_queue.num_free_blocks == 10
    assert [
        b.block_id for b in manager.block_pool.free_block_queue.get_all_free_blocks()
    ] == [6, 10, 5, 4, 3, 2, 1, 9, 8, 7]

    # Touch the first 2 blocks.
    req2 = make_request("2", list(range(2 * 16 + 3)), block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req2)
    assert computed_blocks.get_block_ids() == ([1, 2],)
    assert num_computed_tokens == 2 * 16
    blocks = manager.allocate_slots(
        req2, 3, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and blocks.get_block_ids() == ([6],)
    assert manager.block_pool.free_block_queue.num_free_blocks == 7


def test_hybrid_eviction_keeps_a_prefix_every_group_can_hit():
    """Evicting half the cached blocks should preserve half the prefix."""
    manager = make_kv_cache_manager(
        make_kv_cache_config_hybrid_model(16, 28, sliding_window_blocks=2),
        max_model_len=8192,
        hash_block_size=16,
    )
    prompt = list(range(129))
    req = make_request("0", prompt, 16, sha256)
    assert manager.allocate_slots(req, len(prompt)) is not None
    manager.free(req)

    # Five blocks per group consume one partial block and four cached blocks.
    pressure = make_request("1", [999] * 80, 16, sha256)
    assert manager.allocate_slots(pressure, pressure.num_tokens) is not None
    replay = make_request("2", prompt, 16, sha256)
    assert manager.get_computed_blocks(replay)[1] == 64


def test_hybrid_eviction_preserves_swa_positions_after_chunked_prefill():
    """A skipped SWA prefix must not shift its blocks relative to FA."""
    config = make_kv_cache_config(block_size=32, num_blocks=16)
    swa = _swa_layer(
        block_size=16,
        sliding_window=32,
        num_kv_heads=2,
        head_size=1,
        dtype=torch.float32,
    )
    config.kv_cache_groups.append(new_kv_cache_group(["swa"], swa))
    manager = make_kv_cache_manager(config, max_model_len=8192, hash_block_size=16)
    prompt = list(range(129))
    req = make_request("0", prompt, 16, sha256)
    assert manager.allocate_slots(req, 64) is not None
    req.num_computed_tokens = 64
    # The second chunk releases the first two SWA blocks.
    assert manager.allocate_slots(req, len(prompt) - 64) is not None
    manager.free(req)

    # Eight allocations consume one unused block, both partial blocks, the
    # two skipped SWA blocks and the last 32 tokens (one FA and two SWA).
    pressure = make_request("1", [999] * 80, 16, sha256)
    assert manager.allocate_slots(pressure, pressure.num_tokens) is not None
    replay = make_request("2", prompt, 16, sha256)
    assert manager.get_computed_blocks(replay)[1] == 96


def test_hash_block_correct_reuse():
    """This tests when a previously cached block is reused as a new block,
    its hash metadata should be correctly reset.
    """
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(16, 2),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    # Allocate 1 block and cache it.
    num_tokens = block_size * 1
    req = make_request("0", list(range(num_tokens)), block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req, num_tokens, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and len(blocks.blocks[0]) == 1

    # Deallocate the block.
    manager.free(req)

    # Allocate a new block that's not full, make sure hash info on the
    # block is cleared.
    req = make_request("1", list(range(num_tokens - 1)), block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req, num_tokens - 1, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and len(blocks.blocks[0]) == 1

    assert manager.block_pool.blocks[blocks.blocks[0][0].block_id].block_hash is None


def test_computed_blocks_not_evicted():
    """Test that the computed blocks are not evicted when getting new blocks
    for a request if there are any other free blocks.
    """
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 3),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    # Allocate a block and cache it.
    num_tokens = block_size * 1
    req0 = make_request("0", list(range(num_tokens)), block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req0, num_tokens, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and len(blocks.blocks[0]) == 1
    assert blocks.blocks[0][0].block_id == 1

    # Allocate another block.
    req1 = make_request(
        "1", list(range(num_tokens, num_tokens * 2)), block_size, sha256
    )
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req1, num_tokens, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and len(blocks.blocks[0]) == 1
    assert blocks.blocks[0][0].block_id == 2

    # Free the blocks.
    manager.free(req0)
    manager.free(req1)

    # Now if we have a cache hit on the first block, we should evict the second
    # cached block rather than the first one.
    req2 = make_request("2", list(range(num_tokens * 2)), block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req2)
    assert len(computed_blocks.blocks[0]) == 1
    assert computed_blocks.blocks[0][0].block_id == 1
    assert num_computed_tokens == block_size

    blocks = manager.allocate_slots(
        req2,
        num_tokens * 2 - num_tokens,
        len(computed_blocks.blocks[0]) * 16,
        computed_blocks,
    )
    assert blocks is not None and len(blocks.blocks[0]) == 1
    assert blocks.blocks[0][0].block_id == 2


@pytest.mark.parametrize(
    "start,prompt_logprobs,for_connector,expected_hit",
    [(0, None, False, 0), (5, None, False, 4), (5, 0, False, 4), (5, None, True, 4)],
)
def test_fixed_token_scores_reuse_only_unscored_prefix(
    start, prompt_logprobs, for_connector, expected_hit
):
    block_size = 4
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 8),
        max_model_len=32,
        enable_caching=True,
        hash_block_size=block_size,
    )
    tokens = list(range(16))
    warm = make_request("warm", tokens, block_size, sha256)
    assert manager.allocate_slots(warm, len(tokens)) is not None
    manager.free(warm)
    scoring = make_request(
        "scoring",
        tokens,
        block_size,
        sha256,
        sampling_params=SamplingParams(
            prompt_logprob_token_ids=[[1]] * (len(tokens) - 1 - start),
            prompt_logprob_start=start,
            prompt_logprobs=prompt_logprobs,
            skip_reading_prefix_cache=False,
        ),
    )
    lookup = (
        manager.get_computed_blocks_for_connector
        if for_connector
        else manager.get_computed_blocks
    )
    assert lookup(scoring)[1] == expected_hit
    if expected_hit:
        assert lookup(scoring, max_cache_hit_length=len(tokens))[1] == expected_hit
        assert lookup(scoring, max_cache_hit_length=block_size - 1)[1] == 0


@pytest.mark.parametrize(
    "kwargs,expected_limit",
    [
        ({}, None),
        ({"skip_reading_prefix_cache": True}, 0),
        # Prompt scoring skips cache reads by default.
        ({"prompt_logprobs": 1, "prompt_logprob_start": 5}, 0),
        ({"prompt_logprobs": 1, "skip_reading_prefix_cache": False}, 0),
        (
            {
                "prompt_logprobs": 1,
                "prompt_logprob_start": 5,
                "skip_reading_prefix_cache": False,
            },
            5,
        ),
    ],
)
def test_prefix_cache_hit_limit(kwargs, expected_limit):
    request = make_request(
        "req", list(range(16)), 4, sha256, sampling_params=SamplingParams(**kwargs)
    )
    assert request.prefix_cache_hit_limit == expected_limit
    assert request.skip_reading_external_kv == (expected_limit is not None)


def test_attention_free_request_has_no_blocks_to_release():
    manager = make_kv_cache_manager(
        KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[]),
        max_model_len=128,
        enable_caching=False,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    req = make_request("0", list(range(32)), 16, sha256)
    assert manager.allocate_slots(req, req.num_tokens) is not None
    assert manager.pop_blocks_for_free(req) == []


def test_basic_prefix_caching_disabled():
    """This tests that the prefix caching is disabled."""
    block_size = 4
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 5),
        max_model_len=8192,
        enable_caching=False,
        hash_block_size=block_size,
    )

    req1 = make_request(
        "1", list(range(10)), block_size, sha256
    )  # 2 blocks and some more

    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req1, 10, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and len(blocks.blocks[0]) == 3

    # Free the blocks.
    manager.free(req1)

    # No caching.
    req2 = make_request("2", list(range(16)), block_size, sha256)  # shared prefix
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req2)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req2, 16, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and len(blocks.blocks[0]) == 4

    # New requests should not have any blocks.
    req3 = make_request("3", list(range(4)), block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req3)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req3, 4, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert not blocks


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_cache_blocks(hash_fn):
    """This is a unit test that tests the correctness of the _cache_full_blocks
    function of KVCacheManager.
    """
    block_size = 4
    block_pool = BlockPool(
        num_gpu_blocks=5,
        enable_caching=True,
        hash_block_size=block_size,
    )
    # Req:
    #  Block 0: [0, 1, 2, 3]
    #  Block 1: [4, 5, 6, 7]
    #  Block 2: [8, 9, 10, 11]
    #  Block 3: [12, 13]
    req = make_request("0", list(range(14)), block_size, hash_fn)

    # Test that blocks are cached correctly for 2 full blocks from the start.
    blocks = [KVCacheBlock(block_id=i) for i in range(2)]

    block_pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=0,
    )

    assert len(block_pool.cached_block_hash_to_block) == 2
    assert all([block.block_hash is not None for block in blocks])

    # Test that blocks that don't start from the beginning are cached
    # correctly.
    blocks += [KVCacheBlock(block_id=2)]
    block_pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=2,
        num_full_blocks=3,
        block_size=block_size,
        kv_cache_group_id=0,
    )
    assert len(block_pool.cached_block_hash_to_block) == 3
    assert blocks[0].block_hash is not None


def test_cache_blocks_multi_group():
    """This tests that blocks are cached correctly for different kv cache groups."""
    block_size = 4
    block_pool = BlockPool(
        num_gpu_blocks=10, enable_caching=True, hash_block_size=block_size
    )

    # Req:
    #  Block 0/4: [0, 1, 2, 3]
    #  Block 1/5: [4, 5, 6, 7]
    #  Block 2/6: [8, 9, 10, 11]
    #  Block 3/7: [12, 13]
    req = make_request("0", list(range(14)), block_size, sha256)

    # Cache the blocks for group 0.
    blocks = [KVCacheBlock(block_id=i) for i in range(2)]
    block_pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=0,
    )
    assert len(block_pool.cached_block_hash_to_block) == 2
    assert len(req.block_hashes) == 3
    assert all([block.block_hash is not None for block in blocks])

    # Cache the blocks for group 1.
    blocks = [KVCacheBlock(block_id=i) for i in range(3)]
    block_pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=3,
        block_size=block_size,
        kv_cache_group_id=1,
    )
    assert len(block_pool.cached_block_hash_to_block) == 5
    assert len(req.block_hashes) == 3
    assert all([block.block_hash is not None for block in blocks])

    # Block hash 0: hit for group 0 and 1
    # Block hash 1: hit for group 0 and 1
    # Block hash 2: hit for group 1

    assert (
        block_pool.get_cached_block(req.block_hashes[0], kv_cache_group_ids=[0])
        is not None
    )
    assert (
        block_pool.get_cached_block(req.block_hashes[1], kv_cache_group_ids=[0])
        is not None
    )
    assert (
        block_pool.get_cached_block(req.block_hashes[2], kv_cache_group_ids=[0]) is None
    )
    assert (
        block_pool.get_cached_block(req.block_hashes[0], kv_cache_group_ids=[1])
        is not None
    )
    assert (
        block_pool.get_cached_block(req.block_hashes[1], kv_cache_group_ids=[1])
        is not None
    )
    assert (
        block_pool.get_cached_block(req.block_hashes[2], kv_cache_group_ids=[1])
        is not None
    )
    assert (
        block_pool.get_cached_block(req.block_hashes[0], kv_cache_group_ids=[0, 1])
        is not None
    )
    assert (
        block_pool.get_cached_block(req.block_hashes[1], kv_cache_group_ids=[0, 1])
        is not None
    )
    assert (
        block_pool.get_cached_block(req.block_hashes[2], kv_cache_group_ids=[0, 1])
        is None
    )


def test_mm_prefix_caching():
    """This tests that the multi-modal prefix caching is correct."""
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    # Common prompt tokens (T is text tokens and P is image placeholder tokens)
    # [T,...,T, P0,...,P0], [P0,...,P0,T,...,T,P1,...,P1], [P1,...,P1]
    common_token_ids = list(range(10)) + [-1] * 6
    common_token_ids += [-1] * 4 + list(range(10, 20)) + [-1] * 2
    common_token_ids += [-1] * 16

    common_mm_positions = [
        PlaceholderRange(offset=11, length=10),
        PlaceholderRange(offset=30, length=18),
    ]
    common_mm_hashes = ["aaa", "bbb"]

    # A unique image plus some text tokens.
    unique_token_ids = [-1] * 7 + [100] * 4
    all_token_ids = common_token_ids + unique_token_ids
    mm_positions = common_mm_positions + [PlaceholderRange(offset=48, length=7)]
    mm_hashes = common_mm_hashes + ["ccc"]
    req0 = make_request(
        "0",
        all_token_ids,
        block_size,
        sha256,
        mm_positions=mm_positions,
        mm_hashes=mm_hashes,
    )
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)

    # Completed block should have hashes
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    block_hashes = req0.block_hashes
    assert len(block_hashes) == 3
    assert block_hashes[0] == sha256(
        (
            kv_cache_utils.NONE_HASH,
            tuple(all_token_ids[:block_size]),
            (("mm", "aaa", 11),),
        )
    )
    assert block_hashes[1] == sha256(
        (
            block_hashes[0],
            tuple(all_token_ids[block_size : block_size * 2]),
            (("mm", "aaa", -5), ("mm", "bbb", 14)),
        )
    )
    assert block_hashes[2] == sha256(
        (
            block_hashes[1],
            tuple(all_token_ids[block_size * 2 : block_size * 3]),
            (("mm", "bbb", -2),),
        )
    )

    blocks = manager.allocate_slots(
        req0, 59, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None
    assert blocks.get_block_ids() == ([1, 2, 3, 4],)
    req0.num_computed_tokens = 59

    # Append slots without allocating a new block.
    for _ in range(5):
        req0.append_output_token_ids(8)
    new_blocks = manager.allocate_slots(
        req0, 5, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert new_blocks is not None and len(new_blocks.blocks[0]) == 0
    assert len(block_hashes) == 4
    assert block_hashes[3] == sha256(
        (
            block_hashes[2],
            tuple(all_token_ids[3 * block_size :] + [8] * 5),
            (("mm", "ccc", 0),),
        )
    )

    # Cache hit.
    unique_token_ids = [-1] * 7 + [200] * 5
    all_token_ids = common_token_ids + unique_token_ids
    mm_positions = common_mm_positions + [PlaceholderRange(offset=48, length=7)]
    mm_hashes = common_mm_hashes + ["ccc"]
    req1 = make_request(
        "1",
        all_token_ids,
        block_size,
        sha256,
        mm_positions=mm_positions,
        mm_hashes=mm_hashes,
    )
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert len(computed_blocks.blocks[0]) == 3
    assert num_computed_tokens == 3 * 16


def test_cache_key_salting():
    """This tests that cache salts are applied during hashing and the cache
    is separated cache as expected.
    """
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    # 3 complete blocks and an incomplete block with 11 tokens.
    common_token_ids = [i for i in range(3) for _ in range(block_size)]
    token_ids = common_token_ids + [3] * 11
    req0 = make_request("0", token_ids, block_size, sha256, cache_salt="salt1")
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)

    # Completed block should have hashes
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    block_hashes = req0.block_hashes
    assert len(block_hashes) == 3
    assert block_hashes[0] == sha256(
        (
            kv_cache_utils.NONE_HASH,
            tuple(token_ids[:block_size]),
            (("cache_salt", "salt1"),),
        )
    )
    assert block_hashes[1] == sha256(
        (block_hashes[0], tuple(token_ids[block_size : block_size * 2]), None)
    )
    assert block_hashes[2] == sha256(
        (block_hashes[1], tuple(token_ids[block_size * 2 : block_size * 3]), None)
    )

    blocks = manager.allocate_slots(
        req0, 59, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None
    assert blocks.get_block_ids() == ([1, 2, 3, 4],)
    req0.num_computed_tokens = 59

    # Append slots without allocating a new block.
    for _ in range(5):
        req0.append_output_token_ids(8)
    new_blocks = manager.allocate_slots(
        req0, 5, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert new_blocks is not None and len(new_blocks.blocks[0]) == 0
    assert len(block_hashes) == 4
    assert block_hashes[3] == sha256(
        (block_hashes[2], tuple(token_ids[3 * block_size :] + [8] * 5), None)
    )

    # Test cache hit with a new request that has the same salt.
    token_ids = common_token_ids + [4] * 11
    req1 = make_request("1", token_ids, block_size, sha256, cache_salt="salt1")
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    # Should match only a prefix of 3 blocks.
    assert len(computed_blocks.blocks[0]) == 3
    assert num_computed_tokens == 3 * block_size

    # Test cache miss with same content but different salt.
    token_ids = common_token_ids + [4] * 11
    req2 = make_request("2", token_ids, block_size, sha256, cache_salt="salt2")
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req2)
    assert len(computed_blocks.blocks[0]) == 0
    assert num_computed_tokens == 0
    block_hashes = req2.block_hashes
    assert len(block_hashes) == 3
    assert block_hashes[0] == sha256(
        (
            kv_cache_utils.NONE_HASH,
            tuple(token_ids[:block_size]),
            (("cache_salt", "salt2"),),
        )
    )
    assert block_hashes[1] == sha256(
        (block_hashes[0], tuple(token_ids[block_size : block_size * 2]), None)
    )
    assert block_hashes[2] == sha256(
        (block_hashes[1], tuple(token_ids[block_size * 2 : block_size * 3]), None)
    )


def test_prefill_not_enough_free_blocks_with_computed_blocks():
    """This is a unit test that tests the correctness of the allocate_slots
    when there is not enough free blocks. Specifically, when a request
    has computed blocks but cannot be allocated due to not enough free blocks,
    the computed blocks should not be touched.
    """
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )
    # Complete 3 blocks (48 tokens)
    # | Common-0 | Common-1 | Common-2 | ... |
    common_token_ids = [i for i in range(3) for _ in range(16)]
    req0 = make_request("0", common_token_ids, block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    manager.allocate_slots(
        req0, 48, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    block_part0 = manager.coordinator.single_type_managers[0].req_to_blocks[
        req0.request_id
    ]

    # | Common-0 | Common-1 | Common-2 | Req1-3 | Req1-4 | Req1-5 | ... |
    req1 = make_request("1", common_token_ids * 2, block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert computed_blocks.blocks[0] == block_part0
    assert num_computed_tokens == 3 * 16
    manager.allocate_slots(
        req1, 48, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    block_part1 = manager.coordinator.single_type_managers[0].req_to_blocks[
        req1.request_id
    ]
    # | Common-0 | Common-1 | Common-2 | Req1-3 (F) | Req1-4 (F) |
    # | Req1-5(F)| ... |
    manager.free(req1)
    assert {block.ref_cnt for block in block_part1[:3]} == {1}
    assert {block.ref_cnt for block in block_part1[3:]} == {0}

    # | Common-0 | Common-1 | Common-2 | Req1-3 (F) | Req1-4 (F) |
    # | Req1-5(F)| Req2-0   | Req2-1   | ... |
    req2 = make_request("2", [7] * block_size * 2, block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req2)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    manager.allocate_slots(
        req2,
        block_size * 2,
        len(computed_blocks.blocks[0]) * block_size,
        computed_blocks,
    )

    # Req3 is Req2 + 3 new blocks, so the first 6 blocks are computed,
    # but it cannot be allocated due to insufficient free blocks (2).
    # In this case, the ref_cnt of the computed blocks should not be changed.
    assert manager.block_pool.free_block_queue.num_free_blocks == 5
    req3 = make_request("3", common_token_ids * 3, block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req3)
    assert computed_blocks.blocks[0] == block_part1
    assert num_computed_tokens == 6 * 16
    # Req3 cannot be allocated.
    assert (
        manager.allocate_slots(
            req3, 48, len(computed_blocks.blocks[0]) * 16, computed_blocks
        )
        is None
    )
    # Block 0-2 are used by Req 1.
    assert {block.ref_cnt for block in block_part1[:3]} == {1}
    # Block 3-5 are free.
    assert {block.ref_cnt for block in block_part1[3:]} == {0}


def test_reset_prefix_cache():
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    full_block_token_ids = [i for i in range(3) for _ in range(16)]
    unique_token_ids = [3] * 7
    all_token_ids = full_block_token_ids + unique_token_ids
    req0 = make_request("0", all_token_ids, block_size, sha256)
    blocks = manager.allocate_slots(req0, 55)
    assert blocks is not None and blocks.get_block_ids() == ([1, 2, 3, 4],)

    unique_token_ids = [4] * 7
    all_token_ids = full_block_token_ids + unique_token_ids
    req1 = make_request("1", all_token_ids, block_size, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(req1)
    assert len(req1.block_hashes) == 3
    assert len(computed_blocks.blocks[0]) == 3
    blocks = manager.allocate_slots(
        req1, 7, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None and blocks.get_block_ids() == ([5],)

    # Failed to reset prefix cache because some blocks are not freed yet.
    assert not manager.reset_prefix_cache()
    assert manager.block_pool.cached_block_hash_to_block

    # Free the blocks.
    manager.free(req0)
    manager.free(req1)

    cache = manager.block_pool.cached_block_hash_to_block
    assert manager.reset_prefix_cache()
    # Cleared in place, so the map stays out of the cyclic GC.
    assert manager.block_pool.cached_block_hash_to_block is cache
    assert not cache and not gc.is_tracked(cache._cache)
    assert all([blk.block_hash is None for blk in manager.block_pool.blocks])


def test_prefix_cache_stats_disabled():
    """Test that prefix_cache_stats is None when collect_stats is False."""
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 11),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        collect_stats=False,  # Disable logging stats
    )
    assert manager.prefix_cache_stats is None

    # Call all functions that check whether collect_stats is disabled.
    req = make_request("0", list(range(16)), block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req)
    assert not computed_blocks.blocks[0]
    assert num_computed_tokens == 0
    manager.allocate_slots(
        req, 16, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    manager.reset_prefix_cache()

    # Ensure prefix_cache_stats remains None
    assert manager.prefix_cache_stats is None


def test_maybe_evict_cached_block():
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    block_hash0 = make_block_hash_with_group_id(BlockHash(b"10"), 1000)
    block_hash1 = make_block_hash_with_group_id(BlockHash(b"20"), 2000)
    block_hash2 = make_block_hash_with_group_id(BlockHash(b"30"), 3000)
    block_hashes = [
        block_hash0,
        block_hash1,
        block_hash2,
        # block3 had the exact same block_hash as the first block
        block_hash0,
    ]
    assert len(pool.blocks) == len(block_hashes)
    # Manually add all blocks to cached_blocks
    for block, block_hash in zip(pool.blocks, block_hashes):
        block.set_block_hash(block_hash)
        pool.cached_block_hash_to_block.insert(block_hash, block)

    block0, block1, block2, block3 = pool.blocks
    cache = pool.cached_block_hash_to_block
    # Only bytes and block ids, and explicitly untracked: never traversed by GC.
    assert not gc.is_tracked(cache._cache)
    assert cache._cache == {block_hash0: 0, block_hash1: 1, block_hash2: 2}
    assert cache._dup_ids == {block_hash0: {0: None, 3: None}}
    # Evict block1
    pool._maybe_evict_cached_block(block1)
    assert cache._cache == {block_hash0: 0, block_hash2: 2}
    assert cache._dup_ids == {block_hash0: {0: None, 3: None}}
    # Evict block0: block_hash0 entry should NOT be removed, as block3
    # also use the same hash
    pool._maybe_evict_cached_block(block0)
    assert cache._cache == {block_hash0: 3, block_hash2: 2}
    assert cache.get_one_block(block_hash0) is block3
    assert cache._dup_ids == {}
    # Evict block2
    pool._maybe_evict_cached_block(block2)
    assert cache._cache == {block_hash0: 3}
    # Evict block3
    pool._maybe_evict_cached_block(block3)
    assert cache._cache == {}


@pytest.mark.parametrize("blocks_to_cache", [2, 3, 10])
def test_kv_cache_events(blocks_to_cache: int):
    block_size = 16
    num_blocks = blocks_to_cache + 1

    # Allocate Blocks
    # Should see a single block stored event with a blocks_to_cache number of
    # block hashes
    # take_events should reset the kv_event_queue
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, num_blocks),
        max_model_len=8192,
        enable_caching=True,
        enable_kv_cache_events=True,
        hash_block_size=block_size,
    )

    num_tokens = block_size * blocks_to_cache
    req0 = make_request("0", list(range(num_tokens)), block_size, sha256)
    _ = manager.allocate_slots(req0, num_tokens)
    events = manager.take_events()

    block = events[-1]
    assert isinstance(block, BlockStored)
    assert (
        len(block.block_hashes)
        == blocks_to_cache
        == len(manager.block_pool.cached_block_hash_to_block)
    )
    assert len(block.token_ids) == block.block_size * len(block.block_hashes)
    assert block.kv_cache_spec_kind == KVCacheSpecKind.FULL_ATTENTION.value
    assert len(manager.block_pool.kv_event_queue) == 0

    stored_block_hash = block.block_hashes

    # Remove blocks and send another request
    # Should see block_to_cache number of removed block events and a new block
    # stored event
    manager.free(req0)
    req1 = make_request("1", list(range(num_tokens)), block_size, sha256)
    _ = manager.allocate_slots(req1, num_tokens)
    events = manager.take_events()

    for blocks in events[:-1]:
        assert isinstance(blocks, BlockRemoved)
        assert blocks.block_hashes[0] in stored_block_hash
    assert len(events) == blocks_to_cache + 1
    assert isinstance(events[-2], BlockRemoved)
    assert isinstance(events[-1], BlockStored)
    assert (
        len(events[-1].block_hashes)
        == blocks_to_cache
        == len(manager.block_pool.cached_block_hash_to_block)
    )

    # All Blocks Cleared
    # Should see a single all blocks cleared event
    manager.free(req1)
    manager.reset_prefix_cache()
    events = manager.take_events()

    assert isinstance(events[-1], AllBlocksCleared)
    assert len(manager.block_pool.cached_block_hash_to_block) == 0


def test_null_parent_block_hash():
    block_size = 1
    num_cached_blocks = 2
    num_full_blocks = 4
    kv_cache_group_id = 0

    pool = BlockPool(
        num_gpu_blocks=8,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )

    req = make_request(
        "req_null_parent",
        prompt_token_ids=[10, 11, 12, 13],
        block_size=block_size,
        hash_fn=sha256,
    )
    assert len(req.block_hashes) == num_full_blocks

    # Physical parent is `null_block` (no hash), while the logical parent hash
    # still exists in `request.block_hashes[num_cached_blocks - 1]`.
    assert pool.null_block.block_hash is None
    new_blocks = pool.get_new_blocks(num_full_blocks - 1)
    blocks: list[Any] = [
        new_blocks[: num_cached_blocks - 1],
        pool.null_block,  # physical parent
        *new_blocks[num_cached_blocks - 1 :],
    ]

    pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=num_cached_blocks,
        num_full_blocks=num_full_blocks,
        block_size=block_size,
        kv_cache_group_id=kv_cache_group_id,
    )

    events = pool.take_events()
    assert len(events) == 1
    event = events[0]
    assert isinstance(event, BlockStored)

    expected_parent = kv_cache_utils.maybe_convert_block_hash(
        req.block_hashes[num_cached_blocks - 1]
    )
    assert event.parent_block_hash == expected_parent
    assert event.parent_block_hash is not None

    expected_new_hashes = [
        kv_cache_utils.maybe_convert_block_hash(h)
        for h in req.block_hashes[num_cached_blocks:num_full_blocks]
    ]
    assert event.block_hashes == expected_new_hashes
    assert event.group_idx == kv_cache_group_id
    assert event.kv_cache_spec_kind is None
    assert event.kv_cache_spec_sliding_window is None

    # Ensure we didn't accidentally assign a hash to the null block.
    assert pool.null_block.block_hash is None
    # Sanity check: newly cached physical blocks should have hashes assigned.
    assert blocks[num_cached_blocks].block_hash is not None
    assert blocks[num_full_blocks - 1].block_hash is not None


@pytest.mark.parametrize("blocks_to_cache", [2, 3, 10])
def test_kv_cache_events_with_lora(blocks_to_cache: int):
    """Test BlockStored events contain correct lora_id when using LoRA requests."""
    block_size = 16
    num_blocks = blocks_to_cache + 1

    # Create KVCacheManager with events enabled
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, num_blocks),
        max_model_len=8192,
        enable_caching=True,
        enable_kv_cache_events=True,
        hash_block_size=block_size,
    )

    # Test with LoRA request
    lora_request = LoRARequest(
        lora_name="test_lora", lora_int_id=42, lora_path="/test/path"
    )

    num_tokens = block_size * blocks_to_cache
    req_with_lora = make_request(
        "lora_req",
        list(range(num_tokens)),
        block_size,
        sha256,
        lora_request=lora_request,
    )

    # Allocate slots and get events
    _ = manager.allocate_slots(req_with_lora, num_tokens)
    events = manager.take_events()

    # Verify BlockStored event contains correct lora_id
    block_stored_event = events[-1]
    assert isinstance(block_stored_event, BlockStored)
    assert block_stored_event.lora_id == 42  # Should match lora_request.adapter_id
    assert len(block_stored_event.block_hashes) == blocks_to_cache
    assert block_stored_event.block_size == block_size

    # Clean up
    manager.free(req_with_lora)

    # Test without LoRA request (should have lora_id=None)
    req_without_lora = make_request(
        "no_lora_req", list(range(num_tokens)), block_size, sha256
    )

    _ = manager.allocate_slots(req_without_lora, num_tokens)
    events = manager.take_events()

    block_stored_event = events[-1]
    assert isinstance(block_stored_event, BlockStored)
    assert block_stored_event.lora_id is None  # Should be None when no LoRA request
    assert len(block_stored_event.block_hashes) == blocks_to_cache
    assert block_stored_event.block_size == block_size


@pytest.mark.parametrize("group_id", [0, 1, 2])
def test_block_stored_event_group_idx(group_id: int):
    """Test BlockStored events emitted by cache_full_blocks carry the correct
    group_idx."""
    block_size = 4
    num_tokens = block_size * 2

    manager = make_kv_cache_manager(
        make_kv_cache_config_three_types(block_size, num_blocks=5),
        max_model_len=8192,
        enable_caching=True,
        enable_kv_cache_events=True,
        hash_block_size=block_size,
    )
    pool = manager.block_pool

    req = make_request(
        "req_grp_idx",
        prompt_token_ids=list(range(num_tokens)),
        block_size=block_size,
        hash_fn=sha256,
    )

    blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=group_id,
    )

    events = manager.take_events()
    assert len(events) == 1
    assert isinstance(events[0], BlockStored)
    assert events[0].group_idx == group_id
    assert (
        events[0].kv_cache_spec_kind
        == [
            KVCacheSpecKind.FULL_ATTENTION.value,
            KVCacheSpecKind.SLIDING_WINDOW.value,
            KVCacheSpecKind.MAMBA.value,
        ][group_id]
    )
    assert (
        events[0].kv_cache_spec_sliding_window
        == [
            None,
            2 * block_size,
            None,
        ][group_id]
    )


def test_block_stored_event_session_id():
    block_size = 4
    session_id = "agent-session-1"
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, num_blocks=5),
        max_model_len=8192,
        enable_caching=True,
        enable_kv_cache_events=True,
        hash_block_size=block_size,
    )
    req = make_request(
        "req_session_id",
        prompt_token_ids=list(range(block_size * 2)),
        block_size=block_size,
        hash_fn=sha256,
        session_id=session_id,
    )

    manager.allocate_slots(req, req.num_tokens)
    events = manager.take_events()

    assert len(events) == 1
    assert isinstance(events[0], BlockStored)
    assert events[0].session_id == session_id


def test_session_id_does_not_affect_prefix_cache_identity():
    block_size = 4
    prompt_token_ids = list(range(block_size * 2 + 1))
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, num_blocks=8),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )
    first_req = make_request(
        "req_session_a",
        prompt_token_ids,
        block_size,
        sha256,
        session_id="session-a",
    )
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(first_req)
    allocated_blocks = manager.allocate_slots(
        first_req,
        first_req.num_tokens,
        num_computed_tokens,
        computed_blocks,
    )
    assert allocated_blocks is not None

    second_req = make_request(
        "req_session_b",
        prompt_token_ids,
        block_size,
        sha256,
        session_id="session-b",
    )
    assert second_req.block_hashes == first_req.block_hashes

    cached_blocks, num_cached_tokens, _ = manager.get_computed_blocks(second_req)
    assert num_cached_tokens == block_size * 2
    assert cached_blocks.get_block_ids() == (allocated_blocks.get_block_ids()[0][:2],)


def test_block_stored_event_group_idx_multiple_groups():
    """Test BlockStored events for separate HMA groups that each carry the
    correct group_idx.

    Simulates the HMA scenario where full-attention blocks (group 0) and
    sliding-window blocks (group 1) are cached independently and must be
    distinguishable by consumers doing HMA-aware prefix-cache routing.
    """
    block_size = 4
    num_tokens = block_size * 2

    manager = make_kv_cache_manager(
        KVCacheConfig(
            num_blocks=5,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["layer1"],
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                ),
                new_kv_cache_group(
                    ["layer2"],
                    _swa_layer(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                        sliding_window=128,
                    ),
                ),
            ],
        ),
        max_model_len=8192,
        enable_caching=True,
        enable_kv_cache_events=True,
        hash_block_size=block_size,
    )
    pool = manager.block_pool

    req = make_request(
        "req_multi_grp",
        prompt_token_ids=list(range(num_tokens)),
        block_size=block_size,
        hash_fn=sha256,
    )

    # Cache blocks for group 0 (full-attention)
    blocks_grp0 = pool.get_new_blocks(2)
    pool.cache_full_blocks(
        request=req,
        blocks=blocks_grp0,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=0,
    )

    # Cache blocks for group 1 (sliding-window)
    blocks_grp1 = pool.get_new_blocks(2)
    pool.cache_full_blocks(
        request=req,
        blocks=blocks_grp1,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=1,
    )

    events = manager.take_events()
    assert len(events) == 2
    assert isinstance(events[0], BlockStored)
    assert events[0].group_idx == 0
    assert events[0].kv_cache_spec_kind == KVCacheSpecKind.FULL_ATTENTION.value
    assert events[0].kv_cache_spec_sliding_window is None
    assert isinstance(events[1], BlockStored)
    assert events[1].group_idx == 1
    assert events[1].kv_cache_spec_kind == KVCacheSpecKind.SLIDING_WINDOW.value
    assert events[1].kv_cache_spec_sliding_window == 128


def test_block_stored_event_group_idx_out_of_bounds(monkeypatch):
    """Out-of-range group_idx events are returned without metadata annotation."""
    block_size = 4
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, num_blocks=5),
        max_model_len=8192,
        enable_caching=True,
        enable_kv_cache_events=True,
        hash_block_size=block_size,
    )
    event = BlockStored(
        block_hashes=[1],
        parent_block_hash=None,
        token_ids=list(range(block_size)),
        block_size=block_size,
        lora_id=None,
        medium=None,
        lora_name=None,
        group_idx=1,
    )
    manager.block_pool.kv_event_queue.append(event)
    warnings = []

    def collect_warning(message, *args, **kwargs):
        del kwargs
        warnings.append(message % args if args else message)

    monkeypatch.setattr(kv_cache_manager.logger, "warning", collect_warning)
    events = manager.take_events()

    assert events == [event]
    assert event.kv_cache_spec_kind is None
    assert event.kv_cache_spec_sliding_window is None
    assert warnings == ["Group index `1` not in KV cache metadata"]


@pytest.mark.parametrize("group_id", [0, 1, 2])
def test_block_removed_event_group_idx(group_id: int):
    """Test BlockRemoved events emitted on eviction carry the group_idx extracted
    from the evicted block's BlockHashWithGroupId via get_group_id().
    """
    block_size = 4
    num_tokens = block_size * 2

    # null block + 4 usable; allocate all 4, cache 2, free all, re-allocate
    # all 4 so the 2 cached blocks are forced through _maybe_evict_cached_block.
    pool = BlockPool(
        num_gpu_blocks=5,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )

    req = make_request(
        "req_evict_grp",
        prompt_token_ids=list(range(num_tokens)),
        block_size=block_size,
        hash_fn=sha256,
    )

    # Allocate all usable blocks and cache the first two for the target group.
    all_blocks = pool.get_new_blocks(4)
    pool.cache_full_blocks(
        request=req,
        blocks=all_blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=group_id,
    )

    # Drain the BlockStored events so only eviction events remain later.
    pool.take_events()

    # Return all blocks to the free queue so they become eviction candidates.
    pool.free_blocks(all_blocks)

    # Re-allocate all blocks; the two with hashes trigger BlockRemoved events.
    pool.get_new_blocks(4)

    events = pool.take_events()
    removed_events = [e for e in events if isinstance(e, BlockRemoved)]

    assert len(removed_events) == 2
    for event in removed_events:
        assert event.group_idx == group_id


def test_emit_cached_block_events():
    """emit_cached_block_events emits one BlockStored for already-cached
    (reused) prefix blocks, carrying the correct group_idx /
    parent_block_hash / token_ids, and without mutating block state."""
    block_size = 4
    num_cached_blocks = 3
    kv_cache_group_id = 1
    num_tokens = block_size * 4  # 4 full blocks; reuse the first 3

    pool = BlockPool(
        num_gpu_blocks=8,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )

    req = make_request(
        "req_emit_cached",
        prompt_token_ids=list(range(num_tokens)),
        block_size=block_size,
        hash_fn=sha256,
        session_id="agent-session-reuse",
    )
    assert len(req.block_hashes) >= num_cached_blocks

    # Snapshot block state to prove emit_cached_block_events does not mutate it.
    free_before = pool.get_num_free_blocks()
    assert len(pool.cached_block_hash_to_block) == 0

    pool.emit_cached_block_events(
        request=req,
        num_cached_blocks=num_cached_blocks,
        block_size=block_size,
        kv_cache_group_id=kv_cache_group_id,
    )

    # No block-state mutation: nothing allocated, nothing inserted into the
    # prefix-cache map.
    assert pool.get_num_free_blocks() == free_before
    assert len(pool.cached_block_hash_to_block) == 0

    events = pool.take_events()
    assert len(events) == 1
    event = events[0]
    assert isinstance(event, BlockStored)

    expected_hashes = [
        kv_cache_utils.maybe_convert_block_hash(req.block_hashes[i])
        for i in range(num_cached_blocks)
    ]
    assert event.block_hashes == expected_hashes
    # Reused blocks start from block 0, so there is no parent block hash.
    assert event.parent_block_hash is None
    assert event.token_ids == list(req.all_token_ids[: num_cached_blocks * block_size])
    assert event.group_idx == kv_cache_group_id
    assert event.block_size == block_size
    assert event.medium == MEDIUM_GPU
    assert event.lora_id is None
    assert event.lora_name is None
    assert event.session_id == "agent-session-reuse"


def test_emit_cached_block_events_disabled():
    """No events are emitted when enable_kv_cache_events is False."""
    block_size = 4
    pool = BlockPool(
        num_gpu_blocks=8,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=False,
    )
    req = make_request(
        "req_emit_disabled",
        prompt_token_ids=list(range(block_size * 4)),
        block_size=block_size,
        hash_fn=sha256,
    )

    pool.emit_cached_block_events(
        request=req,
        num_cached_blocks=3,
        block_size=block_size,
        kv_cache_group_id=0,
    )

    assert pool.take_events() == []


def test_emit_cached_block_events_zero_cached():
    """No events are emitted when num_cached_blocks == 0."""
    block_size = 4
    pool = BlockPool(
        num_gpu_blocks=8,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    req = make_request(
        "req_emit_zero",
        prompt_token_ids=list(range(block_size * 4)),
        block_size=block_size,
        hash_fn=sha256,
    )

    pool.emit_cached_block_events(
        request=req,
        num_cached_blocks=0,
        block_size=block_size,
        kv_cache_group_id=0,
    )

    assert pool.take_events() == []


@pytest.mark.parametrize(
    ("lookahead", "num_prompt_tokens", "expected_blocks"),
    [
        # Lookahead hashes prove the boundary.
        (1, 48, 2),
        (1, 37, 2),
        (3, 33, 1),
    ],
)
def test_hash_lookahead_identical_prompt_hit(
    lookahead: int, num_prompt_tokens: int, expected_blocks: int
):
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, num_blocks=10),
        max_model_len=8192,
        enable_caching=True,
        num_hash_lookahead_tokens=lookahead,
        hash_block_size=block_size,
    )
    token_ids = [0] * num_prompt_tokens

    req = make_request(
        "prime", token_ids, block_size, sha256, num_hash_lookahead_tokens=lookahead
    )
    assert manager.allocate_slots(req, len(token_ids)) is not None
    manager.free(req)

    resend = make_request(
        "resend", token_ids, block_size, sha256, num_hash_lookahead_tokens=lookahead
    )
    computed_blocks, num_tokens, _ = manager.get_computed_blocks(resend)
    assert len(computed_blocks.blocks[0]) == expected_blocks
    assert num_tokens == expected_blocks * block_size


@pytest.mark.parametrize("lookahead", [1, 3])
def test_sparse_retention_keeps_the_lookahead_replay_boundary(lookahead: int):
    """A resend reaches only the blocks whose lookahead tokens are known."""
    block_size, num_tokens = 16, 66
    manager = make_kv_cache_manager(
        make_kv_cache_config_hybrid_model(block_size, 64, 2),
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=block_size,
        num_hash_lookahead_tokens=lookahead,
        retention_interval=0,
    )
    token_ids = list(range(num_tokens))
    prime = make_request(
        "prime", token_ids, block_size, sha256, num_hash_lookahead_tokens=lookahead
    )
    assert manager.allocate_slots(prime, num_tokens) is not None
    manager.free(prime)

    resend = make_request(
        "resend", token_ids, block_size, sha256, num_hash_lookahead_tokens=lookahead
    )
    _, num_computed_tokens, _ = manager.get_computed_blocks(resend)
    # With three lookahead tokens, the block ending at 64 has no hash.
    assert num_computed_tokens == (64 if lookahead == 1 else 48)


@pytest.mark.parametrize("lookahead", [1, 2])
def test_kv_events_reconstruct_lookahead_block_hashes(lookahead: int):
    block_size = 2
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, num_blocks=20),
        max_model_len=8192,
        enable_caching=True,
        num_hash_lookahead_tokens=lookahead,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    token_ids = list(range(2 * block_size + lookahead))
    request = make_request(
        "request",
        token_ids,
        block_size,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    assert manager.allocate_slots(request, request.num_tokens) is not None

    (event,) = manager.take_events()
    assert isinstance(event, BlockStored)
    assert event.block_hashes == [
        kv_cache_utils.maybe_convert_block_hash(block_hash)
        for block_hash in request.block_hashes
    ]
    assert event.token_ids == [0, 1, 2, 3]
    assert event.lookahead_token_ids == [
        token_ids[end : end + lookahead] for end in (2, 4)
    ]
    reconstructed_hashes = []
    parent_hash = event.parent_block_hash
    assert event.extra_keys is not None
    for block_start, extra_keys, lookahead_token_ids in zip(
        range(0, len(event.token_ids), block_size),
        event.extra_keys,
        event.lookahead_token_ids,
        strict=True,
    ):
        parent_hash = kv_cache_utils.hash_block_tokens(
            sha256,
            parent_hash,
            event.token_ids[block_start : block_start + block_size],
            (extra_keys, *lookahead_token_ids),
        )
        reconstructed_hashes.append(parent_hash)
    assert reconstructed_hashes == request.block_hashes


@pytest.mark.parametrize(
    "lookahead,prompt_len,expected_boundary",
    [
        (1, 1089, 1088),
        (2, 1089, 1024),
        (3, 1091, 1088),
    ],
)
@pytest.mark.parametrize("checkpoint_blocks", [0, 1])
@pytest.mark.parametrize("full_block_size", [64, 128])
def test_lookahead_checkpoint_has_available_hash(
    lookahead, prompt_len, expected_boundary, checkpoint_blocks, full_block_size
):
    """Prefill checkpoints must be reusable at the boundary their hash proves."""
    config = _make_hybrid_kv_cache_config(64, 100, ["full", "mamba", "full"])
    _replace_group(config, 0, block_size=full_block_size)
    _replace_group(
        config,
        1,
        block_size=512,
        num_prefill_checkpoint_blocks=checkpoint_blocks,
        prefill_checkpoint_alignment=64 if checkpoint_blocks else None,
    )
    manager = make_kv_cache_manager(
        config,
        max_model_len=4096,
        enable_caching=True,
        hash_block_size=64,
        num_hash_lookahead_tokens=lookahead,
    )
    tokens = list(range(prompt_len))
    request = make_request(
        "producer", tokens, 64, sha256, num_hash_lookahead_tokens=lookahead
    )
    if not checkpoint_blocks:
        assert manager.allocate_slots(request, expected_boundary) is not None
        request.num_computed_tokens = expected_boundary
        manager.new_step_starts()
    new_blocks = manager.allocate_slots(
        request, len(tokens) - request.num_computed_tokens
    )
    assert new_blocks is not None
    checkpoint_hash = request.block_hashes[expected_boundary // 64 - 1]
    blocks = manager.block_pool.get_cached_block(checkpoint_hash, [1])
    assert blocks is not None
    assert blocks[0].block_hash_num_tokens == expected_boundary
    if checkpoint_blocks:
        ckpts, retained = manager.take_mamba_prefill_checkpoints()
        assert ckpts == {
            1: {request.request_id: (expected_boundary, blocks[0].block_id)}
        }
        assert blocks[0].block_id not in manager.get_block_ids(request.request_id)[1]
        manager.block_pool.free_blocks(retained)

    request.num_computed_tokens = len(tokens)
    manager.free(request)
    manager.new_step_starts()
    replay = make_request(
        "replay", tokens, 64, sha256, num_hash_lookahead_tokens=lookahead
    )
    _, hit_tokens, _ = manager.get_computed_blocks(replay)
    assert hit_tokens == expected_boundary


def test_hash_lookahead_hybrid_mamba_hits_partial_prompt_boundary():
    hash_block_size = 16
    mamba_block_size = 544
    token_ids = list(range(1249))
    config = _make_hybrid_kv_cache_config(hash_block_size, 200, ["full", "mamba"])
    _replace_group(config, 1, block_size=mamba_block_size)
    manager = make_kv_cache_manager(
        config,
        max_model_len=8192,
        enable_caching=True,
        num_hash_lookahead_tokens=1,
        hash_block_size=hash_block_size,
    )

    first = make_request(
        "first",
        token_ids,
        hash_block_size,
        sha256,
        num_hash_lookahead_tokens=1,
    )
    assert manager.allocate_slots(first, 1248) is not None
    first.num_computed_tokens = 1248
    manager.new_step_starts()
    assert manager.allocate_slots(first, 1) is not None
    first.num_computed_tokens = 1249
    manager.new_step_starts()
    manager.free(first)

    second = make_request(
        "second",
        token_ids,
        hash_block_size,
        sha256,
        num_hash_lookahead_tokens=1,
    )
    _, num_computed, _ = manager.get_computed_blocks(second)

    assert num_computed == 1248
    # Per-group lookup returns the whole matched prefix.
    coordinator = manager.coordinator
    assert isinstance(coordinator, HybridKVCacheCoordinator)
    _, per_group_hits = coordinator.find_longest_cache_hit_per_group(
        second.block_hashes, 2 * hash_block_size
    )
    assert per_group_hits[0] == 2 * hash_block_size


@pytest.mark.parametrize("lookahead", [0, 1, 2])
@pytest.mark.parametrize("diverge_offset", [0, 1, 2])
def test_mamba_partial_hit_requires_matching_lookahead_tokens(
    lookahead: int, diverge_offset: int
):
    """A partial Mamba hit at boundary b also needs tokens [b, b + lookahead)."""
    hash_block_size = 16
    mamba_block_size = 544
    prompt_len = 1249
    config = _make_hybrid_kv_cache_config(hash_block_size, 200, ["full", "mamba"])
    _replace_group(config, 1, block_size=mamba_block_size)
    manager = make_kv_cache_manager(
        config,
        max_model_len=8192,
        enable_caching=True,
        num_hash_lookahead_tokens=lookahead,
        hash_block_size=hash_block_size,
    )
    boundary = (prompt_len - max(1, lookahead)) // hash_block_size * hash_block_size
    assert boundary % mamba_block_size != 0

    token_ids = list(range(prompt_len))
    producer = make_request(
        "producer",
        token_ids,
        hash_block_size,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    for chunk_end in (boundary, prompt_len):
        assert (
            manager.allocate_slots(producer, chunk_end - producer.num_computed_tokens)
            is not None
        )
        producer.num_computed_tokens = chunk_end
        manager.new_step_starts()
    manager.free(producer)

    shared_len = boundary + diverge_offset
    consumer_ids = token_ids[:shared_len] + [
        100_000 + i for i in range(prompt_len + hash_block_size - shared_len)
    ]
    consumer = make_request(
        "consumer",
        consumer_ids,
        hash_block_size,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    _, num_computed, _ = manager.get_computed_blocks(consumer)
    # No Mamba state is retained below the prompt's partial boundary.
    assert num_computed == (boundary if diverge_offset >= lookahead else 0)


def test_hash_lookahead_grouped_swa_siblings_use_same_cache_mask():
    """Equal-spec SWA groups retain the same hash-ready segment tails."""
    block_size = 8
    swa_spec = _swa_layer(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=block_size,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=4 * block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(["swa_main"], swa_spec),
            new_kv_cache_group(["swa_mtp"], swa_spec),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        num_hash_lookahead_tokens=1,
    )

    token_ids = [i for i in range(9) for _ in range(block_size)]
    req0 = make_request("0", token_ids, block_size, sha256, num_hash_lookahead_tokens=1)
    computed_blocks, _, _ = manager.get_computed_blocks(req0)
    blocks = manager.allocate_slots(
        req0,
        len(token_ids),
        len(computed_blocks.blocks[0]) * block_size,
        computed_blocks,
    )
    assert blocks is not None

    pool = manager.block_pool
    assert len(req0.block_hashes) == 8  # The last block has no lookahead yet.
    assert pool.get_cached_block(req0.block_hashes[3], kv_cache_group_ids=[1, 2])
    assert pool.get_cached_block(req0.block_hashes[7], kv_cache_group_ids=[1, 2])
    manager.free(req0)

    req1 = make_request(
        "1", token_ids + [999], block_size, sha256, num_hash_lookahead_tokens=1
    )
    _, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert num_computed_tokens == 8 * block_size


def test_different_block_size():
    block_size = 16
    # full attention and sliding window attention layers have the same page size:
    # (32 tokens/block * float16 token, vs. 16 tokens/block * float32 token)
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer1"],
                AttentionSpec(
                    block_size=block_size * 2,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(
                ["layer2"],
                _swa_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=2 * block_size,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    # 10 blocks of 16 tokens each. Token ids are not strictly aligned for each block.
    common_token_ids = [i for i in range(10) for _ in range(block_size)]

    req0 = make_request("0", common_token_ids, block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert not computed_blocks.blocks[0]
    assert not computed_blocks.blocks[1]
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req0, 7 * block_size, len(computed_blocks.blocks[0]) * 16, computed_blocks
    )
    assert blocks is not None
    assert blocks.get_block_ids() == ([1, 2, 3, 4], [5, 6, 7, 8, 9, 10, 11])
    req1 = make_request("1", common_token_ids[: 7 * block_size + 1], block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert len(computed_blocks.blocks[0]) == 3
    assert len(computed_blocks.blocks[1]) == 6
    assert num_computed_tokens == 6 * 16

    req2 = make_request("2", common_token_ids[: 6 * block_size + 1], block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req2)
    assert len(computed_blocks.blocks[0]) == 3
    assert len(computed_blocks.blocks[1]) == 6
    assert num_computed_tokens == 6 * 16

    # Evict some blocks to make sliding window cache hit length 5*16
    # But should return 4 * 16 because full attention cache hit length must be
    # a multiple of 32
    manager.block_pool.cached_block_hash_to_block.pop(
        make_block_hash_with_group_id(req1.block_hashes[6], 1), 11
    )
    manager.block_pool.cached_block_hash_to_block.pop(
        make_block_hash_with_group_id(req1.block_hashes[5], 1), 10
    )
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert len(computed_blocks.blocks[0]) == 2
    assert len(computed_blocks.blocks[1]) == 4
    assert num_computed_tokens == 4 * 16


def test_hybrid_cache_blocks_swa_tail_window_only():
    """Within each lcm-aligned segment, SWA's `find_longest_cache_hit` only
    returns the trailing `ceil((sliding_window - 1) / block_size)` blocks
    (its right-to-left scan stops once a contiguous match is found). Blocks
    earlier in the segment can never serve a hit, so
    `HybridKVCacheCoordinator.cache_blocks` should skip them rather than
    polluting the prefix-cache hash map."""
    block_size = 8
    # Full attn block_size=32, SWA block_size=8, sw=8 -> lcm=32.
    # tail = ceil(7/8) = 1; per_segment = 32/8 = 4.
    # Per-segment template = [F, F, F, T]; only the last SWA block in each
    # 32-token segment ends up in the prefix-cache hash map.
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer1"],
                AttentionSpec(
                    block_size=4 * block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(
                ["layer2"],
                _swa_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=block_size,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    # 8 hash-blocks of 8 tokens (64 tokens, two lcm-aligned segments).
    token_ids = [i for i in range(8) for _ in range(block_size)]
    req = make_request("0", token_ids, block_size, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(req)
    blocks = manager.allocate_slots(
        req,
        8 * block_size,
        len(computed_blocks.blocks[0]) * block_size,
        computed_blocks,
    )
    assert blocks is not None
    assert len(req.block_hashes) == 8

    pool = manager.block_pool
    # SWA group_id=1: only hash 3 and hash 7 (the last block of each
    # 32-token segment) should be cached. Hashes 0,1,2,4,5,6 cannot serve
    # a hit at any lcm-aligned length, so they must NOT be cached.
    expected_cached = {3, 7}
    for i in range(8):
        cached = pool.get_cached_block(req.block_hashes[i], kv_cache_group_ids=[1])
        if i in expected_cached:
            assert cached is not None, f"SWA hash {i} should be cached"
        else:
            assert cached is None, (
                f"SWA hash {i} cannot serve any lcm-aligned hit; should not be cached"
            )


@pytest.mark.parametrize(("num_shared_tokens", "num_held_blocks"), [(32, 3), (40, 2)])
def test_dflash_drafter_hit_needs_cached_drafter_kv_only_in_its_window(
    num_shared_tokens, num_held_blocks
):
    """A DFlash drafter group backs only each prefill's tail, and a later
    request's hit needs cached drafter blocks only in the window before that
    request's end (here tokens 37..43, block 9), not below the hit like plain
    SWA."""
    block_size = 4
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer1"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["draft"],
                _dflash_layer(
                    sliding_window=8,
                    num_speculative_tokens=2,
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    req0 = make_request("0", list(range(40)), block_size, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(req0)
    blocks = manager.allocate_slots(
        req0, 40, 0, computed_blocks, full_sequence_must_fit=True
    )
    assert blocks is not None
    _, draft_ids = blocks.get_block_ids()
    # The 40-token prefill backs drafter blocks from (40 - 10) // 4 = 7 on.
    assert draft_ids[:7] == [0] * 7 and 0 not in draft_ids[7:]
    manager.free(req0)

    token_ids = list(range(num_shared_tokens))
    token_ids += [100 + i for i in range(44 - num_shared_tokens)]
    req1 = make_request("1", token_ids, block_size, sha256)
    # A tighter lookup bound keeps the request end: block 6 is null, yet a hit
    # at 32 still needs nothing below token 37.
    _, num_bounded_tokens, _ = manager.get_computed_blocks(
        req1, max_cache_hit_length=32
    )
    assert num_bounded_tokens == 32
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert num_computed_tokens == num_shared_tokens
    _, draft_hit_ids = computed_blocks.get_block_ids()
    num_hit_blocks = num_shared_tokens // block_size
    assert draft_hit_ids == [0] * min(9, num_hit_blocks) + draft_ids[9:num_hit_blocks]

    blocks = manager.allocate_slots(
        req1,
        44 - num_computed_tokens,
        num_computed_tokens,
        computed_blocks,
        full_sequence_must_fit=True,
    )
    assert blocks is not None
    held = [b for b in manager.coordinator.get_blocks("1")[1] if not b.is_null]
    # The 44-token request's tail from block 8, except blocks the hit left null.
    assert len(held) == num_held_blocks


def test_hybrid_cache_blocks_clamped_to_lcm():
    """HybridKVCacheCoordinator.cache_blocks() clamps to scheduler_block_size.
    Chunks past the last lcm-aligned boundary can never participate in a
    cache hit (find_longest_cache_hit always returns lcm-aligned hits), so
    caching them only pollutes the prefix-cache hash map and keeps blocks
    on the LRU list that could otherwise return to the free pool."""
    block_size = 16
    # Full attn block_size=32, SWA block_size=16 -> lcm=32.
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer1"],
                AttentionSpec(
                    block_size=block_size * 2,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(
                ["layer2"],
                _swa_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=2 * block_size,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    # 7 hash-blocks of 16 tokens (112 tokens). With lcm=32 the clamp truncates
    # to 96 tokens — SWA caches 6 hashes, full-attn caches 3.
    token_ids = [i for i in range(7) for _ in range(block_size)]
    req = make_request("0", token_ids, block_size, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(req)
    blocks = manager.allocate_slots(
        req,
        7 * block_size,
        len(computed_blocks.blocks[0]) * block_size,
        computed_blocks,
    )
    assert blocks is not None
    assert len(req.block_hashes) == 7

    pool = manager.block_pool
    # SWA group_id=1: hashes 0..5 cached (6 blocks * 16 tokens = 96), hash 6
    # spans tokens [96, 112) past the lcm boundary and must NOT be cached.
    for i in range(6):
        assert (
            pool.get_cached_block(req.block_hashes[i], kv_cache_group_ids=[1])
            is not None
        ), f"SWA hash {i} should be cached"
    assert pool.get_cached_block(req.block_hashes[6], kv_cache_group_ids=[1]) is None, (
        "SWA hash 6 spans tokens past the lcm boundary; should not be cached"
    )


def test_hybrid_local_kv_retention_interval_aligns_in_manager():
    """Verify fixed intervals retain sparse tails plus the latest replay tail."""
    block_size = 8
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer1"],
                AttentionSpec(
                    block_size=4 * block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(
                ["layer2"],
                _swa_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=block_size,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=64,
    )

    # The SWA manager uses the configured 64-token interval (a multiple of the
    # 32-token lcm_block_size) as its retention segment. For this 128-token
    # prompt, the retained SWA tails are the 64-token interval boundary, the
    # 96-token replay boundary, and the 128-token interval boundary.
    token_ids = [i for i in range(16) for _ in range(block_size)]
    req = make_request("0", token_ids, block_size, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(req)
    blocks = manager.allocate_slots(
        req,
        len(token_ids),
        len(computed_blocks.blocks[0]) * block_size,
        computed_blocks,
    )
    assert blocks is not None

    pool = manager.block_pool
    expected_swa_cached = {7, 11, 15}
    for i in range(16):
        cached = pool.get_cached_block(req.block_hashes[i], kv_cache_group_ids=[1])
        if i in expected_swa_cached:
            assert cached is not None, f"SWA hash {i} should be cached"
        else:
            assert cached is None, f"SWA hash {i} should not be cached"


@pytest.mark.parametrize(
    "interval, expected_match",
    [
        # scheduler_block_size is 32 (= lcm(4*8, 8)); 33 is not a multiple of it.
        (33, "multiple of scheduler_block_size"),
        # A negative multiple (-32 % 32 == 0) must still be rejected explicitly,
        # otherwise it would pass the modulo check and silently degrade to dense.
        (-32, "non-negative"),
    ],
)
def test_hybrid_local_kv_retention_interval_rejects_invalid(interval, expected_match):
    """A retention interval that is negative or not a multiple of
    scheduler_block_size errors out at construction time."""
    block_size = 8
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer1"],
                AttentionSpec(
                    block_size=4 * block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(
                ["layer2"],
                _swa_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=block_size,
                ),
            ),
        ],
    )
    with pytest.raises(ValueError, match=expected_match):
        make_kv_cache_manager(
            kv_cache_config=kv_cache_config,
            max_model_len=8192,
            enable_caching=True,
            hash_block_size=block_size,
            retention_interval=interval,
        )


def test_zero_retention_is_ignored_for_full_attention():
    kv_cache_config = make_kv_cache_config(block_size=16, num_blocks=10)
    manager = make_kv_cache_manager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=16,
        retention_interval=0,
    )
    assert manager.coordinator.retention_interval == 0


def test_positive_retention_rejects_full_attention():
    kv_cache_config = make_kv_cache_config(block_size=16, num_blocks=10)
    with pytest.raises(ValueError, match="no sliding-window"):
        make_kv_cache_manager(
            kv_cache_config,
            max_model_len=8192,
            enable_caching=True,
            hash_block_size=16,
            retention_interval=16,
        )


@pytest.mark.parametrize(
    "group_types",
    [
        ["mamba"],
        ["full", "mamba"],
        ["full", "sliding_window", "mamba"],
    ],
    ids=["pure-mamba", "full-mamba", "full-swa-mamba"],
)
@pytest.mark.parametrize("retention_interval", [None, 0, 16, 64, -16])
def test_mamba_retention_interval_only_allows_zero_or_none(
    group_types, retention_interval
):
    """Mamba and hybrid Mamba models only allow 0 or None retention_interval."""
    kv_cache_config = _make_hybrid_kv_cache_config(16, 100, group_types)
    if retention_interval in (0, None):
        manager = make_kv_cache_manager(
            kv_cache_config,
            max_model_len=8192,
            enable_caching=True,
            hash_block_size=16,
            retention_interval=retention_interval,
        )
        assert manager.coordinator.retention_interval == retention_interval
    else:
        with pytest.raises(ValueError, match="must be 0 or None"):
            make_kv_cache_manager(
                kv_cache_config,
                max_model_len=8192,
                enable_caching=True,
                hash_block_size=16,
                retention_interval=retention_interval,
            )


def test_hybrid_local_kv_retention_interval_survives_recycling():
    """Verify retained local checkpoints are reused after block recycling."""
    hash_block_size = 4
    kv_cache_config = KVCacheConfig(
        num_blocks=800,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                MLAAttentionSpec(
                    block_size=64 * hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.uint8,
                    tokens_per_state=4,
                ),
            ),
            new_kv_cache_group(
                ["swa"],
                _swa_layer(
                    block_size=16 * hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=512,
                ),
            ),
            new_kv_cache_group(
                ["c128"],
                _swa_layer(
                    block_size=2 * hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=128,
                ),
            ),
            new_kv_cache_group(
                ["c4"],
                _swa_layer(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=8,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=4096,
        enable_caching=True,
        hash_block_size=hash_block_size,
        retention_interval=1024,
    )

    def fill_request(request_id: str, token_offset: int) -> list[int]:
        token_ids = [
            token_offset + i for i in range(1024) for _ in range(hash_block_size)
        ]
        fill_req = make_request(request_id, token_ids, hash_block_size, sha256)
        while fill_req.num_computed_tokens < len(token_ids):
            num_new_tokens = min(512, len(token_ids) - fill_req.num_computed_tokens)
            blocks = manager.allocate_slots(fill_req, num_new_tokens)
            assert blocks is not None
            fill_req.num_computed_tokens += num_new_tokens
        manager.free(fill_req)
        return token_ids

    token_ids = fill_request("fill_0", 0)
    replay_req = make_request("replay", token_ids[:1800], hash_block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(replay_req)
    assert num_computed_tokens == 1024
    assert [len(blocks) for blocks in computed_blocks.blocks] == [4, 16, 128, 256]

    fill_request("fill_1", 100_000)
    replay_req = make_request("replay_again", token_ids[:1800], hash_block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(replay_req)
    assert num_computed_tokens == 1024
    assert [len(blocks) for blocks in computed_blocks.blocks] == [4, 16, 128, 256]


def test_hybrid_local_kv_retention_latest_only_reuses_replay_boundary():
    """Latest-only retention keeps the resend and the extension boundaries."""
    block_size = 8
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer1"],
                AttentionSpec(
                    block_size=4 * block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(
                ["layer2"],
                _swa_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=block_size,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=0,
    )

    token_ids = [i for i in range(16) for _ in range(block_size)]
    req0 = make_request("0", token_ids, block_size, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(req0)
    blocks = manager.allocate_slots(
        req0,
        len(token_ids),
        len(computed_blocks.blocks[0]) * block_size,
        computed_blocks,
    )
    assert blocks is not None

    pool = manager.block_pool
    # A resend resumes at 96 (block 11); a longer request extending the
    # block-aligned prompt resumes at 128 (block 15).
    expected_swa_cached = {11, 15}
    for i in range(16):
        cached = pool.get_cached_block(req0.block_hashes[i], kv_cache_group_ids=[1])
        if i in expected_swa_cached:
            assert cached is not None, f"SWA hash {i} should be cached"
        else:
            assert cached is None, f"SWA hash {i} should not be cached"

    manager.free(req0)
    retained_swa_block = pool.get_cached_block(req0.block_hashes[11], [1])
    assert retained_swa_block is not None
    assert retained_swa_block[0].ref_cnt == 0

    req1 = make_request("1", token_ids, block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    # Full prompt hits intentionally recompute the final block for logits, so
    # the longest usable hit is the previous LCM boundary: 96 tokens.
    assert num_computed_tokens == 12 * block_size
    assert len(computed_blocks.blocks[1]) == 12

    longer_req = make_request("3", token_ids + [-1] * block_size, block_size, sha256)
    _, num_computed_tokens, _ = manager.get_computed_blocks(longer_req)
    assert num_computed_tokens == 16 * block_size

    shorter_req = make_request("2", token_ids[: 12 * block_size], block_size, sha256)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(shorter_req)
    assert num_computed_tokens == 0
    assert len(computed_blocks.blocks[1]) == 0


def test_hybrid_local_kv_retention_mtp_reuses_latest_boundary():
    """Sparse MTP retention keeps the latest hash-ready SWA tail."""
    block_size = 8
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=4 * block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(
                ["swa_mtp"],
                _swa_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=block_size,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=0,
        num_hash_lookahead_tokens=1,
    )

    token_ids = [i for i in range(15) for _ in range(block_size)] + [15] * 7
    req0 = make_request("0", token_ids, block_size, sha256, num_hash_lookahead_tokens=1)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert num_computed_tokens == 0
    blocks = manager.allocate_slots(
        req0,
        len(token_ids),
        num_computed_tokens,
        computed_blocks,
    )
    assert blocks is not None

    pool = manager.block_pool
    expected_swa_cached = {11}
    for i in range(15):
        cached = pool.get_cached_block(req0.block_hashes[i], kv_cache_group_ids=[1])
        if i in expected_swa_cached:
            assert cached is not None, f"SWA hash {i} should be cached"
        else:
            assert cached is None, f"SWA hash {i} should not be cached"

    manager.free(req0)

    req1 = make_request("1", token_ids, block_size, sha256, num_hash_lookahead_tokens=1)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert num_computed_tokens == 12 * block_size
    assert [len(blocks) for blocks in computed_blocks.blocks] == [3, 12]


def test_hybrid_mamba_retention_mtp_resend_of_aligned_prompt():
    """An aligned resend and its extension reuse the same Mamba checkpoint."""
    block_size = 32
    num_spec = 3
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(
                ["mamba_mtp"],
                _mamba_layer(
                    block_size=block_size,
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                    enable_prefix_caching=True,
                    num_speculative_blocks=num_spec,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=0,
        num_hash_lookahead_tokens=1,
    )

    token_ids = [i for i in range(4) for _ in range(block_size)]
    req0 = make_request("0", token_ids, block_size, sha256, num_hash_lookahead_tokens=1)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req0)
    assert num_computed_tokens == 0
    # Materialize the checkpoint through normal block-aligned prefill chunks.
    for chunk_end in (32, 64, 96, 128):
        blocks = manager.allocate_slots(
            req0,
            chunk_end - req0.num_computed_tokens,
            num_computed_tokens,
            computed_blocks,
            num_lookahead_tokens=num_spec,
        )
        assert blocks is not None
        req0.num_computed_tokens = chunk_end

    # Both materialized replay checkpoints survive; resend and extension use 96.
    pool = manager.block_pool
    expected_mamba_cached = {2}
    for i in range(len(req0.block_hashes)):
        cached = pool.get_cached_block(req0.block_hashes[i], kv_cache_group_ids=[1])
        if i in expected_mamba_cached:
            assert cached is not None, f"mamba hash {i} should be cached"
        else:
            assert cached is None, f"mamba hash {i} should not be cached"
    manager.free(req0)

    # The identical resend must reuse the retained checkpoint, not miss to zero.
    req1 = make_request("1", token_ids, block_size, sha256, num_hash_lookahead_tokens=1)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert num_computed_tokens == 3 * block_size
    assert [len(blocks) for blocks in computed_blocks.blocks] == [3, 3]

    # The longer sibling reuses that same checkpoint.
    longer = make_request(
        "2",
        token_ids + [9] * block_size,
        block_size,
        sha256,
        num_hash_lookahead_tokens=1,
    )
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(longer)
    assert num_computed_tokens == 3 * block_size


def test_hybrid_mamba_retention_lookahead_keeps_last_prompt_boundary():
    """Sparse retention keeps the last boundary covered by lookahead hashes."""
    block_size = 32
    kv_cache_config = _make_hybrid_kv_cache_config(block_size, 100, ["full", "mamba"])
    _replace_group(kv_cache_config, 1, num_speculative_blocks=1)
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=0,
        num_hash_lookahead_tokens=1,
    )

    # 129 tokens: the last boundary below the logits token is 128.
    token_ids = [i for i in range(4) for _ in range(block_size)] + [4]
    req0 = make_request("0", token_ids, block_size, sha256, num_hash_lookahead_tokens=1)
    for chunk_end in (32, 64, 96, 128, 129):
        blocks = manager.allocate_slots(
            req0,
            chunk_end - req0.num_computed_tokens,
            num_lookahead_tokens=1,
        )
        assert blocks is not None
        req0.num_computed_tokens = chunk_end

    pool = manager.block_pool
    for i in range(4):
        cached = pool.get_cached_block(req0.block_hashes[i], kv_cache_group_ids=[1])
        if i == 3:
            assert cached is not None, "mamba state at 128 should be retained"
        else:
            assert cached is None, f"mamba hash {i} should not be cached"
    manager.free(req0)

    req1 = make_request("1", token_ids, block_size, sha256, num_hash_lookahead_tokens=1)
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert num_computed_tokens == 4 * block_size
    assert [len(blocks) for blocks in computed_blocks.blocks] == [4, 4]


def test_block_lookup_cache_single_block_per_key():
    block0, block1 = blocks = [KVCacheBlock(0), KVCacheBlock(1)]
    cache = BlockHashToBlockMap(blocks)
    key0 = BlockHashWithGroupId(b"hash0")
    key1 = BlockHashWithGroupId(b"hash1")
    key2 = BlockHashWithGroupId(b"hash2")

    assert cache.get_one_block(key0) is None
    assert cache.get_one_block(key1) is None
    assert cache.get_one_block(key2) is None
    # key0 inserted
    cache.insert(key0, block0)
    assert cache.get_one_block(key0) is block0
    assert cache.get_one_block(key1) is None
    assert cache.get_one_block(key2) is None
    # key1 inserted
    cache.insert(key1, block1)
    assert cache.get_one_block(key0) is block0
    assert cache.get_one_block(key1) is block1
    assert cache.get_one_block(key2) is None
    # No block popped due to block_id mismatch
    assert cache.pop(key0, 100) is None
    assert cache.get_one_block(key0) is block0
    assert cache.get_one_block(key1) is block1
    assert cache.get_one_block(key2) is None
    # block popped with (key0, block ID 0)
    assert cache.pop(key0, 0) is block0
    assert cache.get_one_block(key0) is None
    assert cache.get_one_block(key1) is block1
    assert cache.get_one_block(key2) is None
    # No block popped due to block_id mismatch
    assert cache.pop(key0, 1) is None
    assert cache.get_one_block(key0) is None
    assert cache.get_one_block(key1) is block1
    assert cache.get_one_block(key2) is None
    # block popped with (key1, block ID 1)
    assert cache.pop(key1, 1) is block1
    assert cache.get_one_block(key0) is None
    assert cache.get_one_block(key1) is None
    assert cache.get_one_block(key2) is None


def test_block_lookup_cache_multi_blocks_per_key():
    blocks = [KVCacheBlock(i) for i in range(12)]
    cache = BlockHashToBlockMap(blocks)
    key0 = BlockHashWithGroupId(b"hash0")
    key1 = BlockHashWithGroupId(b"hash1")
    block00, block01, block10, block11 = blocks[0], blocks[1], blocks[10], blocks[11]

    assert cache.get_one_block(key0) is None
    assert cache.get_one_block(key1) is None

    cache.insert(key0, block00)
    cache.insert(key0, block01)
    cache.insert(key1, block10)
    cache.insert(key1, block11)

    assert cache.get_one_block(key0) is block00
    assert cache.pop(key0, 0) is block00
    assert cache.get_one_block(key0) is block01
    assert cache.pop(key0, 1) is block01
    assert cache.get_one_block(key0) is None
    assert cache.pop(key0, 2) is None

    assert cache.get_one_block(key1) is block10
    assert cache.pop(key1, 10) is block10
    assert cache.get_one_block(key1) is block11
    assert cache.pop(key1, 11) is block11
    assert cache.get_one_block(key1) is None
    assert cache.pop(key1, 12) is None


@pytest.mark.parametrize(
    ("make_layer", "num_blocks", "fits"),
    [
        (_swa_layer, 46, True),
        (_swa_layer, 45, False),
        (partial(_dflash_layer, num_speculative_tokens=2), 45, True),
        (partial(_dflash_layer, num_speculative_tokens=2), 44, False),
    ],
)
def test_can_fit_full_sequence_swa_cap_admits_long_prompt(make_layer, num_blocks, fits):
    """Admission reserves the full request's peak holding, not one chunk's."""
    block_size = 16
    sliding_window = 4 * block_size  # 64 tokens
    max_num_batched_tokens = 8 * block_size  # 128 tokens
    max_model_len = 64 * block_size  # 1024 tokens — much larger than the SWA cap

    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer_full"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["layer_swa"],
                make_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=sliding_window,
                ),
            ),
        ],
    )

    manager = make_kv_cache_manager(
        config,
        max_model_len=max_model_len,
        # Single (sync) batch in flight, so in-flight tokens == batched tokens.
        max_in_flight_tokens=max_num_batched_tokens,
        enable_caching=True,
        hash_block_size=block_size,
    )

    # The target needs 32 blocks. SWA reserves ceil((63 + 128) / 16) + 1
    # = 13; DFlash reserves two 66-token tails, each spanning at most 6 blocks.
    # Including the null block, the admission thresholds are 46 and 45.
    prompt_len = 32 * block_size
    req = make_request("long", list(range(prompt_len)), block_size, sha256)

    blocks = manager.allocate_slots(req, block_size, full_sequence_must_fit=True)
    assert (blocks is not None) is fits


@pytest.mark.parametrize(
    ("reserved_blocks", "fits"), [(2, True), (3, False), (10, False)]
)
def test_full_sequence_admission_preserves_reserved_device_blocks(
    reserved_blocks, fits
):
    """The full prompt must fit beside other requests' reserved blocks."""
    block_size = 16
    config = KVCacheConfig(
        num_blocks=11,  # Ten usable blocks after the null block.
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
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
    manager = make_kv_cache_manager(
        config, max_model_len=128, enable_caching=True, hash_block_size=block_size
    )
    request = make_request("chunk", list(range(128)), block_size, sha256)

    blocks = manager.allocate_slots(
        request,
        block_size,
        full_sequence_must_fit=True,
        reserved_blocks=reserved_blocks,
    )

    assert (blocks is not None) is fits


def test_can_fit_full_sequence_full_attention_still_gates_oversized():
    """The cap only loosens the SWA group; a prompt that exceeds the
    full-attention pool capacity must still be rejected."""
    block_size = 16
    sliding_window = 4 * block_size
    max_num_batched_tokens = 8 * block_size
    max_model_len = 64 * block_size
    # Provide a tiny pool — even a small prompt should be rejected.
    num_blocks = 5

    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer_full"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["layer_swa"],
                _swa_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=sliding_window,
                ),
            ),
        ],
    )

    manager = make_kv_cache_manager(
        config,
        max_model_len=max_model_len,
        # Single (sync) batch in flight, so in-flight tokens == batched tokens.
        max_in_flight_tokens=max_num_batched_tokens,
        enable_caching=True,
        hash_block_size=block_size,
    )

    # 16 blocks of full attention demand alone exceeds the 5-block pool.
    prompt_len = 16 * block_size
    req = make_request("oversized", list(range(prompt_len)), block_size, sha256)

    assert manager.allocate_slots(req, block_size, full_sequence_must_fit=True) is None


def test_can_fit_full_sequence_hisparse_caps_device_pages():
    manager = make_hisparse_kv_cache_manager(
        num_blocks=11,
        host_num_blocks=9,
        max_model_len=8 * HISPARSE_BLOCK_SIZE,
        max_in_flight_tokens=2 * HISPARSE_BLOCK_SIZE,
    )
    request = make_request(
        "long-hisparse",
        list(range(8 * HISPARSE_BLOCK_SIZE)),
        HISPARSE_BLOCK_SIZE,
        sha256,
    )

    assert (
        _allocate_scheduled(
            manager,
            request,
            num_new_tokens=HISPARSE_BLOCK_SIZE,
            full_sequence_must_fit=True,
        )
        is not None
    )


def test_cache_hit_local_and_external():
    # Regression test for #33775: when a request hits the local prefix cache
    # in one KV cache group and needs external (connector) blocks in another,
    # the external allocation of an earlier group must not evict the local
    # cache-hit blocks of a later group. Otherwise the same physical block can
    # be handed out twice, producing duplicate block IDs / ref_cnt corruption.
    block_size = 16
    kv_cache_config = make_kv_cache_config_hybrid_model(block_size, 31, 100)
    del kv_cache_config.kv_cache_groups[2:]
    req_id = "test"
    manager = make_kv_cache_manager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    top_blocks = []
    head = manager.block_pool.free_block_queue.fake_free_list_head
    for _ in range(10):
        top_blocks.append(head.next_free_block)
        head = head.next_free_block
    cache_hit = KVCacheBlocks((top_blocks[:5], top_blocks[5:]))

    manager.allocate_slots(
        make_request(req_id, [0] * (8 * block_size), block_size, sha256),
        16,
        5 * block_size,
        cache_hit,
        0,
        2 * block_size,
    )

    req_blocks = manager.get_blocks(req_id)
    req_block_ids = req_blocks.get_block_ids()
    all_block_ids = req_block_ids[0] + req_block_ids[1]
    assert len(set(all_block_ids)) == len(all_block_ids), "Block IDs are not unique"


def _take_free_blocks(manager: KVCacheManager, num_blocks: int) -> list[KVCacheBlock]:
    """Grab the first `num_blocks` blocks at the head of the free queue
    without removing them. These ref_cnt==0 blocks stand in for evictable
    cache-hit blocks left behind by a previous (e.g. preempted) request, and
    sitting at the head guarantees a later group's external `get_new_blocks`
    would contend for them on unpatched code (issue #33775)."""
    blocks: list[KVCacheBlock] = []
    head = manager.block_pool.free_block_queue.fake_free_list_head
    for _ in range(num_blocks):
        head = head.next_free_block
        blocks.append(head)
    return blocks


def _assert_no_double_allocation(manager: KVCacheManager, req_id: str) -> None:
    """No physical block may be handed out twice across groups, and every
    block referenced by the request must have a live ref_cnt."""
    block_ids = manager.get_blocks(req_id).get_block_ids()
    flat = [block_id for group in block_ids for block_id in group]
    assert len(set(flat)) == len(flat), "Block IDs are not unique across groups"
    null_id = manager.block_pool.null_block.block_id
    for block_id in flat:
        if block_id == null_id:
            continue
        assert manager.block_pool.blocks[block_id].ref_cnt >= 1, (
            f"block {block_id} referenced by the request has ref_cnt 0"
        )


def _two_phase_block_size(manager: KVCacheManager) -> int:
    return manager.kv_cache_config.kv_cache_groups[0].block_size


def _cross_group_cache_hit(
    manager: KVCacheManager,
    req_id: str,
    num_groups: int,
    local_blocks_per_group: int = 5,
    num_external_blocks: int = 2,
    num_new_blocks: int = 1,
) -> Request:
    """Allocate `req_id` with a per-group local prefix hit plus external
    (connector) computed tokens, driving the coordinator's two-phase path.
    Returns the allocated request so callers can free it (e.g. to preempt)."""
    block_size = _two_phase_block_size(manager)
    hit_blocks = _take_free_blocks(manager, num_groups * local_blocks_per_group)
    cache_hit = KVCacheBlocks(
        tuple(
            hit_blocks[i * local_blocks_per_group : (i + 1) * local_blocks_per_group]
            for i in range(num_groups)
        )
    )
    prompt_blocks = local_blocks_per_group + num_external_blocks + num_new_blocks
    request = make_request(
        req_id, [0] * (prompt_blocks * block_size), block_size, sha256
    )
    manager.allocate_slots(
        request,
        num_new_blocks * block_size,
        local_blocks_per_group * block_size,
        cache_hit,
        0,
        num_external_blocks * block_size,
    )
    return request


def _make_two_phase_manager(num_groups: int) -> KVCacheManager:
    assert num_groups in (2, 3)
    block_size = 16
    kv_cache_config = make_kv_cache_config_hybrid_model(block_size, 31, 100)
    del kv_cache_config.kv_cache_groups[num_groups:]
    return make_kv_cache_manager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )


def test_cache_hit_local_and_external_three_groups():
    # Scenario 1 (issue #33775): SWA + full attention with *three* KV cache
    # groups (1 full + 2 sliding-window). A local prefix hit in some groups
    # combined with external (connector) blocks in others must not let one
    # group's external `get_new_blocks` evict another group's not-yet-touched
    # cache-hit blocks, which would hand the same physical block out twice.
    manager = _make_two_phase_manager(num_groups=3)
    _cross_group_cache_hit(manager, "test", num_groups=3)
    _assert_no_double_allocation(manager, "test")


def test_cache_hit_local_and_external_three_groups_preempt_and_reallocate():
    # Scenario 2: the same 3-group hybrid config, but the request is preempted
    # (freed) and then reallocated. After the free, the coordinator must treat
    # the request as new again so external blocks are re-allocated, and the
    # two-phase ordering must still prevent cross-group double allocation when
    # reallocating against the now-evictable cache-hit blocks.
    manager = _make_two_phase_manager(num_groups=3)

    request = _cross_group_cache_hit(manager, "test", num_groups=3)
    _assert_no_double_allocation(manager, "test")

    # Preempt: free the request; its blocks return to the pool (full ones stay
    # cached/evictable) and the coordinator forgets it.
    manager.free(request)
    assert manager.get_blocks("test").get_block_ids() == ([], [], [])

    # Reallocate the same request id against fresh cache-hit blocks taken from
    # the current free-queue head, mirroring a preempted request being
    # scheduled again. Because the request is no longer known, the coordinator
    # re-arms `is_new_request` and re-runs external allocation, which must still
    # not double-allocate across groups.
    _cross_group_cache_hit(manager, "test", num_groups=3)
    _assert_no_double_allocation(manager, "test")
    assert manager.get_blocks("test").get_block_ids() != ([], [], [])


def test_cache_hit_local_and_external_two_groups_preempt_and_reallocate():
    # Scenario 3: the minimal 2-group hybrid config (1 full + 1 sliding-window)
    # exercised through the same preempt -> reallocate cycle as scenario 2.
    manager = _make_two_phase_manager(num_groups=2)

    request = _cross_group_cache_hit(manager, "test", num_groups=2)
    _assert_no_double_allocation(manager, "test")

    manager.free(request)
    assert manager.get_blocks("test").get_block_ids() == ([], [])

    _cross_group_cache_hit(manager, "test", num_groups=2)
    _assert_no_double_allocation(manager, "test")
    assert manager.get_blocks("test").get_block_ids() != ([], [])


def test_swa_free_split_keeps_cached_tail_ahead_of_scratch():
    """Dense retention: freeing an SWA request must place its
    uncached scratch blocks at the front of the free queue (recycled first)
    and keep its cached checkpoint blocks at the back (retained for prefix
    hits). This split is always-on, independent of the retention interval."""
    block_size = 8
    kv_cache_config = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer1"],
                AttentionSpec(
                    block_size=4 * block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(
                ["layer2"],
                _swa_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=block_size,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    token_ids = [i for i in range(16) for _ in range(block_size)]
    req = make_request("0", token_ids, block_size, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(req)
    blocks = manager.allocate_slots(
        req,
        len(token_ids),
        len(computed_blocks.blocks[0]) * block_size,
        computed_blocks,
    )
    assert blocks is not None

    swa_manager = manager.coordinator.single_type_managers[1]
    null_block = manager.block_pool.null_block
    cached_ids: set[int] = set()
    uncached_ids: set[int] = set()
    cached_hash_indices: list[int] = []
    for i, block in enumerate(swa_manager.req_to_blocks[req.request_id]):
        if block is null_block:
            continue
        if block.block_hash is None:
            uncached_ids.add(block.block_id)
        else:
            cached_ids.add(block.block_id)
            cached_hash_indices.append(i)
    # The dense default mask caches only the per-segment tails, so a 16-block
    # SWA prompt must produce a mix of retained and scratch blocks.
    assert cached_ids, "expected some retained (cached) SWA tail blocks"
    assert uncached_ids, "expected some scratch (uncached) SWA blocks"

    manager.free(req)

    order = [
        b.block_id for b in manager.block_pool.free_block_queue.get_all_free_blocks()
    ]
    pos = {bid: i for i, bid in enumerate(order)}
    # Every scratch block is recycled before every retained block.
    assert max(pos[bid] for bid in uncached_ids) < min(pos[bid] for bid in cached_ids)
    # The retained tails survive the free and still serve a prefix-cache hit.
    for i in cached_hash_indices:
        assert (
            manager.block_pool.get_cached_block(
                req.block_hashes[i], kv_cache_group_ids=[1]
            )
            is not None
        )


def _make_pure_swa_manager(block_size, sliding_window, num_blocks=100, **kwargs):
    """Single sliding-window group (UnitaryKVCacheCoordinator)."""
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer"],
                _swa_layer(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=sliding_window,
                ),
            ),
        ],
    )
    return make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        **kwargs,
    )


def test_pure_swa_retention_interval_caches_sparse_tails():
    """Sparse retention must work for a pure-SWA single-group model, not just
    hybrid models: only the per-interval tails plus the latest replay tail are
    cached, and a replay still hits the latest replayable boundary."""
    block_size = 16
    manager = _make_pure_swa_manager(
        block_size, sliding_window=block_size, retention_interval=64
    )
    assert type(manager.coordinator).__name__ == "UnitaryKVCacheCoordinator"

    token_ids = [i for i in range(16) for _ in range(block_size)]
    req = make_request("0", token_ids, block_size, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(req)
    blocks = manager.allocate_slots(
        req,
        len(token_ids),
        len(computed_blocks.blocks[0]) * block_size,
        computed_blocks,
    )
    assert blocks is not None

    pool = manager.block_pool
    cached = {
        i
        for i in range(16)
        if pool.get_cached_block(req.block_hashes[i], kv_cache_group_ids=[0])
        is not None
    }
    # per_segment = 64 / 16 = 4, need = cdiv(16-1, 16) = 1 -> segment tails at
    # i%4==3 -> {3,7,11,15}; latest replay boundary (255//16*16 = 240) -> tail
    # block 14. Crucially this is a strict subset of all 16 blocks: retention
    # is actually sparse for pure SWA (not silently dense).
    assert cached == {3, 7, 11, 14, 15}

    # A replay of the same prompt hits the latest replayable boundary (240).
    replay = make_request("1", token_ids, block_size, sha256)
    _, num_computed, _ = manager.get_computed_blocks(replay)
    assert num_computed == 240


def test_pure_swa_retention_latest_only():
    """`=0` on a pure-SWA model keeps only the replay-boundary tails."""
    block_size = 16
    manager = _make_pure_swa_manager(
        block_size, sliding_window=block_size, retention_interval=0
    )

    token_ids = [i for i in range(16) for _ in range(block_size)]
    req = make_request("0", token_ids, block_size, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(req)
    blocks = manager.allocate_slots(
        req,
        len(token_ids),
        len(computed_blocks.blocks[0]) * block_size,
        computed_blocks,
    )
    assert blocks is not None

    pool = manager.block_pool
    cached = {
        i
        for i in range(16)
        if pool.get_cached_block(req.block_hashes[i], kv_cache_group_ids=[0])
        is not None
    }
    # No segment tails (interval 0); only the replay-boundary tails: a resend
    # resumes at 255 -> 240 (block 14), an extension at 256 (block 15).
    assert cached == {14, 15}

    replay = make_request("1", token_ids, block_size, sha256)
    _, num_computed, _ = manager.get_computed_blocks(replay)
    assert num_computed == 240


def test_pure_swa_dense_retention_caches_all():
    """With retention set to `None`, a pure-SWA model keeps dense behavior:
    every block boundary is a potential hit, so all blocks are cached."""
    block_size = 16
    manager = _make_pure_swa_manager(block_size, sliding_window=block_size)

    token_ids = [i for i in range(16) for _ in range(block_size)]
    req = make_request("0", token_ids, block_size, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(req)
    blocks = manager.allocate_slots(
        req,
        len(token_ids),
        len(computed_blocks.blocks[0]) * block_size,
        computed_blocks,
    )
    assert blocks is not None

    pool = manager.block_pool
    cached = {
        i
        for i in range(16)
        if pool.get_cached_block(req.block_hashes[i], kv_cache_group_ids=[0])
        is not None
    }
    assert cached == set(range(16))


def test_mamba_reachable_block_mask_sparsifies_retention():
    """Mamba state-snapshot retention: with a configured retention interval,
    the manager keeps one cached state per interval-sized segment (plus the
    latest replay boundary) instead of a snapshot per block, which is what
    lets a small attention block_size avoid Mamba dominating the KV pool."""
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    block_size = 16
    spec = _mamba_layer(
        block_size=block_size,
        shapes=(1, 1),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )

    def retained(retention_interval, num_prompt_tokens=256, end_block=16):
        m = MambaManager.reachable_block_mask(
            start_block=0,
            end_block=end_block,
            alignment_tokens=block_size,
            block_size=spec.spec.block_size,
            manager_config=spec.manager_config,
            retention_interval=retention_interval,
            reachable_boundaries=(num_prompt_tokens - 1,),
        )
        return None if m is None else {i for i, v in enumerate(m) if v}

    # Dense retention (None) -> no mask, every block cached.
    assert retained(None) is None
    # interval 0 -> only the latest replay boundary (block 14).
    assert retained(0) == {14}
    # Any non-zero interval is rejected for Mamba.
    for invalid in (block_size, 64, -block_size):
        with pytest.raises(ValueError, match="must be 0 or None"):
            retained(invalid)


def test_mamba_reachable_block_mask_pins_shared_prefix():
    """A Marconi-detected shared prefix (`shared_prefix_boundary`) lands before
    `num_prompt` so the replay-boundary rule alone would drop it. The mask must
    pin the single state block ending on that boundary so sparse retention does
    not defeat cross-request shared-prefix reuse."""
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    block_size = 16
    spec = _mamba_layer(
        block_size=block_size,
        shapes=(1, 1),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )

    def retained(retention_interval, shared_prefix_boundary, end_block=16):
        boundaries = [255]  # replay boundary (num_prompt 256 - 1)
        if shared_prefix_boundary:
            boundaries.append(shared_prefix_boundary)
        m = MambaManager.reachable_block_mask(
            start_block=0,
            end_block=end_block,
            alignment_tokens=block_size,
            block_size=spec.spec.block_size,
            manager_config=spec.manager_config,
            retention_interval=retention_interval,
            reachable_boundaries=boundaries,
        )
        return None if m is None else {i for i, v in enumerate(m) if v}

    # interval 0 keeps only replay boundary 14; the shared prefix at token 96
    # (state block 96//16 - 1 = 5) is now pinned too.
    assert retained(0, 96) == {5, 14}
    # A non-aligned boundary floors to the enclosing aligned boundary.
    assert retained(0, 100) == {5, 14}
    # Dense retention ignores the hint (nothing to sparsify).
    assert retained(None, 96) is None
    # Out-of-range boundary is a no-op (only replay 14 remains).
    assert retained(0, 16 * block_size * 2) == {14}
    # No boundary given -> unchanged replay-only behavior.
    assert retained(0, 0) == {14}
    assert retained(0, None) == {14}


def test_mamba_align_siblings_hit_committed_boundary_in_one_step():
    """Requests that hit a Mamba state committed in an earlier step must not
    defer each other. Re-caching that boundary through the prompt-tail path
    used to mark its hash as cached in the current step, so every sibling
    sharing the boundary was refused until the next step and siblings ran one
    per engine step (e.g. many reads over one shared prompt)."""
    block_size = 16
    manager = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(block_size, 200, ["full", "mamba"]),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )
    shared = [7] * (2 * block_size)

    # Step 1: the producer prefills up to the end of the shared prefix, which
    # commits the Mamba state at that block boundary.
    manager.new_step_starts()
    producer = make_request("p", shared + [50] * 8, block_size, sha256)
    blocks, num_computed, _ = manager.get_computed_blocks(producer)
    assert num_computed == 0
    assert manager.allocate_slots(producer, 2 * block_size, num_computed, blocks)
    producer.num_computed_tokens = 2 * block_size

    # Step 2: the producer finishes its prompt, and siblings that share the
    # committed boundary are all admitted in the same step.
    manager.new_step_starts()
    assert manager.allocate_slots(producer, 8) is not None
    for i, tail in enumerate((60, 70, 80)):
        sibling = make_request(f"s{i}", shared + [tail] * 8, block_size, sha256)
        blocks, num_computed, _ = manager.get_computed_blocks(sibling)
        assert num_computed == 2 * block_size
        new_blocks = manager.allocate_slots(
            sibling, len(sibling.all_token_ids) - num_computed, num_computed, blocks
        )
        assert new_blocks is not None, f"sibling {i} was deferred"


def test_mamba_shared_prefix_reuse_under_zero_retention():
    """Full cross-request Marconi flow: a partial shared prefix cached by the
    detecting request must stay reusable by a later request under
    `prefix_cache_retention_interval=0`. Without the pin the junction is
    masked out and the later request misses; with it (and under dense) the reuse
    is preserved."""
    block_size = 16

    def last_req_hit(retention, pin):
        manager = make_kv_cache_manager(
            _make_hybrid_kv_cache_config(block_size, 200, ["full", "mamba"]),
            max_model_len=8192,
            enable_caching=True,
            hash_block_size=block_size,
            retention_interval=retention,
        )
        shared = [7 for _ in range(2 * block_size)]  # 2-block shared prefix

        def distinct(v):
            return [v for _ in range(2 * block_size)]

        # req0 primes the shared prefix's (dense) attention cache; align-mode
        # Mamba keeps only its own tail, not the shared-prefix junction.
        req0 = make_request("0", shared + distinct(50), block_size, sha256)
        cb, nc, _ = manager.get_computed_blocks(req0)
        manager.allocate_slots(req0, len(req0.all_token_ids), nc, cb)

        # req1 detects the shared prefix (attn hit, Mamba lag) and, via the
        # Marconi chunk, caches the junction's Mamba state.
        req1 = make_request("1", shared + distinct(60), block_size, sha256)
        cb, nc, boundary = manager.get_computed_blocks(req1)
        assert boundary == 2 * block_size  # junction detected at 2 shared blocks
        if pin:
            req1.shared_prefix_boundary = boundary
        # Simulate the Marconi chunk: schedule up to the junction (boundary - nc).
        manager.allocate_slots(req1, boundary - nc, nc, cb)

        # req2 shares the same prefix: does it reuse the cached junction?
        req2 = make_request("2", shared + distinct(70), block_size, sha256)
        _, nc2, _ = manager.get_computed_blocks(req2)
        return nc2

    # Dense retains the junction -> reuse works (baseline ceiling).
    assert last_req_hit(retention=None, pin=False) == 2 * block_size
    # retention=0 without the pin masks the junction out -> reuse lost (the bug).
    assert last_req_hit(retention=0, pin=False) == 0
    # retention=0 with the pin keeps the junction -> reuse restored.
    assert last_req_hit(retention=0, pin=True) == 2 * block_size


@pytest.mark.parametrize("lookahead", [0, 1])
def test_mamba_sparse_retention_caches_decode_resume_state_on_free(lookahead):
    """Sparse retention caches only the latest decode-crossed Mamba state, once
    the request is freed, so the next turn replaying the output hits there."""
    block_size = 16
    kv_cache_config = _make_hybrid_kv_cache_config(block_size, 200, ["full", "mamba"])
    # Lookahead hashes come with MTP, which also reserves speculative blocks.
    _replace_group(kv_cache_config, 1, num_speculative_blocks=lookahead)
    manager = make_kv_cache_manager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=0,
        num_hash_lookahead_tokens=lookahead,
    )

    prompt = [i for i in range(3) for _ in range(block_size)] + [3] * 4
    req0 = make_request(
        "0", prompt, block_size, sha256, num_hash_lookahead_tokens=lookahead
    )
    for chunk_end in (16, 32, 48, 52):
        blocks = manager.allocate_slots(
            req0,
            chunk_end - req0.num_computed_tokens,
            num_lookahead_tokens=lookahead,
        )
        assert blocks is not None
        req0.num_computed_tokens = chunk_end
    # Decode crosses boundaries 64, 80 and 96.
    for token in range(100, 156):
        req0.append_output_token_ids(token)
        blocks = manager.allocate_slots(req0, 1, num_lookahead_tokens=lookahead)
        assert blocks is not None
        req0.num_computed_tokens += 1

    pool = manager.block_pool

    def cached_mamba_blocks() -> set[int]:
        return {
            i
            for i, block_hash in enumerate(req0.block_hashes)
            if pool.get_cached_block(block_hash, kv_cache_group_ids=[1])
        }

    # Block 2 holds the replay boundary (51 -> 48); block 5 the state at 96.
    assert cached_mamba_blocks() == {2}
    manager.free(req0)
    assert cached_mamba_blocks() == {2, 5}

    req1 = make_request(
        "1",
        list(req0.all_token_ids) + [7] * 20,
        block_size,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    computed_blocks, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert num_computed_tokens == 6 * block_size
    assert [len(blocks) for blocks in computed_blocks.blocks] == [6, 6]


@pytest.mark.parametrize("lookahead", [0, 1])
@pytest.mark.parametrize("fa_block_size,dcp", [(16, 1), (16, 8), (128, 1)])
def test_mamba_decode_retains_only_latest_common_boundary(
    fa_block_size, dcp, lookahead
):
    """A replay reaches the last full attention boundary after newer, unusable
    Mamba boundaries were crossed, without holding their intermediate states."""
    mamba_block_size, hash_block_size = 16, 4
    config = _make_hybrid_kv_cache_config(16, 200, ["full", "mamba"])
    _replace_group(config, 0, block_size=fa_block_size)
    _replace_group(config, 1, num_speculative_blocks=lookahead)
    alignment = lcm(fa_block_size * dcp, mamba_block_size)
    manager = make_kv_cache_manager(
        config,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=hash_block_size,
        scheduler_block_size=alignment,
        dcp_world_size=dcp,
        retention_interval=0,
        num_hash_lookahead_tokens=lookahead,
    )
    req0 = make_request(
        "0",
        list(range(52)),
        hash_block_size,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    for chunk_end in (16, 32, 48, 52):
        assert (
            manager.allocate_slots(
                req0,
                chunk_end - req0.num_computed_tokens,
                num_lookahead_tokens=lookahead,
            )
            is not None
        )
        req0.num_computed_tokens = chunk_end

    peak = 0
    for token in range(1000, 1477):
        req0.append_output_token_ids(token)
        assert manager.allocate_slots(req0, 1, num_lookahead_tokens=lookahead)
        req0.num_computed_tokens += 1
        held = manager.get_blocks(req0.request_id).blocks[1]
        peak = max(peak, sum(not block.is_null for block in held))
        assert peak <= 3 + lookahead
    resume = req0.num_computed_tokens // alignment * alignment
    manager.free(req0)

    req1 = make_request(
        "1",
        list(req0.all_token_ids) + [7] * 20,
        hash_block_size,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    assert manager.get_computed_blocks(req1)[1] == resume
    assert peak == (2 if alignment == mamba_block_size else 3) + lookahead
    assert req0.num_computed_tokens - resume < alignment
    assert all(block.ref_cnt == 0 for block in manager.block_pool.blocks)

    changed = list(req0.all_token_ids)
    changed[52] = 8
    divergent = make_request(
        "divergent",
        changed + [7] * 20,
        hash_block_size,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    assert manager.get_computed_blocks(divergent)[1] == 48


@pytest.mark.parametrize(
    "attn_block_size,dcp,retention_interval,expected_blocks",
    [
        (16, 1, 0, 3),
        (16, 8, 0, 4),
        (128, 1, 0, 4),
        (16, 8, None, 3),
        (128, 1, None, 3),
    ],
)
def test_mamba_decode_common_boundary_capacity_reservation(
    attn_block_size, dcp, retention_interval, expected_blocks
):
    """Only mismatched-grid sparse retention reserves an extra Mamba state
    beyond the current, previous and retained checkpoint states."""
    config = _make_hybrid_kv_cache_config(16, 200, ["full", "mamba"])
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=attn_block_size,
            prefix_cache_retention_interval=retention_interval,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
    )
    mamba_group = config.kv_cache_groups[1]
    assert (
        mamba_group.max_allocated_blocks_per_request(
            vllm_config  # type: ignore[arg-type]
        )
        == expected_blocks
    )


def test_mamba_decode_free_skips_null_common_boundary_without_empty_event():
    """A resumed prefill that skips past a common boundary leaves a null slot
    there; freeing the request must not emit an empty BlockStored event."""
    config = _make_hybrid_kv_cache_config(16, 200, ["full", "mamba"])
    _replace_group(config, 0, block_size=64)
    manager = make_kv_cache_manager(
        config,
        max_model_len=1024,
        enable_caching=True,
        enable_kv_cache_events=True,
        hash_block_size=16,
        scheduler_block_size=64,
        retention_interval=0,
    )
    # Preempted request replaying 50 prompt + 50 output tokens in one pass.
    req = make_request("0", list(range(50)), 16, sha256)
    for token in range(1000, 1050):
        req.append_output_token_ids(token)
    assert manager.allocate_slots(req, 99) is not None
    req.num_computed_tokens = 99
    # Block index 3 (ending at common boundary 64) was skipped during prefill.
    assert manager.get_blocks(req.request_id).blocks[1][3].is_null
    manager.take_events()

    manager.free(req)
    stored = [e for e in manager.take_events() if isinstance(e, BlockStored)]
    assert stored == []
    assert all(block.ref_cnt == 0 for block in manager.block_pool.blocks)


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_mamba_decode_resume_skips_off_boundary_checkpoint_block(async_scheduling):
    """A resumed prefill over [0, 95) runs in one pass with prompt=50. Under
    retention_interval=0, neither the skipped block-0 end (64) nor the
    transient resumed position (80) may be cached; only the reusable prompt
    replay checkpoint (48) is exported into a detached block."""
    hash_block_size, mamba_block_size = 16, 64
    kv_cache_config = _make_hybrid_kv_cache_config(
        hash_block_size, 100, ["full", "mamba"]
    )
    _replace_group(
        kv_cache_config,
        1,
        block_size=mamba_block_size,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=hash_block_size,
    )
    manager = make_kv_cache_manager(
        kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
        retention_interval=0,
    )
    # A preempted request: 50 prompt tokens, then 45 output tokens to replay.
    req = make_request("0", list(range(50)), hash_block_size, sha256)
    for token in range(1000, 1045):
        req.append_output_token_ids(token)

    # Mirror the scheduler: a step is scheduled, then its output arrives.
    def schedule(num_new_tokens: int) -> int:
        manager.new_step_starts()
        assert manager.allocate_slots(req, num_new_tokens) is not None
        req.num_computed_tokens += num_new_tokens
        req.num_in_flight_tokens += num_new_tokens
        return num_new_tokens

    def finish(num_scheduled_tokens: int) -> None:
        req.num_in_flight_tokens -= num_scheduled_tokens
        req.append_output_token_ids(7)

    resumed_prefill = schedule(95)
    if async_scheduling:
        # The next step is scheduled before the resumed prefill finishes.
        decode = schedule(1)
        finish(resumed_prefill)
        schedule(1)
        finish(decode)
    else:
        finish(resumed_prefill)
        schedule(1)
    manager.free(req)

    # The state at 64 was never computed and the one at 80 is transient, so
    # neither is cached; only the reusable prompt replay checkpoint at 48 is
    # exported into a detached block.
    assert manager.block_pool.get_cached_block(req.block_hashes[3], [1]) is None
    assert manager.block_pool.get_cached_block(req.block_hashes[4], [1]) is None
    probe = make_request("probe", req.all_token_ids[:96], hash_block_size, sha256)
    _, num_hit_tokens, _ = manager.get_computed_blocks(probe)
    assert num_hit_tokens == 48


@pytest.mark.skip_global_cleanup
def test_swa_reachable_block_mask_final_partial_segment():
    """Only a final SWA horizon makes its incomplete segment tail reachable."""
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    spec = _swa_layer(
        block_size=4,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=16,
    )
    start_block = 243
    end_block = 250

    def reachable_blocks(final_segment_end_block: int) -> set[int]:
        mask = SlidingWindowManager.reachable_block_mask(
            start_block=start_block,
            end_block=end_block,
            alignment_tokens=36,
            block_size=spec.spec.block_size,
            manager_config=spec.manager_config,
            final_segment_end_block=final_segment_end_block,
        )
        assert mask is not None
        return {start_block + i for i, reachable in enumerate(mask) if reachable}

    assert reachable_blocks(300) == {248, 249}
    assert reachable_blocks(250) == {246, 247, 248, 249}


def test_swa_reachable_block_mask_pins_shared_prefix():
    """SWA analog of the Mamba pin: the shared-prefix junction must keep the
    `need`-block sliding-window tail ending on that boundary (not a single
    block), so a windowed hit can land there under sparse retention."""
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    block_size = 16

    def retained(retention, boundary, window, end_block=16):
        spec = _swa_layer(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            sliding_window=window,
        )
        boundaries = [255]  # replay boundary (num_prompt 256 - 1)
        if boundary:
            boundaries.append(boundary)
        m = SlidingWindowManager.reachable_block_mask(
            start_block=0,
            end_block=end_block,
            alignment_tokens=block_size,
            block_size=spec.spec.block_size,
            manager_config=spec.manager_config,
            retention_interval=retention,
            reachable_boundaries=boundaries,
        )
        return None if m is None else {i for i, v in enumerate(m) if v}

    # window == block_size -> need = cdiv(15, 16) = 1: single-block tail (like
    # Mamba). Junction at token 96 -> block 5; replay boundary -> block 14.
    assert retained(0, 96, block_size) == {5, 14}
    # window == 3 * block_size -> need = cdiv(47, 16) = 3: the junction keeps a
    # 3-block WINDOW {3,4,5} (the SWA distinction), plus replay window {12,13,14}.
    assert retained(0, 96, 3 * block_size) == {3, 4, 5, 12, 13, 14}
    # Coexists with segment tails (interval 64, need=1): {3,7,11,15} + replay 14
    # + junction 5.
    assert retained(64, 96, block_size) == {3, 5, 7, 11, 14, 15}
    # Dense (all blocks reachable) ignores the hint.
    assert retained(None, 96, block_size) is None
    # No boundary -> unchanged replay-only behavior.
    assert retained(0, 0, block_size) == {14}


def test_swa_reachable_block_mask_with_dcp_scaling():
    """DCP shards each block's KV across ranks, scaling the effective block size.
    Verify that dcp_world_size > 1 scales block size in reachability calculations,
    producing different masks than dcp_world_size=1."""
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    block_size = 16
    sliding_window = 32  # need = cdiv(31, 16) = 2

    def get_mask(dcp_world_size):
        spec = _swa_layer(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            sliding_window=sliding_window,
        )
        m = SlidingWindowManager.reachable_block_mask(
            start_block=0,
            end_block=16,
            alignment_tokens=64,  # alignment constraint
            block_size=spec.spec.block_size,
            manager_config=spec.manager_config,
            retention_interval=64,  # sparse: 1 state per 64-token segment
            reachable_boundaries=(255,),
            dcp_world_size=dcp_world_size,
        )
        return None if m is None else {i for i, v in enumerate(m) if v}

    # With dcp_world_size=1: effective block_size = 16
    # per_segment = 64 // 16 = 4 blocks per segment
    # need = 2, so 2 < 4 -> sparse retention with coarser granularity
    mask_no_dcp = get_mask(dcp_world_size=1)

    # With dcp_world_size=2: effective block_size = 32
    # per_segment = 64 // 32 = 2 blocks per segment
    # need = 2, so 2 >= 2 -> different retention granularity
    mask_with_dcp = get_mask(dcp_world_size=2)

    # DCP scaling changes block_size, altering segment granularity
    assert mask_no_dcp is not None
    assert mask_with_dcp is not None
    # Different DCP world sizes should produce different masks
    assert mask_no_dcp != mask_with_dcp, (
        "DCP scaling should change retention granularity"
    )


@pytest.mark.parametrize(
    "block_size,dcp_world_size,alignment_tokens",
    [
        (16, 1, 24),  # 24 % 16 != 0
        (16, 3, 64),  # effective block_size 48; 64 % 48 != 0
    ],
)
def test_swa_reachable_block_mask_sub_block_alignment_is_dense(
    block_size, dcp_world_size, alignment_tokens
):
    """The mask is block-granular, so a sub-block alignment_tokens (not a
    multiple of the DCP-scaled block size) cannot be represented exactly. This
    happens for hybrid offloading (e.g. Gemma), where alignment_tokens is the
    full-attention chunk size and need not divide the SWA block size. The mask
    must fall back to dense (None) rather than raise."""
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    spec = _swa_layer(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=32,
    )

    mask = SlidingWindowManager.reachable_block_mask(
        start_block=0,
        end_block=16,
        alignment_tokens=alignment_tokens,
        block_size=spec.spec.block_size,
        manager_config=spec.manager_config,
        retention_interval=alignment_tokens,
        reachable_boundaries=(),
        dcp_world_size=dcp_world_size,
    )
    assert mask is None


def test_mamba_reachable_block_mask_ignores_dcp():
    """Mamba uses TP, not DCP: each rank holds the full recurrent state, so a
    state block spans the group block_size tokens regardless of DCP. The
    mask must not scale by dcp_world_size, so retention granularity is
    identical for any DCP world size."""
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    spec = _mamba_layer(
        block_size=16,
        shapes=(1, 1),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )

    def get_mask(dcp_world_size):
        m = MambaManager.reachable_block_mask(
            start_block=0,
            end_block=16,
            alignment_tokens=64,
            block_size=spec.spec.block_size,
            manager_config=spec.manager_config,
            retention_interval=0,
            reachable_boundaries=(255,),
            dcp_world_size=dcp_world_size,
        )
        return None if m is None else {i for i, v in enumerate(m) if v}

    # block_size stays 16 regardless of DCP: boundary 192 -> block 11.
    mask_no_dcp = get_mask(dcp_world_size=1)
    assert mask_no_dcp == {11}
    assert get_mask(dcp_world_size=2) == mask_no_dcp
    assert get_mask(dcp_world_size=16) == mask_no_dcp


def test_swa_shared_prefix_reuse_under_zero_retention():
    """Pinning a shared-prefix junction preserves its SWA window under retention=0."""
    block_size = 16

    def last_req_hit(retention, pin):
        config = _make_hybrid_kv_cache_config(
            block_size, 200, ["full", "sliding_window"]
        )
        manager = make_kv_cache_manager(
            config,
            max_model_len=8192,
            enable_caching=True,
            hash_block_size=block_size,
            retention_interval=retention,
        )
        shared = [7 for _ in range(4 * block_size)]  # 4-block shared prefix

        def distinct(v):
            return [v for _ in range(4 * block_size)]

        # req0 primes the (dense) full-attention cache; SWA under RET=0 keeps
        # only its own replay window, not the shared-prefix boundary.
        req0 = make_request("0", shared + distinct(50), block_size, sha256)
        cb, nc, _ = manager.get_computed_blocks(req0)
        manager.allocate_slots(req0, len(req0.all_token_ids), nc, cb)

        # req1 detects the shared prefix (full-attn hit, SWA lag). No chunk for
        # SWA -- the pin fires during normal prefill.
        req1 = make_request("1", shared + distinct(60), block_size, sha256)
        cb, nc, boundary = manager.get_computed_blocks(req1)
        if retention == 0:
            assert boundary == 4 * block_size  # junction detected when SWA lags
        if pin and boundary:
            req1.shared_prefix_boundary = boundary
        manager.allocate_slots(req1, len(req1.all_token_ids), nc, cb)

        # req2 shares the same prefix: does its SWA window reuse the junction?
        req2 = make_request("2", shared + distinct(70), block_size, sha256)
        _, nc2, _ = manager.get_computed_blocks(req2)
        return nc2

    expected = 4 * block_size
    # Dense keeps every SWA tail -> reuse works (ceiling).
    assert last_req_hit(retention=None, pin=False) == expected
    # retention=0 without the pin drops the junction window -> reuse lost.
    assert last_req_hit(retention=0, pin=False) == 0
    # retention=0 with the pin keeps the junction window -> reuse restored.
    assert last_req_hit(retention=0, pin=True) == expected


def test_device_eviction_keeps_host_prefix():
    """Device eviction must not target a same-numbered host block."""
    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    request = make_request("producer", list(range(64)), HISPARSE_BLOCK_SIZE, sha256)
    assert _allocate_scheduled(manager, request, 64) is not None
    _publish_hisparse_pages(manager)
    host, indexer, _, _ = manager.get_blocks(request.request_id).blocks
    device_block = indexer[0]
    host_block = host[0]
    assert device_block.block_id == host_block.block_id
    manager.free(request)
    assert host_block.block_hash is not None and device_block.block_hash is not None
    manager.evict_blocks({device_block.block_id})
    assert device_block.block_hash is None, (
        "Device eviction left the indexer prefix cached"
    )
    assert host_block.block_hash is not None, (
        "Device eviction invalidated unrelated host KV"
    )


def test_get_unhashed_block_ids_all_groups():
    """Unhashed, non-null block ids are reported per KV cache group.
    A group with no unhashed blocks reports an empty list, not a missing entry.
    """

    def hashed(block_id: int, group_id: int) -> KVCacheBlock:
        block = KVCacheBlock(block_id=block_id)
        block.set_block_hash(make_block_hash_with_group_id(BlockHash(b"h"), group_id))
        return block

    blocks = KVCacheBlocks(
        (
            [
                KVCacheBlock(block_id=1),  # unhashed
                hashed(2, group_id=0),  # cached
                KVCacheBlock(block_id=3, is_null=True),  # null padding
                KVCacheBlock(block_id=4),  # unhashed
            ],
            # No unhashed blocks in this group.
            [hashed(5, group_id=1), KVCacheBlock(block_id=6, is_null=True)],
        )
    )

    assert blocks.get_unhashed_block_ids_all_groups() == [[1, 4], []]


def test_full_report_with_dcp_uses_effective_block_size():
    """Full KV cache report must use the DCP-effective block size when
    emitting BlockStored events for cached prefix blocks. Using the raw
    physical page size triggers an assertion in resolve_block_hashes()
    because hash blocks are sized at physical * dcp_world_size."""
    physical_block_size = 64
    dcp_size = 8
    effective_block_size = physical_block_size * dcp_size

    manager = make_kv_cache_manager(
        make_kv_cache_config(physical_block_size, num_blocks=8),
        max_model_len=8192,
        scheduler_block_size=effective_block_size,
        hash_block_size=effective_block_size,
        enable_caching=True,
        enable_kv_cache_events=True,
        dcp_world_size=dcp_size,
    )

    token_ids = list(range(2 * effective_block_size))

    # Prime the cache with a request.
    prime = make_request("prime", token_ids, effective_block_size, sha256)
    assert manager.allocate_slots(prime, len(token_ids)) is not None
    prime_events = [e for e in manager.take_events() if isinstance(e, BlockStored)]
    assert len(prime_events) > 0
    prime_hashes = prime_events[0].block_hashes
    manager.free(prime)

    # Trigger the full report path with a prefix-hitting request.
    trigger = make_request("trigger", token_ids, effective_block_size, sha256)
    trigger.kv_cache_report_mode = "full"

    # Before the fix this raised AssertionError in resolve_block_hashes().
    manager.get_computed_blocks(trigger)

    events = manager.take_events()
    stored_events = [e for e in events if isinstance(e, BlockStored)]
    assert len(stored_events) > 0
    for event in stored_events:
        assert event.block_size == effective_block_size
        # Announced hashes for the reused prefix must match the hashes that
        # were stored when the prefix was first cached. Hits stop at
        # num_tokens - 1, so only complete prefix blocks are reported.
        assert event.block_hashes == prime_hashes[: len(event.block_hashes)]
        assert len(event.block_hashes) >= 1


@pytest.mark.parametrize("prompt_len", [1, 2, 3, 4, 5])
def test_short_prompt_with_multi_token_lookahead_has_no_partial_hit(prompt_len):
    manager = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(8, 32, ["full", "mamba"]),
        max_model_len=64,
        enable_caching=True,
        hash_block_size=2,
        num_hash_lookahead_tokens=4,
    )
    request = make_request(
        "short", list(range(prompt_len)), 2, sha256, num_hash_lookahead_tokens=4
    )
    assert manager.allocate_slots(request, prompt_len) is not None
    manager.free(request)
    _, hit, _ = manager.get_computed_blocks(request)
    assert hit == 0


def test_estimate_cached_tokens_tracks_hashed_prefix_of_each_group():
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config_hybrid_model(
            block_size, num_blocks=50, sliding_window_blocks=2
        ),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )
    token_ids = list(range(4 * block_size + 1))
    request = make_request("0", token_ids, block_size, sha256)
    assert (
        manager.allocate_slots(request, len(token_ids), delay_cache_blocks=True)
        is not None
    )
    assert manager.estimate_cached_tokens(request) == 0

    # The block table has an unhashed tail.
    manager.cache_blocks(request, 2 * block_size)
    assert manager.estimate_cached_tokens(request) == 2 * block_size

    manager.cache_blocks(request, 4 * block_size)
    assert manager.estimate_cached_tokens(request) == 4 * block_size

    # Evicting one group's last hashed block lowers the estimate to that group's.
    full_attention_blocks = manager.get_blocks(request.request_id).blocks[0]
    manager.block_pool.evict_blocks({full_attention_blocks[3].block_id})
    assert manager.estimate_cached_tokens(request) == 3 * block_size


def _run_mamba_finished_request(
    manager: KVCacheManager, request: Request, chunk_ends: list[int]
) -> int:
    blocks, hit, junction = manager.get_computed_blocks(request)
    request.shared_prefix_boundary = junction
    num_computed = hit
    prefix_hit: tuple = (hit, blocks)
    for end in chunk_ends:
        manager.new_step_starts()
        assert manager.allocate_slots(request, end - num_computed, *prefix_hit)
        prefix_hit = ()
        request.num_computed_tokens = num_computed = end
    request.status = RequestStatus.FINISHED_STOPPED
    manager.free(request)
    return hit


def test_mamba_deprioritize_superseded_state():
    """States two or more turns behind the latest tip are deprioritized across
    all Mamba groups (evicted after uncached blocks but before normal
    LRU-cached blocks), while the immediate predecessor stays in normal LRU as
    a rollback fallback."""
    block_size = 16
    manager = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(block_size, 60, ["full", "mamba", "mamba"]),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=0,
    )
    older = make_request("o", [9] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, older, [32, 40]) == 0
    turn1 = make_request("t1", [1] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, turn1, [32, 40]) == 0
    turn2 = make_request("t2", [1] * 40 + [2] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, turn2, [64, 80]) == 32

    pool = manager.block_pool
    # After turn2, turn1 is the immediate predecessor fallback and must stay
    # behind older's blocks in normal LRU order (not deprioritized yet).
    free_blocks = pool.free_block_queue.get_all_free_blocks()
    t1_block = pool.get_cached_block(turn1.block_hashes[1], [1])
    older_block = pool.get_cached_block(older.block_hashes[1], [1])
    assert t1_block is not None and older_block is not None
    assert free_blocks.index(t1_block[0]) > free_blocks.index(older_block[0])

    # A third turn makes turn1 two turns behind (superseded) and promotes turn2
    # to the one-turn fallback.
    turn3 = make_request("t3", [1] * 40 + [2] * 40 + [3] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, turn3, [112, 120]) == 80

    free_blocks = pool.free_block_queue.get_all_free_blocks()
    num_uncached = sum(b.block_hash is None for b in free_blocks)
    assert num_uncached > 0

    # Consuming all uncached blocks keeps the deprioritized states alive.
    pool.get_new_blocks(num_uncached)
    assert pool.get_cached_block(turn1.block_hashes[1], [1, 2]) is not None

    # The first 2 cached evictions take turn1's superseded states across both
    # Mamba groups while keeping turn2's fallback and older's prefix intact.
    pool.get_new_blocks(2)
    assert pool.get_cached_block(turn1.block_hashes[1], [1]) is None
    assert pool.get_cached_block(turn1.block_hashes[1], [2]) is None
    assert pool.get_cached_block(turn2.block_hashes[4], [1, 2]) is not None
    assert pool.get_cached_block(older.block_hashes[1], [0, 1, 2]) is not None


def test_mamba_deprioritize_keeps_shared_prefix_junction():
    """Shared-prefix junction states keep normal LRU order even when multiple
    later turns advance past them."""
    block_size = 16
    manager = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(block_size, 50, ["full", "mamba"]),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=0,
    )
    shared = [7] * (2 * block_size)
    primer = make_request("p", shared + [50] * 32, block_size, sha256)
    assert _run_mamba_finished_request(manager, primer, [48, 64]) == 0
    writer = make_request("w1", shared + [60] * 8, block_size, sha256)
    assert _run_mamba_finished_request(manager, writer, [32, 40]) == 0
    turn2 = make_request("w2", shared + [60] * 8 + [61] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, turn2, [64, 80]) == 32
    turn3 = make_request(
        "w3", shared + [60] * 8 + [61] * 40 + [62] * 40, block_size, sha256
    )
    assert _run_mamba_finished_request(manager, turn3, [112, 120]) == 80

    pool = manager.block_pool
    num_uncached = sum(
        b.block_hash is None for b in pool.free_block_queue.get_all_free_blocks()
    )
    pool.get_new_blocks(num_uncached + 1)
    assert pool.get_cached_block(writer.block_hashes[1], [1]) is not None


def test_mamba_deprioritize_skips_referenced_state():
    """A superseded state still referenced by another reader is left untouched
    and returns to normal LRU when released."""
    block_size = 16
    manager = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(block_size, 50, ["full", "mamba"]),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=0,
    )
    older = make_request("o", [9] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, older, [32, 40]) == 0
    turn1 = make_request("t1", [1] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, turn1, [32, 40]) == 0
    turn2 = make_request("t2", [1] * 40 + [2] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, turn2, [64, 80]) == 32

    pool = manager.block_pool
    t1_blocks = pool.get_cached_block(turn1.block_hashes[1], [1])
    assert t1_blocks is not None
    # Hold an external reference while turn3 supersedes turn1.
    pool.touch(t1_blocks)
    turn3 = make_request("t3", [1] * 40 + [2] * 40 + [3] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, turn3, [112, 120]) == 80

    # Releasing the reference returns turn1 to the normal LRU tail.
    pool.free_blocks(t1_blocks)
    assert pool.free_block_queue.get_all_free_blocks()[-1] is t1_blocks[0]


@pytest.mark.parametrize(
    "status", [RequestStatus.PREEMPTED, RequestStatus.FINISHED_ABORTED]
)
def test_mamba_deprioritize_preempted_request_keeps_old_state(status):
    """A preempted or aborted request does not deprioritize earlier states and
    cleans up its tracked hit/tip metadata."""
    block_size = 16
    manager = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(block_size, 50, ["full", "mamba"]),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=0,
    )
    older = make_request("o", [9] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, older, [32, 40]) == 0
    turn1 = make_request("t1", [1] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, turn1, [32, 40]) == 0
    turn2 = make_request("t2", [1] * 40 + [2] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, turn2, [64, 80]) == 32

    turn3 = make_request("t3", [1] * 40 + [2] * 40 + [3] * 40, block_size, sha256)
    blocks, hit, junction = manager.get_computed_blocks(turn3)
    assert hit == 80
    turn3.shared_prefix_boundary = junction
    manager.new_step_starts()
    assert manager.allocate_slots(turn3, 32, hit, blocks)
    turn3.num_computed_tokens = 112
    # Preempted or aborted: free without deprioritizing turn1's state.
    turn3.status = status
    manager.free(turn3)
    mamba_mgr = manager.coordinator.single_type_managers[1]
    assert isinstance(mamba_mgr, MambaManager)
    assert turn3.request_id not in mamba_mgr._req_hit
    assert turn3.request_id not in mamba_mgr._req_tip

    pool = manager.block_pool
    num_uncached = sum(
        b.block_hash is None for b in pool.free_block_queue.get_all_free_blocks()
    )
    pool.get_new_blocks(num_uncached + 1)
    assert pool.get_cached_block(turn1.block_hashes[1], [1]) is not None


def test_mamba_deprioritize_preserves_shared_fork_fallback():
    """A cached fork state (A -> B and A -> C) is treated as a shared branch
    point and keeps normal LRU order when either branch advances."""
    block_size = 16
    manager = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(block_size, 80, ["full", "mamba"]),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=0,
    )
    older = make_request("o", [9] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, older, [32, 40]) == 0
    root_a = make_request("a", [1] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, root_a, [32, 40]) == 0

    # Two independent continuations fork from already-cached root_a
    # (so shared_prefix_boundary == 0 for both).
    branch_b = make_request("b", [1] * 40 + [2] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, branch_b, [64, 80]) == 32
    branch_c = make_request("c", [1] * 40 + [3] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, branch_c, [64, 80]) == 32

    # Advancing both branches past b and c must keep shared fork root_a in
    # normal LRU (behind older's blocks), while later turns on a linear branch
    # still deprioritize their own superseded states.
    branch_d = make_request("d", [1] * 40 + [2] * 40 + [4] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, branch_d, [112, 120]) == 80
    branch_e = make_request("e", [1] * 40 + [3] * 40 + [5] * 40, block_size, sha256)
    assert _run_mamba_finished_request(manager, branch_e, [112, 120]) == 80

    pool = manager.block_pool
    free_blocks = pool.free_block_queue.get_all_free_blocks()
    a_block = pool.get_cached_block(root_a.block_hashes[1], [1])
    older_block = pool.get_cached_block(older.block_hashes[1], [1])
    assert a_block is not None and older_block is not None
    assert free_blocks.index(a_block[0]) > free_blocks.index(older_block[0])

    # Advancing branch_d -> f (linear chain b -> d -> f) deprioritizes b.
    branch_f = make_request(
        "f", [1] * 40 + [2] * 40 + [4] * 40 + [6] * 40, block_size, sha256
    )
    assert _run_mamba_finished_request(manager, branch_f, [144, 160]) == 112
    num_uncached = sum(
        b.block_hash is None for b in pool.free_block_queue.get_all_free_blocks()
    )
    pool.get_new_blocks(num_uncached + 1)
    assert pool.get_cached_block(branch_b.block_hashes[4], [1]) is None
    assert pool.get_cached_block(root_a.block_hashes[1], [1]) is not None


@pytest.mark.parametrize(
    (
        "num_local_tokens",
        "num_external_tokens",
        "num_new_tokens",
        "num_speculative_blocks",
        "prefill_checkpoint",
        "evictable_hit",
    ),
    [
        (0, 64, 96, 0, False, False),
        (0, 64, 96, 2, False, False),
        (0, 64, 96, 0, True, False),
        (0, 64, 1, 0, False, False),
        (0, 60, 100, 0, False, False),
        (0, 70, 2, 2, False, False),
        (32, 48, 64, 0, False, False),
        (32, 48, 64, 2, True, True),
        (32, 17, 7, 0, False, True),
        (32, 17, 7, 2, False, False),
    ],
)
def test_mamba_sync_external_hit_fits_its_prediction(
    num_local_tokens,
    num_external_tokens,
    num_new_tokens,
    num_speculative_blocks,
    prefill_checkpoint,
    evictable_hit,
):
    """A same-step external hit on a hybrid model takes exactly the blocks
    that the free-block check reserved for it."""
    block_size = 16
    num_blocks = 64
    config = make_kv_cache_config_hybrid_model(
        block_size, num_blocks, 0, second_spec_type="mamba"
    )
    changes = {"num_speculative_blocks": num_speculative_blocks}
    if prefill_checkpoint:
        changes["num_prefill_checkpoint_blocks"] = 1
        changes["prefill_checkpoint_alignment"] = block_size
    for group_index in (1, 2):
        _replace_group(config, group_index, **changes)
    manager = make_kv_cache_manager(
        config,
        max_model_len=4096,
        enable_caching=True,
        hash_block_size=block_size,
    )
    tokens = list(range(12 * block_size))
    if num_local_tokens:
        # Leave a local hit: a Mamba state is kept where a chunk ends.
        warm = make_request(
            "warm", tokens[:num_local_tokens] + [9999] * 3, block_size, sha256
        )
        for n in (num_local_tokens, 3):
            assert manager.allocate_slots(warm, n) is not None
            warm.num_computed_tokens += n
        manager.new_step_starts()
        if evictable_hit:
            # No request holds the hit blocks, so taking them costs free blocks.
            warm.status = RequestStatus.FINISHED_STOPPED
            manager.free(warm)

    req = make_request("req", tokens, block_size, sha256)
    computed_blocks, num_computed_tokens = manager.get_computed_blocks(req)[:2]
    assert num_computed_tokens == num_local_tokens

    # Predict exactly as `allocate_slots` does, then pin the pool to it.
    predicted = manager.coordinator.get_num_blocks_to_allocate(
        request_id=req.request_id,
        num_tokens=num_local_tokens + num_external_tokens + num_new_tokens,
        new_computed_blocks=computed_blocks.blocks,
        num_encoder_tokens=0,
        total_computed_tokens=num_local_tokens + num_external_tokens,
        num_local_computed_tokens=num_local_tokens,
        num_tokens_main_model=num_local_tokens + num_external_tokens + num_new_tokens,
        prefill_end=req.num_prompt_tokens,
        num_prompt_tokens=req.num_prompt_tokens,
    )
    pool = manager.block_pool
    filler = pool.get_new_blocks(pool.get_num_free_blocks() - predicted)

    blocks = manager.allocate_slots(
        req,
        num_new_tokens,
        num_new_computed_tokens=num_local_tokens,
        new_computed_blocks=computed_blocks,
        num_external_computed_tokens=num_external_tokens,
    )
    assert blocks is not None
    # The prediction is exact: everything reserved was taken.
    assert pool.get_num_free_blocks() == 0
    pool.free_blocks(filler)


_CKPT_BLOCK = 16
_RECURRENT_GROUPS = (1, 2)  # e.g. GDN and PLE next to full attention


def _make_checkpoint_manager(
    detached: bool,
    num_blocks: int = 200,
    retention_interval: int | None = 0,
    full_block_size: int = _CKPT_BLOCK,
    **kwargs,
) -> KVCacheManager:
    """Full attention plus two recurrent groups, under sparse retention by
    default; with `detached`, interior prompt checkpoints go to detached
    blocks."""
    config = _make_hybrid_kv_cache_config(
        _CKPT_BLOCK, num_blocks, ["full", "mamba", "mamba"]
    )
    if full_block_size != _CKPT_BLOCK:
        _replace_group(config, 0, block_size=full_block_size)
    if detached:
        for gid in _RECURRENT_GROUPS:
            _replace_group(
                config,
                gid,
                num_prefill_checkpoint_blocks=1,
                prefill_checkpoint_alignment=_CKPT_BLOCK,
            )
    return make_kv_cache_manager(
        config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=_CKPT_BLOCK,
        retention_interval=retention_interval,
        **kwargs,
    )


def _retained(manager: KVCacheManager, request_id: str) -> list:
    """Each recurrent group's retained checkpoint block of the request."""
    retained = []
    for gid in _RECURRENT_GROUPS:
        mgr = manager.coordinator.single_type_managers[gid]
        assert isinstance(mgr, MambaManager)
        entry = mgr._retained_checkpoints.get(request_id)
        retained.append(None if entry is None else entry[1])
    return retained


def _assert_ref_cnts_balanced(manager: KVCacheManager) -> None:
    """Every block is referenced exactly by its table slots plus the retained
    checkpoint entries (at most one per request and group), and every other
    block is free."""
    expected: Counter[int] = Counter()
    for mgr in manager.coordinator.single_type_managers:
        for blocks in mgr.req_to_blocks.values():
            expected.update(b.block_id for b in blocks if not b.is_null)
        if isinstance(mgr, MambaManager):
            expected.update(b.block_id for _, b in mgr._retained_checkpoints.values())
    pool = manager.block_pool
    for block in pool.blocks:
        if not block.is_null:
            assert block.ref_cnt == expected[block.block_id], block
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1 - len(expected)


def _ckpt_step(
    manager: KVCacheManager, request: Request, end: int, *prefix_hit
) -> None:
    """One scheduler step: allocate up to `end`, then release this step's
    step-retained blocks as if the step already ran."""
    manager.new_step_starts()
    num_new = end - request.num_computed_tokens - (prefix_hit[0] if prefix_hit else 0)
    assert manager.allocate_slots(request, num_new, *prefix_hit) is not None
    _, retained = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(retained)
    request.num_computed_tokens = end
    _assert_ref_cnts_balanced(manager)


def _ckpt_decode(manager: KVCacheManager, request: Request, num_steps: int) -> None:
    for i in range(num_steps):
        request.append_output_token_ids(1000 + i)
        _ckpt_step(manager, request, request.num_computed_tokens + 1)


def _checkpoint_blocks(
    manager: KVCacheManager, request: Request, num_tokens: int
) -> list[KVCacheBlock]:
    """The recurrent groups' cached state blocks at `num_tokens`."""
    blocks = manager.block_pool.get_cached_block(
        request.block_hashes[num_tokens // _CKPT_BLOCK - 1], list(_RECURRENT_GROUPS)
    )
    assert blocks is not None
    return blocks


@pytest.mark.parametrize("detached", [False, True])
def test_mamba_running_request_retains_latest_prompt_checkpoint(detached):
    """The replay-boundary checkpoint keeps one extra reference while its
    request runs past it, although the request's own table slot is retired,
    and is released, still cached, when the request finishes."""
    manager = _make_checkpoint_manager(detached)
    pool = manager.block_pool
    num_free = pool.get_num_free_blocks()
    prompt = [i for i in range(3) for _ in range(_CKPT_BLOCK)] + [3] * 4  # 52
    req0 = make_request("0", prompt, _CKPT_BLOCK, sha256)
    # The checkpoint at 48 is the in-table state at a chunk end, or the
    # detached state inside one 52-token chunk.
    for end in (52,) if detached else (48, 52):
        _ckpt_step(manager, req0, end)
    # Decode far past the checkpoint; retirement has nulled its table slot.
    _ckpt_decode(manager, req0, 3 * _CKPT_BLOCK)

    checkpoints = _checkpoint_blocks(manager, req0, 48)
    assert _retained(manager, "0") == checkpoints
    assert all(block.ref_cnt == 1 for block in checkpoints)
    req_blocks = manager.get_blocks("0").blocks
    for gid, block in zip(_RECURRENT_GROUPS, checkpoints):
        assert block not in req_blocks[gid]

    req0.status = RequestStatus.FINISHED_STOPPED
    manager.free(req0)
    assert all(block.ref_cnt == 0 for block in checkpoints)
    assert _retained(manager, "0") == [None, None]
    assert pool.get_num_free_blocks() == num_free
    # Still cached, so the next turn hits it.
    req1 = make_request("1", prompt + [9] * 20, _CKPT_BLOCK, sha256)
    _, num_computed_tokens, _ = manager.get_computed_blocks(req1)
    assert num_computed_tokens == 48


@pytest.mark.parametrize("detached", [False, True])
def test_mamba_checkpoint_retention_keeps_block_retirement(detached, monkeypatch):
    """The retained reference is independent of the request's block table:
    after every step, retirement has nulled exactly the same table slots as
    without retention."""

    def run() -> tuple[list[list[list[bool]]], int]:
        manager = _make_checkpoint_manager(detached)
        prompt = [i for i in range(6) for _ in range(_CKPT_BLOCK)] + [6] * 4
        req = make_request("0", prompt, _CKPT_BLOCK, sha256)
        masks: list[list[list[bool]]] = []
        num_retaining_steps = 0

        def capture() -> None:
            # Snapshot now: the table lists are mutated by later steps.
            nonlocal num_retaining_steps
            blocks = manager.get_blocks("0").blocks
            masks.append(
                [[b.is_null for b in blocks[gid]] for gid in _RECURRENT_GROUPS]
            )
            num_retaining_steps += any(b is not None for b in _retained(manager, "0"))

        for end in (32, 64, 96, 100):
            _ckpt_step(manager, req, end)
            capture()
        for _ in range(2 * _CKPT_BLOCK):
            _ckpt_decode(manager, req, 1)
            capture()
        return masks, num_retaining_steps

    with_retention, num_retaining_steps = run()
    # Retention was active, and retirement changed the tables along the way.
    assert num_retaining_steps > 0
    assert len({str(mask) for mask in with_retention}) > 1
    monkeypatch.setattr(MambaManager, "_retain_checkpoint", lambda *args: None)
    without_retention, num_retaining_steps = run()
    assert num_retaining_steps == 0
    assert len(without_retention) == len(with_retention)
    for step, (with_mask, without_mask) in enumerate(
        zip(with_retention, without_retention)
    ):
        assert with_mask == without_mask, f"step {step}"


@pytest.mark.parametrize("detached", [False, True])
def test_mamba_newer_prompt_checkpoint_replaces_retained_hit(detached):
    """A next turn retains the checkpoint it hit through its multi-chunk
    prefill and releases it once its own newer checkpoint is cached."""
    manager = _make_checkpoint_manager(detached)
    pool = manager.block_pool
    prompt0 = [i for i in range(3) for _ in range(_CKPT_BLOCK)] + [3] * 4
    req0 = make_request("0", prompt0, _CKPT_BLOCK, sha256)
    for end in (52,) if detached else (48, 52):
        _ckpt_step(manager, req0, end)
    req0.status = RequestStatus.FINISHED_STOPPED
    manager.free(req0)

    prompt1 = prompt0 + [i for i in range(4, 7) for _ in range(_CKPT_BLOCK)]  # 100
    req1 = make_request("1", prompt1, _CKPT_BLOCK, sha256)
    computed, num_hit, _ = manager.get_computed_blocks(req1)
    assert num_hit == 48
    hit = _checkpoint_blocks(manager, req1, 48)
    _ckpt_step(manager, req1, 64, num_hit, computed)
    _ckpt_step(manager, req1, 80)
    # Past the hit; its table slot is retired, it is still retained.
    assert all(block.ref_cnt == 1 for block in hit)
    assert _retained(manager, "1") == hit

    # The last chunk caches the replay boundary at 96 (in-table: chunk end).
    for end in (100,) if detached else (96, 100):
        _ckpt_step(manager, req1, end)
    _ckpt_decode(manager, req1, 2)
    newer = _checkpoint_blocks(manager, req1, 96)
    assert _retained(manager, "1") == newer
    assert all(block.ref_cnt == 1 for block in newer)
    assert all(block.ref_cnt == 0 and block.block_hash is not None for block in hit)

    req1.status = RequestStatus.FINISHED_STOPPED
    manager.free(req1)
    assert all(block.ref_cnt == 0 for block in newer)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


@pytest.mark.parametrize("detached", [False, True])
def test_mamba_admission_reserves_retained_checkpoint(detached):
    """A request admitted with `full_sequence_must_fit` finishes its prefill in
    the pool it was admitted to, although its retained checkpoint stays pinned
    after its table slot is retired, until a newer one is cached."""
    prompt0 = [i for i in range(3) for _ in range(_CKPT_BLOCK)] + [3] * 4  # 52
    prompt1 = prompt0 + [i for i in range(4, 7) for _ in range(_CKPT_BLOCK)]  # 100

    def admit(num_blocks: int) -> tuple[KVCacheManager, Request] | None:
        manager = _make_checkpoint_manager(detached, num_blocks=num_blocks)
        req0 = make_request("0", prompt0, _CKPT_BLOCK, sha256)
        for end in (52,) if detached else (48, 52):
            manager.new_step_starts()
            num_new = end - req0.num_computed_tokens
            if manager.allocate_slots(req0, num_new) is None:
                return None
            _, retained = manager.take_mamba_prefill_checkpoints()
            manager.block_pool.free_blocks(retained)
            req0.num_computed_tokens = end
        req0.status = RequestStatus.FINISHED_STOPPED
        manager.free(req0)
        req1 = make_request("1", prompt1, _CKPT_BLOCK, sha256)
        computed, num_hit, _ = manager.get_computed_blocks(req1)
        assert num_hit == 48
        manager.new_step_starts()
        if (
            manager.allocate_slots(
                req1, 64 - num_hit, num_hit, computed, full_sequence_must_fit=True
            )
            is None
        ):
            return None
        _, retained = manager.take_mamba_prefill_checkpoints()
        manager.block_pool.free_blocks(retained)
        req1.num_computed_tokens = 64
        return manager, req1

    # The smallest pool that admits the request.
    admitted = next(a for a in (admit(n) for n in range(8, 64)) if a is not None)
    manager, req1 = admitted
    assert all(block is not None for block in _retained(manager, "1"))
    for end in (80, 100):
        _ckpt_step(manager, req1, end)


@pytest.mark.parametrize("usable_blocks", [10, 11])
def test_mamba_admission_reserves_input_state_without_mamba_hit(usable_blocks):
    block_size = 16
    config = _make_hybrid_kv_cache_config(
        block_size, usable_blocks + 1, ["full", "mamba"]
    )
    _replace_group(
        config,
        1,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=block_size,
    )
    manager = make_kv_cache_manager(
        config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        retention_interval=0,
    )

    prefix = list(range(48))
    primer = make_request("primer", prefix + [50] * 20, block_size, sha256)
    for end in (32, 64, 68):
        _ckpt_step(manager, primer, end)
    primer.status = RequestStatus.FINISHED_STOPPED
    manager.free(primer)
    assert manager.block_pool.get_num_free_blocks() == usable_blocks

    request = make_request("follower", prefix + [51] * 52, block_size, sha256)
    manager.new_step_starts()
    computed, num_hit, junction = manager.get_computed_blocks(request)
    assert (num_hit, junction) == (0, 48)
    request.shared_prefix_boundary = junction

    first = manager.allocate_slots(
        request, 32, num_hit, computed, full_sequence_must_fit=True
    )
    if usable_blocks == 10:
        assert first is None
        return

    assert first is not None
    _, step_retained = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(step_retained)
    request.num_computed_tokens = 32
    for end in (48, 80, 100):
        _ckpt_step(manager, request, end)


def test_mamba_external_restored_checkpoint_is_retained_once_cached():
    """A block-aligned recurrent state restored from an external KV cache is
    retained once its cache entry becomes valid (the load has finished), not
    while the load is pending. Retirement releases the request's own
    reference, the retained one keeps the checkpoint, a newer checkpoint
    supersedes it, and finishing releases the rest."""
    # Dense retention caches the restored state at 48; under sparse retention
    # 48 is not a reachable boundary of this request and is never cached.
    manager = _make_checkpoint_manager(detached=False, retention_interval=None)
    pool = manager.block_pool
    num_free = pool.get_num_free_blocks()
    prompt = [i for i in range(6) for _ in range(_CKPT_BLOCK)] + [6] * 4  # 100
    req = make_request("0", prompt, _CKPT_BLOCK, sha256)
    assert manager.get_computed_blocks(req)[1] == 0

    # Async external load of 48 tokens: blocks are allocated, caching waits.
    manager.new_step_starts()
    assert (
        manager.allocate_slots(
            req, 0, num_external_computed_tokens=48, delay_cache_blocks=True
        )
        is not None
    )
    restored = [manager.get_blocks("0").blocks[gid][2] for gid in _RECURRENT_GROUPS]
    assert all(block.block_hash is None and block.ref_cnt == 1 for block in restored)
    assert _retained(manager, "0") == [None, None]

    # The load finished: the scheduler caches the loaded blocks.
    req.num_computed_tokens = 48
    manager.cache_blocks(req, 48)
    _assert_ref_cnts_balanced(manager)
    assert _checkpoint_blocks(manager, req, 48) == restored
    assert _retained(manager, "0") == restored
    assert all(block.ref_cnt == 2 for block in restored)

    # Chunks ending inside blocks cache no newer checkpoint; the second one
    # retires the restored slot, and the retained reference keeps it.
    _ckpt_step(manager, req, 63)
    assert all(block.ref_cnt == 2 for block in restored)
    _ckpt_step(manager, req, 66)
    req_blocks = manager.get_blocks("0").blocks
    for gid, block in zip(_RECURRENT_GROUPS, restored):
        assert block not in req_blocks[gid]
    assert _retained(manager, "0") == restored
    assert all(block.ref_cnt == 1 for block in restored)

    # The prompt-end chunk caches the state at 96, which supersedes it.
    _ckpt_step(manager, req, 96)
    newer = _checkpoint_blocks(manager, req, 96)
    assert _retained(manager, "0") == newer
    assert all(block.ref_cnt == 0 for block in restored)
    assert _checkpoint_blocks(manager, req, 48) == restored  # still cached

    _ckpt_step(manager, req, 100)
    _ckpt_decode(manager, req, 2)
    req.status = RequestStatus.FINISHED_STOPPED
    manager.free(req)
    assert _retained(manager, "0") == [None, None]
    assert all(block.ref_cnt == 0 for block in pool.blocks if not block.is_null)
    assert pool.get_num_free_blocks() == num_free


def test_mamba_detached_checkpoint_retained_next_to_step_reference():
    """A drained detached checkpoint keeps its step-retained reference until
    the step has run; the retained reference is an additional one, so
    superseding a checkpoint never returns a block an in-flight step still
    writes."""
    manager = _make_checkpoint_manager(detached=True)
    pool = manager.block_pool
    prompt0 = [i for i in range(3) for _ in range(_CKPT_BLOCK)] + [3] * 4
    req0 = make_request("0", prompt0, _CKPT_BLOCK, sha256)
    _ckpt_step(manager, req0, 52)
    req0.status = RequestStatus.FINISHED_STOPPED
    manager.free(req0)

    prompt1 = prompt0 + [i for i in range(4, 7) for _ in range(_CKPT_BLOCK)]  # 100
    req1 = make_request("1", prompt1, _CKPT_BLOCK, sha256)
    computed, num_hit, _ = manager.get_computed_blocks(req1)
    hit = _checkpoint_blocks(manager, req1, 48)
    _ckpt_step(manager, req1, 64, num_hit, computed)

    # The step that writes the checkpoint at 96 is still in flight.
    manager.new_step_starts()
    assert manager.allocate_slots(req1, 100 - 64) is not None
    # Not retained before it is drained: an un-drained one may be rolled back.
    assert _retained(manager, "1") == hit
    _, step_retained = manager.take_mamba_prefill_checkpoints()
    newer = _checkpoint_blocks(manager, req1, 96)
    assert sorted(b.block_id for b in step_retained) == sorted(
        b.block_id for b in newer
    )
    assert _retained(manager, "1") == newer
    assert all(block.ref_cnt == 2 for block in newer)
    assert all(block.ref_cnt == 0 for block in hit)
    # The step has run.
    pool.free_blocks(step_retained)
    req1.num_computed_tokens = 100
    _assert_ref_cnts_balanced(manager)
    assert all(block.ref_cnt == 1 for block in newer)

    req1.status = RequestStatus.FINISHED_STOPPED
    manager.free(req1)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


def test_mamba_shared_retained_checkpoint_released_per_request():
    """Two running requests hitting the same checkpoint each retain one
    reference; one moving to a newer checkpoint releases only its own."""
    manager = _make_checkpoint_manager(detached=True)
    prompt0 = [i for i in range(3) for _ in range(_CKPT_BLOCK)] + [3] * 4
    req0 = make_request("0", prompt0, _CKPT_BLOCK, sha256)
    _ckpt_step(manager, req0, 52)
    req0.status = RequestStatus.FINISHED_STOPPED
    manager.free(req0)

    reqs = []
    for i, tail in enumerate(([5] * 52, [6] * 4)):
        req = make_request(str(i + 1), prompt0[:48] + tail, _CKPT_BLOCK, sha256)
        computed, num_hit, _ = manager.get_computed_blocks(req)
        assert num_hit == 48
        _ckpt_step(manager, req, min(64, len(req.all_token_ids)), num_hit, computed)
        reqs.append(req)
    shared = _checkpoint_blocks(manager, reqs[0], 48)
    assert _retained(manager, "1") == _retained(manager, "2") == shared
    # Both move on; retirement drops their table references to the hit.
    _ckpt_step(manager, reqs[0], 80)
    _ckpt_decode(manager, reqs[1], 2)
    req_blocks = [manager.get_blocks(req.request_id).blocks for req in reqs]
    assert not any(
        block in blocks[gid]
        for blocks in req_blocks
        for gid, block in zip(_RECURRENT_GROUPS, shared)
    )
    assert all(block.ref_cnt == 2 for block in shared)

    # req1 caches its checkpoint at 96 and drops its reference to the shared one.
    _ckpt_step(manager, reqs[0], 100)
    _ckpt_decode(manager, reqs[0], 2)
    assert all(block.ref_cnt == 1 for block in shared)
    assert _retained(manager, "2") == shared

    for req in reqs:
        req.status = RequestStatus.FINISHED_STOPPED
        manager.free(req)
        _assert_ref_cnts_balanced(manager)
    assert all(block.ref_cnt == 0 for block in shared)
    assert (
        manager.block_pool.get_num_free_blocks()
        == manager.block_pool.num_gpu_blocks - 1
    )


@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("before_step_ran", [False, True])
@pytest.mark.parametrize("status", [RequestStatus.PREEMPTED, "abort"])
def test_mamba_preemption_releases_retained_checkpoint(
    detached, before_step_ran, status
):
    """Preemption and abort release the retained checkpoint with the
    request's blocks, also in the step that allocated a detached checkpoint,
    which is rolled back and never retained."""
    manager = _make_checkpoint_manager(detached)
    pool = manager.block_pool
    num_free = pool.get_num_free_blocks()
    prompt = [i for i in range(6) for _ in range(_CKPT_BLOCK)] + [6] * 4  # 100
    req = make_request("0", prompt, _CKPT_BLOCK, sha256)
    _ckpt_step(manager, req, 64)
    # The checkpoint at 96: a detached one inside 64..100, or a chunk end.
    end = 100 if detached else 96
    if before_step_ran:
        # Preempted before the step is drained and run.
        manager.new_step_starts()
        assert manager.allocate_slots(req, end - 64) is not None
    else:
        _ckpt_step(manager, req, end)
    expect_retained = not (detached and before_step_ran)
    assert all(
        (block is not None) == expect_retained for block in _retained(manager, "0")
    )

    req.status = (
        RequestStatus.FINISHED_ABORTED if status == "abort" else RequestStatus.PREEMPTED
    )
    manager.free(req)
    _, step_retained = manager.take_mamba_prefill_checkpoints()
    assert step_retained == []
    assert _retained(manager, "0") == [None, None]
    assert pool.get_num_free_blocks() == num_free
    assert all(block.ref_cnt == 0 for block in pool.blocks if not block.is_null)


def test_mamba_unaligned_checkpoint_does_not_replace_retained():
    """Only checkpoints at cache-hit-aligned positions are retained: a
    detached checkpoint at 160 does not supersede the retained one at 128
    when a hit must be 128-aligned."""
    manager = _make_checkpoint_manager(
        detached=True, retention_interval=None, full_block_size=128
    )
    assert all(
        mgr.cache_hit_alignment_tokens == 128
        for mgr in manager.coordinator.single_type_managers
    )
    req = make_request("0", list(range(200)), _CKPT_BLOCK, sha256)
    _ckpt_step(manager, req, 144)
    aligned = _checkpoint_blocks(manager, req, 128)
    assert _retained(manager, "0") == aligned
    # Dense retention caches a detached checkpoint at 160 in this chunk.
    _ckpt_step(manager, req, 165)
    unaligned = _checkpoint_blocks(manager, req, 160)
    assert all(block.ref_cnt == 0 for block in unaligned)
    assert _retained(manager, "0") == aligned
    assert all(block.ref_cnt == 1 for block in aligned)

    _ckpt_step(manager, req, 200)
    _ckpt_decode(manager, req, 2)
    assert _retained(manager, "0") == aligned
    req.status = RequestStatus.FINISHED_STOPPED
    manager.free(req)
    assert manager.block_pool.get_num_free_blocks() == (
        manager.block_pool.num_gpu_blocks - 1
    )


@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("hit_past_prompt", [False, True])
def test_mamba_resumed_request_retains_only_prompt_checkpoints(
    detached, hit_past_prompt
):
    """After preemption, neither a hit on a decode state nor a checkpoint the
    resumed prefill caches past the original prompt is retained: they contain
    generated output, and do not supersede the retained prompt checkpoint."""
    manager = _make_checkpoint_manager(detached, retention_interval=None)
    pool = manager.block_pool
    prompt = [i for i in range(6) for _ in range(_CKPT_BLOCK)] + [6] * 4  # 100
    req = make_request("0", prompt, _CKPT_BLOCK, sha256)
    for end in (100,) if detached else (96, 100):
        _ckpt_step(manager, req, end)
    _ckpt_decode(manager, req, 35)
    prompt_ckpt = _checkpoint_blocks(manager, req, 96)
    assert _retained(manager, "0") == prompt_ckpt

    req.status = RequestStatus.PREEMPTED
    manager.free(req)
    req.num_computed_tokens = 0
    assert _retained(manager, "0") == [None, None]
    if not hit_past_prompt:
        # Drop the decode states so the resumed request hits the prompt one.
        pool.evict_blocks(
            {
                block.block_id
                for num_tokens in (112, 128)
                for block in _checkpoint_blocks(manager, req, num_tokens)
            }
        )
    computed, num_hit, _ = manager.get_computed_blocks(req)
    assert num_hit == (128 if hit_past_prompt else 96)
    req.status = RequestStatus.RUNNING
    # The resumed prefill replays output up to 135 and caches its state at
    # 128: the in-table state at a chunk end, or a detached one.
    if not detached and not hit_past_prompt:
        _ckpt_step(manager, req, 128, num_hit, computed)
        _ckpt_step(manager, req, 135)
    else:
        _ckpt_step(manager, req, 135, num_hit, computed)
    _ckpt_decode(manager, req, 2)
    output_ckpt = _checkpoint_blocks(manager, req, 128)
    assert all(block.ref_cnt <= 1 for block in output_ckpt)
    expected = [None, None] if hit_past_prompt else prompt_ckpt
    assert _retained(manager, "0") == expected

    req.status = RequestStatus.FINISHED_STOPPED
    manager.free(req)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


@pytest.mark.parametrize("detached", [False, True])
def test_mamba_checkpoints_evicted_tail_first(detached):
    """On free, a request's recurrent states are evicted tail first, like its
    attention blocks, whether the retained checkpoint is still in the
    request's table or a detached block. Reclaiming the tail keeps the shared
    attention + Mamba prefix hit at the earlier state."""
    manager = _make_checkpoint_manager(detached, retention_interval=None)
    if detached:
        # A prefix hit at 32 in the table, and a detached checkpoint at 48
        # inside one 32-52 chunk.
        prompt0 = [i for i in range(2) for _ in range(_CKPT_BLOCK)] + [9] * 4
        req0 = make_request("0", prompt0, _CKPT_BLOCK, sha256)
        _ckpt_step(manager, req0, 36)
        req0.status = RequestStatus.FINISHED_STOPPED
        manager.free(req0)
    prompt = [i for i in range(3) for _ in range(_CKPT_BLOCK)] + [3] * 4  # 52
    req = make_request("1", prompt, _CKPT_BLOCK, sha256)
    if detached:
        computed, num_hit, _ = manager.get_computed_blocks(req)
        assert num_hit == 32
        _ckpt_step(manager, req, 52, num_hit, computed)
    else:
        # Both states stay in the table under dense retention.
        for end in (32, 48):
            _ckpt_step(manager, req, end)
    earlier = _checkpoint_blocks(manager, req, 32)
    latest = _checkpoint_blocks(manager, req, 48)
    assert _retained(manager, "1") == latest
    held = [b for gid in _RECURRENT_GROUPS for b in manager.get_blocks("1").blocks[gid]]
    assert all(block in held for block in earlier)
    assert all(block not in held for block in latest) == detached

    req.status = RequestStatus.FINISHED_ABORTED
    manager.free(req)
    pool = manager.block_pool
    queue = pool.free_block_queue.get_all_free_blocks()
    for old, new in zip(earlier, latest):
        assert queue.index(new) < queue.index(old)

    # Reclaim up to the @48 tail: the @32 prefix stays hittable in every group.
    reclaimed = pool.get_new_blocks(max(queue.index(b) for b in latest) + 1)
    assert not any(block in reclaimed for block in earlier)
    follow_up = make_request("2", prompt, _CKPT_BLOCK, sha256)
    _, num_hit, _ = manager.get_computed_blocks(follow_up)
    assert num_hit == 32
    pool.free_blocks(reclaimed)


def _ckpt_steps_all(manager: KVCacheManager, reqs: list[Request], end: int) -> None:
    """One scheduler step that runs every request up to `end`."""
    manager.new_step_starts()
    for req in reqs:
        assert manager.allocate_slots(req, end - req.num_computed_tokens) is not None
    _, retained = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(retained)
    for req in reqs:
        req.num_computed_tokens = end


@pytest.mark.parametrize("detached", [False, True])
def test_mamba_identical_requests_share_retained_checkpoint(detached):
    """Requests that compute the same checkpoint in one step each cache a copy;
    from the next step on they retain one shared copy, and the other copies
    are released, still cached and evictable."""
    manager = _make_checkpoint_manager(detached)
    prompt = [i for i in range(3) for _ in range(_CKPT_BLOCK)] + [3] * 4  # 52
    reqs = [make_request(str(i), prompt, _CKPT_BLOCK, sha256) for i in range(3)]
    # All requests in one step: none can use another's copy yet.
    _ckpt_steps_all(manager, reqs, 52 if detached else 48)
    # Each request retains its own copy.
    copies = [_retained(manager, req.request_id) for req in reqs]
    assert len({block.block_id for group in copies for block in group}) == len(
        reqs
    ) * len(_RECURRENT_GROUPS)
    if not detached:
        _ckpt_steps_all(manager, reqs, 52)

    for i in range(2):
        manager.new_step_starts()
        for req in reqs:
            req.append_output_token_ids(1000 + i)
            assert manager.allocate_slots(req, 1) is not None
        _, retained = manager.take_mamba_prefill_checkpoints()
        manager.block_pool.free_blocks(retained)
        for req in reqs:
            req.num_computed_tokens += 1
        _assert_ref_cnts_balanced(manager)
    shared = _retained(manager, "0")
    assert all(_retained(manager, req.request_id) == shared for req in reqs)
    assert all(block.ref_cnt >= len(reqs) for block in shared)
    # The other copies are no longer pinned (references balanced above), and
    # stay cached.
    others = [b for g in copies for b in g if all(b is not s for s in shared)]
    assert len(others) == (len(reqs) - 1) * len(_RECURRENT_GROUPS)
    assert all(block.block_hash is not None for block in others)

    for req in reqs:
        req.status = RequestStatus.FINISHED_STOPPED
        manager.free(req)
    assert all(block.ref_cnt == 0 for block in shared)
    pool = manager.block_pool
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


def test_mamba_replays_share_retained_checkpoint_past_a_free_copy():
    """Replaying a block-aligned prompt hits @48 and recomputes @64, where
    the first copy under that hash is still cached but evictable."""
    manager = _make_checkpoint_manager(detached=False)
    prompt = list(range(64))
    primer = make_request("primer", prompt, _CKPT_BLOCK, sha256)
    for end in (48, 64):
        _ckpt_step(manager, primer, end)
    manager.free(primer)
    original = _checkpoint_blocks(manager, primer, 64)

    reqs = [make_request(str(i), prompt, _CKPT_BLOCK, sha256) for i in range(6)]
    manager.new_step_starts()
    for req in reqs:
        computed, hit, _ = manager.get_computed_blocks(req)
        assert hit == 48
        assert manager.allocate_slots(req, 64 - hit, hit, computed) is not None
        req.num_computed_tokens = 64

    # Materialize the copies and retire their table slots.
    for end in (65, 66):
        for req in reqs:
            req.append_output_token_ids(end)
        _ckpt_steps_all(manager, reqs, end)
    for old in original:
        assert old.ref_cnt == 0
        pinned = [
            b.ref_cnt
            for b in manager.block_pool.blocks
            if b.block_hash == old.block_hash and b.ref_cnt
        ]
        assert pinned == [len(reqs)]
    for req in reqs:
        manager.free(req)
    _assert_ref_cnts_balanced(manager)


@pytest.mark.parametrize("already_retained", [False, True])
def test_mamba_checkpoint_sharing_preserves_free_blocks(already_retained):
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    # Three blocks including the null block leaves two usable blocks.
    manager = _make_checkpoint_manager(detached=False, num_blocks=3)
    group_id = _RECURRENT_GROUPS[0]
    mamba = manager.coordinator.single_type_managers[group_id]
    assert isinstance(mamba, MambaManager)

    pool = manager.block_pool
    request = make_request("request", list(range(_CKPT_BLOCK + 1)), _CKPT_BLOCK, sha256)
    cached, own = pool.get_new_blocks(2)
    mamba.req_to_blocks[request.request_id] = [own]

    # Register the other copy first so lookup returns it for this hash.
    for block in (cached, own):
        pool.cache_full_blocks(
            request=request,
            blocks=[block],
            num_cached_blocks=0,
            num_full_blocks=1,
            block_size=_CKPT_BLOCK,
            kv_cache_group_id=group_id,
        )

    if already_retained:
        # The duplicate is still unmaterialized, so the first pin is on own.
        assert mamba._retain_checkpoint(
            request.request_id, own, request.num_prompt_tokens
        )
        assert mamba._retained_checkpoints[request.request_id][1] is own

    pool.free_blocks([cached])
    pool.new_step_starts()
    assert pool.get_num_free_blocks() == 1

    if already_retained:
        mamba._share_retained_checkpoint(request.request_id)
    else:
        assert mamba._retain_checkpoint(
            request.request_id, own, request.num_prompt_tokens
        )

    assert mamba._retained_checkpoints[request.request_id][1] is own
    assert own.ref_cnt == 2  # Block table plus retained reference.
    assert cached.ref_cnt == 0
    assert pool.get_num_free_blocks() == 1

    # A subsequent allocation can still reclaim the only free block.
    reclaimed = pool.get_new_blocks(1)
    assert reclaimed == [cached]
    pool.free_blocks(reclaimed)
    request.status = RequestStatus.FINISHED_STOPPED
    manager.free(request)
    assert own.ref_cnt == 0
    _assert_ref_cnts_balanced(manager)


def test_mamba_decode_checkpoint_evicted_before_retained_prompt_checkpoint():
    """After decode has retired (nulled) the leading table slots, the latest
    state is still evicted before the earlier retained prompt checkpoint, at
    its table position."""
    manager = _make_checkpoint_manager(detached=False)
    prompt = [i for i in range(3) for _ in range(_CKPT_BLOCK)] + [3] * 4  # 52
    req = make_request("0", prompt, _CKPT_BLOCK, sha256)
    for end in (48, 52):
        _ckpt_step(manager, req, end)
    _ckpt_decode(manager, req, 20)  # past the block end at 64
    prompt_ckpt = _checkpoint_blocks(manager, req, 48)
    assert _retained(manager, "0") == prompt_ckpt
    held = [manager.get_blocks("0").blocks[gid] for gid in _RECURRENT_GROUPS]
    assert all(table[0].is_null for table in held)

    req.status = RequestStatus.FINISHED_STOPPED
    manager.free(req)
    decode_ckpt = _checkpoint_blocks(manager, req, 64)
    queue = manager.block_pool.free_block_queue.get_all_free_blocks()
    for old, new in zip(prompt_ckpt, decode_ckpt):
        assert queue.index(new) < queue.index(old)


def test_mamba_retained_checkpoint_not_shared_inside_a_block():
    """A state inside a block is never shared: the cached copy may be a running
    table block's partial tail, which is overwritten after a CoW."""
    manager = _make_checkpoint_manager(detached=False)
    mgr = manager.coordinator.single_type_managers[_RECURRENT_GROUPS[0]]
    assert isinstance(mgr, MambaManager)
    pool = manager.block_pool
    own, other = pool.get_new_blocks(2)
    key = make_block_hash_with_group_id(BlockHash(b"state"), _RECURRENT_GROUPS[0])
    for block, num_tokens in ((other, 8), (own, 8)):
        block.block_hash = key
        block.block_hash_num_tokens = num_tokens
        pool.cached_block_hash_to_block.insert(key, block)
    pool.new_step_starts()
    assert mgr._shared_checkpoint_copy(own) is own
    # At a block end the materialized cached copy is shared.
    for block in (own, other):
        block.block_hash_num_tokens = _CKPT_BLOCK
    assert mgr._shared_checkpoint_copy(own) is other


def test_mamba_checkpoint_retention_records_no_cache_access():
    """The retained reference is not a cache access: a checkpoint hit by two
    later requests has exactly the one reuse gap between those hits."""
    collector = KVCacheMetricsCollector(sample_rate=1.0)
    manager = _make_checkpoint_manager(detached=False, metrics_collector=collector)
    prompt0 = [i for i in range(3) for _ in range(_CKPT_BLOCK)] + [3] * 4
    req0 = make_request("0", prompt0, _CKPT_BLOCK, sha256)
    for end in (48, 52):
        _ckpt_step(manager, req0, end)
    req0.status = RequestStatus.FINISHED_STOPPED
    manager.free(req0)
    ckpt = _checkpoint_blocks(manager, req0, 48)

    for i in range(2):
        req = make_request(str(i + 1), prompt0[:48] + [9] * 20, _CKPT_BLOCK, sha256)
        computed, num_hit, _ = manager.get_computed_blocks(req)
        assert num_hit == 48
        _ckpt_step(manager, req, 68, num_hit, computed)
        assert _retained(manager, req.request_id) == ckpt
        req.status = RequestStatus.FINISHED_STOPPED
        manager.free(req)

    collector.drain_events()
    manager.block_pool.evict_blocks({block.block_id for block in ckpt})
    events = collector.drain_events()
    assert len(events) == len(ckpt)
    assert all(len(event.reuse_gaps_seconds) == 1 for event in events)


def _sparse_swa_kv_cache_manager(num_blocks: int = 200) -> KVCacheManager:
    spec = {"num_kv_heads": 1, "head_size": 1, "dtype": torch.float32}
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["full"], AttentionSpec(block_size=16, **spec)),
            new_kv_cache_group(
                ["conv"],
                SparseSlidingWindowManager.layer_config(
                    AttentionSpec(block_size=4, **spec),
                    sliding_window=4,
                    max_in_flight_steps=2,
                ),
            ),
        ],
    )
    return make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=4,
        retention_interval=0,
    )


def _prefill_sparse_swa_in_chunks(
    manager, request, chunks, computed_blocks=None, num_hit=0
):
    """Allocate `chunks` and assert every step's conv history stays backed."""
    conv_manager = manager.coordinator.single_type_managers[1]
    start = num_hit
    for num_new_tokens in chunks:
        blocks = manager.allocate_slots(
            request,
            num_new_tokens,
            num_hit if start == num_hit else 0,
            computed_blocks if start == num_hit else None,
            full_sequence_must_fit=True,
        )
        assert blocks is not None
        conv_blocks = conv_manager.req_to_blocks[request.request_id]
        for position in range(max(start - 3, 0), start):
            assert not conv_blocks[position // 4].is_null, position
        num_held_blocks = sum(not block.is_null for block in conv_blocks)
        assert num_held_blocks <= conv_manager.max_admission_blocks_per_request
        start += num_new_tokens
        request.num_computed_tokens = start
    return conv_manager.req_to_blocks[request.request_id]


@pytest.mark.parametrize("chunks", [(100,), (13, 51, 36), (97, 3)])
@pytest.mark.parametrize("follow_up", [list(range(100)), list(range(150))])
def test_sparse_swa_reuses_prompt_prefix(chunks, follow_up):
    manager = _sparse_swa_kv_cache_manager()
    request = make_request("0", list(range(100)), 4, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(request)
    _prefill_sparse_swa_in_chunks(manager, request, chunks, computed_blocks)
    manager.free(request)

    follower = make_request("1", follow_up, 4, sha256)
    _, num_hit_tokens, _ = manager.get_computed_blocks(follower)
    assert num_hit_tokens == 96


def test_sparse_swa_reuses_shared_prefix_junction():
    manager = _sparse_swa_kv_cache_manager()
    req0 = make_request("0", list(range(100)), 4, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(req0)
    _prefill_sparse_swa_in_chunks(manager, req0, (100,), computed_blocks)
    manager.free(req0)

    req1 = make_request("1", list(range(70)) + [999] * 40, 4, sha256)
    computed_blocks, num_hit_tokens, boundary = manager.get_computed_blocks(req1)
    assert num_hit_tokens == 0
    assert boundary == 64
    req1.shared_prefix_boundary = boundary
    _prefill_sparse_swa_in_chunks(manager, req1, (110,), computed_blocks)
    manager.free(req1)

    req2 = make_request("2", list(range(70)) + [888] * 40, 4, sha256)
    _, num_hit_tokens, _ = manager.get_computed_blocks(req2)
    assert num_hit_tokens == 64


def test_sparse_swa_resumes_a_hit_from_a_backed_tail():
    manager = _sparse_swa_kv_cache_manager()
    request = make_request("0", list(range(100)), 4, sha256)
    computed_blocks, _, _ = manager.get_computed_blocks(request)
    conv_blocks = _prefill_sparse_swa_in_chunks(
        manager, request, (64, 36), computed_blocks
    )
    assert [i for i, b in enumerate(conv_blocks) if not b.is_null] == [15, 23, 24]
    manager.free(request)
    assert manager.block_pool.get_usage() == 0

    follower = make_request("1", list(range(140)), 4, sha256)
    computed_blocks, num_hit_tokens, _ = manager.get_computed_blocks(follower)
    assert num_hit_tokens == 96
    conv_blocks = _prefill_sparse_swa_in_chunks(
        manager, follower, (44,), computed_blocks, num_hit=96
    )
    assert not conv_blocks[23].is_null


def test_sparse_swa_load_backs_the_rows_before_its_hit():
    manager = _sparse_swa_kv_cache_manager()
    conv_manager = manager.coordinator.single_type_managers[1]
    request = make_request("0", list(range(164)), 4, sha256)
    free_blocks = manager.block_pool.get_num_free_blocks()
    assert manager.allocate_slots(request, 100, num_external_computed_tokens=64)
    conv_blocks = conv_manager.req_to_blocks[request.request_id]
    backed = [i for i, block in enumerate(conv_blocks) if not block.is_null]
    assert backed == [15, 39, 40]
    num_full_attention_blocks = 11
    assert free_blocks - manager.block_pool.get_num_free_blocks() == (
        num_full_attention_blocks + len(backed)
    )


def test_kv_cache_manager_encapsulation_helpers():
    null_blk = KVCacheBlock(block_id=0, is_null=True)
    hashed_0 = KVCacheBlock(block_id=1)
    hashed_0.set_block_hash(make_block_hash_with_group_id(BlockHash(b"h0"), 0))
    unhashed_1 = KVCacheBlock(block_id=2)
    hashed_2 = KVCacheBlock(block_id=3)
    hashed_2.set_block_hash(make_block_hash_with_group_id(BlockHash(b"h2"), 1))
    blocks = KVCacheBlocks(blocks=([null_blk, hashed_0, unhashed_1], [hashed_2]))
    assert blocks.get_num_hashed_blocks_per_group() == (1, 1)

    block_size = 16
    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=block_size * 2,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                _mamba_layer(
                    block_size=block_size * 2,
                    shapes=((2, 2),),
                    dtypes=(torch.float32,),
                    enable_prefix_caching=True,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=block_size,
    )

    initial_free = manager.get_num_free_blocks()
    assert initial_free == 31
    assert manager.hash_block_size == block_size
    assert manager.group_block_sizes == (32, 32)
    assert manager.enable_partial_hash_hits is True

    req = make_request("r0", list(range(64)), block_size, sha256)
    assert manager.get_request_remaining_blocks(req) > 0
    allocated = manager.allocate_slots(req, 32)
    assert allocated is not None
    req.num_computed_tokens = 32
    assert manager.get_num_free_blocks() < initial_free

    fa_bid = manager.get_block_ids(req.request_id)[0][0]
    expected_fa_hash = make_block_hash_with_group_id(req.block_hashes[1], 0)
    assert manager.has_cached_block(req.block_hashes[1], 0) is True
    assert manager.has_cached_block(BlockHash(b"missing"), 0) is False
    assert manager.get_cached_block_id(req.block_hashes[1], 0) == fa_bid
    assert manager.get_cached_block_id(BlockHash(b"missing"), 0) is None
    assert manager.is_block_unmaterialized(fa_bid) is True
    assert manager.is_block_unmaterialized(0) is False
    manager.new_step_starts()
    assert manager.is_block_unmaterialized(fa_bid) is False
    assert manager.get_num_cached_tokens_per_group(req) == (32, 32)

    # Hash metadata inspection (primary, partial secondary alias, and null block).
    fa_info = manager.get_block_hash_info(fa_bid)
    assert fa_info.block_id == fa_bid
    assert fa_info.block_hash == expected_fa_hash
    assert fa_info.secondary_hashes == ()
    assert fa_info.num_tokens == 32

    partial_alias = make_block_hash_with_group_id(req.block_hashes[0], 0)
    manager.block_pool._insert_block_hash(
        partial_alias, manager.block_pool.blocks[fa_bid], num_tokens=None
    )
    fa_info_with_alias = manager.get_block_hash_info(fa_bid)
    assert fa_info_with_alias.secondary_hashes == (partial_alias,)

    null_info = manager.get_block_hash_info(0)
    assert null_info.block_id == 0
    assert null_info.block_hash is None
    assert null_info.secondary_hashes == ()
    assert null_info.num_tokens is None

    # Deferred block return round-trip.
    popped = manager.pop_blocks_for_free(req)
    assert popped
    manager.free_blocks(popped)
    assert manager.get_num_free_blocks() == initial_free

    # Bounded eviction-order scan of free blocks.
    assert list(manager.iter_free_block_hashes(0)) == []
    assert list(manager.iter_free_block_hashes(-1)) == []
    first_three = list(manager.iter_free_block_hashes(3))
    assert len(first_three) == 3
    all_free = list(manager.iter_free_block_hashes(initial_free + 5))
    assert len(all_free) == initial_free
    assert [info.block_id for info in all_free[:3]] == [
        info.block_id for info in first_three
    ]
    assert all_free[0].block_hash is None
    fa_scan_entry = next(info for info in all_free if info.block_id == fa_bid)
    assert fa_scan_entry == fa_info_with_alias

    # Block-ID refcount pinning and deprioritization round-trip.
    mamba_bid = next(
        info.block_id
        for info in all_free
        if info.block_hash is not None and info.block_id != fa_bid
    )
    uncached_bid = all_free[0].block_id
    manager.touch_block_ids([fa_bid, mamba_bid])
    assert manager.get_num_free_blocks() == initial_free - 2
    manager.free_block_ids([fa_bid])
    assert manager.get_num_free_blocks() == initial_free - 1
    # Deprioritizing skips still-referenced and uncached blocks, moving only
    # free cached blocks ahead of normal LRU entries.
    manager.deprioritize_block_ids([fa_bid, uncached_bid, mamba_bid, 0])
    free_after_deprio = [
        info.block_id for info in manager.iter_free_block_hashes(initial_free)
    ]
    assert free_after_deprio[0] == uncached_bid
    assert mamba_bid not in free_after_deprio
    manager.free_block_ids([mamba_bid])
    free_final = [
        info.block_id for info in manager.iter_free_block_hashes(initial_free)
    ]
    assert free_final.index(fa_bid) < free_final.index(mamba_bid)
    assert manager.get_num_free_blocks() == initial_free
