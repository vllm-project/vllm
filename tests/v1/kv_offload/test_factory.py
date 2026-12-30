# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for native offloading specs and their factory."""

import contextlib
import logging
import os
import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.config import DeviceConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    OffloadingHistogramMetadata,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.config import (
    OffloadingGroupConfig,
)
from vllm.v1.kv_offload.cpu.common import CPUOffloadingInfo
from vllm.v1.kv_offload.cpu.platforms.base import RuntimeCapabilities
from vllm.v1.kv_offload.cpu.platforms.rocm import RocmRuntime
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec


def _install_runtime(
    monkeypatch,
    *,
    shared_region: bool,
    cpu_offload: bool = True,
    async_init: bool = False,
):
    """Install a fake platform runtime with the requested capabilities."""
    import vllm.v1.kv_offload.cpu.spec as cpu_spec
    import vllm.v1.kv_offload.tiering.spec as tiering_spec

    runtime = MagicMock()
    runtime.capabilities = RuntimeCapabilities(
        cpu_offload=cpu_offload,
        shared_region=shared_region,
        async_init=async_init,
    )
    monkeypatch.setattr(cpu_spec, "get_device_runtime", lambda: runtime)
    monkeypatch.setattr(tiering_spec, "get_device_runtime", lambda: runtime)
    return runtime


@pytest.fixture(autouse=True)
def restore_registry():
    original = dict(OffloadingSpecFactory._registry)
    yield
    OffloadingSpecFactory._registry = original


def _patch_local_rank(monkeypatch, local_rank: int) -> None:
    """Mock the logical rank assigned by the distributed world group."""
    import vllm.distributed.parallel_state as parallel_state

    monkeypatch.setattr(
        parallel_state,
        "get_world_group",
        lambda: SimpleNamespace(local_rank=local_rank),
    )


def _create_spec(**kwargs: Any) -> OffloadingSpec:
    return OffloadingSpecFactory.create_spec(make_offloading_config(**kwargs))


def _capacity_tokens(spec: OffloadingSpec) -> str | int | float | bool:
    """The token capacity the manager of the spec publishes as an info label."""
    (info,) = spec.get_manager(None).config_info()
    return info["cpu_kv_cache_size_tokens"]


class SingleArgExternalOffloadingSpec(OffloadingSpec):
    def get_manager(self, offloading_parent) -> OffloadingManager:
        raise NotImplementedError

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        raise NotImplementedError


def test_pre_registered_specs_can_be_imported():
    for name in OffloadingSpecFactory._registry:
        cls = OffloadingSpecFactory._registry[name]()
        assert issubclass(cls, OffloadingSpec)


def test_cpu_spec_registered():
    cls = OffloadingSpecFactory._registry["CPUOffloadingSpec"]()
    assert cls is CPUOffloadingSpec


def test_tiering_spec_registered():
    cls = OffloadingSpecFactory._registry["TieringOffloadingSpec"]()
    assert cls is TieringOffloadingSpec


def test_get_spec_cls_returns_registered_class():
    spec_cls = OffloadingSpecFactory.get_spec_cls(make_offloading_config().extra_config)
    assert spec_cls is CPUOffloadingSpec


def test_get_spec_cls_defaults_to_cpu():
    spec_cls = OffloadingSpecFactory.get_spec_cls(
        make_offloading_config(spec_name=None).extra_config
    )
    assert spec_cls is CPUOffloadingSpec


def test_create_cpu_offloading_spec():
    spec = _create_spec()
    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks > 0


@pytest.mark.parametrize("shared_region", [False, True])
def test_cpu_spec_sizes_normalized_worker_layout(monkeypatch, shared_region):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(
        CPUOffloadingSpec, "_uses_shared_region", lambda _: shared_region
    )
    log_info = MagicMock()
    monkeypatch.setattr(cpu_spec_module.logger, "info", log_info)
    alignment = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    budget = alignment * 18
    spec = _create_spec(
        cpu_bytes_to_use=budget,
        worker_kv_bytes_per_block=16,
        blocks_per_chunk=2,
        world_size=6,
        tp_size=3,
        pp_size=2,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.cpu_page_size_per_worker == 32
    assert spec.kv_bytes_per_chunk == alignment * (6 if shared_region else 1)
    assert spec.num_chunks == (3 if shared_region else 18)
    assert spec.num_chunks * spec.kv_bytes_per_chunk <= budget
    # The chunks lost to per-rank padding are reported.
    assert log_info.called is shared_region
    if shared_region:
        assert log_info.call_args.args[1:] == (3, 15)


def test_cpu_spec_zero_worker_bytes_produces_empty_cache():
    spec = _create_spec(worker_kv_bytes_per_block=0, world_size=4)

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.cpu_page_size_per_worker == 0
    assert spec.kv_bytes_per_chunk == 0
    assert spec.num_chunks == 0


@pytest.mark.parametrize("blocks_per_chunk", [1, 2, 4])
def test_cpu_config_info_converts_slots_to_tokens(blocks_per_chunk: int):
    """One uncapped group makes the capacity the slot count in KV tokens.

    A slot holds blocks_per_chunk blocks of tokens_per_block tokens each, so
    dropping either factor understates the tier.
    """
    alignment = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    tokens_per_block = 8
    spec = _create_spec(
        cpu_bytes_to_use=alignment * 12,
        worker_kv_bytes_per_block=alignment,
        blocks_per_chunk=blocks_per_chunk,
        groups=(OffloadingGroupConfig(tokens_per_block, ("layer",), 0),),
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks == 12 // blocks_per_chunk
    assert _capacity_tokens(spec) == (
        spec.num_chunks * blocks_per_chunk * tokens_per_block
    )


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_cpu_config_info_capacity_accounts_for_tensor_parallel_copies(
    world_size: int,
):
    """A slot holds every worker's copy of the block, so capacity divides by TP.

    Without the num_copies factor a TP=4 tier would be reported at four times
    the tokens it can hold.
    """
    alignment = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    tokens_per_block = 8
    spec = _create_spec(
        cpu_bytes_to_use=alignment * 12,
        worker_kv_bytes_per_block=alignment,
        world_size=world_size,
        groups=(OffloadingGroupConfig(tokens_per_block, ("layer",), 0),),
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks == 12 // world_size
    assert _capacity_tokens(spec) == spec.num_chunks * tokens_per_block


@pytest.mark.parametrize(("local_world_size", "chunks"), [(4, 6), (2, 3)])
def test_cpu_config_info_capacity_dedups_a_replicated_layout(
    monkeypatch, local_world_size, chunks
):
    """One page-aligned copy per host counts against the engine's budget."""
    _install_runtime(monkeypatch, shared_region=True)
    alignment = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    tokens_per_block = 8
    spec = _create_spec(
        cpu_bytes_to_use=alignment * 13,
        worker_kv_bytes_per_block=alignment + 1,
        world_size=4,
        local_world_size=local_world_size,
        replicated_layout=True,
        groups=(OffloadingGroupConfig(tokens_per_block, ("layer",), 0),),
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks == chunks
    assert spec.kv_bytes_per_chunk == 2 * alignment
    assert spec.cpu_info.cpu_kv_cache_size_bytes == 12 * alignment
    assert _capacity_tokens(spec) == chunks * tokens_per_block


@pytest.mark.parametrize("shared_region", [False, True])
@pytest.mark.parametrize("replicated_bytes,split_bytes", [(16384, 1024), (1024, 8192)])
@pytest.mark.parametrize("blocks_per_chunk", [1, 3])
def test_cpu_mixed_groups_size_slots_for_one_copy(
    monkeypatch, shared_region, replicated_bytes, split_bytes, blocks_per_chunk
):
    _install_runtime(monkeypatch, shared_region=shared_region)
    spec = _create_spec(
        cpu_bytes_to_use=1 << 20,
        worker_kv_bytes_per_block=max(replicated_bytes, split_bytes),
        world_size=4,
        blocks_per_chunk=blocks_per_chunk,
        groups=(
            OffloadingGroupConfig(
                16,
                ("replicated",),
                0,
                kv_bytes_per_block=replicated_bytes,
                replicated_layout=True,
            ),
            OffloadingGroupConfig(16, ("split",), 1, kv_bytes_per_block=split_bytes),
        ),
    )
    assert isinstance(spec, CPUOffloadingSpec)
    if shared_region:
        expected = max(replicated_bytes, split_bytes) * blocks_per_chunk
    else:
        expected = 4 * max(replicated_bytes, split_bytes) * blocks_per_chunk
    expected = round_up(expected, spec.BLOCK_SIZE_ALIGNMENT)
    assert spec.kv_bytes_per_chunk == expected
    if shared_region:
        assert spec.cpu_page_size_per_worker == expected
    assert spec.num_chunks == (1 << 20) // expected
    assert spec.replicated_layout is shared_region
    slots_per_request = cdiv(4096, 16 * blocks_per_chunk) * (
        sum(layout.num_slots for layout in spec._group_slot_layouts.values())
        if shared_region
        else 2
    )
    assert _capacity_tokens(spec) == spec.num_chunks * 4096 // slots_per_request


def test_cpu_mixed_groups_pack_split_slices_into_aligned_slots(monkeypatch):
    _install_runtime(monkeypatch, shared_region=True)
    monkeypatch.setattr(CPUOffloadingSpec, "BLOCK_SIZE_ALIGNMENT", 8192)
    spec = _create_spec(
        cpu_bytes_to_use=1 << 20,
        worker_kv_bytes_per_block=6144,
        world_size=4,
        groups=(
            OffloadingGroupConfig(
                16, ("replicated",), 0, kv_bytes_per_block=6144, replicated_layout=True
            ),
            OffloadingGroupConfig(16, ("split",), 1, kv_bytes_per_block=4096),
        ),
    )
    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.kv_bytes_per_chunk == 8192
    assert spec.cpu_page_size_per_worker == 8192
    # Two 4 KiB slices fit in one 8 KiB slot, so four ranks need two slots.
    layouts = spec._group_slot_layouts
    assert {g: layout.num_slots for g, layout in layouts.items()} == {0: 1, 1: 2}
    assert layouts[1].rank_slot_ids == (0, 0, 1, 1)
    assert layouts[1].rank_offsets == (0, 4096, 0, 4096)


def test_cpu_mixed_groups_without_chunks_use_the_tensor_path(monkeypatch):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    _install_runtime(monkeypatch, shared_region=True)
    spec = _create_spec(
        cpu_bytes_to_use=1,
        worker_kv_bytes_per_block=8192,
        world_size=4,
        groups=(
            OffloadingGroupConfig(
                16, ("replicated",), 0, kv_bytes_per_block=8192, replicated_layout=True
            ),
            OffloadingGroupConfig(16, ("split",), 1, kv_bytes_per_block=1024),
        ),
    )
    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks == 0
    endpoint_calls: list[dict[str, Any]] = []

    def fake_endpoint_ctor(**kwargs):
        endpoint_calls.append(kwargs)
        return MagicMock()

    monkeypatch.setattr(cpu_spec_module, "LocalCPUEndpoint", fake_endpoint_ctor)
    monkeypatch.setattr(cpu_spec_module, "CPUOffloadingWorker", MagicMock())
    spec.create_worker(MagicMock())
    assert endpoint_calls[0]["mmap_region"] is None
    assert endpoint_calls[0]["groups"] == ()


@pytest.mark.parametrize("group_count", [1, 2])
@pytest.mark.parametrize("replicated", [False, True])
def test_uniform_groups_keep_their_existing_slot_layout(
    monkeypatch, group_count, replicated
):
    _install_runtime(monkeypatch, shared_region=True)
    page_bytes = 8192
    spec = _create_spec(
        cpu_bytes_to_use=1 << 20,
        worker_kv_bytes_per_block=page_bytes * group_count,
        world_size=4,
        replicated_layout=replicated,
        groups=tuple(
            OffloadingGroupConfig(
                16,
                (f"layer{i}",),
                i,
                kv_bytes_per_block=page_bytes,
                replicated_layout=replicated,
            )
            for i in range(group_count)
        ),
    )
    assert isinstance(spec, CPUOffloadingSpec)
    copies = 1 if replicated else 4
    row = round_up(page_bytes * group_count, spec.BLOCK_SIZE_ALIGNMENT) * copies
    assert spec.kv_bytes_per_chunk == row
    assert spec.num_chunks == (1 << 20) // row


def test_cpu_replicated_groups_keep_split_group_writers(monkeypatch):
    _install_runtime(monkeypatch, shared_region=True)
    spec = _create_spec(
        rank=1,
        world_size=2,
        groups=(
            OffloadingGroupConfig(
                16, ("replicated",), 0, kv_bytes_per_block=8, replicated_layout=True
            ),
            OffloadingGroupConfig(16, ("split",), 1, kv_bytes_per_block=8),
        ),
    )
    worker = OffloadingConnectorWorker(
        spec,
        VllmConfig(device_config=DeviceConfig(device="cpu")),
        KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]),
    )
    assert worker._is_store_writer


def test_cpu_config_info_mirrors_spec_sizing():
    """The published labels are the facts of the spec, not a second derivation.

    The frontend turns these keys into Prometheus label names, so a renamed key
    renames a label. The "cpu_" prefix keeps one name for the cache, standalone
    or as the primary tier of a tiering manager.
    """
    alignment = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    tokens_per_block = 16
    spec = _create_spec(
        cpu_bytes_to_use=alignment * 5,
        worker_kv_bytes_per_block=alignment,
        blocks_per_chunk=1,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.get_manager(None).config_info() == [
        {
            "cpu_num_chunks": spec.num_chunks,
            "cpu_blocks_per_chunk": spec.blocks_per_chunk,
            "cpu_kv_cache_size_bytes": spec.num_chunks * spec.kv_bytes_per_chunk,
            "cpu_kv_cache_size_tokens": spec.num_chunks * tokens_per_block,
        }
    ]


def test_cpu_config_info_zero_capacity_is_exact_not_unknown():
    """A tier sized to nothing holds zero tokens; that is known, not unknown."""
    spec = _create_spec(
        worker_kv_bytes_per_block=0,
        groups=(OffloadingGroupConfig(16, ("layer",), 0),),
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks == 0
    assert _capacity_tokens(spec) == 0


def test_cpu_config_info_capacity_shrinks_when_a_second_group_shares_slots():
    """Two groups take two chunks for one request, so the capacity halves."""
    one_group = _create_spec(groups=(OffloadingGroupConfig(16, ("full_layer",), 0),))
    two_groups = _create_spec(
        groups=(
            OffloadingGroupConfig(16, ("full_layer",), 0),
            OffloadingGroupConfig(16, ("swa_layer",), 1),
        ),
    )

    assert isinstance(one_group, CPUOffloadingSpec)
    assert isinstance(two_groups, CPUOffloadingSpec)
    assert two_groups.num_chunks == one_group.num_chunks
    one_capacity = _capacity_tokens(one_group)
    assert isinstance(one_capacity, int)
    assert _capacity_tokens(two_groups) == one_capacity // 2


def test_cpu_config_info_no_token_capacity_without_a_kv_cache_group():
    """A model with no KV cache has no group whose chunk size to apply."""
    spec = _create_spec(groups=())

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks > 0
    assert _capacity_tokens(spec) == "None"


def test_cpu_config_info_no_token_capacity_without_max_model_len():
    """The capacity holds at max_model_len, so an unknown length gives None."""
    spec = _create_spec(max_model_len=0)

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks > 0
    assert _capacity_tokens(spec) == "None"


def test_tiering_primary_tier_publishes_the_cpu_labels():
    """The primary tier must keep the labels, because it renders them itself.

    TieringOffloadingManager.config_info() does not touch a primary tier label,
    so a CPU fact keeps one name in both managers. The tiering spec passes the
    same config info as the CPU spec.
    """
    primary_tier = CPUPrimaryTierOffloadingManager(
        num_chunks=5,
        mmap_region=MagicMock(),
        info=CPUOffloadingInfo.from_config(
            make_offloading_config(blocks_per_chunk=2, max_model_len=1024),
            num_chunks=5,
            kv_bytes_per_chunk=4096,
        ),
    )

    assert primary_tier.config_info() == [
        {
            "cpu_num_chunks": 5,
            "cpu_blocks_per_chunk": 2,
            "cpu_kv_cache_size_bytes": 5 * 4096,
            # 5 slots of 32 tokens each, over a request of 32 chunks.
            "cpu_kv_cache_size_tokens": 160,
        }
    ]


@pytest.mark.skip_global_cleanup
def test_tiering_spec_passes_the_cpu_facts_to_the_primary_tier():
    """Primary-only tiering publishes the CPU capacity without a scheduler mmap."""
    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        blocks_per_chunk=2,
        max_model_len=1024,
    )
    assert isinstance(spec, TieringOffloadingSpec)

    manager = spec.get_manager(None)
    try:
        (primary_info,) = manager.config_info()
        assert primary_info == {
            "tier": "0:primary",
            "cpu_num_chunks": spec.num_chunks,
            "cpu_blocks_per_chunk": 2,
            "cpu_kv_cache_size_bytes": spec.num_chunks * spec.kv_bytes_per_chunk,
            # 32 tokens for each chunk, over a request of 32 chunks.
            "cpu_kv_cache_size_tokens": spec.num_chunks * 32,
        }
    finally:
        manager.shutdown()


@pytest.mark.skip_global_cleanup
@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="requires /dev/shm")
def test_tiering_spec_forwards_cpu_manager_params_to_the_primary_tier():
    """A CPU manager parameter in extra_config reaches the tiering primary tier."""
    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        engine_id=f"test-tiering-{uuid.uuid4().hex}",
        blocks_per_chunk=2,
        max_model_len=1024,
        extra_config={"max_tracker_size": 17},
    )
    manager = spec.get_manager(None)
    assert isinstance(manager, TieringOffloadingManager)
    try:
        assert manager.primary_tier.max_tracker_size == 17
    finally:
        manager.shutdown()


def test_tiering_spec_aligns_row_size():
    alignment = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        cpu_bytes_to_use=alignment * 3,
        worker_kv_bytes_per_block=16,
        blocks_per_chunk=2,
        world_size=6,
        tp_size=3,
        pp_size=2,
    )

    assert isinstance(spec, TieringOffloadingSpec)
    assert spec.cpu_page_size_per_worker == 32
    assert spec.kv_bytes_per_chunk == alignment
    assert spec.num_chunks == 3


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_tiering_spec_replicated_sizing_removes_world_factor(world_size: int):
    worker_kv_bytes_per_block = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        cpu_bytes_to_use=worker_kv_bytes_per_block * 8,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        world_size=world_size,
        replicated_layout=True,
    )

    assert isinstance(spec, TieringOffloadingSpec)
    assert spec.replicated_layout is True
    assert spec.cpu_page_size_per_worker == worker_kv_bytes_per_block
    assert spec.kv_bytes_per_chunk == worker_kv_bytes_per_block
    assert spec.num_chunks == 8


def test_tiering_spec_create_worker_uses_single_slot_for_replicated_layout(monkeypatch):
    import vllm.v1.kv_offload.tiering.spec as tiering_spec_module

    worker_kv_bytes_per_block = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        cpu_bytes_to_use=worker_kv_bytes_per_block * 8,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        rank=3,
        world_size=4,
        local_world_size=2,
        replicated_layout=True,
    )
    assert isinstance(spec, TieringOffloadingSpec)

    region = MagicMock()
    region_calls: list[dict[str, Any]] = []
    worker_calls: list[dict[str, Any]] = []

    def fake_region_ctor(**kwargs):
        region_calls.append(kwargs)
        return region

    endpoint = MagicMock()
    endpoint_calls: list[dict[str, Any]] = []

    def fake_worker_ctor(**kwargs):
        worker_calls.append(kwargs)
        return MagicMock()

    def fake_endpoint_ctor(**kwargs):
        endpoint_calls.append(kwargs)
        return endpoint

    monkeypatch.setattr(tiering_spec_module, "SharedOffloadRegion", fake_region_ctor)
    monkeypatch.setattr(tiering_spec_module, "CPUOffloadingWorker", fake_worker_ctor)
    monkeypatch.setattr(tiering_spec_module, "LocalCPUEndpoint", fake_endpoint_ctor)
    _patch_local_rank(monkeypatch, 1)

    kv_caches = MagicMock()
    spec.create_worker(kv_caches)

    assert region_calls[0]["rank"] == 0
    # Workers share the slot, so each pre-faults only its share of the region.
    assert region_calls[0]["populate_shard"] == (1, 2)
    assert region_calls[0]["kv_bytes_per_chunk"] == worker_kv_bytes_per_block
    assert endpoint_calls[0]["mmap_region"] is region
    assert endpoint_calls[0]["kv_caches"] is kv_caches
    assert worker_calls[0]["endpoint"] is endpoint


@pytest.mark.parametrize(
    "rank,local_rank,world_size,per_rank_engine,replicas,expected_slot,unlink_owner,expected_populate_shard",
    [
        (1, 0, 4, False, 1, 1, True, None),  # first worker on a second Ray host
        (2, 1, 4, False, 1, 2, False, None),
        (2, 0, 4, True, 1, 0, False, None),  # per-rank scheduler unlinks
        (2, 0, 4, False, 2, 1, True, None),  # two canonical KV heads
        (3, 3, 4, False, 4, 0, False, (3, 4)),  # single canonical copy shards prefault
        (0, 0, 1, False, 1, 0, True, None),  # single local worker needs no shard split
    ],
)
def test_tiering_spec_create_sharded_worker(
    monkeypatch,
    rank,
    local_rank,
    world_size,
    per_rank_engine,
    replicas,
    expected_slot,
    unlink_owner,
    expected_populate_shard,
):
    import vllm.v1.kv_offload.tiering.spec as tiering_spec_module

    config = make_offloading_config(
        spec_name="TieringOffloadingSpec",
        worker_kv_bytes_per_block=SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
        rank=rank,
        world_size=world_size,
        tp_size=2 if per_rank_engine else world_size,
        per_rank_engine=per_rank_engine,
        canonical_layout=replicas > 1,
    )
    spec = TieringOffloadingSpec(replace(config, canonical_kv_replicas=replicas))

    region = MagicMock()
    monkeypatch.setattr(tiering_spec_module, "SharedOffloadRegion", region)
    monkeypatch.setattr(tiering_spec_module, "CPUOffloadingWorker", MagicMock())
    monkeypatch.setattr(tiering_spec_module, "LocalCPUEndpoint", MagicMock())
    _patch_local_rank(monkeypatch, local_rank)

    spec.create_worker(CanonicalKVCaches(tensors=[], group_data_refs=[]))

    args = region.call_args.kwargs
    assert args["rank"] == expected_slot
    assert (args["rank"] + 1) * args["cpu_page_size"] <= args["kv_bytes_per_chunk"]
    assert args["unlink_owner"] is unlink_owner
    assert args["populate_shard"] == expected_populate_shard


@pytest.mark.parametrize(
    "secondary_tiers,canonical_layout,is_parallelism_agnostic,replicated_layout,warns",
    [
        ([{"type": "example"}], False, True, False, True),
        ([{"type": "example"}], False, False, False, True),
        ([{"type": "example"}], True, False, False, True),
        ([{"type": "example"}], True, True, False, False),
        ([{"type": "example"}], False, False, True, False),
        ([], False, False, False, False),
    ],
)
def test_tiering_spec_warns_when_secondary_tiers_are_topology_bound(
    caplog_vllm,
    monkeypatch,
    secondary_tiers,
    canonical_layout,
    is_parallelism_agnostic,
    replicated_layout,
    warns,
):
    """Direct-layout KV warns even when it is flagged parallelism-agnostic,
    unless it is replicated MLA, which FileMapper shares across TP sizes."""
    import vllm.v1.kv_offload.tiering.spec as tiering_spec_module

    for name in ("SharedOffloadRegion", "CPUPrimaryTierOffloadingManager"):
        monkeypatch.setattr(tiering_spec_module, name, MagicMock())
    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        worker_kv_bytes_per_block=4096,
        world_size=2 if replicated_layout else 1,
        is_parallelism_agnostic=is_parallelism_agnostic,
        replicated_layout=replicated_layout,
        canonical_layout=canonical_layout,
        extra_config={"secondary_tiers": secondary_tiers},
    )

    spec.get_manager(None).shutdown()

    warnings = [
        record
        for record in caplog_vllm.records
        if record.name == tiering_spec_module.__name__
        and record.levelno == logging.WARNING
    ]
    assert len(warnings) == int(warns)


@pytest.mark.parametrize(
    ("supported", "expected"),
    [(True, True), (False, False)],
    ids=["supported", "other"],
)
def test_cpu_spec_async_init_platform_gate(
    monkeypatch, supported: bool, expected: bool
):
    # async_init is honored where the platform runtime supports it (CUDA, XPU),
    # and falls back to a synchronous setup elsewhere.
    _install_runtime(monkeypatch, shared_region=True, async_init=supported)
    spec = _create_spec(extra_config={"async_init": True})

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.async_init is expected


@pytest.mark.parametrize(
    "page_size", [16, 8], ids=["worker-init-fails", "worker-shutdown"]
)
def test_tiering_spec_cleanup_before_scheduler_mapping(
    monkeypatch, tmp_path, page_size
):
    from vllm.platforms import PlatformEnum, current_platform

    monkeypatch.setattr(current_platform, "_enum", PlatformEnum.CUDA)
    monkeypatch.setattr(
        "vllm.v1.kv_offload.cpu.shared_offload_region.SHM_PATH", str(tmp_path)
    )
    monkeypatch.setattr("vllm.v1.kv_offload.cpu.endpoints.local.PIN_MEMORY", False)
    config = make_offloading_config(
        spec_name="TieringOffloadingSpec",
        worker_kv_bytes_per_block=8,
        extra_config={"secondary_tiers": [{"type": "example"}]},
    )
    spec = TieringOffloadingSpec(config)
    monkeypatch.setattr(spec, "_shared_region_barrier", lambda: None)
    tensor = torch.empty((1, page_size), dtype=torch.int8)
    caches = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor, page_size)],
        group_data_refs=[[CanonicalKVCacheRef(0, page_size)]],
    )
    path = tmp_path / f"vllm_offload_{config.engine_id}.mmap"
    if page_size > config.worker_kv_bytes_per_block:
        with pytest.raises(AssertionError, match="exceeds worker area"):
            spec.create_worker(caches)
    else:
        creator = spec.create_worker(caches)
        try:
            spec.create_worker(caches).shutdown()  # A joiner leaves the name available.
            assert path.exists()
        finally:
            creator.shutdown()
    assert not path.exists()


def test_tiering_spec_scheduler_region_uses_startup_barrier(monkeypatch):
    import vllm.v1.kv_offload.tiering.spec as tiering_spec_module

    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        worker_kv_bytes_per_block=4096,
        world_size=2,
        per_rank_engine=True,
    )
    assert isinstance(spec, TieringOffloadingSpec)

    region = MagicMock()
    region.create_kv_memoryview.return_value = MagicMock()
    region_calls: list[dict[str, Any]] = []

    def fake_region_ctor(**kwargs):
        region_calls.append(kwargs)
        if kwargs["barrier"] is not None:
            kwargs["barrier"]()
        return region

    barrier = MagicMock()
    monkeypatch.setattr(tiering_spec_module, "SharedOffloadRegion", fake_region_ctor)
    monkeypatch.setattr(spec, "_shared_region_barrier", barrier)

    spec.get_manager(None)

    assert region_calls[0]["barrier"] is barrier
    assert region_calls[0]["unlink_owner"] is True
    assert region_calls[0]["join_only"] is True
    barrier.assert_called_once_with()
    region._unlink.assert_not_called()


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_cpu_spec_replicated_sizing_on_shared_region(monkeypatch, world_size: int):
    # On CUDA the default spec honors
    # replicated layout: a single MLA copy (num_copies=1), matching tiering.

    _install_runtime(monkeypatch, shared_region=True)
    worker_kv_bytes_per_block = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    spec = _create_spec(
        cpu_bytes_to_use=worker_kv_bytes_per_block * 8,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        world_size=world_size,
        replicated_layout=True,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.replicated_layout is True
    assert spec.cpu_page_size_per_worker == worker_kv_bytes_per_block
    assert spec.kv_bytes_per_chunk == worker_kv_bytes_per_block
    assert spec.num_chunks == 8


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_cpu_spec_replicated_disabled_without_shared_region(
    monkeypatch, world_size: int
):
    # Data-loss guard: platforms without shared regions keep a private pinned
    # tensor (no shared medium), so replicated layout MUST stay off. Otherwise
    # the rank-0 writer gate would ack rank>0 stores without writing, leaving
    # those private buffers empty and corrupting subsequent loads.

    _install_runtime(monkeypatch, shared_region=False)
    worker_kv_bytes_per_block = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    spec = _create_spec(
        cpu_bytes_to_use=worker_kv_bytes_per_block * world_size * 2,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        world_size=world_size,
        replicated_layout=True,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.replicated_layout is False
    assert spec.cpu_page_size_per_worker == worker_kv_bytes_per_block
    assert spec.kv_bytes_per_chunk == worker_kv_bytes_per_block * world_size
    assert spec.num_chunks == 2


@pytest.mark.parametrize("config_replicated", [True, False])
@pytest.mark.parametrize(
    ("cuda_alike", "rocm", "shared_region"),
    [(True, False, True), (True, True, False), (False, False, False)],
    ids=["cuda", "rocm", "non-cuda-alike"],
)
def test_cpu_spec_replicated_layout_truth_matrix(
    monkeypatch,
    cuda_alike: bool,
    rocm: bool,
    shared_region: bool,
    config_replicated: bool,
):
    # replicated_layout is enabled iff the config gate passes AND the deployment
    # actually allocates on the shared region.

    _install_runtime(monkeypatch, shared_region=cuda_alike and not rocm)
    worker_kv_bytes_per_block = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    spec = _create_spec(
        cpu_bytes_to_use=worker_kv_bytes_per_block * 8,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        world_size=4,
        replicated_layout=config_replicated,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.replicated_layout is (shared_region and config_replicated)


_GiB = 1 << 30
# RAM - RAM / 64 - 1.5 GiB.
_KFD_LIMIT_1TIB = (1 << 40) - (16 << 30) - (3 << 29)
_SOCKETS = (frozenset({0, 1}), frozenset({2, 3}))


def _install_rocm(
    monkeypatch,
    tmp_path,
    *,
    mem_total: int,
    shm_free: int,
    no_limit: bool = False,
    sockets: str = "0" * 16,
) -> Any:
    """The ROCm runtime on a node with `mem_total` RAM and `shm_free` bytes left
    in /dev/shm, with its devices on `sockets`. Returns the disk usage, for a test
    to change."""
    import vllm.v1.kv_offload.cpu.platforms.rocm as rocm_platform
    import vllm.v1.kv_offload.cpu.spec as cpu_spec
    import vllm.v1.kv_offload.tiering.spec as tiering_spec

    param = tmp_path / "no_system_mem_limit"
    param.write_text("Y\n" if no_limit else "N\n")
    monkeypatch.setattr(rocm_platform, "_KFD_NO_SYSTEM_MEM_LIMIT", str(param))
    monkeypatch.setattr(
        rocm_platform.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=mem_total),
    )
    usage = SimpleNamespace(total=1 << 50, free=shm_free)
    monkeypatch.setattr(
        cpu_spec, "shutil", SimpleNamespace(disk_usage=lambda path: usage)
    )
    runtime = RocmRuntime()
    monkeypatch.setattr(
        runtime, "device_socket_cpus", lambda: [_SOCKETS[int(s)] for s in sockets]
    )
    monkeypatch.setattr(cpu_spec, "get_device_runtime", lambda: runtime)
    monkeypatch.setattr(tiering_spec, "get_device_runtime", lambda: runtime)
    return usage


def _plan(
    spec_cls: type[OffloadingSpec] = CPUOffloadingSpec, **kwargs: Any
) -> tuple[int, ...] | None:
    kwargs = {"world_size": 8, "replicated_layout": True, **kwargs}
    return spec_cls.plan_shared_host_kv_groups(make_offloading_config(**kwargs))


@pytest.mark.parametrize(
    ("no_limit", "shm_free", "engines", "fit"),
    [
        # Each worker registers its copy, after 10 GiB of headroom apiece.
        pytest.param(False, 1 << 50, {}, (_KFD_LIMIT_1TIB - 80 * _GiB) // 8, id="kfd"),
        # Each engine leaves 1 GiB of /dev/shm to its message queues.
        pytest.param(True, 100 * _GiB, {}, 99 * _GiB, id="shm"),
        pytest.param(False, 100 * _GiB, {}, 99 * _GiB, id="shm-below-kfd"),
        # Two engines on the node split both limits.
        pytest.param(
            False,
            1 << 50,
            {"node_data_parallel_size": 2},
            (_KFD_LIMIT_1TIB - 160 * _GiB) // 16,
            id="kfd-dp2",
        ),
        # Engines on other nodes do not.
        pytest.param(
            False,
            1 << 50,
            {"data_parallel_size": 2},
            (_KFD_LIMIT_1TIB - 80 * _GiB) // 8,
            id="kfd-dp2-on-two-nodes",
        ),
        pytest.param(
            True, 100 * _GiB, {"node_data_parallel_size": 2}, 49 * _GiB, id="shm-dp2"
        ),
    ],
)
def test_rocm_shares_replicated_kv_iff_it_fits(
    caplog_vllm, monkeypatch, tmp_path, no_limit, shm_free, engines, fit
):
    _install_rocm(
        monkeypatch,
        tmp_path,
        mem_total=1 << 40,
        shm_free=shm_free,
        no_limit=no_limit,
    )
    assert _plan(cpu_bytes_to_use=fit, **engines) == (0,) * 8
    assert not caplog_vllm.records
    assert _plan(cpu_bytes_to_use=fit + 1, **engines) is None
    # The warning names the largest size that fits.
    (record,) = caplog_vllm.records
    assert record.levelno == logging.WARNING
    assert f"At most {fit} (" in record.getMessage()


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"replicated_layout": False}, id="not-replicated"),
        pytest.param({"local_world_size": 4}, id="multi-node"),
        pytest.param(
            {"cpu_bytes_to_use": None, "default_num_blocks": 16}, id="sized-by-blocks"
        ),
        pytest.param({"spec_cls": TieringOffloadingSpec}, id="tiering"),
    ],
)
def test_rocm_keeps_default_layout_silently(caplog_vllm, monkeypatch, tmp_path, kwargs):
    _install_rocm(
        monkeypatch, tmp_path, mem_total=1 << 40, shm_free=1 << 50, no_limit=True
    )
    assert _plan(**kwargs) is None
    assert not caplog_vllm.records


@pytest.mark.parametrize(
    ("sockets", "first", "plan"),
    [
        ("00001111", 0, (0, 0, 0, 0, 1, 1, 1, 1)),
        ("01010101", 0, (0, 1, 0, 1, 0, 1, 0, 1)),
        # The second of two engines, all on the second socket.
        ("0000000011111111", 8, (0,) * 8),
        # Fewer devices than workers: the topology is unknown.
        ("0000", 0, None),
    ],
)
def test_rocm_keeps_a_copy_per_socket(monkeypatch, tmp_path, sockets, first, plan):
    _install_rocm(
        monkeypatch, tmp_path, mem_total=1 << 40, shm_free=1 << 50, sockets=sockets
    )
    # Each worker registers only its own copy.
    fit = (_KFD_LIMIT_1TIB - 80 * _GiB) // 8 * len(set(plan or (0,)))
    assert _plan(cpu_bytes_to_use=fit, first_device_index=first) == plan
    assert _plan(cpu_bytes_to_use=fit + 1, first_device_index=first) is None


def test_rocm_dp_engines_can_decide_differently(monkeypatch, tmp_path):
    # Two TP4 engines on six devices of one socket and two of the other. The
    # second one's workers register half as much each, so only it fits.
    _install_rocm(
        monkeypatch, tmp_path, mem_total=1 << 40, shm_free=1 << 50, sockets="00000011"
    )
    cpu_bytes = (_KFD_LIMIT_1TIB - 80 * _GiB) // 8 + 1
    config: dict[str, Any] = {
        "world_size": 4,
        "node_data_parallel_size": 2,
        "cpu_bytes_to_use": cpu_bytes,
    }
    assert _plan(first_device_index=0, **config) is None
    assert _plan(first_device_index=4, **config) == (0, 0, 1, 1)


def test_rocm_dp_engines_share_with_the_documented_shm_space(monkeypatch, tmp_path):
    # Twice the combined tiers plus 1 GiB per engine is enough for the engine
    # that decides after the other one allocated. Without the 1 GiB it is not.
    config: dict[str, Any] = {"cpu_bytes_to_use": _GiB, "node_data_parallel_size": 2}
    usage = _install_rocm(
        monkeypatch, tmp_path, mem_total=1 << 40, shm_free=(2 * 2 + 2) * _GiB
    )
    assert _plan(**config) == (0,) * 8
    usage.free -= _GiB
    assert _plan(**config) == (0,) * 8

    usage.free = 2 * 2 * _GiB
    assert _plan(**config) == (0,) * 8
    usage.free -= _GiB
    assert _plan(**config) is None


def test_worker_starts_where_affinity_changes_are_blocked(monkeypatch):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    set_affinity = MagicMock(side_effect=PermissionError)
    bind_memory = MagicMock()
    monkeypatch.setattr(cpu_spec_module.os, "sched_getaffinity", lambda _: {0, 1, 2})
    monkeypatch.setattr(cpu_spec_module.os, "sched_setaffinity", set_affinity)
    monkeypatch.setattr(cpu_spec_module, "bind_memory_to_cpus", bind_memory)
    with cpu_spec_module._run_on(_SOCKETS[0], _GiB):
        # The memory policy can still place the pages.
        bind_memory.assert_called_once_with(_SOCKETS[0], _GiB)
    # Nothing was changed, so nothing is restored.
    set_affinity.assert_called_once_with(0, {0, 1})

    # A failed restore does not stop the worker either.
    set_affinity.side_effect = [None, OSError]
    with cpu_spec_module._run_on(_SOCKETS[0], _GiB):
        pass
    set_affinity.assert_called_with(0, {0, 1, 2})


def test_platforms_with_shared_region_are_not_asked_to_fit(monkeypatch):
    runtime = _install_runtime(monkeypatch, shared_region=True)
    assert _plan() is None
    runtime.host_registration_budget.assert_not_called()


@pytest.mark.parametrize(
    ("plan", "num_chunks"),
    [(None, 8), ((0,) * 8, 64), ((0, 0, 0, 0, 1, 1, 1, 1), 32)],
)
def test_rocm_specs_follow_the_engine_decision(monkeypatch, tmp_path, plan, num_chunks):
    # Workers allocate before the scheduler sizes its tier. Neither looks at the
    # node again, so all agree on the layout and the chunk count.
    usage = _install_rocm(monkeypatch, tmp_path, mem_total=1 << 40, shm_free=60 * _GiB)
    block = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT

    def layout(rank: int = 0):
        spec = _create_spec(
            rank=rank,
            world_size=8,
            cpu_bytes_to_use=block * 64,
            worker_kv_bytes_per_block=block,
            replicated_layout=True,
            shared_host_kv_groups=plan,
        )
        assert isinstance(spec, CPUOffloadingSpec)
        return spec.replicated_layout, spec._uses_shared_region(), spec.num_chunks

    workers = {layout(rank) for rank in range(8)}
    usage.free = 0
    shares = plan is not None
    assert workers == {layout()} == {(shares, shares, num_chunks)}


def test_rocm_workers_share_a_region_per_copy(monkeypatch, tmp_path):
    # Workers 0 and 2 map and register one copy, worker 1 the other. A worker whose
    # registration fails keeps using them pageable, so the layout does not depend on it.
    import vllm.v1.kv_offload.cpu.endpoints.local as local_endpoint
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    _install_rocm(
        monkeypatch, tmp_path, mem_total=1 << 40, shm_free=60 * _GiB, sockets="010"
    )
    barrier = MagicMock()
    block = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    regions: dict[int, SharedOffloadRegion] = {}
    shards: dict[int, tuple[int, int]] = {}
    affinity = [_SOCKETS[0] | _SOCKETS[1]]
    monkeypatch.setattr(cpu_spec_module.os, "sched_getaffinity", lambda _: affinity[-1])
    monkeypatch.setattr(
        cpu_spec_module.os, "sched_setaffinity", lambda _, cpus: affinity.append(cpus)
    )

    bound: list[tuple[frozenset[int], int]] = []

    @contextlib.contextmanager
    def bind_memory(*args):
        bound.append(args)
        yield
        bound.pop()

    monkeypatch.setattr(cpu_spec_module, "bind_memory_to_cpus", bind_memory)

    def region_ctor(**kwargs):
        # The pages are first touched on, and bound to, the socket of the worker's
        # device, which also has to hold the other engine's copy.
        assert affinity[-1] == _SOCKETS[rank % 2]
        assert bound == [(_SOCKETS[rank % 2], 2 * block * 8)]
        path = str(tmp_path / kwargs["engine_id"])
        shards[rank] = kwargs["populate_shard"]
        regions[rank] = SharedOffloadRegion(**kwargs, mmap_path=path)
        return regions[rank]

    registered: list[int] = []
    unregister = MagicMock()
    monkeypatch.setattr(cpu_spec_module, "SharedOffloadRegion", region_ctor)
    monkeypatch.setattr(cpu_spec_module, "CPUOffloadingWorker", MagicMock())
    monkeypatch.setattr(local_endpoint, "PIN_MEMORY", True)
    monkeypatch.setattr(RocmRuntime, "unregister_host", unregister)
    # The first rank of a copy unlinks its file, so it comes last without a real
    # barrier.
    for rank, registers in ((2, False), (1, True), (0, True)):
        monkeypatch.setattr(
            RocmRuntime,
            "register_host",
            lambda self, ptr, size, ok=registers: registered.append(size) or ok,
        )
        _patch_local_rank(monkeypatch, rank)
        spec = _create_spec(
            rank=rank,
            world_size=3,
            node_data_parallel_size=2,
            cpu_bytes_to_use=block * 16,
            worker_kv_bytes_per_block=block,
            replicated_layout=True,
            shared_host_kv_groups=(0, 1, 0),
        )
        assert isinstance(spec, CPUOffloadingSpec)
        # The other DP engine may keep private buffers and never reach a barrier,
        # so only this engine's workers wait for each other.
        assert spec._shared_region_barrier is cpu_spec_module._engine_barrier
        monkeypatch.setattr(spec, "_shared_region_barrier", barrier)
        spec.create_worker(CanonicalKVCaches(tensors=[], group_data_refs=[]))

    try:
        assert barrier.call_count == 2 * 3
        assert affinity[-1] == affinity[0]
        assert registered == [block * 8] * 3
        assert shards == {0: (0, 2), 1: (0, 1), 2: (1, 2)}
        assert {r: regions[r].is_pinned for r in range(3)} == {0: 1, 1: 1, 2: 0}
        regions[0].base_tensor[5] = 7
        assert [int(regions[r].base_tensor[5]) for r in range(3)] == [7, 0, 7]
    finally:
        for region in regions.values():
            region.cleanup()


def test_rocm_non_replicated_tier_needs_no_shm(monkeypatch, tmp_path):
    # A 768 MiB tier on a 1 GiB /dev/shm with 709 MiB free keeps private buffers.
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    _install_rocm(monkeypatch, tmp_path, mem_total=128 * _GiB, shm_free=709 << 20)
    config: dict[str, Any] = {
        "world_size": 4,
        "cpu_bytes_to_use": 768 << 20,
        "worker_kv_bytes_per_block": 1 << 20,
        "replicated_layout": False,
    }
    assert _plan(**config) is None
    spec = _create_spec(**config)
    assert isinstance(spec, CPUOffloadingSpec)
    endpoint_ctor, region_ctor = MagicMock(), MagicMock()
    monkeypatch.setattr(cpu_spec_module, "LocalCPUEndpoint", endpoint_ctor)
    monkeypatch.setattr(cpu_spec_module, "SharedOffloadRegion", region_ctor)
    monkeypatch.setattr(cpu_spec_module, "CPUOffloadingWorker", MagicMock())
    spec.create_worker(MagicMock())

    region_ctor.assert_not_called()
    assert endpoint_ctor.call_args.kwargs["mmap_region"] is None


@pytest.mark.parametrize("cpu_bytes", [64 << 20, _GiB, 64 * _GiB])
def test_rocm_tiering_starts_whatever_the_kfd_limit(monkeypatch, tmp_path, cpu_bytes):
    # 40 GiB of per-worker headroom exceeds this node's limit. Tiering still
    # starts, and a worker that cannot register its region leaves it pageable.
    _install_rocm(monkeypatch, tmp_path, mem_total=32 * _GiB, shm_free=1 << 50)
    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        world_size=4,
        cpu_bytes_to_use=cpu_bytes,
        worker_kv_bytes_per_block=1 << 20,
    )
    assert isinstance(spec, TieringOffloadingSpec)
    assert spec.num_chunks == cpu_bytes // (4 << 20)


@pytest.mark.parametrize("worker_fails", [False, True])
def test_cpu_spec_create_worker_uses_mmap_on_cuda(monkeypatch, worker_fails):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    _install_runtime(monkeypatch, shared_region=True)
    worker_kv_bytes_per_block = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    spec = _create_spec(
        cpu_bytes_to_use=worker_kv_bytes_per_block * 8,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        world_size=4,
    )
    assert isinstance(spec, CPUOffloadingSpec)

    region = MagicMock()
    region_calls: list[dict[str, Any]] = []
    worker_calls: list[dict[str, Any]] = []

    def fake_region_ctor(**kwargs):
        region_calls.append(kwargs)
        return region

    endpoint = MagicMock()
    endpoint_calls: list[dict[str, Any]] = []

    def fake_worker_ctor(**kwargs):
        if worker_fails:
            raise RuntimeError("worker setup failed")
        worker_calls.append(kwargs)
        return MagicMock()

    def fake_endpoint_ctor(**kwargs):
        endpoint_calls.append(kwargs)
        return endpoint

    monkeypatch.setattr(cpu_spec_module, "SharedOffloadRegion", fake_region_ctor)
    monkeypatch.setattr(cpu_spec_module, "CPUOffloadingWorker", fake_worker_ctor)
    monkeypatch.setattr(cpu_spec_module, "LocalCPUEndpoint", fake_endpoint_ctor)
    _patch_local_rank(monkeypatch, 1)
    monkeypatch.setattr(cpu_spec_module, "check_shm_free_space", MagicMock())
    monkeypatch.setattr(spec, "_shared_region_barrier", MagicMock())

    kv_caches = MagicMock()
    if worker_fails:
        with pytest.raises(RuntimeError, match="worker setup failed"):
            spec.create_worker(kv_caches)
        endpoint.abort_startup_cleanup.assert_called_once_with()
        endpoint.cleanup.assert_not_called()
        region.abort_startup_cleanup.assert_not_called()
        return
    spec.create_worker(kv_caches)

    # The logical rank keys its private region, regardless of the CUDA device.
    assert region_calls[0]["engine_id"] == "test-engine_1"
    assert region_calls[0]["rank"] == 0
    assert region_calls[0]["kv_bytes_per_chunk"] == worker_kv_bytes_per_block
    assert region_calls[0]["private"] is True
    assert region_calls[0]["unlink_owner"] is True
    assert endpoint_calls[0]["kv_caches"] is kv_caches
    assert endpoint_calls[0]["mmap_region"] is region
    assert worker_calls[0]["endpoint"] is endpoint


def test_cpu_spec_create_worker_uses_tensor_path_without_shared_region(monkeypatch):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    _install_runtime(monkeypatch, shared_region=False)
    spec = _create_spec(worker_kv_bytes_per_block=4096, world_size=4)
    assert isinstance(spec, CPUOffloadingSpec)

    region_calls: list[dict[str, Any]] = []
    worker_calls: list[dict[str, Any]] = []

    def fake_region_ctor(**kwargs):
        region_calls.append(kwargs)
        return MagicMock()

    endpoint = MagicMock()
    endpoint_calls: list[dict[str, Any]] = []

    def fake_worker_ctor(**kwargs):
        worker_calls.append(kwargs)
        return MagicMock()

    def fake_endpoint_ctor(**kwargs):
        endpoint_calls.append(kwargs)
        return endpoint

    monkeypatch.setattr(cpu_spec_module, "SharedOffloadRegion", fake_region_ctor)
    monkeypatch.setattr(cpu_spec_module, "CPUOffloadingWorker", fake_worker_ctor)
    monkeypatch.setattr(cpu_spec_module, "LocalCPUEndpoint", fake_endpoint_ctor)

    spec.create_worker(MagicMock())

    # ROCm and non-CUDA-alike platforms use the per-rank pinned-tensor path.
    assert region_calls == []
    assert endpoint_calls[0]["mmap_region"] is None
    assert worker_calls[0]["endpoint"] is endpoint


def test_cpu_spec_create_worker_skips_mmap_for_empty_cache(monkeypatch):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    # worker_kv_bytes_per_block=0 yields num_chunks=0; a zero-byte region cannot
    # be mmap'd, so even on CUDA this must fall back to the tensor path.
    _install_runtime(monkeypatch, shared_region=True)
    spec = _create_spec(worker_kv_bytes_per_block=0, world_size=4)
    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks == 0

    region_calls: list[dict[str, Any]] = []
    worker_calls: list[dict[str, Any]] = []

    endpoint = MagicMock()
    endpoint_calls: list[dict[str, Any]] = []

    def fake_endpoint_ctor(**kwargs):
        endpoint_calls.append(kwargs)
        return endpoint

    monkeypatch.setattr(
        cpu_spec_module,
        "SharedOffloadRegion",
        lambda **kwargs: region_calls.append(kwargs),
    )
    monkeypatch.setattr(
        cpu_spec_module,
        "CPUOffloadingWorker",
        lambda **kwargs: worker_calls.append(kwargs),
    )
    monkeypatch.setattr(cpu_spec_module, "LocalCPUEndpoint", fake_endpoint_ctor)

    spec.create_worker(MagicMock())

    assert region_calls == []
    assert endpoint_calls[0]["mmap_region"] is None
    assert worker_calls[0]["endpoint"] is endpoint


@pytest.mark.parametrize(
    (
        "replicated_layout",
        "local_rank",
        "world_size",
        "tp_size",
        "data_parallel_size",
        "per_rank_engine",
        "expected_worker_rank",
        "expected_rank",
        "expected_owner",
    ),
    [
        (True, 1, 4, 4, 1, False, 1, 0, False),  # shared slot, worker rank 1
        (True, 0, 4, 4, 1, False, 0, 0, True),  # shared slot, worker rank 0
        (True, 2, 4, 2, 2, True, 0, 0, True),  # replicated layout, next DP rank 0
        (False, 2, 4, 2, 2, True, 0, 0, True),  # external DP engine 1, rank 0
        (False, 3, 4, 2, 2, True, 1, 0, True),  # external DP engine 1, rank 1
        (False, 2, 4, 2, 1, True, 0, 0, True),  # independent DP config, rank 0
    ],
)
def test_cpu_spec_create_worker_rank_assignment(
    monkeypatch,
    replicated_layout,
    local_rank,
    world_size,
    tp_size,
    data_parallel_size,
    per_rank_engine,
    expected_worker_rank,
    expected_rank,
    expected_owner,
):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(CPUOffloadingSpec, "_uses_shared_region", lambda _: True)
    worker_kv_bytes_per_block = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    spec = _create_spec(
        cpu_bytes_to_use=worker_kv_bytes_per_block * 8,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        world_size=world_size,
        tp_size=tp_size,
        data_parallel_size=data_parallel_size,
        per_rank_engine=per_rank_engine,
        replicated_layout=replicated_layout,
    )
    assert isinstance(spec, CPUOffloadingSpec)

    region_calls: list[dict[str, Any]] = []
    memory_check = MagicMock()
    barrier = MagicMock()

    def fake_region_ctor(**kwargs):
        region_calls.append(kwargs)
        return MagicMock()

    monkeypatch.setattr(cpu_spec_module, "SharedOffloadRegion", fake_region_ctor)
    monkeypatch.setattr(cpu_spec_module, "CPUOffloadingWorker", MagicMock())
    monkeypatch.setattr(cpu_spec_module, "LocalCPUEndpoint", MagicMock())
    monkeypatch.setattr(cpu_spec_module, "check_shm_free_space", memory_check)
    monkeypatch.setattr(spec, "_shared_region_barrier", barrier)
    _patch_local_rank(monkeypatch, local_rank)

    assert spec.worker_rank == expected_worker_rank
    spec.create_worker(MagicMock())

    assert region_calls[0]["rank"] == expected_rank
    assert region_calls[0]["unlink_owner"] is expected_owner
    assert region_calls[0]["private"] is not replicated_layout
    if replicated_layout:
        assert region_calls[0]["populate_shard"] == (
            expected_worker_rank,
            tp_size if per_rank_engine else world_size,
        )
        memory_check.assert_not_called()
        barrier.assert_not_called()
    else:
        memory_check.assert_called_once()
        barrier.assert_called_once_with()


@pytest.mark.parametrize(
    (
        "replicated_layout",
        "rank",
        "local_rank",
        "world_size",
        "local_world_size",
        "expected_engine_id",
        "capacity_error",
    ),
    [
        (True, 1, 1, 5, 4, "test-engine", False),
        (True, 2, 0, 4, 2, "test-engine", False),
        (False, 1, 1, 5, 4, "test-engine_1", False),
        (False, 0, 0, 5, 4, "test-engine_0", False),
        (False, 3, 3, 6, 4, "test-engine_3", False),
        # Different nodes can reuse local-rank names in their separate /dev/shm.
        (False, 7, 1, 8, 2, "test-engine_1", False),
        (False, 0, 0, 5, 4, "test-engine_0", True),
    ],
)
def test_cpu_spec_create_worker_region_assignment(
    monkeypatch,
    replicated_layout,
    rank,
    local_rank,
    world_size,
    local_world_size,
    expected_engine_id,
    capacity_error,
):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    _install_runtime(monkeypatch, shared_region=True)
    worker_kv_bytes_per_block = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    spec = _create_spec(
        cpu_bytes_to_use=worker_kv_bytes_per_block * 8,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        rank=rank,
        world_size=world_size,
        local_world_size=local_world_size,
        replicated_layout=replicated_layout,
    )
    assert isinstance(spec, CPUOffloadingSpec)

    region_calls: list[dict[str, Any]] = []
    memory_check = MagicMock()
    barrier = MagicMock()

    def fake_region_ctor(**kwargs):
        region_calls.append(kwargs)
        return MagicMock()

    monkeypatch.setattr(cpu_spec_module, "SharedOffloadRegion", fake_region_ctor)
    monkeypatch.setattr(cpu_spec_module, "CPUOffloadingWorker", MagicMock())
    monkeypatch.setattr(cpu_spec_module, "LocalCPUEndpoint", MagicMock())
    monkeypatch.setattr(cpu_spec_module, "check_shm_free_space", memory_check)
    monkeypatch.setattr(spec, "_shared_region_barrier", barrier)
    _patch_local_rank(monkeypatch, local_rank)

    if capacity_error:
        memory_check.side_effect = RuntimeError("Insufficient space in /dev/shm")
        with pytest.raises(RuntimeError, match="Insufficient space"):
            spec.create_worker(MagicMock())
        barrier.assert_called_once_with()
        assert region_calls == []
        return

    spec.create_worker(MagicMock())

    assert region_calls[0]["engine_id"] == expected_engine_id
    assert region_calls[0]["rank"] == 0
    assert region_calls[0]["populate_shard"] == (
        (local_rank, local_world_size) if replicated_layout else None
    )
    assert region_calls[0]["private"] is not replicated_layout
    assert region_calls[0]["unlink_owner"] is (
        local_rank == 0 if replicated_layout else True
    )
    if replicated_layout:
        assert region_calls[0]["barrier"] is barrier
        memory_check.assert_not_called()
        barrier.assert_not_called()
    else:
        assert region_calls[0]["barrier"] is None
        region_bytes = spec.num_chunks * region_calls[0]["kv_bytes_per_chunk"]
        memory_check.assert_called_once_with(
            region_bytes * local_world_size,
            allocation_name="CPU KV offload regions in /dev/shm",
        )
        barrier.assert_called_once_with()


def test_offloading_spec_has_replicated_layout_default():
    spec = SingleArgExternalOffloadingSpec(make_offloading_config())
    assert spec.replicated_layout is False


def test_offloading_spec_uses_normalized_chunk_geometry():
    groups = (
        OffloadingGroupConfig(12, ("full_layer",), 0),
        OffloadingGroupConfig(16, ("mla_layer",), 1),
    )
    spec = _create_spec(
        groups=groups,
        tokens_per_hash=4,
        blocks_per_chunk=2,
    )

    assert spec.tokens_per_block == (12, 16)
    assert spec.tokens_per_hash == 4
    assert spec.blocks_per_chunk == 2


def test_create_dynamic_spec_receives_config():
    config = make_offloading_config(
        spec_name="SingleArgExternalOffloadingSpec",
        extra_config={"spec_module_path": "tests.v1.kv_offload.test_factory"},
    )

    spec = OffloadingSpecFactory.create_spec(config)

    assert isinstance(spec, SingleArgExternalOffloadingSpec)
    assert spec.config is config


def test_dynamic_load_via_spec_module_path():
    del OffloadingSpecFactory._registry["CPUOffloadingSpec"]
    config = make_offloading_config(
        extra_config={"spec_module_path": "vllm.v1.kv_offload.cpu.spec"}
    )

    spec_cls = OffloadingSpecFactory.get_spec_cls(config.extra_config)

    assert spec_cls is CPUOffloadingSpec


def test_unregistered_spec_without_module_path_raises():
    config = make_offloading_config(spec_name="NonexistentSpec")
    with pytest.raises(ValueError, match="Unsupported spec type"):
        OffloadingSpecFactory.get_spec_cls(config.extra_config)

    with pytest.raises(ValueError, match="Unsupported spec type"):
        OffloadingSpecFactory.create_spec(config)


def test_cpu_spec_missing_cpu_bytes_to_use_raises():
    with pytest.raises(Exception, match="cpu_bytes_to_use must be specified"):
        _create_spec(cpu_bytes_to_use=None)


@pytest.mark.parametrize("blocks_per_chunk", [1, 4])
def test_cpu_spec_default_num_blocks_sizes_without_cpu_bytes(blocks_per_chunk):
    spec = _create_spec(
        cpu_bytes_to_use=None,
        default_num_blocks=37,
        blocks_per_chunk=blocks_per_chunk,
        world_size=4,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks == -(-37 // blocks_per_chunk)


def test_cpu_spec_cpu_bytes_to_use_overrides_default_num_blocks():
    spec = _create_spec(cpu_bytes_to_use=65536, default_num_blocks=1)
    baseline = _create_spec(cpu_bytes_to_use=65536)

    assert isinstance(spec, CPUOffloadingSpec)
    assert isinstance(baseline, CPUOffloadingSpec)
    assert spec.num_chunks == baseline.num_chunks


@pytest.mark.parametrize("ttl_s", [0, -1, 3601, float("nan"), float("inf")])
def test_cpu_spec_rejects_out_of_range_default_retention_ttl(ttl_s):
    with pytest.raises(ValueError, match="default_retention_ttl_s"):
        _create_spec(extra_config={"default_retention_ttl_s": ttl_s})


@pytest.mark.parametrize("spec_cls", [CPUOffloadingSpec, TieringOffloadingSpec])
def test_default_retention_ttl_is_an_accepted_extra_config_key(spec_cls):
    assert "default_retention_ttl_s" in spec_cls.get_extra_config_keys({})


def test_duplicate_registration_raises():
    with pytest.raises(ValueError, match="is already registered"):
        OffloadingSpecFactory.register_spec(
            "CPUOffloadingSpec", "some.module", "SomeClass"
        )


def test_build_metric_definitions_below_threshold():
    from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics

    extra_config = {"store_threshold": 1}
    spec_cls = OffloadingSpecFactory.get_spec_cls({"spec_name": "CPUOffloadingSpec"})
    metrics = spec_cls.build_metric_definitions(extra_config)

    assert CPUOffloadingMetrics.STORES_SKIPPED not in metrics
    assert CPUOffloadingMetrics.CPU_ALLOCATION_SIZE in metrics


def test_build_metric_definitions_allocation_size_histogram():
    from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics

    spec_cls = OffloadingSpecFactory.get_spec_cls({"spec_name": "CPUOffloadingSpec"})
    metrics = spec_cls.build_metric_definitions({})
    metadata = metrics[CPUOffloadingMetrics.CPU_ALLOCATION_SIZE]

    assert isinstance(metadata, OffloadingHistogramMetadata)
    assert metadata.buckets == (
        1,
        4,
        16,
        64,
        256,
        1024,
        4096,
        16384,
        65536,
        262144,
    )


def test_build_metric_definitions_returns_counter_at_threshold():
    from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics

    extra_config = {"store_threshold": 2}
    spec_cls = OffloadingSpecFactory.get_spec_cls({"spec_name": "CPUOffloadingSpec"})
    metrics = spec_cls.build_metric_definitions(extra_config)

    assert CPUOffloadingMetrics.STORES_SKIPPED in metrics


@pytest.mark.parametrize(
    ("secondary_tiers", "spanning_group", "rejected"),
    [
        ([], "tp", False),
        ([{"type": "example"}], None, False),
        ([{"type": "example"}], "tp", True),
        ([{"type": "example"}], "pp", True),
        ([{"type": "example"}], "pcp", True),
    ],
)
def test_tiering_spec_rejects_secondary_tiers_across_nodes(
    monkeypatch, secondary_tiers, spanning_group, rejected
):
    import vllm.distributed.parallel_state as parallel_state
    import vllm.v1.kv_offload.tiering.spec as tiering_spec_module

    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        worker_kv_bytes_per_block=4096,
        rank=1,
        world_size=4,
        tp_size=2,
        pp_size=2,
        extra_config={"secondary_tiers": secondary_tiers},
    )
    assert isinstance(spec, TieringOffloadingSpec)

    groups = {
        name: MagicMock(world_size=2, cpu_group=name) for name in ("tp", "pp", "pcp")
    }
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: groups["tp"])
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: groups["pp"])
    monkeypatch.setattr(parallel_state, "get_pcp_group", lambda: groups["pcp"])
    queried: list[str] = []

    def same_node_as(group, source_rank):
        queried.append(group)
        return [True, group != spanning_group]

    monkeypatch.setattr(parallel_state, "in_the_same_node_as", same_node_as)
    region_ctor = MagicMock()
    worker_ctor = MagicMock()
    endpoint_ctor = MagicMock()
    monkeypatch.setattr(tiering_spec_module, "SharedOffloadRegion", region_ctor)
    monkeypatch.setattr(tiering_spec_module, "CPUOffloadingWorker", worker_ctor)
    monkeypatch.setattr(tiering_spec_module, "LocalCPUEndpoint", endpoint_ctor)

    if rejected:
        with pytest.raises(NotImplementedError, match="span several nodes"):
            spec.create_worker(MagicMock())
        # Rejected before any CPU memory is allocated.
        region_ctor.assert_not_called()
        worker_ctor.assert_not_called()
        endpoint_ctor.assert_not_called()
    else:
        spec.create_worker(MagicMock())
        region_ctor.assert_called_once()
        worker_ctor.assert_called_once()
        endpoint_ctor.assert_called_once()
    # Without secondary tiers each node's region serves its own workers. With
    # them every group is queried, even after one spans nodes, since each
    # query is a collective that the group's other ranks also join.
    assert sorted(queried) == (["pcp", "pp", "tp"] if secondary_tiers else [])
