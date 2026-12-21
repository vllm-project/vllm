# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for native offloading specs and their factory."""

import logging
import os
import uuid
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import regex as re
import torch

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.utils.math_utils import round_up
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
from vllm.v1.kv_offload.cpu.endpoints.local import pin_mmap_region
from vllm.v1.kv_offload.cpu.platforms.base import RuntimeCapabilities
from vllm.v1.kv_offload.cpu.platforms.rocm import _KFD_WORKER_HEADROOM, RocmRuntime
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
    runtime.host_registration_budget.return_value = None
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
    "rank,local_rank,per_rank_engine,replicas,expected_slot,unlink_owner",
    [
        (1, 0, False, 1, 1, True),  # first worker on a second Ray host
        (2, 1, False, 1, 2, False),
        (2, 0, True, 1, 0, False),  # per-rank scheduler unlinks
        (2, 0, False, 2, 1, True),  # two canonical KV heads
        (3, 3, False, 4, 0, False),  # one canonical KV head
    ],
)
def test_tiering_spec_create_sharded_worker(
    monkeypatch,
    rank,
    local_rank,
    per_rank_engine,
    replicas,
    expected_slot,
    unlink_owner,
):
    import vllm.v1.kv_offload.tiering.spec as tiering_spec_module

    config = make_offloading_config(
        spec_name="TieringOffloadingSpec",
        worker_kv_bytes_per_block=SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
        rank=rank,
        world_size=4,
        tp_size=2 if per_rank_engine else 4,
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
    assert args["populate_shard"] is None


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


_PAGE = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT


def _install_rocm(
    monkeypatch, tmp_path, kfd_limit: int | None, shm_bytes: int = 1 << 50
) -> RocmRuntime:
    """The ROCm runtime on a node whose amdkfd limit is `kfd_limit` (None: lifted
    by amdgpu.no_system_mem_limit) and whose /dev/shm holds `shm_bytes`."""
    import vllm.v1.kv_offload.cpu.platforms.rocm as rocm_platform
    import vllm.v1.kv_offload.cpu.spec as cpu_spec
    import vllm.v1.kv_offload.tiering.spec as tiering_spec

    param = tmp_path / "no_system_mem_limit"
    param.write_text("N\n" if kfd_limit is not None else "Y\n")
    monkeypatch.setattr(rocm_platform, "_KFD_NO_SYSTEM_MEM_LIMIT", str(param))
    if kfd_limit is not None:
        # The MemTotal for which mem - mem // 64 - 1.5 GiB == kfd_limit.
        mem = kfd_limit + (3 << 29)
        mem += mem // 63
        monkeypatch.setattr(
            rocm_platform.psutil, "virtual_memory", lambda: MagicMock(total=mem)
        )
    monkeypatch.setattr(
        cpu_spec,
        "shutil",
        SimpleNamespace(disk_usage=lambda _: SimpleNamespace(total=shm_bytes)),
    )
    runtime = RocmRuntime()
    monkeypatch.setattr(cpu_spec, "get_device_runtime", lambda: runtime)
    monkeypatch.setattr(tiering_spec, "get_device_runtime", lambda: runtime)
    return runtime


def _fit_bytes(message: str) -> int:
    """The cpu_bytes_to_use an over-limit message suggests."""
    match = re.search(r"; cpu_bytes_to_use=(\d+) ", message)
    assert match, message
    return int(match.group(1))


@pytest.mark.parametrize("over_limit", [False, True], ids=["fits", "one-byte-over"])
@pytest.mark.parametrize("replicated", [True, False], ids=["replicated", "per-rank"])
@pytest.mark.parametrize(
    ("config_dp_size", "node_dp_size"),
    [(2, 2), (1, 2), (2, 1)],
    # The CPU spec counts every DP engine, even those that may run elsewhere.
    ids=["moe", "dense", "moe-across-nodes"],
)
def test_cpu_spec_rocm_kfd_budget(
    monkeypatch, tmp_path, replicated, over_limit, config_dp_size, node_dp_size
):
    # TP4 x DP2 on one node: the shared region is used iff the registrations of
    # every local worker of every DP engine fit after the per-worker headroom.
    # Dense-model engines run with DP 1 but still share the node.
    world_size, dp_size = 4, 2
    charged = _PAGE * 16 * world_size * dp_size
    _install_rocm(
        monkeypatch,
        tmp_path,
        charged + _KFD_WORKER_HEADROOM * world_size * dp_size - over_limit,
    )
    spec = _create_spec(
        cpu_bytes_to_use=_PAGE * 16 * (1 if replicated else world_size),
        worker_kv_bytes_per_block=_PAGE,
        world_size=world_size,
        data_parallel_size=config_dp_size,
        node_data_parallel_size=node_dp_size,
        replicated_layout=replicated,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec._uses_shared_region() is not over_limit
    assert spec.replicated_layout is (replicated and not over_limit)


@pytest.mark.parametrize("over_limit", [False, True], ids=["fits", "one-byte-over"])
@pytest.mark.parametrize(
    ("blocks_per_chunk", "fit_blocks"), [(1, 15), (4, 12)], ids=["bpc1", "bpc4"]
)
def test_cpu_spec_rocm_kfd_budget_with_default_num_blocks(
    caplog_vllm, monkeypatch, tmp_path, over_limit, blocks_per_chunk, fit_blocks
):
    # Without cpu_bytes_to_use, default_num_blocks sizes both the shared region
    # and the private buffers that replace it over the limit.
    world_size = 4
    _install_rocm(
        monkeypatch,
        tmp_path,
        _PAGE * 16 * world_size + _KFD_WORKER_HEADROOM * world_size - over_limit,
    )

    def create(num_blocks):
        return _create_spec(
            cpu_bytes_to_use=None,
            default_num_blocks=num_blocks,
            blocks_per_chunk=blocks_per_chunk,
            worker_kv_bytes_per_block=_PAGE,
            world_size=world_size,
            replicated_layout=True,
        )

    spec = create(16)
    assert isinstance(spec, CPUOffloadingSpec)
    assert spec._uses_shared_region() is not over_limit
    # The private buffers keep the shared region's host memory, so each holds
    # 1 / world_size of the chunks.
    assert spec.num_chunks * spec.kv_bytes_per_chunk == _PAGE * 16
    assert spec.num_chunks == 16 // blocks_per_chunk // (
        world_size if over_limit else 1
    )
    warnings = [
        r.getMessage() for r in caplog_vllm.records if r.levelno == logging.WARNING
    ]
    if over_limit:
        (message,) = warnings
        assert "16 offloaded blocks register" in message
        # Whole chunks: the suggestion fits and one more block does not.
        assert f"at most {fit_blocks} blocks fit" in message
        assert create(fit_blocks)._uses_shared_region()
        assert not create(fit_blocks + 1)._uses_shared_region()
    else:
        assert warnings == []


@pytest.mark.parametrize("over_limit", [False, True], ids=["fits", "one-byte-over"])
@pytest.mark.parametrize("spec_name", ["CPUOffloadingSpec", "TieringOffloadingSpec"])
def test_rocm_kfd_budget_with_per_rank_engines(
    monkeypatch, tmp_path, spec_name, over_limit
):
    # With external_launcher, world_size already holds the workers of both DP
    # ranks, so the DP engines are not counted again.
    world_size = 8  # TP4 x DP2
    _install_rocm(
        monkeypatch,
        tmp_path,
        _PAGE * 16 * world_size + _KFD_WORKER_HEADROOM * world_size - over_limit,
    )

    def create():
        return _create_spec(
            spec_name=spec_name,
            cpu_bytes_to_use=_PAGE * 16,
            worker_kv_bytes_per_block=_PAGE,
            world_size=world_size,
            tp_size=4,
            data_parallel_size=2,
            node_data_parallel_size=2,
            per_rank_engine=True,
            replicated_layout=True,
        )

    if spec_name == "TieringOffloadingSpec" and over_limit:
        with pytest.raises(ValueError):
            create()
        return
    spec = create()
    assert spec._uses_shared_region() is not over_limit


@pytest.mark.parametrize(
    ("local_world_size", "ray_workers"), [(8, False), (16, True)], ids=["mp", "ray"]
)
def test_cpu_spec_rocm_multi_node_keeps_private_buffers(
    caplog_vllm, monkeypatch, tmp_path, local_world_size, ray_workers
):
    # Each node has its own limit and /dev/shm, so workers that may be on
    # several nodes keep the private buffers even with the limit lifted. Ray
    # can place them on nodes vLLM sees as one.
    _install_rocm(monkeypatch, tmp_path, None)
    spec = _create_spec(
        cpu_bytes_to_use=_PAGE * 64,
        worker_kv_bytes_per_block=_PAGE,
        world_size=16,
        local_world_size=local_world_size,
        ray_workers=ray_workers,
        replicated_layout=True,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec._uses_shared_region() is False
    assert spec.replicated_layout is False
    # Nothing for the user to fix, so no warning.
    assert not [r for r in caplog_vllm.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("over_shm", [False, True], ids=["fits", "one-byte-over"])
@pytest.mark.parametrize("replicated", [True, False], ids=["replicated", "per-rank"])
def test_cpu_spec_rocm_keeps_private_buffers_over_shm(
    caplog_vllm, monkeypatch, tmp_path, replicated, over_shm
):
    # ROCm used private buffers before the shared region, which lives in
    # /dev/shm; keep them where /dev/shm cannot hold the regions.
    world_size = 4
    region_bytes = _PAGE * 16 * (1 if replicated else world_size)
    _install_rocm(monkeypatch, tmp_path, None, shm_bytes=region_bytes - over_shm)
    spec = _create_spec(
        cpu_bytes_to_use=region_bytes,
        worker_kv_bytes_per_block=_PAGE,
        world_size=world_size,
        replicated_layout=replicated,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec._uses_shared_region() is not over_shm
    warnings = [
        r.getMessage() for r in caplog_vllm.records if r.levelno == logging.WARNING
    ]
    if over_shm:
        (message,) = warnings
        assert "/dev/shm" in message
    else:
        assert warnings == []


@pytest.mark.parametrize(
    ("region_gib", "shared"), [(110, True), (120, False)], ids=["110gib", "120gib"]
)
def test_cpu_spec_rocm_kfd_headroom_on_1tib_tp8(
    caplog_vllm, monkeypatch, tmp_path, region_gib, shared
):
    # Measured on a 1 TiB MI308X node, GLM-5.3 FP8 TP8: 8 x 110 GiB registered;
    # at 8 x 120 GiB one worker's registration failed although 960 GiB is under
    # the limit.
    mem = int(1007.5 * (1 << 30))
    _install_rocm(monkeypatch, tmp_path, mem - (mem >> 6) - (3 << 29))

    def create(cpu_bytes):
        return _create_spec(
            cpu_bytes_to_use=cpu_bytes,
            worker_kv_bytes_per_block=3098112,
            world_size=8,
            replicated_layout=True,
        )

    spec = create(region_gib << 30)
    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.replicated_layout is shared
    warnings = [
        r.getMessage() for r in caplog_vllm.records if r.levelno == logging.WARNING
    ]
    if shared:
        assert warnings == []
    else:
        (message,) = warnings
        assert "#rocm-host-memory-limit" in message
        # 120 GiB is not a whole number of chunks: the suggestion still fits,
        # and one more chunk does not.
        fit = _fit_bytes(message)
        assert create(fit).replicated_layout
        assert not create(fit + round_up(3098112, _PAGE)).replicated_layout


@pytest.mark.parametrize(
    ("block_bytes", "canonical", "slots"),
    [
        pytest.param((1 << 20) + 1904, False, True, id="slots"),
        pytest.param(1 << 20, False, True, id="page-aligned-slots"),
        pytest.param(_PAGE, False, False, id="small-rows"),
        pytest.param(1 << 20, True, False, id="canonical"),
    ],
)
def test_tiering_host_registered_bytes(
    monkeypatch, tmp_path, block_bytes, canonical, slots
):
    # Workers register only their page-rounded slots when that saves enough per
    # row; otherwise every local worker registers whole rows.
    _install_rocm(monkeypatch, tmp_path, None)
    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        cpu_bytes_to_use=round_up(block_bytes * 4, _PAGE) * 16,
        worker_kv_bytes_per_block=block_bytes,
        world_size=4,
        canonical_layout=canonical,
    )

    assert isinstance(spec, TieringOffloadingSpec)
    # The bytes each worker passes to register_host, pinned the way the worker
    # pins its region: only its slots when the layout allows it.
    sizes: list[int] = []
    registrar = SimpleNamespace(
        register_host=lambda _, num_bytes: sizes.append(num_bytes) or True,
        unregister_host=lambda _: None,
    )
    region = SharedOffloadRegion(
        engine_id="pin",
        num_chunks=spec.num_chunks,
        rank=0,
        kv_bytes_per_chunk=spec.kv_bytes_per_chunk,
        cpu_page_size=spec.cpu_page_size_per_worker,
        unlink_owner=True,
        populate=False,
        mmap_path=str(tmp_path / "region.mmap"),
        registrar=registrar,
    )
    try:
        for rank in range(4):
            region.rank = rank
            pin_mmap_region(region, worker_slot_only=not canonical)
    finally:
        region.cleanup()
    pinned = sum(sizes)

    whole_rows = 4 * spec.num_chunks * spec.kv_bytes_per_chunk
    registered = spec._host_registered_bytes()
    if slots and block_bytes % _PAGE:
        # At most one page per row and worker above what is pinned.
        assert pinned <= registered <= pinned + 4 * spec.num_chunks * _PAGE
    else:
        # Page-aligned slots and whole rows are charged exactly.
        assert registered == pinned
    assert (pinned < whole_rows) is slots


@pytest.mark.parametrize(
    ("dp_size", "node_dp_size", "budget", "cpu_bytes", "fit"),
    [
        # Each engine registers 8 GiB: 128 chunks of 64 MiB over 8 workers.
        pytest.param(1, 1, (8 << 30) - 1, 1 << 30, 127 << 23, id="over"),
        # 7 MiB past the last whole chunk: scaling the bytes would keep 128.
        pytest.param(
            1, 1, (8 << 30) - 1, (1 << 30) + (7 << 20), 1072635904, id="remainder"
        ),
        pytest.param(1, 1, (64 << 20) - 1, 1 << 30, 0, id="no-chunk-fits"),
        # Other DP engines may run on other nodes: count only this node's.
        pytest.param(2, 1, 8 << 30, 1 << 30, None, id="fits-dp2-across-nodes"),
        pytest.param(2, 2, 8 << 30, 1 << 30, 64 << 23, id="over-dp2-on-one-node"),
        # Dense-model engines run with DP 1 but still share the node.
        pytest.param(1, 2, 8 << 30, 1 << 30, 64 << 23, id="over-dense-dp2-on-one-node"),
    ],
)
def test_tiering_spec_rocm_rejects_region_over_kfd_limit(
    monkeypatch, tmp_path, dp_size, node_dp_size, budget, cpu_bytes, fit
):
    # Tiering has no private-buffer fallback, so it fails at construction.
    _install_rocm(
        monkeypatch, tmp_path, budget + _KFD_WORKER_HEADROOM * 8 * node_dp_size
    )

    def create(size):
        return _create_spec(
            spec_name="TieringOffloadingSpec",
            cpu_bytes_to_use=size,
            worker_kv_bytes_per_block=1 << 20,
            world_size=8,
            data_parallel_size=dp_size,
            node_data_parallel_size=node_dp_size,
            canonical_layout=True,
        )

    if fit is None:
        assert isinstance(create(cpu_bytes), TieringOffloadingSpec)
        return
    with pytest.raises(ValueError) as exc_info:
        create(cpu_bytes)
    message = str(exc_info.value)
    if fit == 0:
        assert "not even one chunk fits" in message
        return
    # The suggestion fits, and one more 8 MiB chunk does not.
    assert _fit_bytes(message) == fit
    assert isinstance(create(fit), TieringOffloadingSpec)
    with pytest.raises(ValueError):
        create(fit + (8 << 20))


def test_tiering_spec_rocm_page_aligned_slots_fit_kfd_limit(monkeypatch, tmp_path):
    # 256 GiB node, TP8, 512 KiB slots: a 170 GiB tier registers exactly 170 GiB,
    # under the 170.5 GiB left after the per-worker headroom.
    mem = 256 << 30
    _install_rocm(monkeypatch, tmp_path, mem - (mem >> 6) - (3 << 29))
    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        cpu_bytes_to_use=170 << 30,
        worker_kv_bytes_per_block=512 << 10,
        world_size=8,
    )

    assert isinstance(spec, TieringOffloadingSpec)
    assert spec._host_registered_bytes() == 170 << 30


def test_cpu_spec_rocm_kfd_check_skipped_with_no_rows(monkeypatch, tmp_path):
    # cpu_bytes_to_use below one row: nothing is registered, so nothing to check,
    # even with a limit below the per-worker headroom.
    _install_rocm(monkeypatch, tmp_path, 1 << 30)
    spec = _create_spec(
        cpu_bytes_to_use=1 << 19,
        worker_kv_bytes_per_block=1 << 20,
        world_size=8,
        replicated_layout=True,
    )
    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks == 0
    assert spec.replicated_layout is True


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
