# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for native offloading specs and their factory."""

import logging
import os
import uuid
from dataclasses import replace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    OffloadingGaugeMetadata,
    OffloadingHistogramMetadata,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.config import (
    OffloadingGroupConfig,
)
from vllm.v1.kv_offload.cpu.common import CPUOffloadingInfo
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.tiering.manager import CPUPrimaryTierOffloadingManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec


@pytest.fixture(autouse=True)
def restore_registry():
    original = dict(OffloadingSpecFactory._registry)
    yield
    OffloadingSpecFactory._registry = original


def _create_spec(**kwargs: Any) -> OffloadingSpec:
    return OffloadingSpecFactory.create_spec(make_offloading_config(**kwargs))


def _capacity_tokens(spec: OffloadingSpec) -> str | int | float | bool:
    """The token capacity the manager of the spec publishes as an info label."""
    (info,) = spec.get_manager().config_info()
    return info["cpu_kv_cache_size_tokens"]


class SingleArgExternalOffloadingSpec(OffloadingSpec):
    def get_manager(self) -> OffloadingManager:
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


@pytest.mark.parametrize(
    "spec_name, extra_config",
    [
        ("CPUOffloadingSpec", {}),
        (
            "SingleArgExternalOffloadingSpec",
            {"spec_module_path": "tests.v1.kv_offload.test_factory"},
        ),
    ],
)
def test_spec_rejects_canonical_layout_by_default(spec_name, extra_config):
    """Specs that don't apply the canonical mapping, including custom ones,
    would store local pages under canonical names; fail at startup."""
    with pytest.raises(
        ValueError, match=f"canonical_layout is not supported by {spec_name}"
    ):
        _create_spec(
            spec_name=spec_name, canonical_layout=True, extra_config=extra_config
        )


def test_tiering_spec_accepts_canonical_layout():
    spec = _create_spec(spec_name="TieringOffloadingSpec", canonical_layout=True)
    assert isinstance(spec, TieringOffloadingSpec)
    assert spec.config.canonical_layout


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
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    # Pin the ROCm answer too: on a ROCm runner the shared-region path is off,
    # and the dedup under test never engages.
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: False)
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
    assert spec.get_manager().config_info() == [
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
@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="requires /dev/shm")
def test_tiering_spec_passes_the_cpu_facts_to_the_primary_tier():
    """The tiering spec must give the primary tier the facts that it publishes.

    The spec builds a real shared region before the primary tier, so this test
    needs /dev/shm. It is the only test that runs the argument list of
    TieringOffloadingSpec.get_manager(). Both the chunk size and the
    configuration have a default, so a dropped argument gives no type error.
    A unique engine_id keeps the region path of this test separate.
    """
    spec = _create_spec(
        spec_name="TieringOffloadingSpec",
        engine_id=f"test-tiering-{uuid.uuid4().hex}",
        blocks_per_chunk=2,
        max_model_len=1024,
    )
    assert isinstance(spec, TieringOffloadingSpec)

    manager = spec.get_manager()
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

    def fake_worker_ctor(**kwargs):
        worker_calls.append(kwargs)
        return MagicMock()

    monkeypatch.setattr(tiering_spec_module, "SharedOffloadRegion", fake_region_ctor)
    monkeypatch.setattr(tiering_spec_module, "CPUOffloadingWorker", fake_worker_ctor)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 5)

    kv_caches = MagicMock()
    spec.create_worker(kv_caches)

    assert region_calls[0]["rank"] == 0
    # Workers share the slot, so each pre-faults only its share of the region.
    assert region_calls[0]["populate_shard"] == (1, 2)
    assert region_calls[0]["kv_bytes_per_chunk"] == worker_kv_bytes_per_block
    assert worker_calls[0]["kv_caches"] is kv_caches
    assert worker_calls[0]["mmap_region"] is region


@pytest.mark.parametrize(
    "rank,replicas,expected_slot",
    [(1, 1, 1), (3, 4, 0), (3, 2, 1)],
    ids=["sharded", "fully-replicated", "partially-replicated"],
)
def test_tiering_spec_create_worker_uses_correct_population_slot(
    monkeypatch, rank, replicas, expected_slot
):
    import vllm.v1.kv_offload.tiering.spec as tiering_spec_module

    config = replace(
        make_offloading_config(
            spec_name="TieringOffloadingSpec",
            worker_kv_bytes_per_block=32768,
            rank=rank,
            world_size=4,
        ),
        canonical_layout=replicas > 1,
        canonical_kv_replicas=replicas,
    )
    spec = TieringOffloadingSpec(config)

    region_calls: list[dict[str, Any]] = []

    def fake_region_ctor(**kwargs):
        region_calls.append(kwargs)
        return MagicMock()

    monkeypatch.setattr(tiering_spec_module, "SharedOffloadRegion", fake_region_ctor)
    monkeypatch.setattr(tiering_spec_module, "CPUOffloadingWorker", MagicMock())
    monkeypatch.setattr(
        torch.accelerator,
        "current_device_index",
        lambda: 6,
    )

    spec.create_worker(MagicMock())

    args = region_calls[0]
    assert args["rank"] == expected_slot
    assert (args["rank"] + 1) * args["cpu_page_size"] <= args["kv_bytes_per_chunk"]
    assert region_calls[0]["populate_shard"] is None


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

    spec.get_manager().shutdown()

    warnings = [
        record
        for record in caplog_vllm.records
        if record.name == tiering_spec_module.__name__
        and record.levelno == logging.WARNING
    ]
    assert len(warnings) == int(warns)


@pytest.mark.parametrize(
    ("cuda", "xpu", "expected"),
    [(True, False, True), (False, True, True), (False, False, False)],
    ids=["cuda", "xpu", "other"],
)
def test_cpu_spec_async_init_platform_gate(
    monkeypatch, cuda: bool, xpu: bool, expected: bool
):
    # async_init is honored on CUDA and XPU, and falls back to a synchronous
    # setup elsewhere.
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda", lambda: cuda)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_xpu", lambda: xpu)
    spec = _create_spec(extra_config={"async_init": True})

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.async_init is expected


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_cpu_spec_replicated_sizing_on_shared_region(monkeypatch, world_size: int):
    # On CUDA the default spec honors
    # replicated layout: a single MLA copy (num_copies=1), matching tiering.
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: False)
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


@pytest.mark.parametrize("rocm", [False, True], ids=["non-cuda-alike", "rocm"])
@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_cpu_spec_replicated_disabled_without_shared_region(
    monkeypatch, world_size: int, rocm: bool
):
    # Data-loss guard: platforms without shared regions keep a private pinned
    # tensor (no shared medium), so replicated layout MUST stay off. Otherwise
    # the rank-0 writer gate would ack rank>0 stores without writing, leaving
    # those private buffers empty and corrupting subsequent loads.
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: rocm)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: rocm)
    # On ROCm, the shared region is off when it exceeds the amdkfd limit.
    monkeypatch.setattr(cpu_spec_module, "_rocm_kfd_system_mem_limit", lambda: 0)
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
    ("cuda_alike", "rocm", "kfd_limit", "shared_region"),
    [
        (True, False, 0, True),
        (True, True, 0, False),
        (True, True, 1 << 40, True),
        (True, True, None, True),
        (False, False, None, False),
    ],
    ids=[
        "cuda",
        "rocm-over-kfd-limit",
        "rocm-within-kfd-limit",
        "rocm-no-kfd-limit",
        "non-cuda-alike",
    ],
)
def test_cpu_spec_replicated_layout_truth_matrix(
    monkeypatch,
    cuda_alike: bool,
    rocm: bool,
    kfd_limit: int | None,
    shared_region: bool,
    config_replicated: bool,
):
    # replicated_layout is enabled iff the config gate passes AND the deployment
    # actually allocates on the shared region.
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(
        cpu_spec_module.current_platform, "is_cuda_alike", lambda: cuda_alike
    )
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: rocm)
    monkeypatch.setattr(
        cpu_spec_module, "_rocm_kfd_system_mem_limit", lambda: kfd_limit
    )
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


@pytest.mark.parametrize("over_limit", [False, True], ids=["fits", "one-byte-over"])
@pytest.mark.parametrize(
    (
        "world_size",
        "local_world_size",
        "dp_size",
        "replicated",
        "worker_block_bytes",
    ),
    [
        # Replicated: every local worker registers that host's whole region.
        (8, 8, 1, True, _PAGE),
        (4, 4, 2, True, _PAGE),
        (16, 8, 1, True, _PAGE),
        # Not replicated: each local rank registers only its own region.
        (8, 8, 1, False, 1 << 20),
        (4, 4, 2, False, _PAGE),
        (16, 8, 1, False, 1 << 20),
    ],
    ids=[
        "replicated-tp8",
        "replicated-tp4-dp2",
        "replicated-tp16-2nodes",
        "per-rank-tp8",
        "per-rank-tp4-dp2",
        "per-rank-tp16-2nodes",
    ],
)
def test_cpu_spec_rocm_shared_region_kfd_budget(
    monkeypatch,
    world_size: int,
    local_world_size: int,
    dp_size: int,
    replicated: bool,
    worker_block_bytes: int,
    over_limit: bool,
):
    # amdkfd charges every host registration of every local worker of every DP
    # engine against one node-wide limit, so the shared region is used iff that
    # per-host total fits.
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: True)
    if replicated:
        region_copies = world_size // local_world_size
        host_region_bytes = worker_block_bytes * 16
        cpu_bytes_to_use = host_region_bytes * region_copies
        charged = host_region_bytes * local_world_size * dp_size
    else:
        cpu_bytes_to_use = worker_block_bytes * world_size * 16
        charged = worker_block_bytes * local_world_size * 16 * dp_size
    headroom = cpu_spec_module._KFD_WORKER_HEADROOM * local_world_size * dp_size
    limit = charged + headroom - (1 if over_limit else 0)
    monkeypatch.setattr(cpu_spec_module, "_rocm_kfd_system_mem_limit", lambda: limit)
    spec = _create_spec(
        cpu_bytes_to_use=cpu_bytes_to_use,
        worker_kv_bytes_per_block=worker_block_bytes,
        world_size=world_size,
        local_world_size=local_world_size,
        data_parallel_size=dp_size,
        replicated_layout=replicated,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec._uses_shared_region() is not over_limit
    assert spec.replicated_layout is (replicated and not over_limit)


@pytest.mark.parametrize(
    ("canonical_layout", "worker_block_bytes", "dp_size", "limit_regions", "raises"),
    [
        (False, 1 << 20, 1, 1, False),
        (False, 1 << 20, 1, 0, True),
        (False, _PAGE, 1, 7, True),
        (False, _PAGE, 1, 8, False),
        (True, 1 << 20, 1, 7, True),
        (True, 1 << 20, 1, 8, False),
        (True, 1 << 20, 2, 8, False),
    ],
    ids=[
        "slots-fit",
        "slots-over",
        "small-rows-over",
        "small-rows-fit",
        "canonical-over",
        "canonical-fit",
        "canonical-fit-dp2",
    ],
)
def test_tiering_spec_rocm_rejects_region_over_kfd_limit(
    monkeypatch,
    canonical_layout: bool,
    worker_block_bytes: int,
    dp_size: int,
    limit_regions: int,
    raises: bool,
):
    # Tiering always uses the shared region, so instead of a fallback it fails
    # at construction. Each worker registers its own slots, or the whole region
    # with the canonical layout or when slot-only registration saves too little.
    # Only this engine counts: other DP engines may run on other nodes.
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: True)
    region_bytes = worker_block_bytes * 8 * 16
    headroom = cpu_spec_module._KFD_WORKER_HEADROOM * 8
    monkeypatch.setattr(
        cpu_spec_module,
        "_rocm_kfd_system_mem_limit",
        lambda: region_bytes * limit_regions + headroom,
    )

    def create():
        return _create_spec(
            spec_name="TieringOffloadingSpec",
            cpu_bytes_to_use=region_bytes,
            worker_kv_bytes_per_block=worker_block_bytes,
            world_size=8,
            data_parallel_size=dp_size,
            canonical_layout=canonical_layout,
        )

    if raises:
        with pytest.raises(ValueError, match="amdgpu.no_system_mem_limit=1"):
            create()
    else:
        assert isinstance(create(), TieringOffloadingSpec)


@pytest.mark.parametrize("over_limit", [False, True], ids=["fits", "one-byte-over"])
@pytest.mark.parametrize(
    ("world_size", "local_world_size", "replicated", "slot_bytes", "row_charge"),
    [
        # 2-node replicated TP16: each host holds cpu_bytes_to_use / 2, pinned by
        # its 8 local workers.
        (16, 8, True, _PAGE, 8 * _PAGE),
        # 2-node non-replicated slot-only with non-page-aligned slot: node 1
        # (ranks 2, 3) straddles an extra page vs node 0 (ranks 0, 1).
        (
            4,
            2,
            False,
            (1 << 20) + 1904,
            ((1 << 20) + 2 * _PAGE) + ((1 << 20) + _PAGE),
        ),
    ],
    ids=["replicated-tp16-2nodes", "slots-tp4-2nodes-unaligned"],
)
def test_tiering_spec_rocm_multinode_kfd_limit(
    monkeypatch,
    world_size: int,
    local_world_size: int,
    replicated: bool,
    slot_bytes: int,
    row_charge: int,
    over_limit: bool,
):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: True)
    num_rows = 16
    if replicated:
        region_copies = world_size // local_world_size
        row = ((slot_bytes + _PAGE - 1) // _PAGE) * _PAGE
        cpu_bytes_to_use = row * num_rows * region_copies
    else:
        row = ((slot_bytes * world_size + _PAGE - 1) // _PAGE) * _PAGE
        cpu_bytes_to_use = row * num_rows
    charged = num_rows * row_charge
    headroom = cpu_spec_module._KFD_WORKER_HEADROOM * local_world_size
    limit = charged + headroom - (1 if over_limit else 0)
    monkeypatch.setattr(cpu_spec_module, "_rocm_kfd_system_mem_limit", lambda: limit)

    def create():
        return _create_spec(
            spec_name="TieringOffloadingSpec",
            cpu_bytes_to_use=cpu_bytes_to_use,
            worker_kv_bytes_per_block=slot_bytes,
            world_size=world_size,
            local_world_size=local_world_size,
            replicated_layout=replicated,
        )

    if over_limit:
        with pytest.raises(ValueError, match="amdgpu.no_system_mem_limit=1"):
            create()
    else:
        spec = create()
        assert isinstance(spec, TieringOffloadingSpec)
        assert spec.num_chunks == num_rows


@pytest.mark.parametrize(
    ("world_size", "local_world_size", "region_gib", "shared"),
    [
        (8, 8, 110, True),
        (8, 8, 120, False),
        (16, 8, 220, True),
        (16, 8, 240, False),
    ],
    ids=[
        "tp8-110gib-fits",
        "tp8-120gib-over",
        "tp16-2nodes-220gib-fits",
        "tp16-2nodes-240gib-over",
    ],
)
def test_cpu_spec_rocm_kfd_headroom_on_1tib_tp8(
    monkeypatch,
    world_size: int,
    local_world_size: int,
    region_gib: int,
    shared: bool,
):
    # Measured on a 1 TiB MI308X node (990.2 GiB amdkfd limit), GLM-5.3 FP8 TP8:
    # 8 x 110 GiB registered with 48 GiB of the limit left; at 8 x 120 GiB one
    # worker's registration failed although 960 GiB is under the limit. With
    # 2-node TP16 (8 local workers per host), 220 GiB total puts 110 GiB on
    # each host and fits, while 240 GiB total puts 120 GiB on each host.
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: True)
    mem = int(1007.5 * (1 << 30))
    limit = mem - (mem >> 6) - (3 << 29)
    monkeypatch.setattr(cpu_spec_module, "_rocm_kfd_system_mem_limit", lambda: limit)
    spec = _create_spec(
        cpu_bytes_to_use=region_gib << 30,
        worker_kv_bytes_per_block=3098112,
        world_size=world_size,
        local_world_size=local_world_size,
        replicated_layout=True,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.replicated_layout is shared


@pytest.mark.parametrize(
    (
        "world_size",
        "local_world_size",
        "cpu_gib",
        "budget_gib",
        "expected_charged",
        "expected_limit",
        "expected_fits",
    ),
    [
        # Single-node: 6 workers x 24 GiB against 132 GiB less 6 x 10 GiB -> 12 GiB.
        (6, 6, 24, 72, "144.0", "132.0", "12.0"),
        # 2-node TP16: 20 GiB/host x 8 local workers = 160 GiB/host against 160 GiB
        # less 8 x 10 GiB -> 10 GiB/host = 20 GiB total cpu_bytes_to_use fits.
        (16, 8, 40, 80, "160.0", "160.0", "20.0"),
    ],
    ids=["single-node", "two-nodes"],
)
def test_cpu_spec_rocm_shared_region_over_kfd_limit_warns(
    caplog_vllm,
    monkeypatch,
    world_size: int,
    local_world_size: int,
    cpu_gib: int,
    budget_gib: int,
    expected_charged: str,
    expected_limit: str,
    expected_fits: str,
):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: True)
    # GiB-sized, so each case's message is unique and warning_once does not drop it.
    monkeypatch.setattr(
        cpu_spec_module,
        "_rocm_kfd_system_mem_limit",
        lambda: (budget_gib << 30) + local_world_size * (10 << 30),
    )
    spec = _create_spec(
        cpu_bytes_to_use=cpu_gib << 30,
        worker_kv_bytes_per_block=1 << 30,
        world_size=world_size,
        local_world_size=local_world_size,
        replicated_layout=True,
    )

    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.replicated_layout is False
    warnings = [
        record
        for record in caplog_vllm.records
        if record.name == cpu_spec_module.__name__ and record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert f"charges {expected_charged} GiB per host" in message
    assert (
        f"limit of {expected_limit} GiB, {budget_gib:.1f} GiB after 10 GiB per worker"
        in message
    )
    assert f"up to about {expected_fits} GiB fits" in message
    assert "amdgpu.no_system_mem_limit=1" in message


@pytest.mark.parametrize(
    ("mem_total", "no_system_mem_limit", "expected"),
    [
        # 1.5 TiB node: mem - mem/64 - 1.5 GiB.
        (1536 << 30, "N\n", (1536 << 30) - (24 << 30) - (3 << 29)),
        # Small node: below twice the reserve the limit is halved instead.
        (2 << 30, "N\n", ((2 << 30) - (32 << 20)) >> 1),
        (1536 << 30, "Y\n", None),
        (1536 << 30, None, (1536 << 30) - (24 << 30) - (3 << 29)),
    ],
    ids=["large-node", "small-node", "limit-disabled", "no-amdgpu-module"],
)
def test_rocm_kfd_system_mem_limit(
    monkeypatch, tmp_path, mem_total, no_system_mem_limit, expected
):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    param = tmp_path / "no_system_mem_limit"
    if no_system_mem_limit is not None:
        param.write_text(no_system_mem_limit)
    monkeypatch.setattr(cpu_spec_module, "_KFD_NO_SYSTEM_MEM_LIMIT", str(param))
    monkeypatch.setattr(
        cpu_spec_module.psutil,
        "virtual_memory",
        lambda: MagicMock(total=mem_total),
    )

    assert cpu_spec_module._rocm_kfd_system_mem_limit() == expected


def test_rocm_kfd_check_with_no_rows_or_no_budget(monkeypatch):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: True)
    # A limit below the per-worker headroom leaves no budget.
    monkeypatch.setattr(cpu_spec_module, "_rocm_kfd_system_mem_limit", lambda: 1 << 30)

    # cpu_bytes_to_use below one row: nothing is registered, so nothing to check.
    spec = _create_spec(
        cpu_bytes_to_use=1 << 19,
        worker_kv_bytes_per_block=1 << 20,
        world_size=8,
        replicated_layout=True,
    )
    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks == 0
    assert spec.replicated_layout is True

    with pytest.raises(ValueError, match="no cpu_bytes_to_use fits; boot with"):
        _create_spec(
            spec_name="TieringOffloadingSpec",
            cpu_bytes_to_use=1 << 30,
            worker_kv_bytes_per_block=1 << 20,
            world_size=8,
        )


@pytest.mark.parametrize(
    ("local_world_size", "chunks_on_nodes", "raises"),
    [
        (8, None, False),
        (4, (8, 8), False),
        (4, (2, 8), True),
    ],
    ids=["single-node", "nodes-agree", "nodes-disagree"],
)
def test_cpu_spec_rocm_create_worker_checks_nodes_agree(
    monkeypatch, local_world_size, chunks_on_nodes, raises
):
    # Each node checks its own amdkfd limit; the scheduler sized the CPU tier on
    # the first node, so a node that sized it differently must not start.
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(cpu_spec_module, "_rocm_kfd_system_mem_limit", lambda: None)
    spec = _create_spec(
        cpu_bytes_to_use=SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT * 64,
        worker_kv_bytes_per_block=SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
        world_size=8,
        local_world_size=local_world_size,
    )
    assert isinstance(spec, CPUOffloadingSpec)

    reduced: list[int] = []

    def fake_min_max(value: int) -> tuple[int, int]:
        reduced.append(value)
        assert chunks_on_nodes is not None
        return chunks_on_nodes

    worker = MagicMock()
    monkeypatch.setattr(cpu_spec_module, "_all_workers_min_max", fake_min_max)
    monkeypatch.setattr(cpu_spec_module, "SharedOffloadRegion", MagicMock())
    monkeypatch.setattr(cpu_spec_module, "CPUOffloadingWorker", lambda **_: worker)
    monkeypatch.setattr(cpu_spec_module, "check_shm_free_space", MagicMock())
    monkeypatch.setattr(cpu_spec_module, "_all_workers_barrier", MagicMock())

    if raises:
        with pytest.raises(RuntimeError, match="from 2 to 8 chunks"):
            spec.create_worker(MagicMock())
    else:
        assert spec.create_worker(MagicMock()) is worker
    assert reduced == ([] if chunks_on_nodes is None else [spec.num_chunks])


def test_cpu_spec_create_worker_uses_mmap_on_cuda(monkeypatch):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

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

    def fake_worker_ctor(**kwargs):
        worker_calls.append(kwargs)
        return MagicMock()

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(cpu_spec_module, "SharedOffloadRegion", fake_region_ctor)
    monkeypatch.setattr(cpu_spec_module, "CPUOffloadingWorker", fake_worker_ctor)
    monkeypatch.setattr(cpu_spec_module, "check_shm_free_space", MagicMock())
    monkeypatch.setattr(cpu_spec_module, "_all_workers_barrier", MagicMock())
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 5)

    kv_caches = MagicMock()
    spec.create_worker(kv_caches)

    # The logical rank keys its private region, regardless of the CUDA device.
    assert region_calls[0]["engine_id"] == "test-engine_0"
    assert region_calls[0]["rank"] == 0
    assert region_calls[0]["kv_bytes_per_chunk"] == worker_kv_bytes_per_block
    assert worker_calls[0]["kv_caches"] is kv_caches
    assert worker_calls[0]["mmap_region"] is region


@pytest.mark.parametrize("rocm", [False, True], ids=["non-cuda-alike", "rocm"])
def test_cpu_spec_create_worker_uses_tensor_path_without_shared_region(
    monkeypatch, rocm
):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    spec = _create_spec(worker_kv_bytes_per_block=4096, world_size=4)
    assert isinstance(spec, CPUOffloadingSpec)

    region_calls: list[dict[str, Any]] = []
    worker_calls: list[dict[str, Any]] = []

    def fake_region_ctor(**kwargs):
        region_calls.append(kwargs)
        return MagicMock()

    def fake_worker_ctor(**kwargs):
        worker_calls.append(kwargs)
        return MagicMock()

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: rocm)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: rocm)
    monkeypatch.setattr(cpu_spec_module, "_rocm_kfd_system_mem_limit", lambda: 0)
    monkeypatch.setattr(cpu_spec_module, "SharedOffloadRegion", fake_region_ctor)
    monkeypatch.setattr(cpu_spec_module, "CPUOffloadingWorker", fake_worker_ctor)

    spec.create_worker(MagicMock())

    # ROCm over the amdkfd limit and non-CUDA-alike platforms use the per-rank
    # pinned-tensor path.
    assert region_calls == []
    assert worker_calls[0]["mmap_region"] is None


def test_cpu_spec_create_worker_skips_mmap_for_empty_cache(monkeypatch):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    # worker_kv_bytes_per_block=0 yields num_chunks=0; a zero-byte region cannot
    # be mmap'd, so even on CUDA this must fall back to the tensor path.
    spec = _create_spec(worker_kv_bytes_per_block=0, world_size=4)
    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks == 0

    region_calls: list[dict[str, Any]] = []
    worker_calls: list[dict[str, Any]] = []

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: False)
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

    spec.create_worker(MagicMock())

    assert region_calls == []
    assert worker_calls[0]["mmap_region"] is None


@pytest.mark.parametrize(
    (
        "replicated_layout",
        "rank",
        "device_index",
        "world_size",
        "local_world_size",
        "expected_engine_id",
        "capacity_error",
    ),
    [
        (True, 1, 5, 4, 4, "test-engine", False),
        (True, 0, 0, 4, 4, "test-engine", False),
        (True, 3, 1, 4, 2, "test-engine", False),
        (False, 1, 5, 4, 4, "test-engine_1", False),
        (False, 0, 5, 4, 4, "test-engine_0", False),
        (False, 3, 6, 4, 4, "test-engine_3", False),
        # Ranks on other nodes do not allocate in this node's /dev/shm.
        (False, 3, 1, 4, 2, "test-engine_3", False),
        (False, 0, 5, 4, 4, "test-engine_0", True),
    ],
)
def test_cpu_spec_create_worker_region_assignment(
    monkeypatch,
    replicated_layout,
    rank,
    device_index,
    world_size,
    local_world_size,
    expected_engine_id,
    capacity_error,
):
    import vllm.v1.kv_offload.cpu.spec as cpu_spec_module

    monkeypatch.setattr(cpu_spec_module.current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(cpu_spec_module.current_platform, "is_rocm", lambda: False)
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
    monkeypatch.setattr(cpu_spec_module, "check_shm_free_space", memory_check)
    monkeypatch.setattr(cpu_spec_module, "_all_workers_barrier", barrier)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: device_index)

    if capacity_error:
        memory_check.side_effect = RuntimeError("Insufficient space in /dev/shm")
        with pytest.raises(RuntimeError, match="Insufficient space"):
            spec.create_worker(MagicMock())
        # Peers waiting at the barrier are released even when the check fails.
        barrier.assert_called_once_with()
        assert region_calls == []
        return

    spec.create_worker(MagicMock())

    assert region_calls[0]["engine_id"] == expected_engine_id
    assert region_calls[0]["rank"] == 0
    assert region_calls[0]["populate_shard"] == (
        (rank % local_world_size, local_world_size) if replicated_layout else None
    )
    assert region_calls[0]["private"] is not replicated_layout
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


def test_build_metric_definitions_retention_gauges():
    from vllm.v1.kv_offload.cpu.common import CPUOffloadingMetrics

    spec_cls = OffloadingSpecFactory.get_spec_cls({"spec_name": "CPUOffloadingSpec"})
    metrics = spec_cls.build_metric_definitions({})

    for name in (
        CPUOffloadingMetrics.CPU_CACHE_RETAINED_PERC,
        CPUOffloadingMetrics.CPU_CACHE_RESIDENT_PERC,
    ):
        metadata = metrics[name]
        assert isinstance(metadata, OffloadingGaugeMetadata)
        assert metadata.documentation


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
    monkeypatch.setattr(tiering_spec_module, "SharedOffloadRegion", region_ctor)
    monkeypatch.setattr(tiering_spec_module, "CPUOffloadingWorker", worker_ctor)

    if rejected:
        with pytest.raises(NotImplementedError, match="span several nodes"):
            spec.create_worker(MagicMock())
        # Rejected before any CPU memory is allocated.
        region_ctor.assert_not_called()
        worker_ctor.assert_not_called()
    else:
        spec.create_worker(MagicMock())
        region_ctor.assert_called_once()
        worker_ctor.assert_called_once()
    # Without secondary tiers each node's region serves its own workers. With
    # them every group is queried, even after one spans nodes, since each
    # query is a collective that the group's other ranks also join.
    assert sorted(queried) == (["pcp", "pp", "tp"] if secondary_tiers else [])
