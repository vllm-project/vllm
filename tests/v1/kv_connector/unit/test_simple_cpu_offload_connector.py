# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SimpleCPUOffloadConnector-level behavior."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
)
from tests.v1.kv_connector.unit.test_multi_connector import _lookahead_connector_config
from tests.v1.kv_connector.unit.utils import as_single_stage, create_vllm_config
from tests.v1.simple_kv_offload.test_scheduler import (
    _BYTES_PER_BLOCK,
    BLOCK_SIZE,
    DTYPE,
    HEAD_SIZE,
    NUM_KV_HEADS,
    _make_lookahead_config,
    _make_vllm_config,
)
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.utils import (
    kv_connector_may_load_foreign_kv,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    SimpleCPUOffloadConnector,
)
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheMemory,
    KVCacheTensor,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.simple_kv_offload.sizing import (
    rank_shared_layer_bytes,
    rank_shared_segments,
)


def _make_kv_cache_config(num_blocks: int = 16) -> KVCacheConfig:
    fa_layers = ["layer0"]
    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    groups = [make_kv_cache_group(fa_layers, spec)]
    size = _BYTES_PER_BLOCK * num_blocks
    tensors = [
        KVCacheTensor(
            size=size,
            layers=fa_layers,
            layer_stride=size,
            block_stride=_BYTES_PER_BLOCK,
        )
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
    )
    return as_single_stage(kv_cache_config)


def _make_connector(
    extra_config: dict | None = None,
    num_gpu_blocks: int = 16,
    cpu_bytes: int = _BYTES_PER_BLOCK * 8,
) -> SimpleCPUOffloadConnector:
    kv_cache_config = _make_kv_cache_config(num_gpu_blocks)
    config_dict = {
        "cpu_bytes_to_use": cpu_bytes,
    }
    if extra_config:
        config_dict.update(extra_config)
    vllm_config = create_vllm_config(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config=config_dict,
    )
    connector = SimpleCPUOffloadConnector(
        vllm_config=vllm_config,
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=kv_cache_config,
    )
    return connector


@pytest.mark.cpu_test
@pytest.mark.parametrize("supported", [False, True])
def test_multi_cpu_coordinator_uses_parent_hash_protocol(supported):
    num_lookahead = 5
    config = _make_lookahead_config(num_lookahead)
    children = [
        {
            "kv_connector": "SimpleCPUOffloadConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"num_cpu_blocks": 8},
        },
        {
            "kv_connector": "SimpleCPUOffloadConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"num_cpu_blocks": 8},
        }
        if supported
        else _lookahead_connector_config(False),
    ]
    children[0] = {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"connectors": [children[0]]},
    }
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": children},
    )
    config.scheduler_config.disable_hybrid_kv_cache_manager = True
    config.num_hash_lookahead_tokens = config._resolve_num_hash_lookahead_tokens()
    connector = KVConnectorFactory.create_connector(
        config, KVConnectorRole.SCHEDULER, _make_kv_cache_config()
    )
    assert isinstance(connector, MultiConnector)
    nested = connector.sub_connectors[0]
    assert isinstance(nested, MultiConnector)
    child = nested.sub_connectors[0]
    assert isinstance(child, SimpleCPUOffloadConnector)
    # An unsupported sibling only warns; the lookahead stays.
    assert config.num_hash_lookahead_tokens == num_lookahead
    assert child.scheduler_manager is not None
    coord = child.scheduler_manager.cpu_coordinator
    assert coord.block_pool.num_hash_lookahead_tokens == num_lookahead


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("extra_config", "may_load_foreign_kv"),
    [
        (None, True),
        ({"canonical_kv": True}, False),
        # Only a JSON true opts in; a string is not parsed.
        ({"canonical_kv": "true"}, True),
        # The disk backend is not claimed.
        ({"canonical_kv": True, "kv_offload_backend": "disk"}, True),
    ],
)
@pytest.mark.parametrize("multi", [False, True])
def test_canonical_kv_is_opt_in(extra_config, may_load_foreign_kv, multi):
    """Backends keep foreign-KV-unsafe fast paths only when the operator opts in,
    also as a MultiConnector child."""
    config = _make_vllm_config()
    child = {
        "kv_connector": "SimpleCPUOffloadConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": extra_config or {},
    }
    if multi:
        child = {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"connectors": [child]},
        }
    config.kv_transfer_config = KVTransferConfig(**child)
    assert kv_connector_may_load_foreign_kv(config) is may_load_foreign_kv


def test_disk_mode_rejects_non_positive_capacity() -> None:
    """Disk mode with disk_capacity_bytes <= 0 raises ValueError.

    Without this guard, the worker operates in disk mode but the scheduler
    classifies events as MEDIUM_CPU instead of MEDIUM_STORAGE, silently
    mislabeling events.
    """
    with pytest.raises(ValueError, match="disk_capacity_bytes > 0"):
        _make_connector(
            extra_config={
                "kv_offload_backend": "disk",
                "disk_path": "/tmp/fake",
                "disk_capacity_bytes": 0,
            }
        )


def _make_ring_kv_cache_config(num_blocks: int = 16) -> KVCacheConfig:
    """A paged full-attention group beside a per-request ring group."""
    full = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    ring = AttentionSpec(
        block_size=6, num_kv_heads=1, head_size=32, head_size_v=0, dtype=DTYPE
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=_BYTES_PER_BLOCK * num_blocks,
                layers=["attn"],
                layer_stride=_BYTES_PER_BLOCK * num_blocks,
                block_stride=_BYTES_PER_BLOCK,
            ),
            KVCacheTensor(
                size=ring.page_size_bytes * num_blocks,
                layers=["ring"],
                layer_stride=ring.page_size_bytes * num_blocks,
                block_stride=ring.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group(["attn"], full),
            make_kv_cache_group(["ring"], ring, CircularBufferManager),
        ],
    )
    return as_single_stage(kv_cache_config)


def test_ring_scratch_group_is_accepted_and_never_offloaded() -> None:
    """The ring group's capacity is not a token granularity, it holds no
    hashed blocks, and it never participates in CPU hits."""
    vllm_config = create_vllm_config(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": _BYTES_PER_BLOCK * 8},
    )
    connector = SimpleCPUOffloadConnector(
        vllm_config=vllm_config,
        role=KVConnectorRole.SCHEDULER,
        kv_cache_config=_make_ring_kv_cache_config(),
    )
    scheduler = connector.scheduler_manager
    assert scheduler is not None
    assert scheduler.fa_gidx == 0
    cpu_groups = scheduler.cpu_kv_cache_config.kv_cache_groups
    assert [g.prefix_cacheable for g in cpu_groups] == [True, False]
    # Only the paged group takes part in CPU-side hit lookup.
    assert isinstance(scheduler.cpu_coordinator, HybridKVCacheCoordinator)
    attention_groups = scheduler.cpu_coordinator.attention_groups
    assert [g.group_ids for g in attention_groups] == [[0]]


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("share", "aliased", "expected_blocks"),
    [(False, False, 64), (True, False, 76), (True, True, 64)],
)
def test_share_replicated_regions_sizes_cpu_pool(share, aliased, expected_blocks):
    """The scheduler's config places no tensors, so the shared bytes come from
    the specs, and only a single cache group shares any."""
    world_size, num_blocks = 2, 4
    attn = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=DTYPE,
    )
    # A group of its own overlays the attention group from byte 0, which a
    # layer-outer layout allows only for equal pages.
    index = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=HEAD_SIZE * (2 if aliased else 1),
        dtype=DTYPE,
        max_tp_shards=1,
    )
    if aliased:
        groups = [
            make_kv_cache_group(["layer0"], attn),
            make_kv_cache_group(["index"], index),
        ]
    else:
        groups = [make_kv_cache_group_from_specs({"layer0": attn, "index": index})]

    vllm_config = create_vllm_config(
        kv_connector="SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"share_replicated_regions": share},
    )
    vllm_config.cache_config.kv_cache_layout = KVCacheLayout.LBNHC.name
    parallel_config = vllm_config.parallel_config
    parallel_config.tensor_parallel_size = parallel_config.world_size = world_size
    parallel_config.distributed_executor_backend = "mp"
    worker_config = as_single_stage(
        get_kv_cache_config_from_groups(vllm_config, groups, num_blocks)
    )
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_connector_extra_config["cpu_bytes_to_use"] = (
        world_size * 64 * worker_config.max_stage_bytes_per_block
    )

    connector = SimpleCPUOffloadConnector(
        vllm_config,
        KVConnectorRole.SCHEDULER,
        replace(worker_config, kv_cache_tensors=[]),
    )
    # Shared: 2 ranks * 98304 B // (2 * 1024 B private + 512 B stored once).
    assert connector.scheduler_manager is not None
    assert connector.scheduler_manager.num_cpu_blocks == expected_blocks

    shared = rank_shared_layer_bytes(worker_config, vllm_config)
    layout = KVCacheLayout.LBNHC
    memory = KVCacheMemory(
        base_tensors=(),
        registration_tensors=(),
        segments=worker_config.segments(layout),
        layer_spans=worker_config.layer_spans(layout),
    )
    index_spans = memory.layer_spans["index"]
    assert rank_shared_segments(memory, shared) == (
        set(index_spans) if shared else set()
    )
    if shared:
        overlaid = dict.fromkeys(memory.layer_spans, index_spans)
        with pytest.raises(ValueError, match="regions of their own"):
            rank_shared_segments(replace(memory, layer_spans=overlaid), shared)
