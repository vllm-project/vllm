# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SimpleCPUOffloadConnector-level behavior."""

from __future__ import annotations

import pytest

from tests.v1.kv_connector.unit.offloading_connector.utils import make_kv_cache_group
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
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheTensor,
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


def test_connector_get_offload_io_stats() -> None:
    """SimpleCPUOffloadConnector exposes cumulative offload IO stats."""
    connector = _make_connector()
    stats = connector.get_offload_io_stats()
    assert stats is not None
    assert stats.total_stored_blocks == 0
    assert stats.total_loaded_tokens == 0

    worker_connector = SimpleCPUOffloadConnector(
        vllm_config=connector._vllm_config,
        role=KVConnectorRole.WORKER,
        kv_cache_config=_make_kv_cache_config(16),
    )
    assert worker_connector.get_offload_io_stats() is None
@pytest.mark.parametrize(
    "connector, prefix_caching, worker_blocks, expected_blocks",
    [
        (None, True, 37, None),
        ("NixlConnector", True, 37, None),
        ("SimpleCPUOffloadConnector", False, 37, None),
        ("SimpleCPUOffloadConnector", True, 37, 37),
        ("MultiConnector", True, 37, 37),
        ("SimpleCPUOffloadConnector", True, None, None),
    ],
)
@pytest.mark.parametrize("extensible", [False, True])
def test_engine_queries_offload_blocks_only_when_enabled(
    monkeypatch, connector, prefix_caching, worker_blocks, expected_blocks, extensible
) -> None:
    """Only active offload queries workers, which must return a block count.

    An extensible KV cache creates the connector in `extend_kv_cache`, so the
    query must follow it.
    """
    config = create_vllm_config(
        kv_connector=connector or "SimpleCPUOffloadConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "SimpleCPUOffloadConnector", "kv_role": "kv_both"}
            ]
        },
    )
    if connector is None:
        config.kv_transfer_config = None
    config.cache_config.enable_prefix_caching = prefix_caching
    config.cache_config.enable_extensible_kv_cache = extensible
    kv_config = KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=[])
    executor = MagicMock()
    executor.get_kv_cache_layer_configs.return_value = [{}]
    executor.get_simple_cpu_offload_num_blocks.return_value = worker_blocks
    engine = object.__new__(engine_core_module.EngineCore)
    engine.model_executor = executor
    monkeypatch.setattr(
        engine_core_module, "get_kv_cache_configs", lambda *args: [kv_config]
    )

    if worker_blocks is None:
        with pytest.raises(AssertionError, match="workers must report"):
            engine._initialize_kv_caches(config)
        return
    engine._initialize_kv_caches(config)

    assert executor.get_simple_cpu_offload_num_blocks.call_count == (
        expected_blocks is not None
    )
    assert config.cache_config.simple_cpu_offload_num_blocks == expected_blocks
    calls = [name for name, _, _ in executor.mock_calls]
    assert ("extend_kv_cache" in calls) == extensible
    if extensible and expected_blocks is not None:
        assert calls.index("extend_kv_cache") < calls.index(
            "get_simple_cpu_offload_num_blocks"
        )
