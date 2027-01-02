# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for translating vLLM cache metadata to native offloading config."""

import ctypes
import threading
from dataclasses import replace
from functools import partial
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

import vllm.envs as envs
from tests.config_utils import create_test_vllm_config
from tests.v1.core.utils import full_layer, plan_kv_cache
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    MockOffloadingSpec,
    make_kv_cache_group,
    make_kv_cache_group_from_specs,
)
from tests.v1.kv_connector.unit.utils import (
    as_pipeline_stage,
    as_single_stage,
    create_vllm_config,
    make_stage_configs,
)
from vllm.config import (
    AttentionConfig,
    AuxOutputConfig,
    KVTransferConfig,
    ParallelConfig,
    ParallelGroup,
    VllmConfig,
)
from vllm.distributed.aux_output_connector.connector import retained_objects
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.core.kv_cache_planning import (
    get_kv_cache_config_from_groups,
    kv_cache_groups_tp_replicas,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    HiSparseDeviceManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    HiSparsePageSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    OffloadingSpec,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime, RuntimeCapabilities
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec
from vllm.v1.kv_offload.fs.worker import FSOffloadingWorker
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.worker.utils import allocate_kv_cache, customize_layer_config


def _make_vllm_config(
    *,
    extra_config: dict[str, Any] | None = None,
    use_mla: bool = False,
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    prefill_context_parallel_size: int = 1,
    decode_context_parallel_size: int = 1,
) -> VllmConfig:
    config = MagicMock()
    config.num_hash_lookahead_tokens = 0
    config.cache_config.block_size = 16
    config.cache_config.enable_prefix_caching = True
    config.cache_config.prefix_match_unit = None
    config.cache_config.cache_dtype = torch.float16
    config.cache_config.prefix_cache_retention_interval = None
    config.model_config.model = "test-model"
    config.model_config.max_model_len = 4096
    config.model_config.use_mla = use_mla
    # _full_attention_spec's heads at tp=1: the parallelism-agnostic gate
    # requires the head shard to cover the model's KV heads exactly
    config.model_config.get_total_num_kv_heads.return_value = 4
    world_size = (
        tensor_parallel_size * pipeline_parallel_size * prefill_context_parallel_size
    )
    with patch.object(current_platform, "device_count", return_value=world_size):
        config.parallel_config = ParallelConfig(
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            prefill_context_parallel_size=prefill_context_parallel_size,
            decode_context_parallel_size=decode_context_parallel_size,
        )
    config.kv_events_config = None
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=dict(extra_config or {}),
    )
    return cast(VllmConfig, config)


def _make_kv_cache_config() -> KVCacheConfig:
    num_blocks = 16
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    kv_tensor = KVCacheTensor(
        size=spec.page_size_bytes * num_blocks,
        layers=["layer"],
        layer_stride=spec.page_size_bytes * num_blocks,
        block_stride=spec.page_size_bytes,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[kv_tensor],
        kv_cache_groups=[make_kv_cache_group(["layer"], spec)],
    )
    return as_single_stage(kv_cache_config)


def _full_attention_spec(block_size: int = 16) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.float32,
    )


def _mla_spec(
    block_size: int = 16,
    head_size: int = 512,
    dtype: torch.dtype = torch.float32,
    tokens_per_state: int = 1,
) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=head_size,
        dtype=dtype,
        tokens_per_state=tokens_per_state,
    )


_HIDDEN_STATE_KWARGS: dict[str, Any] = {
    "block_size": 16,
    "num_kv_heads": 1,
    "head_size": 512,
    "dtype": torch.float32,
}

_MAMBA_SPEC = MambaSpec(
    block_size=16,
    shapes=((16, 1),),
    dtypes=(torch.float32,),
)
# Page sizes of the specs the replicated-layout cases below are built from.
_MLA_PAGE = _mla_spec().page_size_bytes
_HALF_MLA_PAGE = _mla_spec(head_size=256).page_size_bytes
_FULL_PAGE = _full_attention_spec().page_size_bytes
_MAMBA_PAGE = _MAMBA_SPEC.page_size_bytes


def _make_mla_kv_cache_config(
    layer_names: list[str] | None = None,
    head_size: int = 512,
    dtype: torch.dtype = torch.float32,
    num_blocks: int = 4,
    cache_dtype_str: str | None = None,
) -> KVCacheConfig:
    if layer_names is None:
        layer_names = ["layer0", "layer1"]
    spec = _mla_spec(head_size=head_size, dtype=dtype)
    if cache_dtype_str is not None:
        spec = replace(spec, cache_dtype_str=cache_dtype_str)
    layer_stride = spec.page_size_bytes * num_blocks
    kv_cache_tensors = [
        KVCacheTensor(
            size=layer_stride * len(layer_names),
            layers=layer_names,
            layer_stride=layer_stride,
            block_stride=spec.page_size_bytes,
        )
    ]
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=[make_kv_cache_group(layer_names, spec)],
    )
    return as_single_stage(kv_cache_config)


def _make_hybrid_kv_cache_config() -> KVCacheConfig:
    num_blocks = 4
    full_spec = _full_attention_spec(block_size=12)
    mla_spec = _mla_spec()
    # Mixed page sizes across overlaying groups: a block is a window of the largest
    # group's packing, so the layer dim sits inside the block dim.
    window = max(full_spec.page_size_bytes, mla_spec.page_size_bytes)
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=window * num_blocks,
                layers=["full_layer"],
                layer_stride=full_spec.page_size_bytes,
                block_stride=window,
            ),
            KVCacheTensor(
                size=window * num_blocks,
                layers=["mla_layer"],
                layer_stride=mla_spec.page_size_bytes,
                block_stride=window,
            ),
        ],
        kv_cache_groups=[
            make_kv_cache_group(["full_layer"], full_spec),
            make_kv_cache_group(["mla_layer"], mla_spec),
        ],
    )
    return as_single_stage(kv_cache_config)


_MAMBA_ALIGN = MambaManager.config(enable_prefix_caching=True)


def _mamba_spec() -> MambaSpec:
    return MambaSpec(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
    )


def _mamba_group(layer_names: list[str]) -> KVCacheGroup:
    return make_kv_cache_group(layer_names, _mamba_spec(), MambaManager, _MAMBA_ALIGN)


def _multi_layer_group(layer_names: list[str], spec_kind: str) -> KVCacheGroup:
    # DSA models group their indexer and MLA layers, whose layouts differ, but
    # the group is still sharded across DCP.
    if spec_kind == "attention":
        return make_kv_cache_group_from_specs(
            dict(zip(layer_names, (_mla_spec(), _mla_spec(head_size=128))))
        )
    return _mamba_group(layer_names)


def _make_mamba_hybrid_kv_cache_config() -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["full_layer"], _full_attention_spec()),
            _mamba_group(["mamba_layer"]),
        ],
    )


def _parallelism_agnostic(
    kv_cache_groups: list[KVCacheGroup],
    *,
    canonical: bool = False,
) -> bool:
    config = _make_vllm_config(
        extra_config={"canonical_layout": True} if canonical else None,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=kv_cache_groups,
    )
    return build_offloading_config(
        config, kv_cache_config
    ).parallel.is_parallelism_agnostic


def _replicated_layout(
    kv_cache_config: KVCacheConfig,
    *,
    extra_config: dict[str, Any] | None = None,
    tensor_parallel_size: int = 4,
    pipeline_parallel_size: int = 1,
    prefill_context_parallel_size: int = 1,
    decode_context_parallel_size: int = 1,
    use_mla: bool = True,
    distributed_executor_backend: Any = "mp",
    nnodes: int = 1,
    world_size: int | None = None,
) -> bool:
    config = _make_vllm_config(
        extra_config=extra_config,
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        prefill_context_parallel_size=prefill_context_parallel_size,
        decode_context_parallel_size=decode_context_parallel_size,
        use_mla=use_mla,
    )
    config.parallel_config.distributed_executor_backend = distributed_executor_backend
    config.parallel_config.nnodes = nnodes
    if world_size is not None:
        config.parallel_config.world_size = world_size
    kv_cache_config.kv_tp_replicas = kv_cache_groups_tp_replicas(
        kv_cache_config.kv_cache_groups,
        config.parallel_config.tensor_parallel_size,
        config.parallel_config.decode_context_parallel_size,
    )

    return build_offloading_config(
        config, as_single_stage(kv_cache_config)
    ).replicated_layout


_SWA_MLA_PAGE = _MLA_PAGE


def _swa_group(
    layer_names: list[str], spec: KVCacheSpec, sliding_window: int = 128
) -> KVCacheGroup:
    return make_kv_cache_group(
        layer_names,
        spec,
        SlidingWindowManager,
        SlidingWindowManager.config(sliding_window=sliding_window),
    )


def _make_swa_mla_kv_cache_config(
    num_blocks: int = 4,
) -> KVCacheConfig:
    """Single sliding-window MLA group — DSV4 sliding-window layers."""
    spec = _mla_spec()
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=_SWA_MLA_PAGE * num_blocks,
                layers=["layer"],
                layer_stride=_SWA_MLA_PAGE * num_blocks,
                block_stride=_SWA_MLA_PAGE,
            )
        ],
        kv_cache_groups=[_swa_group(["layer"], spec)],
    )


def _make_dsv4_flash_kv_cache_config(num_blocks: int = 4) -> KVCacheConfig:
    """Minimal fake of DeepSeek-V4-Flash's five multi-layer groups.

    The real model has the following groups (layer counts from runtime logs);
    2 per group is enough to exercise the structural properties that govern
    replicated_layout:
        group[0]: 22 sliding-window MLA layers, sliding_window=128
        group[1]: 21 sliding-window MLA layers, sliding_window=128
        group[2]: 62 MLAAttentionSpec layers  (MLA + indexer.k_cache)
        group[3]: 42 sliding-window MLA layers, sliding_window=8
        group[4]: 20 sliding-window MLA layers, sliding_window=128
    All inner specs have num_kv_heads=1 → every group is TP-replicated.
    """
    block_size = 16
    dtype = torch.float32
    head_size = 512

    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=head_size,
        dtype=dtype,
    )

    def _names(tag: str) -> list[str]:
        return [f"{tag}_0", f"{tag}_1"]

    groups = [
        _swa_group(_names("swa_128a"), spec, 128),  # group[0]: SWA-MLA, sw=128
        _swa_group(_names("swa_128b"), spec, 128),  # group[1]: SWA-MLA, sw=128
        make_kv_cache_group(_names("mla"), spec),  # group[2]: MLA + indexer layers
        _swa_group(_names("swa_8"), spec, 8),  # group[3]: SWA-MLA, sw=8
        _swa_group(_names("swa_128c"), spec, 128),  # group[4]: SWA-MLA, sw=128
    ]
    # All specs share the same page size (num_kv_heads=1, head_size=512, fp32).
    page = MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=head_size, dtype=dtype
    ).page_size_bytes
    all_layers = [name for g in groups for name in g.layer_names]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=page * len(all_layers) * num_blocks,
                layers=all_layers,
                layer_stride=page * num_blocks,
                block_stride=page,
            )
        ],
        kv_cache_groups=groups,
    )


def _make_dsv3_2_kv_cache_config(num_blocks: int = 4) -> KVCacheConfig:
    """Minimal fake of DeepSeek-V3.2-Exp's single multi-layer group.

    The real model has 1 group (layer counts from runtime logs):
        group[0]: 122 MLAAttentionSpec layers (self_attn.attn + indexer.k_cache)
    All inner specs have num_kv_heads=1 → the group is TP-replicated.

    GLM-5.3 has the same topology (one group of MLAAttentionSpec
    layers, num_kv_heads=1) with 99 layers instead of 122, so this config
    covers both models.
    """
    block_size = 16
    names = [f"mla_{i}" for i in range(4)]  # 4 layers; real model has 122
    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=512,
        dtype=torch.float32,
    )
    group = make_kv_cache_group(names, spec)
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=spec.page_size_bytes * len(names) * num_blocks,
                layers=names,
                layer_stride=spec.page_size_bytes * num_blocks,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[group],
    )


def test_pipeline_stages_agree_on_cpu_chunks_and_file_names():
    """The scheduler and the workers of every stage reserve CPU space per block
    for the stage with the largest blocks, so they agree on the number of
    chunks and the row layout. They name files alike, and differently for
    another layer split, whose files hold other layers."""
    config = _make_vllm_config(
        extra_config={"cpu_bytes_to_use": 1 << 30}, pipeline_parallel_size=2
    )
    config.cache_config.kv_cache_layout = "LBNHC"
    layers = [f"layer.{i}" for i in range(8)]
    spec = _full_attention_spec()
    group = make_kv_cache_group(layers, spec)
    largest = 5 * spec.page_size_bytes
    base_paths = []
    for split in (3, 5):
        scheduler_config = as_pipeline_stage(
            KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[group]),
            [group],
            [layers[:split], layers[split:]],
        )
        worker_configs = make_stage_configs(scheduler_config)
        for kv_cache_config in (scheduler_config, *worker_configs):
            offloading_config = build_offloading_config(config, kv_cache_config)
            assert offloading_config.worker_kv_bytes_per_block == largest
            mapper = FileMapper.from_offloading_spec(
                "", MockOffloadingSpec(offloading_config)
            )
            base_paths.append(mapper.base_path)
    first, second = base_paths[0], base_paths[3]
    assert first != second
    assert base_paths == [first] * 3 + [second] * 3


@pytest.mark.parametrize(
    "tensor_parallel_size,pipeline_parallel_size", [(1, 1), (2, 1), (1, 2), (2, 2)]
)
def test_fs_ranks_write_the_files_the_scheduler_probes(
    tmp_path, tensor_parallel_size: int, pipeline_parallel_size: int
):
    """A Direct FS disk hit needs every rank's file, so each rank, which sees
    only its stage's layers, must name a chunk's file in every group as the
    scheduler, which sees every layer, probes it."""
    config = _make_vllm_config(
        extra_config={"spec_name": "FSOffloadingSpec", "root_dir": str(tmp_path)},
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
    )
    config.cache_config.kv_cache_layout = "LBNHC"
    layers = [
        [f"stage{s}.full", f"stage{s}.swa"] for s in range(pipeline_parallel_size)
    ]
    spec = _full_attention_spec()
    groups = [
        make_kv_cache_group([full for full, _ in layers], spec),
        _swa_group([swa for _, swa in layers], spec),
    ]
    scheduler_config = as_pipeline_stage(
        KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups),
        groups,
        layers,
    )
    stage_configs = make_stage_configs(scheduler_config)

    def file_mapper(kv_cache_config: KVCacheConfig, rank: int) -> FileMapper:
        config.parallel_config.rank = rank
        offloading_config = build_offloading_config(config, kv_cache_config)
        return FSOffloadingSpec(offloading_config).file_mapper

    scheduler_mapper = file_mapper(scheduler_config, rank=0)
    rank_mappers = [
        file_mapper(stage_configs[rank // tensor_parallel_size], rank)
        for rank in range(tensor_parallel_size * pipeline_parallel_size)
    ]
    for key in [make_offload_key(h, g) for h in (b"a", b"b") for g in (0, 1)]:
        assert [
            scheduler_mapper.get_file_names([key], rank)[0]
            for rank in scheduler_mapper.ranks
        ] == [rank_mapper.get_file_name(key) for rank_mapper in rank_mappers]


def test_offloading_skips_scratch_group():
    kv_cache_config = _make_mamba_hybrid_kv_cache_config()
    kv_cache_config.kv_cache_groups.insert(
        1,
        make_kv_cache_group(
            ["scratch"],
            AttentionSpec(
                block_size=4, num_kv_heads=1, head_size=128, dtype=torch.float32
            ),
            CircularBufferManager,
        ),
    )
    page_size = kv_cache_config.kv_cache_groups[0].page_size_bytes
    kv_cache_config.kv_cache_tensors = [
        KVCacheTensor(
            size=page_size * kv_cache_config.num_blocks,
            layers=["full_layer", "scratch", "mamba_layer"],
            layer_stride=0,
            block_stride=page_size,
        )
    ]
    config = _make_vllm_config()

    kv_cache_config = as_single_stage(kv_cache_config)
    offloading_config = build_offloading_config(config, kv_cache_config)
    scheduler_config = SchedulerOffloadConfig.from_spec(
        MockOffloadingSpec(offloading_config), config, kv_cache_config
    )

    assert [group.group_id for group in offloading_config.groups] == [0, 2]
    assert [group.group_idx for group in scheduler_config.kv_group_configs] == [0, 2]
    assert offloading_config.worker_kv_bytes_per_block == page_size


@pytest.mark.parametrize("mamba", [False, True])
def test_sync_load_budget_is_disabled_for_mamba_models(mamba: bool):
    kv_cache_config = as_single_stage(
        _make_mamba_hybrid_kv_cache_config() if mamba else _make_kv_cache_config()
    )
    config = _make_vllm_config(extra_config={"sync_load_budget_bytes": 1 << 30})

    offloading_config = build_offloading_config(config, kv_cache_config)
    scheduler_config = SchedulerOffloadConfig.from_spec(
        MockOffloadingSpec(offloading_config), config, kv_cache_config
    )

    assert scheduler_config.sync_load_budget_bytes == (0 if mamba else 1 << 30)


@pytest.mark.parametrize(
    "budget,match",
    [
        (-1, r"sync_load_budget_bytes \(-1\)"),
        ("1GiB", "sync_load_budget_bytes must be an integer, got '1GiB'"),
    ],
)
def test_invalid_sync_load_budget_is_rejected(budget, match):
    kv_cache_config = as_single_stage(_make_kv_cache_config())
    config = _make_vllm_config(extra_config={"sync_load_budget_bytes": budget})
    offloading_config = build_offloading_config(config, kv_cache_config)

    with pytest.raises(ValueError, match=match):
        SchedulerOffloadConfig.from_spec(
            MockOffloadingSpec(offloading_config), config, kv_cache_config
        )


@pytest.mark.parametrize("auto_total_host_mem_gib,expected", [(64, 10), (None, None)])
def test_hisparse_indexer_tier_defaults_to_host_pool_tokens(
    auto_total_host_mem_gib, expected
):
    source = make_kv_cache_group(["source"], _mla_spec(), host_resident=True)
    indexer = make_kv_cache_group(
        ["indexer"],
        _mla_spec(block_size=64, head_size=128),
        role=KVCacheGroupRole.HISPARSE_INDEXER,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[source, indexer],
        hisparse_host_num_blocks=37,
    )

    config = _make_vllm_config()
    config.attention_config.hisparse_config.auto_total_host_mem_gib = (
        auto_total_host_mem_gib
    )

    offloading_config = build_offloading_config(config, kv_cache_config)

    # 37 host blocks of 16 tokens fit in 10 indexer blocks of 64 tokens; an
    # explicit KV transfer config must size the tier itself.
    assert offloading_config.default_num_blocks == expected


@pytest.mark.parametrize("indexer_dcp", [1, 2])
def test_hisparse_offloads_only_indexer_group(indexer_dcp):
    config = _make_vllm_config(tensor_parallel_size=2, use_mla=True)
    config.parallel_config.distributed_executor_backend = "mp"
    config.parallel_config.decode_context_parallel_group_sizes = {
        ParallelGroup.INDEXER: indexer_dcp
    }
    host = make_kv_cache_group(
        ["source"], replace(_mla_spec(), dcp_sharded=False), host_resident=True
    )
    indexer = make_kv_cache_group(
        ["indexer"], _mla_spec(head_size=128), role=KVCacheGroupRole.HISPARSE_INDEXER
    )
    device = make_kv_cache_group(
        ["source.hisparse_device"],
        HiSparsePageSpec(block_size=16, page_size=_MLA_PAGE),
        manager_cls=HiSparseDeviceManager,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[host, indexer, device],
        hisparse_host_num_blocks=4,
    )

    scheduler_kv = as_single_stage(kv_cache_config)
    (worker_kv,) = make_stage_configs(scheduler_kv)
    worker = build_offloading_config(config, worker_kv)
    spec = build_offloading_config(config, scheduler_kv)
    scheduler = SchedulerOffloadConfig.from_spec(
        MockOffloadingSpec(spec), config, scheduler_kv
    )

    (group,) = worker.groups
    assert (group.group_id, group.layer_names) == (1, ("indexer",))
    assert group.tokens_per_block == indexer.block_size * indexer_dcp
    assert worker.replicated_layout == spec.replicated_layout == (indexer_dcp == 1)
    assert worker.worker_kv_bytes_per_block == spec.worker_kv_bytes_per_block
    assert worker.parallel.dcp_size == scheduler.dcp_world_size == indexer_dcp
    assert [g.group_idx for g in scheduler.kv_group_configs] == [1]


def test_hisparse_partial_group_size_survives_scheduler_flattening():
    """Worker and scheduler representations must produce identical mmap rows."""
    layer_specs = {name: _full_attention_spec() for name in ("indexer.0", "indexer.1")}
    host = make_kv_cache_group(
        ["source"],
        _full_attention_spec(),
        host_resident=True,
    )
    indexer = make_kv_cache_group_from_specs(
        layer_specs, role=KVCacheGroupRole.HISPARSE_INDEXER
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[host, indexer],
        hisparse_host_num_blocks=4,
    )

    config = _make_vllm_config()
    worker = build_offloading_config(config, kv_cache_config)

    assert worker.worker_kv_bytes_per_block == indexer.page_size_bytes


def test_zero_blocks_skips_tensor_layout_validation():
    kv_cache_config = _make_kv_cache_config()
    kv_cache_config.num_blocks = 0

    offloading_config = build_offloading_config(_make_vllm_config(), kv_cache_config)

    assert offloading_config.worker_kv_bytes_per_block == 0


def test_prefill_context_parallelism_does_not_scale_group_blocks():
    config = _make_vllm_config(
        extra_config={"block_size": 64},
        prefill_context_parallel_size=2,
    )

    offloading_config = build_offloading_config(config, _make_kv_cache_config())

    assert tuple(group.tokens_per_block for group in offloading_config.groups) == (16,)
    assert offloading_config.cache.tokens_per_hash == 16
    assert offloading_config.cache.blocks_per_chunk == 4


def test_dcp_scales_attention_but_not_mamba_group_blocks():
    config = _make_vllm_config(tensor_parallel_size=2, decode_context_parallel_size=2)
    config.speculative_config = None

    offloading_config = build_offloading_config(
        config, as_single_stage(_make_mamba_hybrid_kv_cache_config())
    )

    assert tuple(group.tokens_per_block for group in offloading_config.groups) == (
        32,
        16,
    )
    scheduler_config = SchedulerOffloadConfig.from_spec(
        MockOffloadingSpec(offloading_config),
        config,
        as_single_stage(_make_mamba_hybrid_kv_cache_config()),
    )
    mamba_group = scheduler_config.kv_group_configs[1]
    assert mamba_group.sliding_window_size_in_chunks == 1
    assert scheduler_config.alignment_tokens is not None
    block_mask = mamba_group.manager_cls.reachable_block_mask(
        start_block=0,
        end_block=4,
        alignment_tokens=scheduler_config.alignment_tokens,
        block_size=mamba_group.block_size,
        manager_config=mamba_group.manager_config,
    )
    assert block_mask is None or [i for i in range(4) if block_mask[i]] == [1, 3]


@pytest.mark.parametrize("dcp_size,expected", [(1, 16), (2, 32)])
def test_dcp_scales_uniform_type_attention_group_blocks(dcp_size, expected):
    config = _make_vllm_config(
        tensor_parallel_size=2, decode_context_parallel_size=dcp_size
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=64,
                layers=["mla_layer", "indexer_layer"],
                layer_stride=32,
                block_stride=8,
            )
        ],
        kv_cache_groups=[
            _multi_layer_group(["mla_layer", "indexer_layer"], "attention")
        ],
    )

    offloading_config = build_offloading_config(
        config, as_single_stage(kv_cache_config)
    )

    assert offloading_config.groups[0].tokens_per_block == expected
    assert offloading_config.cache.tokens_per_hash == expected


@pytest.mark.parametrize(
    "spec_kind,expected",
    [
        ("attention", 32),
        # Mamba state is replicated across DCP ranks, so a uniform group of
        # Mamba layers keeps its span.
        ("mamba", 16),
    ],
)
def test_dcp_scales_uniform_type_group_alongside_mamba(spec_kind, expected):
    config = _make_vllm_config(tensor_parallel_size=2, decode_context_parallel_size=2)
    config.speculative_config = None
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _multi_layer_group(["layer0", "layer1"], spec_kind),
            _mamba_group(["mamba_layer"]),
        ],
    )

    offloading_config = build_offloading_config(
        config, as_single_stage(kv_cache_config)
    )

    assert tuple(group.tokens_per_block for group in offloading_config.groups) == (
        expected,
        16,
    )


@pytest.mark.parametrize(
    "kv_cache_group,window_chunks",
    [
        (make_kv_cache_group(["layer"], _full_attention_spec()), None),
        (make_kv_cache_group(["layer"], _mla_spec()), None),
        (
            make_kv_cache_group(
                ["layer"], HiddenStateCacheSpec(**_HIDDEN_STATE_KWARGS)
            ),
            None,
        ),
        (make_kv_cache_group(["layer"], _MAMBA_SPEC), 1),
        (_swa_group(["layer"], _full_attention_spec()), 8),
        (_swa_group(["layer"], _full_attention_spec(), sliding_window=129), 8),
        (_swa_group(["layer"], _full_attention_spec(), sliding_window=1), 1),
        (
            make_kv_cache_group_from_specs(
                {
                    "mla": _mla_spec(),
                    "hidden": HiddenStateCacheSpec(**_HIDDEN_STATE_KWARGS),
                }
            ),
            None,
        ),
        (_swa_group(["swa0", "swa1"], _full_attention_spec()), 8),
    ],
)
def test_group_carries_the_chunks_the_tier_keeps_per_request(
    kv_cache_group: KVCacheGroup, window_chunks: int | None
):
    """The group reports how far back its attention reaches, counted in chunks.

    A capacity estimate needs that bound: a windowed or recurrent group keeps a
    fixed number of chunks however long the request grows, while an unbounded
    group keeps one for every chunk of the request. A group of several layers
    must resolve to the same bound as a single layer.
    """
    kv_cache_config = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[kv_cache_group],
    )

    offloading_config = build_offloading_config(_make_vllm_config(), kv_cache_config)

    assert offloading_config.groups[0].sliding_window_size_in_chunks == window_chunks


def test_cache_config_carries_the_hash_algorithm():
    """A tier that shares blocks compares it: equal seeds do not imply equal hashes."""
    vllm_config = _make_vllm_config()
    vllm_config.cache_config.prefix_caching_hash_algo = "sha256_cbor"

    offloading_config = build_offloading_config(vllm_config, _make_kv_cache_config())

    assert offloading_config.cache.hash_algo == "sha256_cbor"


def test_model_config_carries_the_longest_request():
    """The capacity estimate of a tier holds at max_model_len, so it must travel.

    CPUOffloadingInfo.from_config in vllm/v1/kv_offload/cpu/common.py reads it.
    A model config without it leaves the estimate unknown.
    """
    vllm_config = _make_vllm_config()
    vllm_config.model_config.max_model_len = 32768
    kv_cache_config = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer"], _full_attention_spec())],
    )

    offloading_config = build_offloading_config(vllm_config, kv_cache_config)

    assert offloading_config.model.max_model_len == 32768


def test_preserves_data_parallel_config():
    config = _make_vllm_config()
    config.parallel_config.data_parallel_index = 2
    config.parallel_config.data_parallel_size = 4
    config.parallel_config.data_parallel_rank_local = 1

    offloading_config = build_offloading_config(config, _make_kv_cache_config())

    assert offloading_config.parallel.data_parallel_index == 2
    assert offloading_config.parallel.data_parallel_size == 4
    assert offloading_config.parallel.data_parallel_rank_local == 1


def test_external_launcher_names_offloading_region_per_dp_engine():
    config = _make_vllm_config()
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.engine_id = "base-engine"
    config.parallel_config.distributed_executor_backend = "external_launcher"
    config.parallel_config.data_parallel_index = 1
    config.parallel_config.data_parallel_size = 2

    offloading_config = build_offloading_config(config, _make_kv_cache_config())

    assert offloading_config.engine_id == "base-engine_dp1"


def test_resolves_heterogeneous_hybrid_block_sizes():
    config = _make_vllm_config()
    config.cache_config.block_size = 4

    offloading_config = build_offloading_config(config, _make_hybrid_kv_cache_config())

    assert tuple(group.tokens_per_block for group in offloading_config.groups) == (
        12,
        16,
    )
    assert offloading_config.cache.tokens_per_hash == 4
    assert offloading_config.cache.blocks_per_chunk == 1


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_replicated_layout_enabled_for_pure_mla_tp_mp_single_node(world_size: int):
    assert _replicated_layout(
        _make_mla_kv_cache_config(), tensor_parallel_size=world_size
    )


@pytest.mark.parametrize("world_size", [2, 4])
def test_replicated_layout_enabled_for_swa_mla(world_size: int):
    """Sliding-window MLA groups are also replicated and qualify."""
    assert _replicated_layout(
        _make_swa_mla_kv_cache_config(),
        tensor_parallel_size=world_size,
    )


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_replicated_layout_dsv4_flash(world_size: int):
    """DeepSeek-V4-Flash: all 5 groups are MLA/SWA-MLA with
    num_kv_heads=1, so replicated_layout must be True under TP/mp single-node."""
    assert _replicated_layout(
        _make_dsv4_flash_kv_cache_config(),
        tensor_parallel_size=world_size,
    )


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_replicated_layout_dsv3_2(world_size: int):
    """DeepSeek-V3.2 / GLM-5.3: single group of MLAAttentionSpec
    layers (122 and 99 respectively), num_kv_heads=1 → replicated_layout must
    be True under TP/mp single-node."""
    assert _replicated_layout(
        _make_dsv3_2_kv_cache_config(),
        tensor_parallel_size=world_size,
    )


def test_replicated_layout_enabled_for_uniform_wrapper_mla():
    """A group of MLA layers of different sizes qualifies: each layer is
    replicated and the page accounting sums correctly."""
    mla_layers = ["layer0", "layer1"]
    group = make_kv_cache_group_from_specs(
        {"layer0": _mla_spec(), "layer1": _mla_spec(head_size=256)}
    )
    total_page = group.page_size_bytes
    num_blocks = 4
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=total_page * num_blocks,
                layers=mla_layers,
                layer_stride=total_page * num_blocks,
                block_stride=total_page,
            )
        ],
        kv_cache_groups=[group],
    )
    assert _replicated_layout(kv_cache_config)


@pytest.mark.parametrize(
    ("kv_cache_config", "case"),
    [
        (
            KVCacheConfig(
                num_blocks=4,
                kv_cache_tensors=[
                    KVCacheTensor(
                        size=_MLA_PAGE * 4,
                        layers=["layer"],
                        layer_stride=_MLA_PAGE * 4,
                        block_stride=_MLA_PAGE,
                    )
                ],
                kv_cache_groups=[
                    make_kv_cache_group(
                        ["layer"],
                        HiddenStateCacheSpec(
                            block_size=16,
                            num_kv_heads=1,
                            head_size=512,
                            dtype=torch.float32,
                        ),
                    )
                ],
            ),
            "hidden-state",
        ),
        (
            # Overlaid groups with different page sizes: a block is a window of
            # the largest group's packing.
            KVCacheConfig(
                num_blocks=4,
                kv_cache_tensors=[
                    KVCacheTensor(
                        size=_FULL_PAGE * 4,
                        layers=["mla"],
                        layer_stride=_MLA_PAGE,
                        block_stride=_FULL_PAGE,
                    ),
                    KVCacheTensor(
                        size=_FULL_PAGE * 4,
                        layers=["full"],
                        layer_stride=_FULL_PAGE,
                        block_stride=_FULL_PAGE,
                    ),
                ],
                kv_cache_groups=[
                    make_kv_cache_group(["mla"], _mla_spec()),
                    make_kv_cache_group(["full"], _full_attention_spec()),
                ],
            ),
            "mla-full-hybrid",
        ),
        (
            KVCacheConfig(
                num_blocks=4,
                kv_cache_tensors=[
                    KVCacheTensor(
                        size=_MLA_PAGE * 4,
                        layers=["mla"],
                        layer_stride=_MLA_PAGE,
                        block_stride=_MLA_PAGE,
                    ),
                    KVCacheTensor(
                        size=_MLA_PAGE * 4,
                        layers=["mamba"],
                        layer_stride=_MAMBA_PAGE,
                        block_stride=_MLA_PAGE,
                    ),
                ],
                kv_cache_groups=[
                    make_kv_cache_group(["mla"], _mla_spec()),
                    make_kv_cache_group(["mamba"], _MAMBA_SPEC),
                ],
            ),
            "mla-mamba-hybrid",
        ),
    ],
    ids=[
        "hidden-state",
        "mla-full-hybrid",
        "mla-mamba-hybrid",
    ],
)
def test_replicated_layout_summary_for_mixed_or_unsupported_specs(
    kv_cache_config: KVCacheConfig,
    case: str,
):
    assert not _replicated_layout(kv_cache_config), case


@pytest.mark.parametrize(
    ("kv_cache_config", "case"),
    [
        (
            KVCacheConfig(
                num_blocks=4,
                kv_cache_tensors=[
                    KVCacheTensor(
                        size=_MLA_PAGE * 4,
                        layers=["layer"],
                        layer_stride=_MLA_PAGE * 4,
                        block_stride=_MLA_PAGE,
                    )
                ],
                kv_cache_groups=[
                    _swa_group(["layer"], _mla_spec()),
                ],
            ),
            "sliding-window-mla",
        ),
        (
            # One group, two page sizes: layer1's run starts past layer0's region.
            KVCacheConfig(
                num_blocks=4,
                kv_cache_tensors=[
                    KVCacheTensor(
                        size=(_MLA_PAGE + _HALF_MLA_PAGE) * 4,
                        layers=["layer0"],
                        layer_stride=_MLA_PAGE * 4,
                        block_stride=_MLA_PAGE,
                    ),
                    KVCacheTensor(
                        size=(_MLA_PAGE + _HALF_MLA_PAGE) * 4,
                        layers=["layer1"],
                        layer_stride=_HALF_MLA_PAGE * 4,
                        block_stride=_HALF_MLA_PAGE,
                        offset=_MLA_PAGE * 4,
                    ),
                ],
                kv_cache_groups=[
                    make_kv_cache_group_from_specs(
                        {"layer0": _mla_spec(), "layer1": _mla_spec(head_size=256)}
                    )
                ],
            ),
            "uniform-wrapper",
        ),
        (
            KVCacheConfig(
                num_blocks=4,
                kv_cache_tensors=[
                    KVCacheTensor(
                        size=_MLA_PAGE * 4,
                        layers=[layer],
                        layer_stride=_MLA_PAGE * 4,
                        block_stride=_MLA_PAGE,
                    )
                    for layer in ("layer0", "layer1")
                ],
                kv_cache_groups=[
                    make_kv_cache_group(["layer0"], _mla_spec()),
                    make_kv_cache_group(["layer1"], _mla_spec()),
                ],
            ),
            "multi-group-mla",
        ),
    ],
    ids=[
        "sliding-window-mla",
        "uniform-wrapper",
        "multi-group-mla",
    ],
)
def test_replicated_layout_supported_cache_shapes(
    kv_cache_config: KVCacheConfig,
    case: str,
):
    assert _replicated_layout(kv_cache_config), case


@pytest.mark.parametrize(
    ("main_spec", "add_spec", "expected"),
    [
        (
            _mla_spec(head_size=512),
            _mla_spec(head_size=128, dtype=torch.uint8),  # indexer.k_cache spec
            True,
        ),
        (
            _mla_spec(head_size=512),
            _full_attention_spec(),
            False,
        ),
    ],
    ids=["uniform-mla-indexer", "uniform-mla-fa"],
)
def test_replicated_layout_for_dsa_style_groups(
    main_spec: KVCacheSpec, add_spec: KVCacheSpec, expected: bool
):
    """KV cache groups whose layers have different layouts."""
    num_blocks = 4
    main_layers = [f"main_{i}" for i in range(61)]
    add_layers = [f"add_{i}" for i in range(61)]

    main_bytes = main_spec.page_size_bytes * len(main_layers)
    add_bytes = add_spec.page_size_bytes * len(add_layers)
    size = (main_bytes + add_bytes) * num_blocks

    kv_cache_specs = {
        **{layer: main_spec for layer in main_layers},
        **{layer: add_spec for layer in add_layers},
    }

    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=size,
                layers=main_layers,
                layer_stride=main_spec.page_size_bytes * num_blocks,
                block_stride=main_spec.page_size_bytes,
            ),
            KVCacheTensor(
                size=size,
                layers=add_layers,
                layer_stride=add_spec.page_size_bytes * num_blocks,
                block_stride=add_spec.page_size_bytes,
                offset=main_bytes * num_blocks,
            ),
        ],
        kv_cache_groups=[make_kv_cache_group_from_specs(kv_cache_specs)],
    )

    assert _replicated_layout(kv_cache_config) == expected


def test_model_dtype_identity_uses_normalized_spec_dtype():
    """#56894: sparse MLA workers rewrite cache_dtype (fp8 -> fp8_ds_mla) in the
    worker process; the namespace identity must come from the spec, which
    carries the normalized value under both uni and mp executors."""
    kv_cache_config = _make_mla_kv_cache_config(cache_dtype_str="fp8_ds_mla")
    config = _make_vllm_config()
    config.cache_config.cache_dtype = "fp8"
    assert build_offloading_config(config, kv_cache_config).model.dtype == "fp8_ds_mla"


@pytest.mark.parametrize(
    ("model_dtype", "expected"),
    [(torch.float16, "float16"), (torch.bfloat16, "bfloat16")],
)
def test_model_dtype_identity_resolves_auto_spec_dtype(model_dtype, expected):
    """A spec carrying the literal "auto" must not become the identity: FP16
    and BF16 deployments would otherwise share one namespace."""
    kv_cache_config = _make_mla_kv_cache_config(cache_dtype_str="auto")
    config = _make_vllm_config()
    config.cache_config.cache_dtype = "auto"
    config.model_config.dtype = model_dtype
    assert build_offloading_config(config, kv_cache_config).model.dtype == expected


def test_model_dtype_identity_keeps_knob_without_spec_dtype_str():
    """Plain specs carry no dtype string: the cache_dtype knob stands."""
    config = _make_vllm_config()
    config.cache_config.cache_dtype = "fp8"
    assert (
        build_offloading_config(config, _make_mla_kv_cache_config()).model.dtype
        == "fp8"
    )


@pytest.mark.parametrize(
    ("kwargs", "case"),
    [
        ({"tensor_parallel_size": 1}, "tp1"),
        ({"pipeline_parallel_size": 2, "world_size": 4}, "pp2"),
        ({"prefill_context_parallel_size": 2, "world_size": 4}, "pcp2"),
        ({"decode_context_parallel_size": 2}, "dcp2"),
        ({"world_size": 8}, "world-ne-tp"),
        ({"distributed_executor_backend": "ray"}, "ray"),
        ({"distributed_executor_backend": "uni"}, "uni"),
        ({"distributed_executor_backend": type("DummyExecutor", (), {})}, "class"),
        ({"nnodes": 4}, "one-rank-per-node"),
    ],
    ids=[
        "tp1",
        "pp2",
        "pcp2",
        "dcp2",
        "world-ne-tp",
        "ray",
        "uni",
        "class",
        "one-rank-per-node",
    ],
)
def test_replicated_layout_parallel_gate(kwargs: dict[str, Any], case: str):
    assert not _replicated_layout(_make_mla_kv_cache_config(), **kwargs), case


def test_multi_node_mla_replication_is_independent_of_backend():
    assert _replicated_layout(
        _make_mla_kv_cache_config(), nnodes=2, extra_config={"spec_name": "CustomSpec"}
    )


def test_replicated_layout_does_not_require_mla():
    assert _replicated_layout(_make_mla_kv_cache_config(), use_mla=False)


_SWA_SPEC = SlidingWindowManager.layer_config(
    _full_attention_spec(), sliding_window=128
)
_SWA_MLA_SPEC = SlidingWindowManager.layer_config(
    _mla_spec(head_size=576), sliding_window=128
)


def _groups(*specs: KVCacheSpec | KVCacheLayerConfig) -> list[KVCacheGroup]:
    return [make_kv_cache_group([f"l{i}"], spec) for i, spec in enumerate(specs)]


def _uniform_group(*specs: KVCacheSpec) -> KVCacheGroup:
    """GLM-5.2/DSv3.2-style group: same-type layers whose specs differ."""
    names = [f"l{i}" for i in range(len(specs))]
    return make_kv_cache_group_from_specs(dict(zip(names, specs)))


@pytest.mark.parametrize(
    "kv_cache_groups",
    [
        _groups(_mla_spec(head_size=576)),
        _groups(_SWA_SPEC),
        _groups(_full_attention_spec(), _full_attention_spec()),
    ],
)
def test_parallelism_agnostic_excluded(kv_cache_groups: list[KVCacheGroup]):
    # The direct layout is never parallelism-agnostic.
    assert not _parallelism_agnostic(kv_cache_groups)


@pytest.mark.parametrize(
    ("kv_cache_groups", "certified"),
    [
        pytest.param(_groups(_mla_spec(head_size=576)), True, id="mla-latent"),
        pytest.param(
            _groups(_full_attention_spec(), _SWA_SPEC), True, id="attention-hybrid"
        ),
        pytest.param(_groups(_SWA_MLA_SPEC), False, id="swa-mla"),
        pytest.param(
            list(_make_mamba_hybrid_kv_cache_config().kv_cache_groups),
            False,
            id="mamba-hybrid",
        ),
        pytest.param(
            [_uniform_group(_mla_spec(head_size=576), _mla_spec(head_size=128))],
            True,
            id="uniform-mla-wrapper",
        ),
        pytest.param(
            [_uniform_group(_mla_spec(head_size=576), _mla_spec(tokens_per_state=2))],
            False,
            id="uniform-uncertifiable-inner",
        ),
        pytest.param(
            _groups(
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=4,
                    head_size=128,
                    dtype=torch.float32,
                    num_head_slots=2,
                    state_content_bytes=4 * 128 * 4,
                )
            ),
            False,
            id="split-kv-head-slots",
        ),
        pytest.param(
            _groups(
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=4,
                    head_size=128,
                    dtype=torch.float32,
                    num_head_slots=2,
                )
            ),
            False,
            id="custom-num-head-slots",
        ),
        pytest.param(
            _groups(
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=4,
                    head_size=128,
                    dtype=torch.float32,
                    state_content_bytes=2 * 128 * 4,
                )
            ),
            False,
            id="custom-state-content-bytes",
        ),
        pytest.param(
            _groups(
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=4,
                    head_size=192,
                    head_size_v=128,
                    dtype=torch.float32,
                )
            ),
            False,
            id="asymmetric-kv-head-size",
        ),
    ],
)
def test_canonical_layout_gate(kv_cache_groups, certified):
    """The canonical layout certifies portability group by group; none of
    these shapes are portable in the direct layout."""
    assert not _parallelism_agnostic(kv_cache_groups)
    assert _parallelism_agnostic(kv_cache_groups, canonical=True) is certified


@pytest.mark.parametrize(
    ("spec"),
    [_SWA_MLA_SPEC, _mla_spec(tokens_per_state=2)],
    ids=["swa", "compressed-mla"],
)
def test_uncertifiable_canonical_layout_resets_replication(
    spec: KVCacheSpec | KVCacheLayerConfig,
):
    def _get_offloading_config(canonical: bool):
        config = _make_vllm_config(
            tensor_parallel_size=2,
            extra_config={"canonical_layout": True} if canonical else None,
            use_mla=True,
        )

        group = make_kv_cache_group(["layer"], spec)
        PAGE = group.page_size_bytes
        kv_config = KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=PAGE * 4,
                    layers=["layer"],
                    layer_stride=PAGE * 4,
                    block_stride=PAGE,
                )
            ],
            kv_cache_groups=[
                group,
            ],
        )

        kv_config.kv_tp_replicas = kv_cache_groups_tp_replicas(
            kv_config.kv_cache_groups,
            config.parallel_config.tensor_parallel_size,
            config.parallel_config.decode_context_parallel_size,
        )

        return build_offloading_config(config, as_single_stage(kv_config))

    offload_config = _get_offloading_config(canonical=False)
    assert offload_config.replicated_layout
    assert not offload_config.parallel.is_parallelism_agnostic

    canon_offload_config = _get_offloading_config(canonical=True)
    assert not canon_offload_config.replicated_layout
    assert not canon_offload_config.parallel.is_parallelism_agnostic


def test_canonical_layout_certifies_v2_model_runner():
    """Canonical bytes are certified per layer against live tensor strides at
    registration, so the static gate must not depend on the model-runner
    version — the v2 runner is the case the canonical layout exists for."""
    groups = _groups(_full_attention_spec())
    assert _parallelism_agnostic(groups, canonical=True)


@pytest.mark.parametrize(
    "tp_size,dcp_size,backend",
    [
        (1, 1, "mp"),
        (2, 1, "mp"),
        (4, 1, "mp"),
        (4, 1, "ray"),
        (2, 2, "mp"),
        (4, 2, "mp"),
    ],
)
def test_canonical_mla_rows_are_tp_and_dcp_independent(tp_size, dcp_size, backend):
    block_size = 64 // dcp_size
    specs = {
        f"l{i}": replace(
            _mla_spec(block_size=block_size, head_size=656, dtype=torch.uint8),
            cache_role=SparseCacheRole.SPARSE,
        )
        for i in range(4)
    }
    uniform = make_kv_cache_group_from_specs(specs)
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[
            KVCacheTensor(
                size=4 * uniform.page_size_bytes,
                layers=list(specs),
                layer_stride=0,
                block_stride=uniform.page_size_bytes,
            )
        ],
        kv_cache_groups=[uniform],
    )
    expected_row = round_up(167936, TieringOffloadingSpec.BLOCK_SIZE_ALIGNMENT)
    config = _make_vllm_config(
        tensor_parallel_size=tp_size,
        decode_context_parallel_size=dcp_size,
        extra_config={"canonical_layout": True, "cpu_bytes_to_use": expected_row * 8},
    )
    config.cache_config.block_size = block_size
    config.cache_config.kv_cache_layout = "LBHNC"
    config.parallel_config.distributed_executor_backend = backend
    offloading_config = build_offloading_config(
        config, as_single_stage(kv_cache_config)
    )
    assert offloading_config.parallel.is_parallelism_agnostic
    assert not offloading_config.replicated_layout
    assert offloading_config.canonical_kv_replicas == tp_size // dcp_size
    spec = TieringOffloadingSpec(offloading_config)
    assert spec.kv_bytes_per_chunk == expected_row
    assert spec.num_chunks == 8
    mapper = FileMapper.from_offloading_spec("/cache", spec, parallel_agnostic=True)
    run_cfg = mapper.get_run_config()
    assert run_cfg["tp_size"] == 1
    assert run_cfg["dcp_size"] == 1
    assert "replicated_layout" not in run_cfg
    assert run_cfg["kv_cache_groups"] == [
        {"tokens_per_block": 64, "layer_names": list(specs)}
    ]


def test_canonical_dsa_indexer_portable_across_tp_at_dcp1_and_isolated_at_dcp2():
    """DSA indexer (`[K_0..K_{bs-1}][S_0..S_{bs-1}]`) shares one canonical
    namespace across TP sizes at DCP=1, and fails closed into an isolated
    namespace at DCP>1."""

    def build_dsa_spec(tp_size: int, dcp_size: int, backend: str = "mp"):
        block_size = 128 // dcp_size
        specs = {
            f"mla_{i}": replace(
                _mla_spec(block_size=block_size, head_size=656, dtype=torch.uint8),
                cache_role=SparseCacheRole.SPARSE,
            )
            for i in range(4)
        } | {
            f"idx_{i}": replace(
                _mla_spec(block_size=block_size, head_size=132, dtype=torch.uint8),
                cache_role=SparseCacheRole.INDEXER,
            )
            for i in range(3)
        }
        uniform = make_kv_cache_group_from_specs(specs)
        kv_cache_config = KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=4 * uniform.page_size_bytes,
                    layers=list(specs),
                    layer_stride=0,
                    block_stride=uniform.page_size_bytes,
                )
            ],
            kv_cache_groups=[uniform],
        )
        expected_row = round_up(386560, TieringOffloadingSpec.BLOCK_SIZE_ALIGNMENT)
        config = _make_vllm_config(
            tensor_parallel_size=tp_size,
            decode_context_parallel_size=dcp_size,
            extra_config={
                "canonical_layout": True,
                "cpu_bytes_to_use": expected_row * 8,
            },
        )
        config.cache_config.block_size = block_size
        config.cache_config.kv_cache_layout = "LBHNC"
        config.parallel_config.distributed_executor_backend = backend
        off_cfg = build_offloading_config(config, as_single_stage(kv_cache_config))
        spec = TieringOffloadingSpec(off_cfg)
        mapper = FileMapper.from_offloading_spec("/cache", spec, parallel_agnostic=True)
        return off_cfg, spec, mapper

    tp1_cfg, tp1_spec, tp1_mapper = build_dsa_spec(1, 1, "mp")
    tp4_mp_cfg, tp4_mp_spec, tp4_mp_mapper = build_dsa_spec(4, 1, "mp")
    tp4_ray_cfg, tp4_ray_spec, tp4_ray_mapper = build_dsa_spec(4, 1, "ray")
    assert tp1_cfg.parallel.is_parallelism_agnostic
    assert tp4_mp_cfg.parallel.is_parallelism_agnostic
    assert tp4_ray_cfg.parallel.is_parallelism_agnostic
    assert (
        tp1_spec.kv_bytes_per_chunk
        == tp4_mp_spec.kv_bytes_per_chunk
        == tp4_ray_spec.kv_bytes_per_chunk
        == round_up(386560, TieringOffloadingSpec.BLOCK_SIZE_ALIGNMENT)
    )
    assert tp1_mapper.base_path == tp4_mp_mapper.base_path == tp4_ray_mapper.base_path

    dcp2_cfg, _, dcp2_mapper = build_dsa_spec(2, 2, "mp")
    assert not dcp2_cfg.parallel.is_parallelism_agnostic
    assert dcp2_cfg.canonical_kv_replicas == 1
    assert dcp2_mapper.base_path != tp1_mapper.base_path
    assert dcp2_mapper.fields["tp_size"] == 2
    assert dcp2_mapper.fields["dcp_size"] == 2
    assert dcp2_mapper.fields["parallel_agnostic"] is False


@pytest.mark.parametrize(
    "total_kv_heads,tp_size,dcp_size,canonical",
    [
        (4, 2, 1, True),
        (1, 4, 1, True),
        (2, 4, 1, True),
        (1, 2, 2, True),
        (1, 4, 2, True),
        (2, 4, 2, True),
        (1, 4, 1, False),
    ],
    ids=[
        "sharded",
        "fully-replicated",
        "partially-replicated",
        "dcp-no-residual-1h",
        "dcp-residual-1h",
        "dcp-sharded-2h",
        "noncanonical",
    ],
)
def test_canonical_gqa_file_size_matches_across_tp_and_dcp(
    total_kv_heads, tp_size, dcp_size, canonical
):
    """A shared file namespace must not grow across TP or DCP configurations."""
    block_size = 16 // dcp_size
    config = _make_vllm_config(
        tensor_parallel_size=tp_size,
        decode_context_parallel_size=dcp_size,
        extra_config={"canonical_layout": canonical, "cpu_bytes_to_use": 1 << 20},
    )
    config.cache_config.block_size = block_size
    get_kv_heads = config.model_config.get_total_num_kv_heads
    assert isinstance(get_kv_heads, MagicMock)
    get_kv_heads.return_value = total_kv_heads
    config.cache_config.kv_cache_layout = "LBNHC"
    config.parallel_config.distributed_executor_backend = "mp"
    cache_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=max(1, total_kv_heads // tp_size),
        head_size=128,
        dtype=torch.float16,
    )
    kv_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["layer"], cache_spec)],
    )
    off_config = build_offloading_config(config, as_single_stage(kv_config))
    off = TieringOffloadingSpec(off_config)
    replicas = max(1, tp_size // total_kv_heads) // dcp_size if canonical else 1
    assert off_config.canonical_kv_replicas == replicas
    assert off_config.parallel.is_parallelism_agnostic is canonical
    expected_bytes = 8192 * (
        total_kv_heads
        if canonical or off_config.replicated_layout
        else max(total_kv_heads, tp_size) // dcp_size
    )
    expected_bytes = round_up(expected_bytes, off.BLOCK_SIZE_ALIGNMENT)
    assert off.kv_bytes_per_chunk == expected_bytes
    assert off.num_chunks == (1 << 20) // expected_bytes
    assert off.cpu_page_size_per_worker == cache_spec.page_size_bytes
    if canonical and total_kv_heads == 1:
        ref_config = _make_vllm_config(
            tensor_parallel_size=1,
            extra_config={"canonical_layout": True, "cpu_bytes_to_use": 1 << 20},
        )
        ref_get_kv_heads = ref_config.model_config.get_total_num_kv_heads
        assert isinstance(ref_get_kv_heads, MagicMock)
        ref_get_kv_heads.return_value = 1
        ref_config.cache_config.kv_cache_layout = "LBNHC"
        ref_spec = TieringOffloadingSpec(
            build_offloading_config(
                ref_config,
                as_single_stage(
                    KVCacheConfig(
                        num_blocks=16,
                        kv_cache_tensors=[],
                        kv_cache_groups=[
                            make_kv_cache_group(
                                ["layer"],
                                AttentionSpec(
                                    block_size=16,
                                    num_kv_heads=1,
                                    head_size=128,
                                    dtype=torch.float16,
                                ),
                            )
                        ],
                    )
                ),
            )
        )
        assert (
            FileMapper.from_offloading_spec(
                "/cache", off, parallel_agnostic=True
            ).base_path
            == FileMapper.from_offloading_spec(
                "/cache", ref_spec, parallel_agnostic=True
            ).base_path
        )


def test_canonical_dcp_certification_gates():
    """Static certification fails closed on unsharded DCP layers, bad interleave,
    PCP, mixed layer replica counts, unsupported page layouts, or
    per-worker padded pages under DCP > 1."""

    def _certifies(
        specs: list[KVCacheSpec | KVCacheLayerConfig],
        *,
        tp: int = 2,
        dcp: int = 1,
        pcp: int = 1,
        interleave: int = 1,
        total_kv_heads: int = 1,
        kv_cache_layout: str | None = None,
    ) -> bool:
        cfg = _make_vllm_config(
            tensor_parallel_size=tp,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=pcp,
            extra_config={"canonical_layout": True},
        )
        get_kv_heads = cfg.model_config.get_total_num_kv_heads
        assert isinstance(get_kv_heads, MagicMock)
        get_kv_heads.return_value = total_kv_heads
        first = specs[0].spec if isinstance(specs[0], KVCacheLayerConfig) else specs[0]
        cfg.cache_config.block_size = first.block_size
        if kv_cache_layout is not None:
            cfg.cache_config.kv_cache_layout = kv_cache_layout
        cfg.parallel_config.cp_kv_cache_interleave_size = interleave
        groups = [make_kv_cache_group([f"l{i}"], s) for i, s in enumerate(specs)]
        kv_cfg = KVCacheConfig(
            num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups
        )
        return build_offloading_config(
            cfg, as_single_stage(kv_cfg)
        ).parallel.is_parallelism_agnostic

    attn_1h = AttentionSpec(
        block_size=8, num_kv_heads=1, head_size=128, dtype=torch.float16
    )
    assert _certifies([attn_1h], tp=2, dcp=2, interleave=2)
    assert not _certifies([replace(attn_1h, dcp_sharded=False)], tp=2, dcp=2)
    assert _certifies([replace(attn_1h, dcp_sharded=False)], tp=2, dcp=1)
    assert not _certifies([attn_1h], tp=2, dcp=2, interleave=3)
    assert not _certifies([attn_1h], tp=2, dcp=1, pcp=2)
    # Mixed MLA (num_writers=2) + head-sharded GQA (num_writers=1) at TP=2, DCP=1
    attn_2h = AttentionSpec(
        block_size=8, num_kv_heads=2, head_size=128, dtype=torch.float16
    )
    assert not _certifies(
        [_mla_spec(block_size=8), attn_2h], tp=2, dcp=1, total_kv_heads=4
    )
    # Padded MLA page stays portable across TP at DCP=1, rejected under DCP > 1
    padded_mla = MLAAttentionSpec(
        block_size=8,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=576,
        dtype=torch.uint8,
        alignment=1024,
    )
    assert padded_mla.page_size_bytes != padded_mla.real_page_size_bytes
    assert _certifies([padded_mla], tp=2, dcp=1)
    assert not _certifies([padded_mla], tp=2, dcp=2)
    # Unpadded aligned MLA (e.g. DSv4 indexer when bs*head_dim % 512 == 0)
    aligned_unpadded_mla = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=132,
        dtype=torch.uint8,
        alignment=512,
    )
    assert (
        aligned_unpadded_mla.page_size_bytes
        == aligned_unpadded_mla.real_page_size_bytes
    )
    assert _certifies([aligned_unpadded_mla], tp=2, dcp=1)
    assert not _certifies([aligned_unpadded_mla], tp=2, dcp=2)
    # Packed MLA row blob (e.g. fp8_ds_mla state_content_bytes) remains valid
    ds_mla = MLAAttentionSpec(
        block_size=8,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=576,
        dtype=torch.uint8,
        state_content_bytes=656,
    )
    assert _certifies([ds_mla], tp=2, dcp=2)
    # Sliding-window MLA is rejected across both DCP=1 and DCP > 1
    swa_mla = SlidingWindowManager.layer_config(
        _mla_spec(block_size=8, head_size=576), sliding_window=128
    )
    assert not _certifies([swa_mla], tp=2, dcp=2)
    # GQA requires a single contiguous span for each layer of a block.
    for dcp in (1, 2):
        assert not _certifies([replace(attn_1h, num_head_slots=2)], tp=2, dcp=dcp)
        assert not _certifies(
            [replace(attn_1h, state_content_bytes=512)], tp=2, dcp=dcp
        )
        assert not _certifies([replace(attn_1h, head_size_v=64)], tp=2, dcp=dcp)
        assert not _certifies(
            [replace(attn_1h, block_stride_alignment=MultipleOf(4))], tp=2, dcp=dcp
        )
        assert _certifies(
            [replace(attn_1h, block_stride_alignment=MultipleOf(16))], tp=2, dcp=dcp
        )
        for layout in ("BLHNC", "BLNHC"):
            assert _certifies([attn_1h], tp=2, dcp=dcp, kv_cache_layout=layout)
        for layout in ("BHLNC", "LHBNC"):
            assert not _certifies([attn_1h], tp=2, dcp=dcp, kv_cache_layout=layout)
            assert _certifies([_mla_spec()], tp=2, dcp=dcp, kv_cache_layout=layout)
        split_mla = replace(_mla_spec(), block_stride_alignment=MultipleOf(4))
        assert _certifies([split_mla], tp=2, dcp=dcp)
        assert not _certifies(
            [replace(padded_mla, block_stride_alignment=MultipleOf(4))], tp=2, dcp=dcp
        )


def test_parallelism_agnostic_disabled_on_v2_model_runner():
    config = _make_vllm_config()
    kv_cache_config = KVCacheConfig(
        num_blocks=0,
        kv_cache_tensors=[],
        kv_cache_groups=[make_kv_cache_group(["l0"], _full_attention_spec())],
    )

    offloading_config = build_offloading_config(config, kv_cache_config)

    assert not offloading_config.parallel.is_parallelism_agnostic


def test_accepts_blocks_per_chunk_for_heterogeneous_groups():
    config = _make_vllm_config(extra_config={"blocks_per_chunk": 2})

    offloading_config = build_offloading_config(config, _make_hybrid_kv_cache_config())

    assert tuple(group.tokens_per_block for group in offloading_config.groups) == (
        12,
        16,
    )
    assert offloading_config.cache.blocks_per_chunk == 2


def test_block_size_and_blocks_per_chunk_are_mutually_exclusive():
    config = _make_vllm_config(extra_config={"block_size": 64, "blocks_per_chunk": 2})

    with pytest.raises(ValueError, match="Specify only one"):
        build_offloading_config(config, _make_kv_cache_config())


def test_blocks_per_chunk_must_be_positive():
    config = _make_vllm_config(extra_config={"blocks_per_chunk": 0})

    with pytest.raises(ValueError, match="greater than 0"):
        build_offloading_config(config, _make_kv_cache_config())


@pytest.mark.parametrize("block_size", [0, -16])
def test_block_size_must_be_positive(block_size):
    config = _make_vllm_config(extra_config={"block_size": block_size})

    with pytest.raises(ValueError, match=f"'block_size'={block_size} in"):
        build_offloading_config(config, _make_kv_cache_config())


@pytest.mark.parametrize(
    "option",
    [
        "async_init",
        "canonical_layout",
        "offload_prompt_only",
        "self_describing_kv_events",
    ],
)
def test_boolean_option_rejects_a_string(option):
    with pytest.raises(ValueError, match=f"{option} must be a boolean, got 'false'"):
        _create_connector_spec(cpu_bytes_to_use=1 << 20, **{option: "false"})


def test_fs_spec_boolean_option_rejects_a_string(tmp_path):
    with pytest.raises(ValueError, match="enable_kv_events must be a boolean"):
        _create_connector_spec(
            spec_name="FSOffloadingSpec",
            root_dir=str(tmp_path),
            enable_kv_events="false",
        )


@pytest.mark.parametrize("fs_index_size", [0, -1])
def test_fs_index_size_must_be_positive(tmp_path, fs_index_size):
    with pytest.raises(
        ValueError, match=f"fs_index_size must be > 0, got {fs_index_size}"
    ):
        _create_connector_spec(
            spec_name="FSOffloadingSpec",
            root_dir=str(tmp_path),
            fs_index_size=fs_index_size,
        )


@pytest.mark.parametrize("fs_index_size", [True, 0.5, 2.5, float("inf"), "4", None])
def test_fs_index_size_must_be_an_integer(tmp_path, fs_index_size):
    with pytest.raises(
        ValueError, match=f"fs_index_size must be an integer, got {fs_index_size!r}"
    ):
        _create_connector_spec(
            spec_name="FSOffloadingSpec",
            root_dir=str(tmp_path),
            fs_index_size=fs_index_size,
        )


@pytest.mark.parametrize(
    "tier_poll_interval_s",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        "1.0",
        True,
        False,
        threading.TIMEOUT_MAX * 2,
        10**400,
        None,
        [],
    ],
)
def test_tier_poll_interval_rejects_unwaitable_values(tier_poll_interval_s):
    with pytest.raises(
        ValueError, match="tier_poll_interval_s must be a finite number"
    ) as exc_info:
        _create_connector_spec(
            spec_name="TieringOffloadingSpec",
            cpu_bytes_to_use=1 << 20,
            tier_poll_interval_s=tier_poll_interval_s,
        )
    assert str(exc_info.value).endswith(f"got {tier_poll_interval_s!r}")


@pytest.mark.parametrize(
    ("tier_poll_interval_s", "expected"),
    [(-1, -1.0), (threading.TIMEOUT_MAX, threading.TIMEOUT_MAX)],
)
def test_tier_poll_interval_accepts_waitable_values(tier_poll_interval_s, expected):
    spec = _create_connector_spec(
        spec_name="TieringOffloadingSpec",
        cpu_bytes_to_use=1 << 20,
        tier_poll_interval_s=tier_poll_interval_s,
    )
    assert isinstance(spec, TieringOffloadingSpec)
    assert spec.tier_poll_interval_s == expected


@pytest.mark.parametrize(
    "value",
    [
        "65536",
        "10GB",
        float("nan"),
        float("inf"),
        [1],
        True,
        False,
        "",
        [],
        {},
        0.5,
    ],
)
def test_cpu_bytes_to_use_must_be_a_whole_number(value):
    with pytest.raises(
        ValueError,
        match=r"must be a whole number of bytes \(fractions >= 1 byte are floored\)",
    ) as exc_info:
        _create_connector_spec(cpu_bytes_to_use=value)
    assert str(exc_info.value).endswith(f"got {value!r}")


@pytest.mark.parametrize("value", [-1, -0.5, -1.5, float("-inf")])
def test_cpu_bytes_to_use_must_not_be_negative(value):
    with pytest.raises(ValueError, match=f"cpu_bytes_to_use must be >= 0, got {value}"):
        _create_connector_spec(cpu_bytes_to_use=value)


@pytest.mark.parametrize("too_small", [CPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT - 1, 5.9])
def test_cpu_bytes_to_use_must_fit_one_chunk(too_small):
    chunk_bytes = CPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT
    with pytest.raises(
        ValueError,
        match=rf"at least one chunk \({chunk_bytes} bytes\), got {too_small!r}",
    ):
        _create_connector_spec(cpu_bytes_to_use=too_small)


# --kv-offloading-size is in GiB, so it can yield a fractional byte count.
@pytest.mark.parametrize(
    "cpu_bytes_to_use",
    [
        CPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT,
        CPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT + 0.5,
    ],
)
def test_cpu_bytes_to_use_floors_fractional_bytes(cpu_bytes_to_use):
    spec = _create_connector_spec(cpu_bytes_to_use=cpu_bytes_to_use)
    assert isinstance(spec, CPUOffloadingSpec)
    assert spec.num_chunks == 1


def test_store_threshold_needs_a_tracker():
    with pytest.raises(ValueError, match="max_tracker_size must be >= 1"):
        _create_connector_spec(
            cpu_bytes_to_use=1 << 20, store_threshold=2, max_tracker_size=0
        )


def test_default_tracker_size_follows_the_cpu_tier():
    small = _create_connector_spec(cpu_bytes_to_use=1 << 20)
    assert isinstance(small, CPUOffloadingSpec)
    assert small.max_tracker_size == 64_000 > 4 * small.num_chunks > 0
    large = _create_connector_spec(cpu_bytes_to_use=1 << 30)
    assert isinstance(large, CPUOffloadingSpec)
    assert large.max_tracker_size == 4 * large.num_chunks > 64_000


def test_tiering_rejects_store_threshold_first():
    with pytest.raises(ValueError, match="store_threshold is not supported"):
        _create_connector_spec(
            spec_name="TieringOffloadingSpec",
            cpu_bytes_to_use=1 << 20,
            store_threshold=2,
            max_tracker_size=0,
        )


@pytest.mark.parametrize(
    "spec_name,extra_config",
    [
        ("CPUOffloadingSpec", {"cpu_bytes_to_use": 1 << 20}),
        ("TieringOffloadingSpec", {"cpu_bytes_to_use": 1 << 20}),
        ("FSOffloadingSpec", {"root_dir": "/nonexistent"}),
    ],
    ids=["cpu", "tiering-cpu-primary", "fs-disk-zero"],
)
def test_routed_experts_are_retained_for_the_native_cpu_tier(
    spec_name: str, extra_config: dict
):
    """Without `max_bytes`, routed experts are retained for twice the GPU KV
    cache plus every token a local CPU tier holds, so a prefix the tier
    loads back keeps its rows. Non-CPU specs (e.g. disk) keep the default."""
    config = _make_vllm_config(extra_config={"spec_name": spec_name, **extra_config})
    config.aux_output_config = AuxOutputConfig(enable_return_routed_experts=True)
    kv_cache_config = _make_kv_cache_config()

    num_objects, hash_block_size = retained_objects(config, kv_cache_config)

    tier_tokens = 0
    if spec_name == "CPUOffloadingSpec":
        spec = CPUOffloadingSpec(build_offloading_config(config, kv_cache_config))
        tier_tokens = spec.num_chunks * spec.blocks_per_chunk * 16
        assert tier_tokens > 0
    elif spec_name == "TieringOffloadingSpec":
        spec = TieringOffloadingSpec(build_offloading_config(config, kv_cache_config))
        tier_tokens = spec.num_chunks * spec.blocks_per_chunk * 16
        assert tier_tokens > 0
    assert num_objects * hash_block_size == 2 * 16 * 16 + tier_tokens


def _create_connector_spec(**extra_config: Any) -> OffloadingSpec:
    config = create_vllm_config(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra_config,
    )
    connector = OffloadingConnector(
        config, KVConnectorRole.WORKER, _make_kv_cache_config()
    )
    assert connector.connector_worker is not None
    return connector.connector_worker.spec


@pytest.mark.parametrize("spec_name", ["CPUOffloadingSpec", "TieringOffloadingSpec"])
def test_builtin_spec_reports_all_unknown_keys(spec_name):
    with pytest.raises(ValueError, match=f"{spec_name}: bad_key, unknown_option"):
        _create_connector_spec(
            spec_name=spec_name,
            cpu_bytes_to_use=1 << 20,
            unknown_option=True,
            bad_key=1,
        )


def test_default_cpu_rejects_tiering_keys():
    with pytest.raises(ValueError, match="CPUOffloadingSpec: secondary_tiers"):
        _create_connector_spec(cpu_bytes_to_use=1 << 20, secondary_tiers=[])


@pytest.mark.parametrize("spec_name", ["CPUOffloadingSpec", "TieringOffloadingSpec"])
def test_builtin_spec_accepts_shared_extra_config(spec_name):
    spec = _create_connector_spec(
        spec_name=spec_name,
        cpu_bytes_to_use=1 << 20,
        access_mode="read",
        blocks_per_chunk=2,
        canonical_layout=False,
        offload_prompt_only=False,
        self_describing_kv_events=True,
        store_trigger="on_compute",
        sync_load_budget_bytes=1024,
    )
    assert spec.blocks_per_chunk == 2
    assert spec.access_mode.can_read and not spec.access_mode.can_write
    assert not spec.offload_prompt_only
    assert spec.store_triggers == (StoreTrigger.ON_COMPUTE,)


def test_cpu_spec_accepts_on_preemption_store_trigger():
    spec = _create_connector_spec(
        cpu_bytes_to_use=1 << 20,
        store_trigger="on_preemption",
    )
    assert spec.store_triggers == (StoreTrigger.ON_PREEMPTION,)
    assert spec.offload_prompt_only is False
    for prompt_only in (True, False):
        with pytest.raises(ValueError, match="offload_prompt_only"):
            _create_connector_spec(
                cpu_bytes_to_use=1 << 20,
                store_trigger="on_preemption",
                offload_prompt_only=prompt_only,
            )


def test_tiering_preserves_nested_tier_options():
    tiers = [{"type": "example", "custom_param": 67}]
    spec = _create_connector_spec(
        spec_name="TieringOffloadingSpec",
        cpu_bytes_to_use=1 << 20,
        secondary_tiers=tiers,
    )
    assert isinstance(spec, TieringOffloadingSpec)
    assert spec.secondary_tier_configs == tiers


class ExternalCPUOffloadingSpec(CPUOffloadingSpec):
    extra_config_keys = CPUOffloadingSpec.extra_config_keys | {"custom_option"}


def test_custom_cpu_spec_accepts_its_own_extra_config():
    spec = _create_connector_spec(
        spec_name="ExternalCPUOffloadingSpec",
        spec_module_path=__name__,
        cpu_bytes_to_use=1 << 20,
        custom_option=True,
    )
    assert isinstance(spec, ExternalCPUOffloadingSpec)
    assert spec.extra_config["custom_option"] is True


class InheritedCPUOffloadingSpec(ExternalCPUOffloadingSpec):
    pass


def test_custom_spec_inherits_key_validation():
    with pytest.raises(ValueError, match="InheritedCPUOffloadingSpec: unknown_option"):
        _create_connector_spec(
            spec_name="InheritedCPUOffloadingSpec",
            spec_module_path=__name__,
            cpu_bytes_to_use=1 << 20,
            custom_option=True,
            unknown_option=True,
        )


def test_fs_spec_accepts_gds_options(tmp_path):
    spec = _create_connector_spec(
        spec_name="FSOffloadingSpec",
        root_dir=str(tmp_path),
        fs_index_size=128,
        gds_max_io_threads=4,
    )
    assert isinstance(spec, FSOffloadingSpec)
    assert spec.index_size == 128


def test_fs_spec_rejects_cpu_options(tmp_path):
    with pytest.raises(ValueError, match="FSOffloadingSpec: cpu_bytes_to_use"):
        _create_connector_spec(
            spec_name="FSOffloadingSpec",
            root_dir=str(tmp_path),
            cpu_bytes_to_use=1 << 20,
        )


class ExternalFSWorker(FSOffloadingWorker):
    extra_config_keys = frozenset({"custom_option"})


def test_fs_spec_uses_selected_backend_keys(tmp_path):
    config = {
        "spec_name": "FSOffloadingSpec",
        "root_dir": str(tmp_path),
        "fs_backend": "ExternalFSWorker",
        "fs_backend_module_path": __name__,
        "custom_option": True,
    }
    spec = _create_connector_spec(**config)
    assert spec.extra_config["custom_option"] is True
    with pytest.raises(ValueError, match="FSOffloadingSpec: gds_max_io_threads"):
        _create_connector_spec(**config, gds_max_io_threads=4)


@pytest.mark.parametrize(
    ("tensor_parallel_size", "backend", "expected"),
    [(4, "mp", True), (1, "mp", False), (4, "ray", False)],
)
def test_replicated_groups_are_stored_once_when_supported(
    tensor_parallel_size: int, backend: str, expected: bool
):
    def spec(max_tp_shards: int) -> AttentionSpec:
        return AttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float32,
            max_tp_shards=max_tp_shards,
        )

    config = _make_vllm_config(tensor_parallel_size=tensor_parallel_size)
    config.parallel_config.distributed_executor_backend = backend
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["replicated"], spec(1)),
            make_kv_cache_group(["sharded"], spec(4)),
        ],
    )

    offloading_config = build_offloading_config(
        config, as_single_stage(kv_cache_config)
    )

    assert not offloading_config.replicated_layout
    assert [group.replicated_layout for group in offloading_config.groups] == [
        expected,
        False,
    ]


@pytest.mark.parametrize("tiering", [False, True])
def test_replicated_groups_mla_and_mamba(tiering: bool):
    config = _make_vllm_config(
        tensor_parallel_size=4,
        use_mla=True,
        extra_config={"spec_name": "TieringOffloadingSpec"} if tiering else {},
    )
    config.parallel_config.distributed_executor_backend = "mp"
    config.cache_config.kv_cache_layout = "LBHNC"
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["attention"], _mla_spec()),
            _mamba_group(["state"]),
        ],
    )
    offload = build_offloading_config(config, as_single_stage(kv_cache_config))
    assert [group.replicated_layout for group in offload.groups] == [
        not tiering,
        False,
    ]
    assert not offload.replicated_layout
    mapper = FileMapper.from_offloading_spec(
        "/tmp/kv", MockOffloadingSpec(offload), parallel_agnostic=True
    )
    assert mapper.fields["tp_size"] == 4
    assert "replicated_layout" not in mapper.fields


def test_replicated_groups_all_mla_preserve_layout():
    config = _make_vllm_config(tensor_parallel_size=4, use_mla=True)
    config.parallel_config.distributed_executor_backend = "mp"
    config.cache_config.kv_cache_layout = "LBHNC"
    kv_cache_config = _make_mla_kv_cache_config()
    offload = build_offloading_config(config, as_single_stage(kv_cache_config))
    assert offload.replicated_layout
    assert offload.worker_kv_bytes_per_block == 2 * _MLA_PAGE
    mapper = FileMapper.from_offloading_spec(
        "/tmp/kv", MockOffloadingSpec(offload), parallel_agnostic=True
    )
    assert mapper.fields["tp_size"] == 1
    assert mapper.fields["replicated_layout"] is True


@pytest.mark.parametrize("total_heads", [1, 4])
@pytest.mark.parametrize("max_tp_shards", [None, 1, 4])
def test_replicated_groups_single_head_attention(total_heads, max_tp_shards):
    config = _make_vllm_config(tensor_parallel_size=4)
    config.parallel_config.distributed_executor_backend = "mp"
    get_kv_heads = config.model_config.get_total_num_kv_heads
    assert isinstance(get_kv_heads, MagicMock)
    get_kv_heads.return_value = total_heads
    kv_cache_config = _make_kv_cache_config()
    base_spec = kv_cache_config.kv_cache_groups[0].kv_cache_specs["layer"]
    assert isinstance(base_spec, AttentionSpec)
    kv_cache_config.kv_cache_groups = [
        make_kv_cache_group_from_specs(
            {
                "layer": replace(
                    base_spec,
                    max_tp_shards=max_tp_shards,
                ),
                "auxiliary": replace(_mla_spec(), dtype=torch.uint8),
            }
        )
    ]
    offload = build_offloading_config(config, as_single_stage(kv_cache_config))
    # Only max_tp_shards marks a layer replicated: the model's head total may
    # not be the layer's own, as for a draft layer.
    expected = max_tp_shards == 1
    assert offload.replicated_layout is expected
    assert offload.groups[0].replicated_layout is expected


@pytest.mark.parametrize("padded", ["attention", "state"])
def test_replicated_groups_accept_padding(padded):
    config = _make_vllm_config(tensor_parallel_size=4, use_mla=True)
    config.parallel_config.distributed_executor_backend = "mp"
    specs = {"attention": _mla_spec(), "state": _mamba_spec()}
    specs[padded] = replace(
        specs[padded], page_size_padded=2 * specs[padded].page_size_bytes
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["attention"], specs["attention"]),
            make_kv_cache_group(["state"], specs["state"], MambaManager, _MAMBA_ALIGN),
        ],
    )
    offload = build_offloading_config(config, as_single_stage(kv_cache_config))
    assert not offload.replicated_layout
    assert [group.replicated_layout for group in offload.groups] == [True, False]
    assert [group.kv_bytes_per_block for group in offload.groups] == [
        _MLA_PAGE,
        _mamba_spec().page_size_bytes,
    ]


def test_replicated_groups_keep_padded_mla():
    kv_cache_config = _make_mla_kv_cache_config()
    kv_cache_config.kv_cache_groups = [
        make_kv_cache_group(
            ["layer"], replace(_mla_spec(), page_size_padded=2 * _MLA_PAGE)
        )
    ]
    assert _replicated_layout(kv_cache_config)


@pytest.mark.parametrize("case", ["host", "multi-node", "canonical"])
def test_replicated_groups_exclude_unsupported_layouts(case):
    config = _make_vllm_config(
        tensor_parallel_size=4,
        extra_config={"canonical_layout": case == "canonical"},
    )
    config.parallel_config.distributed_executor_backend = "mp"
    if case == "multi-node":
        config.parallel_config.nnodes = 2
    kv_cache_config = _make_kv_cache_config()
    group = kv_cache_config.kv_cache_groups[0]
    base_spec = group.kv_cache_specs["layer"]
    assert isinstance(base_spec, AttentionSpec)
    kv_cache_config.kv_cache_groups = [
        make_kv_cache_group(["layer"], replace(base_spec, max_tp_shards=1)),
        _mamba_group(["state"]),
    ]
    kv_cache_config.global_kv_cache_groups = tuple(kv_cache_config.kv_cache_groups)
    tensor = kv_cache_config.kv_cache_tensors[0]
    if case == "host":
        tensor.host_resident = True
    offload = build_offloading_config(config, as_single_stage(kv_cache_config))
    assert not offload.replicated_layout
    assert not any(group.replicated_layout for group in offload.groups)


@pytest.mark.parametrize("all_replicated", [False, True])
@pytest.mark.parametrize("state_elements", [512, 2048])
@pytest.mark.parametrize("blocks_per_chunk", [1, 2, 3])
def test_block_outer_replicated_groups_roundtrip(
    monkeypatch, tmp_path, all_replicated, state_elements, blocks_per_chunk
):
    """Packed group pages retain rank ownership through registration and copies."""
    import vllm.v1.kv_offload.cpu.spec as cpu_spec

    runtime = MagicMock(spec=DeviceRuntime)
    runtime.capabilities = RuntimeCapabilities(cpu_offload=True, shared_region=True)
    monkeypatch.setattr(cpu_spec, "get_device_runtime", lambda: runtime)
    monkeypatch.setattr(cpu_spec.CPUOffloadingSpec, "_shared_region_barrier", None)
    monkeypatch.setattr(
        cpu_spec,
        "SharedOffloadRegion",
        partial(SharedOffloadRegion, mmap_path=str(tmp_path / "cache.mmap")),
    )
    config = _make_vllm_config(
        tensor_parallel_size=2,
        extra_config={
            "cpu_bytes_to_use": 1 << 20,
            "blocks_per_chunk": blocks_per_chunk,
        },
    )
    config.parallel_config.distributed_executor_backend = "mp"
    config.attention_config.hisparse_config = None
    config.cache_config.kv_cache_layout = KVCacheLayout.BLHNC
    layout_resolver = config.cache_config.get_resolved_kv_cache_layout
    assert isinstance(layout_resolver, MagicMock)
    layout_resolver.return_value = KVCacheLayout.BLHNC
    state: KVCacheSpec = MambaSpec(
        block_size=16,
        shapes=((state_elements,),),
        dtypes=(torch.float32,),
    )
    if all_replicated:
        state = MLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=state_elements // 16,
            dtype=torch.float32,
            max_tp_shards=1,
        )
    groups = [
        make_kv_cache_group_from_specs(
            {
                "attention": AttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float32,
                    max_tp_shards=1,
                ),
                "indexer": MLAAttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=64,
                    dtype=torch.float32,
                    max_tp_shards=1,
                ),
            }
        ),
        make_kv_cache_group(["state0", "state1"], state),
    ]
    kv_config = get_kv_cache_config_from_groups(config, groups, 4 * blocks_per_chunk)
    workers: list = [None, None]
    connectors: list = [None, None]
    caches: list = [None, None]
    try:
        # Rank 0 removes the shared file name, so it opens the file last.
        for rank in (1, 0):
            config.parallel_config.rank = rank
            offload = build_offloading_config(config, as_single_stage(kv_config))
            assert [g.replicated_layout for g in offload.groups] == [
                True,
                all_replicated,
            ]
            spec = CPUOffloadingSpec(offload)
            payloads = [g.page_size_bytes for g in groups]
            row_bytes = (
                offload.worker_kv_bytes_per_block if all_replicated else max(payloads)
            ) * blocks_per_chunk
            assert spec.kv_bytes_per_chunk == round_up(
                row_bytes, SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
            )
            assert spec.num_chunks == (1 << 20) // spec.kv_bytes_per_chunk
            cache = allocate_kv_cache(
                kv_config, torch.device("cpu"), KVCacheLayout.BLHNC
            )
            connector = OffloadingConnectorWorker(spec, config, kv_config)
            connector.register_kv_caches(cache)
            # Each group's pages sit back to back, so a block is one copy.
            assert [len(r) for r in connector._kv_caches.group_data_refs] == [1, 1]
            workers[rank] = spec.get_worker(connector._kv_caches)
            connectors[rank] = connector
            caches[rank] = cache

        keys = [make_offload_key(bytes([i]), g) for g in range(2) for i in range(2)]
        positions = [
            16 * blocks_per_chunk * (i + 1) for _ in range(2) for i in range(2)
        ]
        store = spec.get_manager(None).prepare_store(
            keys, positions, ReqContext("roundtrip"), trigger=StoreTrigger.ON_COMPUTE
        )
        assert store is not None and store.keys_to_store == keys
        cpu_spec = store.store_spec
        assert isinstance(cpu_spec, CPULoadStoreSpec)
        rank_chunk_ids = cpu_spec.rank_chunk_ids
        count = blocks_per_chunk + 1

        def transfer(rank, group_idx, store):
            connector = connectors[rank]
            if store and not connector._is_store_writer:
                return 0
            block_ids = list(
                range(
                    2 * group_idx * blocks_per_chunk,
                    2 * group_idx * blocks_per_chunk + count,
                )
            )
            cache = caches[rank]
            for layer_idx, name in enumerate(groups[group_idx].layer_names):
                for block_id in block_ids:
                    cache[name][block_id].fill_(
                        10 + 20 * rank + 3 * layer_idx + block_id if store else 0
                    )
            sizes = tuple(count if i == group_idx else 0 for i in range(2))
            pointers = resolve_device_pointers(
                GPULoadStoreSpec(block_ids, group_sizes=sizes, block_indices=(0, 0)),
                connector._kv_caches,
            )
            worker = workers[rank]
            planner = worker._store_handler if store else worker._load_handler
            src, dst, lengths = [np.zeros(2 * count, dtype=np.uint64) for _ in range(3)]
            ops, _ = planner._fill_ops(
                pointers,
                CPULoadStoreSpec(
                    cpu_spec.block_ids[2 * group_idx : 2 * group_idx + 2].tolist(),
                    rank_chunk_ids=(
                        rank_chunk_ids[:, 2 * group_idx : 2 * group_idx + 2].tolist()
                        if rank_chunk_ids is not None
                        else None
                    ),
                ),
                src,
                dst,
                lengths,
            )
            for source, target, length in zip(src[:ops], dst[:ops], lengths[:ops]):
                ctypes.memmove(int(target), int(source), int(length))
            return ops

        for rank in range(2):
            for group_idx in range(2):
                ops = transfer(rank, group_idx, True)
                assert bool(ops) == (
                    rank == 0 or (group_idx == 1 and not all_replicated)
                )
        for rank in range(2):
            for group_idx in range(2):
                assert transfer(rank, group_idx, False)
                writer = 0 if group_idx == 0 or all_replicated else rank
                for layer_idx, name in enumerate(groups[group_idx].layer_names):
                    start = 2 * group_idx * blocks_per_chunk
                    for block_id in range(start, start + count):
                        expected = 10 + 20 * writer + 3 * layer_idx + block_id
                        assert torch.all(caches[rank][name][block_id] == expected)
    finally:
        for worker in workers:
            if worker is not None:
                worker.shutdown()


@pytest.mark.parametrize(
    "layout,expected",
    [
        ("LBNHC", "v3-nhd"),
        ("LBHNC", "v3-hnd"),
        ("BLHNC", "v3-blhnc"),
        ("BLNHC", "v3-blnhc"),
    ],
)
def test_build_offloading_config_resolves_canonical_format(layout, expected):
    spec = _full_attention_spec()
    groups = [make_kv_cache_group(["layer.0"], spec)]
    kv_cfg = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups)

    canonical_cfg = _make_vllm_config(extra_config={"canonical_layout": True})
    canonical_cfg.cache_config.kv_cache_layout = layout
    assert (
        build_offloading_config(canonical_cfg, as_single_stage(kv_cfg)).canonical_format
        == expected
    )

    direct_cfg = _make_vllm_config(extra_config={"canonical_layout": False})
    direct_cfg.cache_config.kv_cache_layout = layout
    assert (
        build_offloading_config(direct_cfg, as_single_stage(kv_cfg)).canonical_format
        is None
    )


def test_batch_invariant_offloading_config_matches_scheduler_and_worker(
    monkeypatch, tmp_path
):
    config = create_test_vllm_config(
        parallel_config=ParallelConfig(
            pipeline_parallel_size=2, distributed_executor_backend="mp"
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "spec_name": "FSOffloadingSpec",
                "root_dir": str(tmp_path),
            },
        ),
    )
    config.cache_config.kv_cache_layout = "LBNHC"
    main = _full_attention_spec(block_size=config.cache_config.block_size)
    indexer = replace(main, cache_role=SparseCacheRole.INDEXER)

    def plan(first, second):
        # Each worker sees only one of the two backends that identify the cache.
        stages = [
            {
                "layer.0": customize_layer_config(first, full_layer(main), "layer.0"),
                "indexer": customize_layer_config(
                    DeepseekV32IndexerBackend, full_layer(indexer), "indexer"
                ),
            },
            {"layer.1": customize_layer_config(second, full_layer(main), "layer.1")},
        ]
        return plan_kv_cache(config, stages, [1 << 30] * 2)

    monkeypatch.setitem(vars(envs), "VLLM_BATCH_INVARIANT", False)
    legacy, _ = plan(TritonAttentionBackend, FlashAttentionBackend)
    disabled = build_offloading_config(config, legacy)
    assert disabled.batch_invariance is None

    monkeypatch.setitem(vars(envs), "VLLM_BATCH_INVARIANT", True)
    with (
        patch.object(current_platform, "is_rocm", return_value=False),
        patch.object(
            current_platform,
            "get_device_capability",
            return_value=DeviceCapability(9, 0),
        ),
    ):
        scheduler_kv, workers = plan(TritonAttentionBackend, FlashAttentionBackend)
        swapped, _ = plan(FlashAttentionBackend, TritonAttentionBackend)
    scheduler = build_offloading_config(config, scheduler_kv)
    assert scheduler.batch_invariance is not None
    path = FSOffloadingSpec(scheduler).file_mapper.base_path
    assert path != FSOffloadingSpec(disabled).file_mapper.base_path

    assert (
        scheduler.batch_invariance.device_identity
        == f"{current_platform.device_name}:9.0"
    )
    other = build_offloading_config(config, swapped)
    assert FSOffloadingSpec(other).file_mapper.base_path != path
    assert scheduler.batch_invariance.attn_backends == (
        "layer.0=TRITON_ATTN",
        "layer.1=FLASH_ATTN",
    )

    assert len(workers) == 2
    for rank, worker_kv in enumerate(workers):
        config.parallel_config.rank = rank
        worker = build_offloading_config(config, worker_kv)
        assert worker.batch_invariance == scheduler.batch_invariance
        assert FSOffloadingSpec(worker).file_mapper.base_path == path


def test_batch_invariant_offloading_config_falls_back_to_explicit_backend(monkeypatch):
    config = create_test_vllm_config(
        attention_config=AttentionConfig(backend=AttentionBackendEnum.TRITON_ATTN),
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector", kv_role="kv_both"
        ),
    )
    config.cache_config.kv_cache_layout = "LBNHC"
    spec = _full_attention_spec(block_size=config.cache_config.block_size)
    monkeypatch.setitem(vars(envs), "VLLM_BATCH_INVARIANT", True)
    scheduler, _ = plan_kv_cache(config, [{"layer": full_layer(spec)}], [1 << 30])
    result = build_offloading_config(config, scheduler)
    assert result.batch_invariance is not None
    assert result.batch_invariance.attn_backends == ("TRITON_ATTN",)


def test_customize_layer_config_stamps_backend_without_changing_identity(monkeypatch):
    layer = full_layer(_full_attention_spec())
    monkeypatch.setitem(vars(envs), "VLLM_BATCH_INVARIANT", False)
    default = customize_layer_config(TritonAttentionBackend, layer, "layer")
    monkeypatch.setitem(vars(envs), "VLLM_BATCH_INVARIANT", True)
    customized = customize_layer_config(TritonAttentionBackend, layer, "layer")
    assert customized == default
    assert hash(customized) == hash(default)
    group = KVCacheGroup.from_layers({"layer": customized})
    assert not KVCacheGroup.from_layers({"layer": default}).attn_backends
    assert group.attn_backends["layer"].name == "TRITON_ATTN"
    assert not group.for_layers(set()).attn_backends
