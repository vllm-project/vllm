# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
from dataclasses import dataclass, replace
from typing import cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    mamba_layer,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import as_single_stage
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    KVTransferConfig,
    LoRAConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    _layer_mapping,
    _opaque_fallback_mapping,
    _RankContext,
    _verify_tiling,
    certify_canonical_layer,
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    create_conv_temporal_state_spec,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.single_type_kv_cache_manager import (
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CopyRun,
    GPULoadStoreSpec,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.rows import TensorRows
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.worker import CopyPlanner
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.worker.utils import allocate_kv_cache

NUM_BLOCKS = 3


@dataclass(frozen=True, kw_only=True)
class _CustomAttentionSpec(AttentionSpec):
    pass


def _make_mamba_vllm_cfg(
    tp: int,
    *,
    dp: int = 1,
    dcp: int = 1,
    total_kv_heads: int = 2,
    tiers: list[dict[str, str]] | None = None,
    lora_config: LoRAConfig | None = None,
) -> VllmConfig:
    if tiers is None:
        tiers = [{"type": "fs", "root_dir": "/tmp/kv"}]
    cfg = MagicMock()
    cfg.num_hash_lookahead_tokens = 0
    cfg.lora_config = lora_config
    cfg.model_config.model = "hybrid-mamba"
    cfg.model_config.dtype = torch.bfloat16
    cfg.model_config.max_model_len = 256
    cfg.model_config.use_mla = False
    cfg.model_config.get_total_num_kv_heads.return_value = total_kv_heads
    cfg.cache_config = CacheConfig(
        block_size=16,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cfg.cache_config.kv_cache_layout = "LBNHC"
    cfg.attention_config = AttentionConfig()
    cfg.kv_events_config = None
    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        engine_id="eng",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "canonical_layout": True,
            "cpu_bytes_to_use": 1 << 20,
            "secondary_tiers": tiers,
        },
    )
    with patch.object(current_platform, "device_count", return_value=tp * dp):
        cfg.parallel_config = ParallelConfig(
            tensor_parallel_size=tp,
            decode_context_parallel_size=dcp,
            data_parallel_size=dp,
            distributed_executor_backend="mp",
        )
    return cast(VllmConfig, cfg)


def _make_mamba_kv_cfg(
    vllm_cfg: VllmConfig,
    *,
    heads: int = 4,
    dim: int = 2,
    state: int = 4,
    rows: int = 3,
    n_groups: int = 1,
    total_kv_heads: int = 2,
    ssm_dtype: torch.dtype = torch.float32,
    dim_first: bool = True,
    attn_alignment: MultipleOf | None = None,
    attn_max_tp_shards: int | None = None,
    attn_cls: type[AttentionSpec] = AttentionSpec,
    include_attn: bool = True,
    num_mamba_layers: int = 1,
    scheduler: bool = False,
) -> KVCacheConfig:
    tp = vllm_cfg.parallel_config.tensor_parallel_size
    local_groups = max(1, n_groups // tp)
    conv_dim = (heads // tp) * dim + 2 * local_groups * state
    conv_shape = (conv_dim, rows) if dim_first else (rows, conv_dim)
    layout = vllm_cfg.cache_config.get_resolved_kv_cache_layout()
    groups = []
    padded = None
    if include_attn:
        attn = attn_cls(
            block_size=16,
            num_kv_heads=max(1, total_kv_heads // tp),
            max_tp_shards=attn_max_tp_shards,
            head_size=4,
            dtype=torch.bfloat16,
            block_stride_alignment=attn_alignment,
        )
        groups.append(make_kv_cache_group(["a"], attn))
        if not layout.is_block_outermost:
            padded = attn.page_size_bytes
    layer = mamba_layer(
        block_size=16,
        shapes=(conv_shape, (heads // tp, dim, state)),
        dtypes=(torch.bfloat16, ssm_dtype),
        page_size_padded=padded,
        enable_prefix_caching=True,
    )
    assert isinstance(layer.spec, MambaSpec)
    spec = create_conv_temporal_state_spec(
        layer.spec,
        {
            "x": (heads // tp) * dim,
            "B": local_groups * state,
            "C": local_groups * state,
        },
        dim_first=dim_first,
        conv_part_max_tp_shards={"B": n_groups, "C": n_groups},
    )
    mamba_names = (
        ["m"] if num_mamba_layers == 1 else [f"m{i}" for i in range(num_mamba_layers)]
    )
    groups.append(make_kv_cache_group(mamba_names, replace(layer, spec=spec)))
    kv_cfg = as_single_stage(
        get_kv_cache_config_from_groups(vllm_cfg, groups, NUM_BLOCKS)
    )
    return replace(kv_cfg, kv_cache_tensors=[]) if scheduler else kv_cfg


def _register_mamba_worker(
    vcfg: VllmConfig, kcfg: KVCacheConfig, views, tmp_path
) -> tuple[TieringOffloadingSpec, CanonicalKVCaches]:
    spec = TieringOffloadingSpec(build_offloading_config(vcfg, kcfg))
    captured: list[CanonicalKVCaches] = []
    runtime = MagicMock(spec=DeviceRuntime)
    runtime.register_host.return_value = True

    def get_worker(kc: CanonicalKVCaches):
        spec._validate_canonical_refs(kc)
        region = SharedOffloadRegion(
            engine_id="reg",
            num_chunks=1,
            rank=0,
            kv_bytes_per_chunk=spec.kv_bytes_per_chunk,
            cpu_page_size=spec.cpu_page_size_per_worker,
            mmap_path=str(tmp_path / "reg.mmap"),
            populate=False,
            unlink_owner=True,
            registrar=runtime,
        )
        LocalCPUEndpoint(
            kc,
            spec.blocks_per_chunk,
            1,
            region,
            canonical_layout=spec.config.canonical_layout,
            canonical_kv_bytes_per_block=spec.config.canonical_kv_bytes_per_block,
            runtime=runtime,
        ).cleanup()
        captured.append(kc)
        return MagicMock()

    spec.get_worker = get_worker  # type: ignore[method-assign]
    OffloadingConnectorWorker(spec, vcfg, kcfg).register_kv_caches(views)
    return spec, captured[0]


@pytest.mark.parametrize(
    "writer_tp,reader_tp,layout",
    [
        (1, 2, KVCacheLayout.LBNHC),
        (2, 1, KVCacheLayout.LBNHC),
        (4, 1, KVCacheLayout.LBNHC),
        (1, 4, KVCacheLayout.LBNHC),
        (4, 1, KVCacheLayout.BLNHC),
    ],
)
def test_mamba2_hybrid_copy_planner_round_trip(
    writer_tp: int, reader_tp: int, layout: KVCacheLayout, tmp_path
):
    """Hybrid GQA + Mamba2 blocks round-trip across TP1/TP2/TP4 through
    CopyPlanner over shared canonical CPU rows, including mixed writer counts
    at TP4 (2 attention writers vs 1 Mamba writer with rank-0-owned B/C)."""
    heads, dim, state, rows, total_kv_heads = 4, 2, 4, 3, 2
    ref_attn = torch.arange(2 * total_kv_heads * 16 * 8, dtype=torch.bfloat16).reshape(
        2, total_kv_heads, 16, 8
    )
    x = torch.arange(heads * dim * rows, dtype=torch.bfloat16).reshape(heads, -1)
    b = (torch.arange(state * rows, dtype=torch.bfloat16) + 50).view(torch.uint8)
    c = (torch.arange(state * rows, dtype=torch.bfloat16) + 80).view(torch.uint8)
    ssm = torch.arange(heads * dim * state, dtype=torch.float32).reshape(heads, -1)

    def mamba_slice(tp: int, rank: int, poison_non_owner_bc: bool = False):
        rb = torch.full_like(b, 0x5A) if poison_non_owner_bc and rank else b
        rc = torch.full_like(c, 0x5A) if poison_non_owner_bc and rank else c
        xs = x.chunk(tp)[rank].view(torch.uint8).flatten()
        ss = ssm.chunk(tp)[rank].view(torch.uint8).flatten()
        return torch.cat([xs, rb, rc, ss])

    def attn_slice(tp: int, rank: int) -> torch.Tensor:
        local_h = max(1, total_kv_heads // tp)
        shard = rank // max(1, tp // total_kv_heads)
        return ref_attn[:, shard * local_h : (shard + 1) * local_h]

    def build_rank(tp: int, rank: int):
        vcfg = _make_mamba_vllm_cfg(tp)
        vcfg.cache_config.kv_cache_layout = layout.name
        vcfg.parallel_config.rank = rank
        kcfg = _make_mamba_kv_cfg(vcfg)
        views = allocate_kv_cache(
            kcfg,
            torch.device("cpu"),
            layout,
            allocate=lambda n: torch.full((n,), 0x5A, dtype=torch.uint8),
        )
        spec, kc = _register_mamba_worker(vcfg, kcfg, views, tmp_path)
        return spec, views, kc

    gpu_spec = GPULoadStoreSpec([0, 1, 2], group_sizes=(2, 1), block_indices=(0, 0))
    cpu_ids = [2, 1, 3]  # even + odd attention rows rotate writers; row 3 holds Mamba
    w0_spec, _, _ = build_rank(writer_tp, 0)
    runtime = MagicMock(spec=DeviceRuntime)
    runtime.register_host.return_value = True
    rt_path = str(tmp_path / "rt.mmap")
    seed_region = SharedOffloadRegion(
        engine_id="rt",
        num_chunks=4,
        rank=0,
        kv_bytes_per_chunk=w0_spec.kv_bytes_per_chunk,
        cpu_page_size=w0_spec.cpu_page_size_per_worker,
        mmap_path=rt_path,
        populate=False,
        unlink_owner=False,
    )
    seed_region.base_tensor.fill_(-7)
    seed_region.cleanup()

    def run_transfer(spec: TieringOffloadingSpec, kc: CanonicalKVCaches, store: bool):
        assert spec.kv_bytes_per_chunk == w0_spec.kv_bytes_per_chunk
        assert spec.config.canonical_spec_format == w0_spec.config.canonical_spec_format
        region = SharedOffloadRegion(
            engine_id="rt",
            num_chunks=4,
            rank=0,
            kv_bytes_per_chunk=spec.kv_bytes_per_chunk,
            cpu_page_size=spec.cpu_page_size_per_worker,
            mmap_path=rt_path,
            populate=False,
            unlink_owner=False,
            registrar=runtime,
        )
        endpoint = LocalCPUEndpoint(
            kc,
            1,
            4,
            region,
            canonical_layout=True,
            canonical_kv_bytes_per_block=spec.config.canonical_kv_bytes_per_block,
            runtime=runtime,
        )
        try:
            planner = CopyPlanner(
                endpoint.cpu_rows,
                endpoint.blocks_per_chunk,
                endpoint.store_layer_refs_per_group
                if store
                else endpoint.layer_refs_per_group,
                device_to_cpu=store,
                canonical_layout=endpoint.canonical_layout,
            )
            dev_ptrs = resolve_device_pointers(gpu_spec, kc)
            cap = planner._estimate_max_copy_ops(dev_ptrs.group_block_counts)
            src = np.empty(cap, dtype=np.uint64)
            dst = np.empty(cap, dtype=np.uint64)
            sizes = np.empty(cap, dtype=np.int64)
            n_ops, n_bytes = planner._fill_ops(
                dev_ptrs, CPULoadStoreSpec(cpu_ids), src, dst, sizes
            )
            assert n_bytes == sizes[:n_ops].sum()
            for s, d, n in zip(src[:n_ops], dst[:n_ops], sizes[:n_ops], strict=True):
                ctypes.memmove(int(d), int(s), int(n))
        finally:
            endpoint.cleanup()

    for rank in range(writer_tp):
        spec, views, kc = build_rank(writer_tp, rank)
        attn_map = kc.group_data_refs[0][0].mapping
        mamba_map = kc.group_data_refs[1][0].mapping
        assert attn_map is not None and mamba_map is not None
        assert attn_map.num_writers == max(1, writer_tp // total_kv_heads)
        assert mamba_map.num_writers == 1
        rank_attn = attn_slice(writer_tp, rank)
        for blk_idx, cpu_id in enumerate(cpu_ids[:2]):
            if attn_map.is_writer(cpu_id):
                views["a"][blk_idx] = rank_attn[blk_idx]
        views["m"][2, 0, 0] = mamba_slice(writer_tp, rank, poison_non_owner_bc=True)
        run_transfer(spec, kc, store=True)

    w0_path = FileMapper.from_offloading_spec(
        "/tmp/kv", w0_spec, parallel_agnostic=True
    ).base_path
    for rank in range(reader_tp):
        spec, views, kc = build_rank(reader_tp, rank)
        assert (
            FileMapper.from_offloading_spec(
                "/tmp/kv", spec, parallel_agnostic=True
            ).base_path
            == w0_path
        )
        run_transfer(spec, kc, store=False)
        assert torch.equal(views["a"][:2], attn_slice(reader_tp, rank))
        assert torch.equal(views["m"][2, 0, 0], mamba_slice(reader_tp, rank))
        mamba_ref = kc.group_data_refs[1][0]
        tail = kc.tensors[mamba_ref.tensor_idx].tensor[2, mamba_ref.page_size_bytes :]
        assert layout.is_block_outermost or (tail.numel() > 0 and (tail == 0x5A).all())


def test_mamba2_canonical_fs_config_gates(tmp_path):
    """Mamba cross-TP sharing requires DP=1, DS conv, and fs-only secondary tiers."""

    def sched_cfg(vcfg: VllmConfig, **kw):
        return build_offloading_config(
            vcfg, _make_mamba_kv_cfg(vcfg, **kw, scheduler=True)
        )

    tp1_vllm = _make_mamba_vllm_cfg(1)
    tp2_vllm = _make_mamba_vllm_cfg(2)
    tp1_sched = sched_cfg(tp1_vllm)
    tp2_sched = sched_cfg(tp2_vllm)
    tp2_worker = build_offloading_config(tp2_vllm, _make_mamba_kv_cfg(tp2_vllm))
    assert tp1_sched.parallel.is_parallelism_agnostic
    assert tp2_sched.parallel.is_parallelism_agnostic
    assert tp2_worker.parallel.is_parallelism_agnostic
    assert (
        tp1_sched.canonical_spec_format
        == tp2_sched.canonical_spec_format
        == tp2_worker.canonical_spec_format
    )

    def fs_fmt(cfg) -> str:
        return FileMapper.from_offloading_spec(
            "/tmp/kv", TieringOffloadingSpec(cfg), parallel_agnostic=True
        ).fields["canonical_format"]

    # Attention-free pure-Mamba models report total_kv_heads == 0 and keep one
    # canonical row size when 2 * TP2 local bytes cross BLOCK_SIZE_ALIGNMENT.
    align = TieringOffloadingSpec.BLOCK_SIZE_ALIGNMENT
    pure_kw = dict(heads=4, dim=8, state=16, rows=15, include_attn=False)
    pure1_vllm = _make_mamba_vllm_cfg(1, total_kv_heads=0)
    pure2_vllm = _make_mamba_vllm_cfg(2, total_kv_heads=0)
    pure1, pure2 = sched_cfg(pure1_vllm, **pure_kw), sched_cfg(pure2_vllm, **pure_kw)
    assert pure1.parallel.is_parallelism_agnostic
    assert pure2.parallel.is_parallelism_agnostic
    assert (
        pure1.worker_kv_bytes_per_block <= align < 2 * pure2.worker_kv_bytes_per_block
    )
    assert pure1.canonical_spec_format == pure2.canonical_spec_format
    assert fs_fmt(pure1) == fs_fmt(pure2) and fs_fmt(pure1).endswith(f";row={align}")
    assert (
        TieringOffloadingSpec(pure1).kv_bytes_per_chunk
        == TieringOffloadingSpec(pure2).kv_bytes_per_chunk
        == align
    )
    # max_tp_shards and state dtypes isolate identical-local-shape namespaces.
    two_group = sched_cfg(pure2_vllm, **pure_kw, n_groups=2)
    assert two_group.canonical_spec_format != pure2.canonical_spec_format
    assert fs_fmt(two_group) != fs_fmt(pure2)
    assert TieringOffloadingSpec(two_group).kv_bytes_per_chunk == 2 * align
    assert (
        sched_cfg(tp2_vllm, ssm_dtype=torch.bfloat16).canonical_spec_format
        != tp2_sched.canonical_spec_format
    )

    # LoRA, DP>1, DCP>1, non-fs secondary tiers, and MLA+Mamba disable sharing.
    lora_vllm = _make_mamba_vllm_cfg(2, lora_config=LoRAConfig(max_lora_rank=8))
    lora_sched = sched_cfg(lora_vllm)
    assert not lora_sched.parallel.is_parallelism_agnostic
    assert lora_sched.canonical_spec_format != tp2_sched.canonical_spec_format
    assert not sched_cfg(_make_mamba_vllm_cfg(2, dp=2)).parallel.is_parallelism_agnostic
    assert not sched_cfg(
        _make_mamba_vllm_cfg(2, dcp=2, total_kv_heads=0), include_attn=False
    ).parallel.is_parallelism_agnostic
    mixed_tiers = [{"type": "fs", "root_dir": "/tmp/kv"}, {"type": "p2p"}]
    assert not sched_cfg(
        _make_mamba_vllm_cfg(2, tiers=mixed_tiers)
    ).parallel.is_parallelism_agnostic
    for tp in (1, 2):
        assert not sched_cfg(
            _make_mamba_vllm_cfg(tp, total_kv_heads=1),
            dim=1,
            state=2,
            total_kv_heads=1,
            attn_cls=MLAAttentionSpec,
        ).parallel.is_parallelism_agnostic

    # SD conv, kernel-block-split or max_tp_shards!=total_kv_heads attention,
    # and AttentionSpec subclasses fail closed.
    assert not sched_cfg(tp2_vllm, dim_first=False).parallel.is_parallelism_agnostic
    assert not sched_cfg(
        tp2_vllm, attn_alignment=MultipleOf(8)
    ).parallel.is_parallelism_agnostic
    replicated_attn = sched_cfg(tp2_vllm, attn_max_tp_shards=1)
    assert not replicated_attn.parallel.is_parallelism_agnostic
    assert (
        replicated_attn.canonical_spec_format is not None
        and "attn_opaque(" in replicated_attn.canonical_spec_format
    )
    assert not sched_cfg(
        tp2_vllm, attn_cls=_CustomAttentionSpec
    ).parallel.is_parallelism_agnostic
    assert not sched_cfg(tp2_vllm, n_groups=3).parallel.is_parallelism_agnostic

    # Replicated GQA heads must not shrink canonical_kv_replicas below sharded Mamba,
    # nor inflate canonical row size across TP sizes or block-outermost layouts.
    tp1_multi = sched_cfg(tp1_vllm, num_mamba_layers=18)
    tp4_hybrid = sched_cfg(
        _make_mamba_vllm_cfg(4, total_kv_heads=2),
        heads=4,
        total_kv_heads=2,
        num_mamba_layers=18,
    )
    assert tp4_hybrid.parallel.is_parallelism_agnostic
    assert tp4_hybrid.canonical_kv_replicas == 1
    assert tp1_multi.canonical_spec_format == tp4_hybrid.canonical_spec_format

    bl_fmts = []
    for tp in (1, 2):
        bl_cfg = _make_mamba_vllm_cfg(tp)
        bl_cfg.cache_config.kv_cache_layout = "BLNHC"
        bl_off = sched_cfg(bl_cfg, heads=4, dim=8, state=16, rows=15)
        assert TieringOffloadingSpec(bl_off).kv_bytes_per_chunk == align
        bl_fmts.append(fs_fmt(bl_off))
    assert bl_fmts[0] == bl_fmts[1] and bl_fmts[0].endswith(f";row={align}")

    # Worker registration validates views, segment overlap, and row budget fail-closed.
    cpu = torch.device("cpu")
    tp2_kv = _make_mamba_kv_cfg(tp2_vllm)
    _register_mamba_worker(
        tp2_vllm, tp2_kv, allocate_kv_cache(tp2_kv, cpu, KVCacheLayout.LBNHC), tmp_path
    )
    lora_spec, lora_kc = _register_mamba_worker(
        lora_vllm,
        tp2_kv,
        allocate_kv_cache(tp2_kv, cpu, KVCacheLayout.LBNHC),
        tmp_path,
    )
    assert not lora_spec.all_layers_portable
    assert lora_kc.group_data_refs[1][0].mapping is not None
    assert not lora_kc.group_data_refs[1][0].mapping.parallelism_agnostic

    bad_views = allocate_kv_cache(
        tp2_kv,
        cpu,
        KVCacheLayout.LBNHC,
        allocate=lambda n: torch.zeros(n + 4, dtype=torch.uint8),
    )
    bad_views["m"] = bad_views["m"].as_strided(
        bad_views["m"].shape,
        bad_views["m"].stride(),
        bad_views["m"].storage_offset() + 1,
    )
    with pytest.raises(RuntimeError, match="parallelism-agnostic"):
        _register_mamba_worker(tp2_vllm, tp2_kv, bad_views, tmp_path)

    a0, a1 = tp2_kv.kv_cache_tensors
    shifted_kv = replace(
        tp2_kv,
        kv_cache_tensors=[
            replace(a0, size=a0.size + 4),
            replace(a1, size=a1.size + 4, offset=4),
        ],
    )
    with pytest.raises(
        ValueError, match=r"segments must not overlap \(pool 0: offset 4 < "
    ):
        _register_mamba_worker(
            tp2_vllm,
            shifted_kv,
            allocate_kv_cache(shifted_kv, cpu, KVCacheLayout.LBNHC),
            tmp_path,
        )
    pure_shifted_kv = replace(
        shifted_kv,
        kv_cache_groups=[
            tp2_kv.kv_cache_groups[0],
            make_kv_cache_group(["m"], tp2_kv.kv_cache_groups[0].kv_cache_specs["a"]),
        ],
    )
    _register_mamba_worker(
        tp2_vllm,
        pure_shifted_kv,
        allocate_kv_cache(pure_shifted_kv, cpu, KVCacheLayout.LBNHC),
        tmp_path,
    )

    disjoint_kv = replace(
        tp2_kv,
        kv_cache_tensors=[
            replace(a0, size=2 * a0.size),
            replace(a1, size=2 * a1.size, offset=a0.size),
        ],
    )
    with pytest.raises(ValueError, match="exceeds the canonical block budget"):
        _register_mamba_worker(
            tp2_vllm,
            disjoint_kv,
            allocate_kv_cache(disjoint_kv, cpu, KVCacheLayout.LBNHC),
            tmp_path,
        )


def _ctx(rank, tp=1, dcp=1, pcp=1, interleave=1, total=None, heads=2):
    return _RankContext(
        tp_size=tp,
        dcp_size=dcp,
        pcp_size=pcp,
        interleave=interleave,
        total_kv_heads=heads * tp if total is None else total,
        rank=rank,
    )


def _full_spec(num_kv_heads: int = 2, block_size: int = 4, **kwargs) -> AttentionSpec:
    # Default: block_size=4, head_dim=64, int8
    return TritonAttentionBackend.customize_spec(
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=64,
            dtype=torch.int8,
            **kwargs,
        )
    )


def _mla_spec(block_size: int = 4, **kwargs) -> MLAAttentionSpec:
    # Default: page = 4 * 64 = 256B, one 64B latent row per token
    return MLAAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.int8, **kwargs
    )


def _split_nhd_cache(spec) -> torch.Tensor:
    return torch.zeros(
        NUM_BLOCKS,
        2,
        spec.block_size,
        spec.num_kv_heads,
        spec.head_size,
        dtype=torch.int8,
    )


def _split_hnd_cache(spec) -> torch.Tensor:
    return torch.zeros(
        NUM_BLOCKS,
        2,
        spec.num_kv_heads,
        spec.block_size,
        spec.head_size,
        dtype=torch.int8,
    ).permute(0, 1, 3, 2, 4)


def _packed_nhd_cache(spec) -> torch.Tensor:
    """Logical (num_blocks, heads, block_size, 2 * head_size) over an NHD
    physical layout — the FlashAttention/FlashInfer/Triton/Flex form."""
    return torch.zeros(
        NUM_BLOCKS,
        spec.block_size,
        spec.num_kv_heads,
        2 * spec.head_size,
        dtype=torch.int8,
    ).permute(0, 2, 1, 3)


def _packed_hnd_cache(spec) -> torch.Tensor:
    return torch.zeros(
        NUM_BLOCKS,
        spec.num_kv_heads,
        spec.block_size,
        2 * spec.head_size,
        dtype=torch.int8,
    )


CACHE_BUILDERS = {
    "split_nhd": _split_nhd_cache,
    "split_hnd": _split_hnd_cache,
    "packed_nhd": _packed_nhd_cache,
    "packed_hnd": _packed_hnd_cache,
}


def _try_mapping(spec, kv_cache, ctx) -> CanonicalPageMapping | None:
    return _layer_mapping(spec, kv_cache, NUM_BLOCKS, ctx)


def _mapping(spec, kv_cache, ctx) -> CanonicalPageMapping:
    mapping = _try_mapping(spec, kv_cache, ctx)
    assert mapping is not None
    return mapping


def _triples(runs: tuple[CopyRun, ...]) -> list[tuple[int, int, int]]:
    """Expand runs to explicit (local_offset, canonical_offset, size) copies."""
    out = []
    for run in runs:
        for i in range(run.num_fragments):
            out.append(
                (
                    run.local_offset + i * run.local_stride,
                    run.canonical_offset + i * run.canonical_stride,
                    run.fragment_size,
                )
            )
    return out


# ---------------------------------------------------------------------------
# TP-only placement (byte-compatible with the uniform interleave layout)
# ---------------------------------------------------------------------------


def test_split_nhd_placement_rank2_of_4():
    spec = _full_spec()
    mapping = _mapping(spec, _split_nhd_cache(spec), _ctx(rank=2, tp=4))
    assert mapping.canonical_page_size_bytes == 4 * 1024
    assert mapping.parallelism_agnostic
    k_dst = [256, 768, 1280, 1792]
    assert _triples(mapping.runs) == [
        (local, canonical, 128)
        for local, canonical in zip(
            [0, 128, 256, 384, 512, 640, 768, 896],
            k_dst + [2048 + o for o in k_dst],
        )
    ]
    # Heads are sharded, not replicated: this rank writes every block
    assert mapping.num_writers == 1


def test_packed_nhd_placement_rank2_of_4():
    spec = _full_spec()
    mapping = _mapping(spec, _packed_nhd_cache(spec), _ctx(rank=2, tp=4))
    assert _triples(mapping.runs) == [
        (0, 512, 256),
        (256, 1536, 256),
        (512, 2560, 256),
        (768, 3584, 256),
    ]


def test_packed_hnd_placement_rank1_of_4():
    spec = _full_spec()
    mapping = _mapping(spec, _packed_hnd_cache(spec), _ctx(rank=1, tp=4))
    # Two heads, each a contiguous canonical head region of 4 tokens x 128B
    assert _triples(mapping.runs) == [(0, 1024, 1024)]


@pytest.mark.parametrize("form", sorted(CACHE_BUILDERS))
def test_single_rank_coalesces_to_one_run(form):
    spec = _full_spec()
    mapping = _mapping(spec, CACHE_BUILDERS[form](spec), _ctx(rank=0))
    assert mapping.canonical_page_size_bytes == 1024
    assert _triples(mapping.runs) == [(0, 0, 1024)]


# ---------------------------------------------------------------------------
# Replication and writer election
# ---------------------------------------------------------------------------


def test_gqa_replicated_heads_rotate_writer():
    # total 2 KV heads on tp=4: replication factor 2, head shard = rank // 2
    spec = _full_spec(num_kv_heads=1)
    cache = _split_nhd_cache(spec)
    ctx = lambda rank: _ctx(rank, tp=4, total=2)  # noqa: E731
    rank2 = _mapping(spec, cache, ctx(2))
    rank3 = _mapping(spec, cache, ctx(3))
    assert rank2.canonical_page_size_bytes == 2 * 512
    # K region: head shard 1 at 64B offsets within 128B token rows
    assert _triples(rank2.runs)[:4] == [
        (0, 64, 64),
        (64, 192, 64),
        (128, 320, 64),
        (192, 448, 64),
    ]
    # Same head shard, so identical bytes: the two take alternate blocks
    assert rank3.runs == rank2.runs
    assert (rank2.is_writer(0), rank3.is_writer(0)) == (True, False)
    assert (rank2.is_writer(1), rank3.is_writer(1)) == (False, True)
    _verify_tiling("gqa", [_mapping(spec, cache, ctx(r)) for r in range(4)])


def test_mla_replicas_rotate_writer():
    spec = _mla_spec()
    rank0 = _mapping(spec, None, _ctx(rank=0, tp=2))
    rank1 = _mapping(spec, None, _ctx(rank=1, tp=2))
    # Latent pages are stored once per block, not once per rank
    assert rank0.canonical_page_size_bytes == 256
    assert _triples(rank0.runs) == [(0, 0, 256)]
    assert rank1.runs == rank0.runs
    assert (rank0.is_writer(0), rank1.is_writer(0)) == (True, False)
    assert (rank0.is_writer(1), rank1.is_writer(1)) == (False, True)


# ---------------------------------------------------------------------------
# DCP / PCP token sharding
# ---------------------------------------------------------------------------


def test_dcp_interleaves_tokens_within_replicas():
    # tp=4, dcp=2, total 2 KV heads: head shard = rank // 2, cp rank = rank % 2
    spec = _full_spec(num_kv_heads=1)
    cache = _split_nhd_cache(spec)
    ctx = lambda rank: _ctx(rank, tp=4, dcp=2, total=2)  # noqa: E731
    per_rank = [_mapping(spec, cache, ctx(rank)) for rank in range(4)]
    assert all(m is not None for m in per_rank)
    # 8 canonical tokens x 2 heads x 64B per region
    assert per_rank[0].canonical_page_size_bytes == 2048
    assert all(m.parallelism_agnostic for m in per_rank)
    # rank 2 = head shard 1, cp rank 0: K tokens 0,2,4,6 at head offset 64
    assert _triples(per_rank[2].runs)[:4] == [
        (0, 64, 64),
        (64, 320, 64),
        (128, 576, 64),
        (192, 832, 64),
    ]
    # every rank contributes (dcp == replication: no residual replicas)
    assert all(m.num_writers == 1 for m in per_rank)
    _verify_tiling("dcp", per_rank)


def test_mla_dcp_shards_latent_tokens():
    spec = _mla_spec()
    ctx = lambda rank: _ctx(rank, tp=2, dcp=2)  # noqa: E731
    rank0 = _mapping(spec, None, ctx(0))
    rank1 = _mapping(spec, None, ctx(1))
    assert rank0.canonical_page_size_bytes == 512
    assert _triples(rank0.runs) == [(o, 2 * o, 64) for o in (0, 64, 128, 192)]
    assert _triples(rank1.runs) == [(o, 2 * o + 64, 64) for o in (0, 64, 128, 192)]
    _verify_tiling("mla-dcp", [rank0, rank1])


def test_pcp_tokens_and_tp_heads_compose():
    # tp=2 x pcp=2: rank = pcp_rank * 2 + tp_rank; 4 workers tile the page
    spec = _full_spec(num_kv_heads=1)
    cache = _packed_nhd_cache(spec)
    per_rank = [
        _mapping(spec, cache, _ctx(rank, tp=2, pcp=2, total=2)) for rank in range(4)
    ]
    assert all(m is not None and m.runs for m in per_rank)
    assert all(not m.parallelism_agnostic for m in per_rank)
    _verify_tiling("pcp", per_rank)
    # PCP combined with DCP also stays non-portable while MRV2 PCP KV layout differs.
    pcp_dcp = [
        _mapping(spec, cache, _ctx(rank, tp=2, dcp=2, pcp=2, total=1))
        for rank in range(4)
    ]
    assert all(not m.parallelism_agnostic for m in pcp_dcp)
    _verify_tiling("pcp-dcp", pcp_dcp)


def test_interleave_chunks_stay_contiguous():
    # interleave=2: chunks of 2 tokens alternate between the 2 cp ranks and
    # coalesce into one contiguous fragment per chunk
    spec = _mla_spec()
    mapping = _mapping(spec, None, _ctx(rank=0, tp=2, dcp=2, interleave=2))
    assert _triples(mapping.runs) == [(0, 0, 128), (128, 256, 128)]
    _verify_tiling(
        "interleave",
        [
            _mapping(spec, None, _ctx(rank, tp=2, dcp=2, interleave=2))
            for rank in range(2)
        ],
    )


@pytest.mark.parametrize("form", sorted(CACHE_BUILDERS))
def test_all_ranks_tile_canonical_page(form):
    spec = _full_spec()
    per_rank = [
        _mapping(spec, CACHE_BUILDERS[form](spec), _ctx(rank, tp=4))
        for rank in range(4)
    ]
    _verify_tiling("layer", per_rank)


# ---------------------------------------------------------------------------
# Byte-level round trips
# ---------------------------------------------------------------------------


def _store_all(mappings, pages, size: int, block_id: int = 0) -> bytes:
    buf = bytearray(size)
    for mapping, page in zip(mappings, pages):
        if not mapping.is_writer(block_id):
            continue
        for local, canonical, n in _triples(mapping.runs):
            buf[canonical : canonical + n] = page[local : local + n]
    return bytes(buf)


def _load_one(mapping, canonical_bytes: bytes) -> bytes:
    page = bytearray(mapping.local_page_size_bytes)
    for local, canonical, n in _triples(mapping.runs):
        page[local : local + n] = canonical_bytes[canonical : canonical + n]
    return bytes(page)


@pytest.mark.parametrize("form", sorted(CACHE_BUILDERS))
def test_cross_tp_store_load(form):
    """Bytes stored under one TP size are the bytes another TP size loads."""
    total_heads, canonical_size = 8, 4096
    reference = bytes((7 + 31 * i) % 256 for i in range(canonical_size))

    def mappings_at(tp: int):
        spec = _full_spec(num_kv_heads=total_heads // tp)
        cache = CACHE_BUILDERS[form](spec)
        return [
            _mapping(spec, cache, _ctx(rank, tp=tp, total=total_heads))
            for rank in range(tp)
        ]

    for tp in (4, 2, 1):
        mappings = mappings_at(tp)
        assert all(m is not None for m in mappings)
        pages = [_load_one(m, reference) for m in mappings]
        assert _store_all(mappings, pages, canonical_size) == reference


def _sliding_window_mappings(
    tp: int, rank: int, total_heads: int, hybrid: bool
) -> dict[str, CanonicalPageMapping]:
    local_heads = total_heads // tp
    swa_layer = sliding_window_layer(
        block_size=4,
        num_kv_heads=local_heads,
        head_size=64,
        dtype=torch.int8,
        sliding_window=16,
    )
    groups = [make_kv_cache_group(["swa_layer"], swa_layer)]
    if hybrid:
        groups.append(
            make_kv_cache_group(["full_layer"], _full_spec(num_kv_heads=local_heads))
        )
    config = _vllm_config(tp=tp, total_kv_heads=total_heads)
    config.parallel_config.rank = rank
    caches = {
        name: _split_nhd_cache(spec)
        for group in groups
        for name, spec in group.kv_cache_specs.items()
    }
    mappings = derive_canonical_mappings(config, _kv_cache_config(groups), caches)
    assert mappings.keys() == caches.keys()
    assert all(mapping.parallelism_agnostic for mapping in mappings.values())
    return mappings


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "writer_tp,reader_tp", [(1, 2), (2, 1)], ids=["tp1-to-tp2", "tp2-to-tp1"]
)
@pytest.mark.parametrize("hybrid", [False, True], ids=["swa-only", "full+swa"])
def test_sliding_window_cross_tp_store_load(
    writer_tp: int, reader_tp: int, hybrid: bool
) -> None:
    """Reconstruct SWA KV across TP sizes against independent head slices."""
    total_heads = 8
    layer_names = ["full_layer", "swa_layer"] if hybrid else ["swa_layer"]
    generator = torch.Generator().manual_seed(0)
    references = {
        name: torch.randint(
            -128,
            128,
            (2, 4, total_heads, 64),
            dtype=torch.int8,
            device="cpu",
            generator=generator,
        )
        for name in layer_names
    }
    writer_mappings = [
        _sliding_window_mappings(writer_tp, rank, total_heads, hybrid)
        for rank in range(writer_tp)
    ]
    reader_mappings = [
        _sliding_window_mappings(reader_tp, rank, total_heads, hybrid)
        for rank in range(reader_tp)
    ]
    for layer_name, reference in references.items():
        expected_full = reference.numpy().tobytes()
        pages = [page.numpy().tobytes() for page in reference.chunk(writer_tp, dim=2)]
        stored = _store_all(
            mappings=[m[layer_name] for m in writer_mappings],
            pages=pages,
            size=len(expected_full),
        )
        assert stored == expected_full, (
            f"Store mismatch: layer={layer_name}, TP{writer_tp}->TP{reader_tp}"
        )

        expected_pages = reference.chunk(reader_tp, dim=2)
        for rank, mappings in enumerate(reader_mappings):
            loaded = _load_one(mappings[layer_name], stored)
            expected = expected_pages[rank].numpy().tobytes()
            assert loaded == expected, (
                f"Load mismatch: layer={layer_name}, "
                f"rank={rank}, TP{writer_tp}->TP{reader_tp}"
            )


def _reference_page(form, tokens, heads, head_size) -> bytes:
    """Serialize logical K/V, token, head, and dimension coordinates."""
    if form.endswith("nhd"):
        token_heads = [(token, head) for token in tokens for head in heads]
    else:
        token_heads = [(token, head) for head in heads for token in tokens]
    if form.startswith("split"):
        cells = ((kv, token, head) for kv in range(2) for token, head in token_heads)
    else:
        cells = ((kv, token, head) for token, head in token_heads for kv in range(2))
    return bytes(
        (31 * token + 13 * head + 5 * kv + dim) % 251
        for kv, token, head in cells
        for dim in range(head_size)
    )


@pytest.mark.parametrize("form", sorted(CACHE_BUILDERS))
@pytest.mark.parametrize("interleave", [1, 2])
def test_tp2_pcp2_store_load_matches_reference(form, interleave):
    """TP head shards and PCP token shards preserve independent reference bytes."""
    spec = _full_spec()
    cache = CACHE_BUILDERS[form](spec)
    mappings = [
        _mapping(
            spec,
            cache,
            _ctx(rank, tp=2, dcp=1, pcp=2, interleave=interleave, total=4),
        )
        for rank in range(4)
    ]
    pcp_tokens = {
        1: ((0, 2, 4, 6), (1, 3, 5, 7)),
        2: ((0, 1, 4, 5), (2, 3, 6, 7)),
    }[interleave]
    # Rank order: PCP0/TP0, PCP0/TP1, PCP1/TP0, PCP1/TP1.
    rank_coordinates = (
        (pcp_tokens[0], (0, 1)),
        (pcp_tokens[0], (2, 3)),
        (pcp_tokens[1], (0, 1)),
        (pcp_tokens[1], (2, 3)),
    )
    pages = [
        _reference_page(form, tokens, heads, spec.head_size)
        for tokens, heads in rank_coordinates
    ]
    reference = _reference_page(form, range(8), range(4), spec.head_size)

    _verify_tiling("tp2-pcp2", mappings)
    assert _store_all(mappings, pages, len(reference)) == reference
    for rank, (mapping, page) in enumerate(zip(mappings, pages)):
        assert mapping.canonical_page_size_bytes == len(reference)
        assert mapping.local_page_size_bytes == len(page)
        assert not mapping.parallelism_agnostic
        assert _load_one(mapping, reference) == page, f"rank {rank}"


_DCP2_TOKENS = {
    1: ((0, 2, 4, 6), (1, 3, 5, 7)),
    2: ((0, 1, 4, 5), (2, 3, 6, 7)),
    4: ((0, 1, 2, 3), (4, 5, 6, 7)),
}


def _assert_round_trip(
    mappings: list[CanonicalPageMapping],
    pages: list[bytes],
    reference: bytes,
    *,
    num_writers: int = 1,
    block_id: int = 0,
) -> bytes:
    # Poison non-writers only for the store. All ranks must load their original page.
    block_pages = [
        page if m.is_writer(block_id) else b"\xff" * len(page)
        for m, page in zip(mappings, pages, strict=True)
    ]
    stored = _store_all(mappings, block_pages, len(reference), block_id=block_id)
    assert stored == reference
    for rank, (mapping, page) in enumerate(zip(mappings, pages, strict=True)):
        assert mapping.canonical_page_size_bytes == len(reference)
        assert mapping.local_page_size_bytes == len(page)
        assert mapping.num_writers == num_writers
        assert mapping.parallelism_agnostic
        assert _load_one(mapping, stored) == page, f"block {block_id}, rank {rank}"
    return stored


@pytest.mark.parametrize("form", sorted(CACHE_BUILDERS))
@pytest.mark.parametrize("interleave", [1, 2, 4])
def test_tp2_dcp2_store_load_matches_reference(form, interleave):
    """TP=2, DCP=2 preserves independent reference bytes and matches TP=1, DCP=1."""
    spec = _full_spec(num_kv_heads=1)
    cache = CACHE_BUILDERS[form](spec)
    mappings = [
        _mapping(
            spec,
            cache,
            _ctx(rank, tp=2, dcp=2, pcp=1, interleave=interleave, total=1),
        )
        for rank in range(2)
    ]
    dcp_tokens = _DCP2_TOKENS[interleave]
    pages = [
        _reference_page(form, tokens, (0,), spec.head_size) for tokens in dcp_tokens
    ]
    reference = _reference_page(form, range(8), (0,), spec.head_size)

    _verify_tiling("tp2-dcp2", mappings)
    stored = _assert_round_trip(mappings, pages, reference)

    # Cross-topology byte equivalence with TP=1, DCP=1 holding the same 8 tokens.
    plain_spec = _full_spec(num_kv_heads=1, block_size=8)
    plain_mapping = _mapping(
        plain_spec,
        CACHE_BUILDERS[form](plain_spec),
        _ctx(0, tp=1, dcp=1, total=1),
    )
    assert _load_one(plain_mapping, stored) == reference
    plain_stored = _store_all([plain_mapping], [reference], len(reference))
    for rank, (mapping, page) in enumerate(zip(mappings, pages)):
        assert _load_one(mapping, plain_stored) == page, f"rank {rank}"


@pytest.mark.parametrize("interleave", [1, 2, 4])
def test_tp2_dcp2_mla_store_load_matches_reference(interleave):
    """MLA TP=2, DCP=2 preserves independent latent bytes and matches TP=1, DCP=1."""
    spec = _mla_spec()
    mappings = [
        _mapping(spec, None, _ctx(rank, tp=2, dcp=2, pcp=1, interleave=interleave))
        for rank in range(2)
    ]

    def mla_page(tokens) -> bytes:
        return bytes(
            (32 * token + dim) % 256
            for token in tokens
            for dim in range(spec.head_size)
        )

    pages = [mla_page(tokens) for tokens in _DCP2_TOKENS[interleave]]
    reference = mla_page(range(8))

    _verify_tiling("tp2-dcp2-mla", mappings)
    stored = _assert_round_trip(mappings, pages, reference)

    plain_mapping = _mapping(_mla_spec(block_size=8), None, _ctx(0, tp=1, dcp=1))
    assert _load_one(plain_mapping, stored) == reference
    plain_stored = _store_all([plain_mapping], [reference], len(reference))
    for rank, (mapping, page) in enumerate(zip(mappings, pages)):
        assert _load_one(mapping, plain_stored) == page, f"rank {rank}"


@pytest.mark.parametrize("form", sorted(CACHE_BUILDERS))
@pytest.mark.parametrize("interleave", [1, 2])
def test_tp4_dcp2_head_sharded_store_load_matches_reference(form, interleave):
    """TP head sharding and DCP token sharding compose against reference bytes."""
    spec = _full_spec(num_kv_heads=1)
    cache = CACHE_BUILDERS[form](spec)
    mappings = [
        _mapping(
            spec,
            cache,
            _ctx(rank, tp=4, dcp=2, pcp=1, interleave=interleave, total=2),
        )
        for rank in range(4)
    ]
    dcp_tokens = _DCP2_TOKENS[interleave]
    # Rank order: (head 0, cp 0), (head 0, cp 1), (head 1, cp 0), (head 1, cp 1).
    rank_coordinates = (
        (dcp_tokens[0], (0,)),
        (dcp_tokens[1], (0,)),
        (dcp_tokens[0], (1,)),
        (dcp_tokens[1], (1,)),
    )
    pages = [
        _reference_page(form, tokens, heads, spec.head_size)
        for tokens, heads in rank_coordinates
    ]
    reference = _reference_page(form, range(8), (0, 1), spec.head_size)

    _verify_tiling("tp4-dcp2-sharded", mappings)
    stored = _assert_round_trip(mappings, pages, reference)

    # Cross-topology equivalence with TP=2, DCP=1 (8-token blocks, 2 total heads).
    tp2_spec = _full_spec(num_kv_heads=1, block_size=8)
    tp2_cache = CACHE_BUILDERS[form](tp2_spec)
    tp2_mappings = [
        _mapping(tp2_spec, tp2_cache, _ctx(rank, tp=2, dcp=1, total=2))
        for rank in range(2)
    ]
    tp2_expected = [
        _reference_page(form, range(8), (rank,), spec.head_size) for rank in range(2)
    ]
    tp2_pages = [_load_one(m, stored) for m in tp2_mappings]
    assert tp2_pages == tp2_expected
    assert _store_all(tp2_mappings, tp2_expected, len(reference)) == reference


@pytest.mark.parametrize("form", sorted(CACHE_BUILDERS))
@pytest.mark.parametrize("interleave", [1, 2])
def test_tp4_dcp2_residual_replicas_rotate_writers_against_reference(form, interleave):
    """Residual KV replicas under DCP rotate block writers without corrupting bytes."""
    spec = _full_spec(num_kv_heads=1)
    cache = CACHE_BUILDERS[form](spec)
    mappings = [
        _mapping(
            spec,
            cache,
            _ctx(rank, tp=4, dcp=2, pcp=1, interleave=interleave, total=1),
        )
        for rank in range(4)
    ]
    dcp_tokens = _DCP2_TOKENS[interleave]
    # Ranks 0,2 hold cp_rank 0; ranks 1,3 hold cp_rank 1.
    pages = [
        _reference_page(form, dcp_tokens[rank % 2], (0,), spec.head_size)
        for rank in range(4)
    ]
    reference = _reference_page(form, range(8), (0,), spec.head_size)

    _verify_tiling("tp4-dcp2-replicas", mappings)
    assert [m.is_writer(0) for m in mappings] == [True, True, False, False]
    assert [m.is_writer(1) for m in mappings] == [False, False, True, True]

    for block_id in (0, 1):
        _assert_round_trip(mappings, pages, reference, num_writers=2, block_id=block_id)


def test_cp_round_trip():
    # tp=4 / dcp=2 / 2 KV heads: 4 workers jointly hold one canonical page
    spec = _full_spec(num_kv_heads=1)
    cache = _split_nhd_cache(spec)
    mappings = [
        _mapping(spec, cache, _ctx(rank, tp=4, dcp=2, total=2)) for rank in range(4)
    ]
    reference = bytes((3 + 17 * i) % 256 for i in range(2048))
    pages = [_load_one(m, reference) for m in mappings]
    assert _store_all(mappings, pages, 2048) == reference


def test_replica_rotation_round_trip():
    """Whichever replica a block elects reproduces the same canonical page."""
    spec = _mla_spec()
    mappings = [_mapping(spec, None, _ctx(rank, tp=2)) for rank in range(2)]
    reference = bytes((5 + 11 * i) % 256 for i in range(256))
    pages = [_load_one(m, reference) for m in mappings]
    for block_id in (0, 1):
        assert _store_all(mappings, pages, 256, block_id) == reference


# ---------------------------------------------------------------------------
# Fail-closed gates
# ---------------------------------------------------------------------------


def test_fail_closed_cases():
    spec = _full_spec()
    nhd = _split_nhd_cache(spec)
    # Spec heads inconsistent with total heads / tp
    assert _try_mapping(spec, nhd, _ctx(0, tp=4, total=2)) is None
    # tp not divisible by total KV heads
    one_head = _full_spec(num_kv_heads=1)
    assert (
        _try_mapping(one_head, _split_nhd_cache(one_head), _ctx(0, tp=3, total=2))
        is None
    )
    # Exact-type and max_tp_shards gates only restrict Mamba configs; pure
    # attention keeps upstream certification behavior.
    one_head_cache = _split_nhd_cache(one_head)
    custom_attn = _CustomAttentionSpec(
        block_size=4, num_kv_heads=1, head_size=64, dtype=torch.int8
    )
    for gated_spec in (replace(one_head, max_tp_shards=1), custom_attn):
        assert (
            _try_mapping(gated_spec, one_head_cache, _ctx(0, tp=4, total=2)) is not None
        )
        assert (
            _try_mapping(
                gated_spec,
                one_head_cache,
                replace(_ctx(0, tp=4, total=2), has_mamba=True),
            )
            is None
        )
    # DCP wider than the KV replication factor (tokens would shard across
    # ranks holding different heads)
    assert _try_mapping(spec, nhd, _ctx(0, tp=4, dcp=2)) is None
    # Interleave must divide the block size
    assert _try_mapping(spec, nhd, _ctx(0, tp=2, dcp=2, interleave=3, total=2)) is None
    # Unsharded attention layers (e.g. draft layers) fail closed under DCP > 1
    unsharded = _full_spec(num_kv_heads=1, dcp_sharded=False)
    unsharded_nhd = _split_nhd_cache(unsharded)
    assert _try_mapping(unsharded, unsharded_nhd, _ctx(0, tp=2, dcp=2, total=1)) is None
    assert (
        _try_mapping(unsharded, unsharded_nhd, _ctx(0, tp=1, dcp=1, total=1))
        is not None
    )
    # Per-token-head scales are packed with the data
    quant_spec = _full_spec(kv_quant_mode=KVQuantMode.FP8_PER_TOKEN_HEAD)
    assert _try_mapping(quant_spec, _split_nhd_cache(quant_spec), _ctx(0, tp=4)) is None
    # Compressed MLA slots are not 1:1 with tokens
    assert (
        _try_mapping(_mla_spec(tokens_per_state=2), None, _ctx(0, tp=2, dcp=2)) is None
    )
    # Sparse indexer and aligned DSv4 MLA pages are not uniform token rows under CP
    indexer_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=132,
        dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    assert _try_mapping(indexer_spec, None, _ctx(0, tp=2, dcp=2)) is None
    aligned_unpadded = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=132,
        dtype=torch.uint8,
        alignment=512,
    )
    assert aligned_unpadded.page_size_bytes == aligned_unpadded.real_page_size_bytes
    assert _try_mapping(aligned_unpadded, None, _ctx(0, tp=2, dcp=2)) is None
    # Padded MLA remains portable at DCP=1, fails closed under DCP > 1
    padded_mla = _mla_spec(alignment=512)
    assert padded_mla.page_size_bytes != padded_mla.real_page_size_bytes
    assert _try_mapping(padded_mla, None, _ctx(0, tp=2, dcp=1)) is not None
    assert _try_mapping(padded_mla, None, _ctx(0, tp=2, dcp=2)) is None
    # Sliding-window MLA fails closed on manager class
    assert (
        certify_canonical_layer(
            _mla_spec(), SlidingWindowManager, tp_size=2, dcp_size=1
        )
        is None
    )
    # Split kernel blocks cannot represent a single GQA page.
    kernel_split_spec = _full_spec(block_stride_alignment=MultipleOf(2))
    assert _try_mapping(kernel_split_spec, nhd, _ctx(0, tp=4)) is None
    unsplit_spec = _full_spec(block_stride_alignment=MultipleOf(8))
    assert _try_mapping(unsplit_spec, nhd, _ctx(0, tp=4)) is not None
    # Unrecognized physical layouts
    swapped = torch.zeros(
        NUM_BLOCKS,
        spec.block_size,
        2,
        spec.num_kv_heads,
        spec.head_size,
        dtype=torch.int8,
    ).permute(0, 2, 1, 3, 4)
    assert _try_mapping(spec, swapped, _ctx(0, tp=4)) is None
    # Non-attention specs
    assert _try_mapping(KVCacheSpec(block_size=4), None, _ctx(0, tp=4, total=8)) is None
    # Split K/V head-slot layouts (e.g. B12x with num_head_slots=2) match
    # packed HND's 4D shape (B, 2, N, 2*D) whenever num_kv_heads == 2, even
    # though dim 1 indexes K vs V planes rather than KV heads.
    split_slot_spec = AttentionSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.int8,
        num_head_slots=2,
        state_content_bytes=2 * 64,
    )
    split_slot_cache = torch.zeros(NUM_BLOCKS, 2, 4, 2 * 64, dtype=torch.int8)
    assert (
        _try_mapping(split_slot_spec, split_slot_cache, _ctx(0, tp=4, total=8)) is None
    )
    # Custom num_head_slots alone (with default state_content_bytes=None) must
    # also fail closed.
    slot_only_spec = AttentionSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.int8,
        num_head_slots=2,
    )
    assert (
        _try_mapping(slot_only_spec, split_slot_cache, _ctx(0, tp=4, total=8)) is None
    )
    # Custom packed state_content_bytes must also fail closed.
    custom_content_spec = AttentionSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.int8,
        state_content_bytes=2 * 64,
    )
    assert (
        _try_mapping(custom_content_spec, _packed_hnd_cache(spec), _ctx(0, tp=4))
        is None
    )
    # Asymmetric K/V head sizes (e.g. MiMo-V2-Flash with K=192, V=128) must
    # also fail closed.
    asym_kv_spec = AttentionSpec(
        block_size=4,
        num_kv_heads=2,
        head_size=192,
        head_size_v=128,
        dtype=torch.int8,
    )
    asym_kv_cache = torch.zeros(NUM_BLOCKS, 2, 4, 192 + 128, dtype=torch.int8)
    assert _try_mapping(asym_kv_spec, asym_kv_cache, _ctx(0, tp=4, total=8)) is None
    asym_kv_packed_cache = torch.zeros(NUM_BLOCKS, 2, 4, 2 * 192, dtype=torch.int8)
    assert (
        _try_mapping(asym_kv_spec, asym_kv_packed_cache, _ctx(0, tp=4, total=8)) is None
    )


def test_opaque_fallback_places_page_whole():
    mapping = _opaque_fallback_mapping(1024, 4, 2)
    assert mapping.canonical_page_size_bytes == 4096
    assert not mapping.parallelism_agnostic
    assert _triples(mapping.runs) == [(0, 2048, 1024)]
    assert mapping.num_writers == 1
    _verify_tiling("opaque", [_opaque_fallback_mapping(1024, 4, r) for r in range(4)])


# ---------------------------------------------------------------------------
# derive_canonical_mappings end to end
# ---------------------------------------------------------------------------


def _vllm_config(tp=1, dcp=1, pcp=1, pp=1, interleave=1, total_kv_heads=2):
    config = MagicMock()
    config.lora_config = None
    config.parallel_config.tensor_parallel_size = tp
    config.parallel_config.max_dcp_size = dcp
    config.parallel_config.prefill_context_parallel_size = pcp
    config.parallel_config.cp_kv_cache_interleave_size = interleave
    config.parallel_config.world_size = pp * tp * pcp
    config.parallel_config.rank = 0
    config.model_config.get_total_num_kv_heads.return_value = total_kv_heads
    return config


def _kv_cache_config(groups):
    config = MagicMock()
    config.kv_cache_groups = groups
    config.num_blocks = NUM_BLOCKS
    return config


def test_derive_mixed_model_with_dcp():
    attn_spec = _full_spec(num_kv_heads=1)
    mla_spec = _mla_spec()
    quant_spec = _full_spec(
        num_kv_heads=1, kv_quant_mode=KVQuantMode.FP8_PER_TOKEN_HEAD
    )
    kv_cache_config = _kv_cache_config(
        [
            make_kv_cache_group(["attn"], attn_spec),
            make_kv_cache_group(["mla"], mla_spec),
            make_kv_cache_group(["quant"], quant_spec),
        ]
    )
    kv_caches = {
        "attn": _split_nhd_cache(attn_spec),
        "quant": _split_nhd_cache(quant_spec),
    }
    mappings = derive_canonical_mappings(
        _vllm_config(tp=4, dcp=2, total_kv_heads=2), kv_cache_config, kv_caches
    )
    assert set(mappings) == {"attn", "mla", "quant"}
    assert mappings["attn"].parallelism_agnostic
    assert mappings["mla"].parallelism_agnostic
    assert mappings["attn"].runs
    # Uncertifiable layers degrade to an opaque page, never disappear
    assert not mappings["quant"].parallelism_agnostic
    assert (
        mappings["quant"].canonical_page_size_bytes
        == 4 * quant_spec.unpadded_page_size_bytes
    )


def test_derive_refuses_foreign_worker_groups():
    attn_spec = _full_spec()
    kv_cache_config = _kv_cache_config([make_kv_cache_group(["attn"], attn_spec)])
    kv_caches = {"attn": _split_nhd_cache(attn_spec)}
    assert (
        derive_canonical_mappings(
            _vllm_config(tp=2, pp=2, total_kv_heads=4), kv_cache_config, kv_caches
        )
        == {}
    )


def test_mla_validates_tensor_view_shape_and_strides():
    """Packed and kernel-block-split unpadded MLA views certify, while
    non-contiguous or list views fail closed."""
    spec = _mla_spec()
    page = spec.real_page_size_bytes
    packed_buf = torch.zeros(NUM_BLOCKS * 2 * page, dtype=torch.int8)
    packed_view = packed_buf.as_strided(
        (NUM_BLOCKS, 1, spec.block_size, spec.head_size),
        (2 * page, page, spec.head_size, 1),
    )
    mapping = _try_mapping(spec, packed_view, _ctx(0, tp=2))
    assert mapping is not None
    assert mapping.parallelism_agnostic
    assert mapping.canonical_page_size_bytes == page

    # Contiguous kernel-block-split unpadded pages stay one contiguous span.
    split_view = torch.zeros(
        NUM_BLOCKS * 2, 1, spec.block_size // 2, spec.head_size, dtype=torch.int8
    )
    split_mapping = _try_mapping(spec, split_view, _ctx(0, tp=2))
    assert split_mapping == mapping

    # Non-contiguous split kernel blocks (stride gap between kernel blocks) fail closed.
    split_gapped = torch.zeros(
        NUM_BLOCKS * 2, 2, spec.block_size // 2, spec.head_size, dtype=torch.int8
    )[:, :1]
    assert _try_mapping(spec, split_gapped, _ctx(0, tp=2)) is None

    # Non-contiguous inner token stride or list views fail closed.
    gapped = torch.zeros(
        NUM_BLOCKS, 1, spec.block_size, spec.head_size * 2, dtype=torch.int8
    )[:, :, :, : spec.head_size]
    assert _try_mapping(spec, gapped, _ctx(0, tp=2)) is None
    assert _try_mapping(spec, [packed_view], _ctx(0, tp=2)) is None


@pytest.mark.parametrize("form", ["split_nhd", "split_hnd"])
def test_copy_planner_dcp_writer_rotation_and_cross_interleave_reload(form):
    """CopyPlanner filters poisoned non-writers under TP=4, DCP=2 (interleave=2)
    and reloads exact reference shards at TP=1, DCP=1 and TP=2, DCP=2 (interleave=1)."""

    def run_planner(planner: CopyPlanner, dev_tensor: torch.Tensor, mapping, cpu_ids):
        page = mapping.local_page_size_bytes
        kv_caches = CanonicalKVCaches(
            tensors=[CanonicalKVCacheTensor(tensor=dev_tensor, page_size_bytes=page)],
            group_data_refs=[
                [
                    CanonicalKVCacheRef(
                        tensor_idx=0, page_size_bytes=page, mapping=mapping
                    )
                ]
            ],
        )
        gpu_spec = GPULoadStoreSpec([0, 1], group_sizes=(2,), block_indices=(0,))
        device_ptrs = resolve_device_pointers(gpu_spec, kv_caches)
        cap = planner._estimate_max_copy_ops(device_ptrs.group_block_counts)
        src = np.empty(cap, dtype=np.uint64)
        dst = np.empty(cap, dtype=np.uint64)
        sizes = np.empty(cap, dtype=np.int64)
        n_ops, _ = planner._fill_ops(
            device_ptrs, CPULoadStoreSpec(cpu_ids), src, dst, sizes
        )
        for s, d, n in zip(src[:n_ops], dst[:n_ops], sizes[:n_ops], strict=True):
            ctypes.memmove(int(d), int(s), int(n))

    writer_spec = _full_spec(num_kv_heads=1, block_size=4)
    writer_group = [make_kv_cache_group(["attn"], writer_spec)]
    canon_refs = [
        _reference_page(form, range(b * 8, (b + 1) * 8), (0,), writer_spec.head_size)
        for b in range(2)
    ]
    assert canon_refs[0] != canon_refs[1]
    canon_bytes = len(canon_refs[0])
    cpu_buffer = torch.zeros((4, canon_bytes), dtype=torch.int8)
    cpu_ids = [2, 1]  # even page id -> writer group 0; odd page id -> writer group 1

    for rank in range(4):
        cfg = _vllm_config(tp=4, dcp=2, interleave=2, total_kv_heads=1)
        cfg.parallel_config.rank = rank
        raw_cache = CACHE_BUILDERS[form](writer_spec)
        mapping = derive_canonical_mappings(
            cfg, _kv_cache_config(writer_group), {"attn": raw_cache}
        )["attn"]
        assert mapping.parallelism_agnostic and mapping.num_writers == 2

        tokens = _DCP2_TOKENS[2][rank % 2]
        dev_pages = torch.empty((2, mapping.local_page_size_bytes), dtype=torch.int8)
        for blk_idx, cpu_id in enumerate(cpu_ids):
            if mapping.is_writer(cpu_id):
                payload = _reference_page(
                    form, [b + blk_idx * 8 for b in tokens], (0,), writer_spec.head_size
                )
            else:
                payload = bytes([0xFF] * mapping.local_page_size_bytes)
            dev_pages[blk_idx] = torch.frombuffer(bytearray(payload), dtype=torch.int8)

        planner = CopyPlanner(
            cpu_rows=[TensorRows.of(cpu_buffer)],
            blocks_per_chunk=1,
            layer_refs_per_group=[
                [
                    CanonicalKVCacheRef(
                        tensor_idx=0,
                        page_size_bytes=mapping.local_page_size_bytes,
                        mapping=mapping,
                    )
                ]
            ],
            device_to_cpu=True,
            canonical_layout=True,
        )
        run_planner(planner, dev_pages, mapping, cpu_ids)

    assert bytes(cpu_buffer[2].numpy()) == canon_refs[0]
    assert bytes(cpu_buffer[1].numpy()) == canon_refs[1]

    # Reload into TP=1, DCP=1 (8-token blocks) and TP=2, DCP=2 with interleave=1.
    for tp, dcp, interleave, bs in ((1, 1, 1, 8), (2, 2, 1, 4)):
        r_spec = _full_spec(num_kv_heads=1, block_size=bs)
        r_group = [make_kv_cache_group(["attn"], r_spec)]
        for rank in range(tp):
            r_cfg = _vllm_config(
                tp=tp, dcp=dcp, interleave=interleave, total_kv_heads=1
            )
            r_cfg.parallel_config.rank = rank
            r_mapping = derive_canonical_mappings(
                r_cfg,
                _kv_cache_config(r_group),
                {"attn": CACHE_BUILDERS[form](r_spec)},
            )["attn"]
            out_dev = torch.zeros(
                (2, r_mapping.local_page_size_bytes), dtype=torch.int8
            )
            load_planner = CopyPlanner(
                cpu_rows=[TensorRows.of(cpu_buffer)],
                blocks_per_chunk=1,
                layer_refs_per_group=[
                    [
                        CanonicalKVCacheRef(
                            tensor_idx=0,
                            page_size_bytes=r_mapping.local_page_size_bytes,
                            mapping=r_mapping,
                        )
                    ]
                ],
                device_to_cpu=False,
                canonical_layout=True,
            )
            run_planner(load_planner, out_dev, r_mapping, cpu_ids)
            tok_seq = range(8) if dcp == 1 else _DCP2_TOKENS[1][rank]
            for blk_idx in range(2):
                exp = _reference_page(
                    form, [t + blk_idx * 8 for t in tok_seq], (0,), r_spec.head_size
                )
                assert bytes(out_dev[blk_idx].numpy()) == exp


def test_dsa_indexer_split_key_scale_physical_layout_under_tp_and_dcp():
    """DSA indexer packs `[K_0..K_{bs-1}][S_0..S_{bs-1}]` (128B key + 4B scale).
    Cross-TP at DCP=1 preserves the split layout whole, while DCP>1 fails closed
    to per-rank opaque storage instead of interleaving 132B rows."""

    def build_indexer_page(tokens) -> bytes:
        k_section = b"".join(
            bytes((17 * tok + d) % 251 for d in range(128)) for tok in tokens
        )
        s_section = b"".join(
            bytes((131 + 29 * tok + s) % 251 for s in range(4)) for tok in tokens
        )
        return k_section + s_section

    def make_indexer_spec(block_size: int) -> MLAAttentionSpec:
        return MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=132,
            dtype=torch.uint8,
            cache_role=SparseCacheRole.INDEXER,
        )

    # DCP=1: whole-block page is TP-replicated and portable across TP=2 -> TP=1.
    dcp1_spec = make_indexer_spec(64)
    dcp1_page = build_indexer_page(range(64))
    tp2_dcp1 = [_mapping(dcp1_spec, None, _ctx(r, tp=2, dcp=1)) for r in range(2)]
    tp1_dcp1 = _mapping(dcp1_spec, None, _ctx(0, tp=1, dcp=1))
    assert all(m.parallelism_agnostic for m in tp2_dcp1)
    stored_dcp1 = _store_all(tp2_dcp1, [dcp1_page, dcp1_page], len(dcp1_page))
    assert stored_dcp1 == dcp1_page
    assert _load_one(tp1_dcp1, stored_dcp1) == dcp1_page

    # DCP=2: _layer_mapping refuses token-row interleaving; derive_canonical_mappings
    # falls back to non-portable opaque per-rank pages that preserve [K][S] intact.
    dcp2_spec = make_indexer_spec(64)
    dcp2_group = [make_kv_cache_group(["idx"], dcp2_spec)]
    dcp2_pages = [build_indexer_page(range(r, 128, 2)) for r in range(2)]
    dcp2_mappings = []
    for rank in range(2):
        cfg = _vllm_config(tp=2, dcp=2, total_kv_heads=1)
        cfg.parallel_config.rank = rank
        m = derive_canonical_mappings(cfg, _kv_cache_config(dcp2_group), {})["idx"]
        assert not m.parallelism_agnostic
        dcp2_mappings.append(m)
    opaque_stored = _store_all(
        dcp2_mappings, dcp2_pages, dcp2_mappings[0].canonical_page_size_bytes
    )
    for rank in range(2):
        assert _load_one(dcp2_mappings[rank], opaque_stored) == dcp2_pages[rank]
