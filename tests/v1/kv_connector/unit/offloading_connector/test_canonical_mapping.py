# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from unittest.mock import MagicMock

import pytest
import torch
from transformers import FalconH1Config

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    mamba_layer,
    sliding_window_layer,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    _layer_mapping,
    _mamba2_mapping,
    _opaque_fallback_mapping,
    _RankContext,
    _verify_tiling,
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    _replicated_bc_layout,
    build_offloading_config,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    create_conv_temporal_state_spec,
)
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    KVCacheTensor,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, CanonicalPageMapping, CopyRun
from vllm.v1.kv_offload.cpu.worker import _build_copy_plan

NUM_BLOCKS = 3


@pytest.mark.parametrize("source_tp", [1, 2])
def test_replicated_mamba2_file_page(source_tp, ds_conv_layout):
    """The two native B/C copies consume one pair of regions on disk."""
    heads, dim, state, rows = 4, 2, 4, 3
    hf = FalconH1Config(
        hidden_size=16,
        num_attention_heads=4,
        mamba_n_heads=heads,
        mamba_d_ssm=heads * dim,
        mamba_d_head=dim,
        mamba_d_state=state,
        mamba_d_conv=rows + 1,
        mamba_n_groups=1,
        num_key_value_heads=2,
    )
    x = torch.arange(heads * dim * rows, dtype=torch.bfloat16).reshape(-1, rows)
    b = (torch.arange(state * rows, dtype=torch.bfloat16) + 50).reshape(-1, rows)
    c = b + 30
    ssm = torch.arange(heads * dim * state, dtype=torch.float32).reshape(
        heads, dim, state
    )

    def native(tp, rank):
        parts = (x.chunk(tp)[rank], b, c, ssm.chunk(tp)[rank])
        return torch.cat([v.view(torch.int8).flatten() for v in parts])

    expected = native(1, 0)
    disk = torch.full_like(expected, -1)
    formats = []
    for store, tp in ((True, source_tp), (False, 3 - source_tp)):
        attn = AttentionSpec(
            block_size=16, num_kv_heads=2 // tp, head_size=4, dtype=torch.bfloat16
        )
        layer = mamba_layer(
            block_size=16,
            shapes=(
                ((heads // tp) * dim + 2 * state, rows),
                (heads // tp, dim, state),
            ),
            dtypes=(x.dtype, ssm.dtype),
            page_size_padded=attn.page_size_bytes,
            enable_prefix_caching=True,
        )
        assert isinstance(layer.spec, MambaSpec)
        spec = create_conv_temporal_state_spec(
            layer.spec, {"x": (heads // tp) * dim, "B": state, "C": state}
        )
        layer = replace(layer, spec=spec)
        page = spec.page_size_bytes
        groups = [
            make_kv_cache_group(["a"], attn),
            make_kv_cache_group(["m"], layer),
        ]
        allocs = [
            KVCacheTensor(NUM_BLOCKS * page, g.layer_names, NUM_BLOCKS * page, page)
            for g in groups
        ]
        cache = KVCacheConfig(
            num_blocks=NUM_BLOCKS, kv_cache_groups=groups, kv_cache_tensors=allocs
        )
        fmt = _replicated_bc_layout(hf, cache, tp)
        # Scheduler KVCacheConfig leaves kv_cache_tensors empty.
        assert _replicated_bc_layout(hf, replace(cache, kv_cache_tensors=[]), tp) == fmt
        formats.append(fmt)
        # With TP2, a genuinely sharded two-group model has the same local shape.
        other = FalconH1Config(**{**hf.to_dict(), "mamba_n_groups": 2})
        assert _replicated_bc_layout(other, cache, tp) is None
        mappings = []
        for rank in range(tp):
            storage = torch.full((NUM_BLOCKS, page), -9, dtype=torch.int8)
            local = storage[:, : spec.real_page_size_bytes].unsqueeze(1).unsqueeze(1)
            mapping = _mamba2_mapping(spec, local, NUM_BLOCKS, _ctx(rank, tp))
            assert mapping is not None
            mappings.append(mapping)
            plan = _build_copy_plan(
                CanonicalKVCacheRef(0, spec.real_page_size_bytes, mapping), store
            )
            reference = native(tp, rank)
            if store:
                storage[1, : len(reference)] = reference
            src, dst = (storage[1], disk) if store else (disk, storage[1])
            for a, z, n in zip(
                plan.frag_offsets_src, plan.frag_offsets_dst, plan.frag_sizes
            ):
                a, z, n = int(a), int(z), int(n)
                dst[z : z + n] = src[a : a + n]
            if not store:
                assert torch.equal(storage[1, : len(reference)], reference)
                assert (storage[1, len(reference) :] == -9).all()
        _verify_tiling("m", mappings)
        assert torch.equal(disk, expected)
    assert formats[0] is not None and formats[0] == formats[1]


def test_mamba2_canonical_fs_config_gates(ds_conv_layout):
    """Sharing requires DP=1 and only fs secondary tiers under TieringOffloadingSpec."""
    heads, dim, state, rows = 4, 2, 4, 3
    hf = FalconH1Config(
        hidden_size=16,
        num_attention_heads=4,
        mamba_n_heads=heads,
        mamba_d_ssm=heads * dim,
        mamba_d_head=dim,
        mamba_d_state=state,
        mamba_d_conv=rows + 1,
        mamba_n_groups=1,
        num_key_value_heads=2,
    )

    def make_vllm_cfg(tp: int, dp: int, tiers: list[dict[str, str]]):
        cfg = MagicMock()
        cfg.model_config.model = "falcon-h1"
        cfg.model_config.dtype = torch.bfloat16
        cfg.model_config.max_model_len = 256
        cfg.model_config.hf_text_config = hf
        cfg.model_config.quantization = None
        cfg.model_config.use_mla = False
        cfg.model_config.get_total_num_kv_heads.return_value = 2
        cfg.cache_config.block_size = 16
        cfg.cache_config.prefix_match_unit = None
        cfg.cache_config.cache_dtype = "auto"
        cfg.cache_config.kv_cache_layout = "LBNHC"
        cfg.cache_config.enable_prefix_caching = True
        cfg.cache_config.use_replayssm = False
        cfg.speculative_config = None
        cfg.attention_config.hisparse_config = None
        cfg.kv_events_config = None
        cfg.kv_transfer_config.engine_id = "eng"
        cfg.kv_transfer_config.kv_connector_extra_config = {
            "spec_name": "TieringOffloadingSpec",
            "canonical_layout": True,
            "secondary_tiers": tiers,
        }
        cfg.parallel_config.tensor_parallel_size = tp
        cfg.parallel_config.pipeline_parallel_size = 1
        cfg.parallel_config.prefill_context_parallel_size = 1
        cfg.parallel_config.decode_context_parallel_size = 1
        cfg.parallel_config.cp_kv_cache_interleave_size = 1
        cfg.parallel_config.data_parallel_size = dp
        cfg.parallel_config.data_parallel_index = 0
        cfg.parallel_config.data_parallel_rank_local = 0
        cfg.parallel_config.nnodes_within_dp = 1
        cfg.parallel_config.rank = 0
        cfg.parallel_config.world_size = tp
        cfg.parallel_config.local_world_size = tp
        cfg.parallel_config.distributed_executor_backend = "mp"
        return cfg

    def make_kv_cfg(tp: int, *, scheduler: bool):
        attn = AttentionSpec(
            block_size=16, num_kv_heads=2 // tp, head_size=4, dtype=torch.bfloat16
        )
        layer = mamba_layer(
            block_size=16,
            shapes=(
                ((heads // tp) * dim + 2 * state, rows),
                (heads // tp, dim, state),
            ),
            dtypes=(torch.bfloat16, torch.float32),
            page_size_padded=attn.page_size_bytes,
            enable_prefix_caching=True,
        )
        assert isinstance(layer.spec, MambaSpec)
        layer = replace(
            layer,
            spec=create_conv_temporal_state_spec(
                layer.spec, {"x": (heads // tp) * dim, "B": state, "C": state}
            ),
        )
        groups = [
            make_kv_cache_group(["a"], attn),
            make_kv_cache_group(["m"], layer),
        ]
        page = attn.page_size_bytes
        allocs = (
            []
            if scheduler
            else [
                KVCacheTensor(NUM_BLOCKS * page, g.layer_names, NUM_BLOCKS * page, page)
                for g in groups
            ]
        )
        from vllm.v1.kv_cache_interface import KVCacheStage

        return KVCacheConfig(
            num_blocks=NUM_BLOCKS,
            kv_cache_groups=groups,
            kv_cache_tensors=allocs,
            pipeline_stages=(
                KVCacheStage(bytes_per_block=page, layers=frozenset({"a", "m"})),
            ),
        )

    fs_only = [{"type": "fs", "root_dir": "/tmp/kv"}]
    tp1_sched = build_offloading_config(
        make_vllm_cfg(1, 1, fs_only), make_kv_cfg(1, scheduler=True)
    )
    tp2_sched = build_offloading_config(
        make_vllm_cfg(2, 1, fs_only), make_kv_cfg(2, scheduler=True)
    )
    tp2_worker = build_offloading_config(
        make_vllm_cfg(2, 1, fs_only), make_kv_cfg(2, scheduler=False)
    )
    assert tp1_sched.parallel.is_parallelism_agnostic
    assert tp2_sched.parallel.is_parallelism_agnostic
    assert tp2_worker.parallel.is_parallelism_agnostic
    assert (
        tp1_sched.mamba2_format == tp2_sched.mamba2_format == tp2_worker.mamba2_format
    )

    # DP>1 keeps TP1 and TP2 in separate namespaces even on one node.
    dp2 = build_offloading_config(
        make_vllm_cfg(2, 2, fs_only), make_kv_cfg(2, scheduler=True)
    )
    assert not dp2.parallel.is_parallelism_agnostic
    assert dp2.mamba2_format is None

    # Non-fs secondary tiers disable cross-TP sharing.
    mixed = build_offloading_config(
        make_vllm_cfg(2, 1, [*fs_only, {"type": "p2p"}]),
        make_kv_cfg(2, scheduler=True),
    )
    assert not mixed.parallel.is_parallelism_agnostic
    assert mixed.mamba2_format is None

    # Worker registration validates overlaid slots and views fail-closed.
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingConnectorWorker,
    )
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
    from vllm.v1.worker.utils import allocate_kv_cache

    def register_worker(tp: int, kv_cfg: KVCacheConfig, views):
        vllm_cfg = make_vllm_cfg(tp, 1, fs_only)
        spec = MagicMock(spec=TieringOffloadingSpec)
        spec.replicated_layout = False
        spec.async_init = False
        spec.config = build_offloading_config(vllm_cfg, kv_cfg)
        assert spec.config.mamba2_format == tp1_sched.mamba2_format
        spec.get_worker.side_effect = lambda kc: (
            TieringOffloadingSpec._validate_canonical_refs(spec, kc) or MagicMock()
        )
        OffloadingConnectorWorker(spec, vllm_cfg, kv_cfg).register_kv_caches(views)

    cpu = torch.device("cpu")
    tp2_kv = make_kv_cfg(2, scheduler=False)
    ext_kv = replace(
        tp2_kv,
        kv_cache_tensors=[
            replace(a, layers=[n]) for a in tp2_kv.kv_cache_tensors for n in a.layers
        ],
    )
    register_worker(
        2,
        ext_kv,
        allocate_kv_cache(
            ext_kv,
            cpu,
            KVCacheLayout.LBNHC,
            allocate=lambda n: torch.zeros(n, dtype=torch.uint8),
        ),
    )
    with pytest.raises(RuntimeError, match="parallelism-agnostic"):
        register_worker(2, tp2_kv, allocate_kv_cache(tp2_kv, cpu, KVCacheLayout.LBHNC))

    a0, a1 = tp2_kv.kv_cache_tensors
    shifted_kv = replace(
        tp2_kv,
        kv_cache_tensors=[
            replace(a0, size=a0.size + 4),
            replace(a1, size=a1.size + 4, offset=4),
        ],
    )
    with pytest.raises(ValueError, match="overlaid layer slots"):
        register_worker(
            2, shifted_kv, allocate_kv_cache(shifted_kv, cpu, KVCacheLayout.LBNHC)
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


def _full_spec(num_kv_heads: int = 2, **kwargs) -> AttentionSpec:
    # block_size=4, head_dim=64, int8
    return TritonAttentionBackend.customize_spec(
        AttentionSpec(
            block_size=4,
            num_kv_heads=num_kv_heads,
            head_size=64,
            dtype=torch.int8,
            **kwargs,
        )
    )


def _mla_spec(**kwargs) -> MLAAttentionSpec:
    # page = 4 * 64 = 256B, one 64B latent row per token
    return MLAAttentionSpec(
        block_size=4, num_kv_heads=1, head_size=64, dtype=torch.int8, **kwargs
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
    assert not per_rank[0].parallelism_agnostic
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
    _verify_tiling("pcp", per_rank)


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
        (32 * token + 8 * head + 4 * kv + dim) % 256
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
    # DCP wider than the KV replication factor (tokens would shard across
    # ranks holding different heads)
    assert _try_mapping(spec, nhd, _ctx(0, tp=4, dcp=2)) is None
    # Interleave must divide the block size
    assert _try_mapping(spec, nhd, _ctx(0, tp=2, dcp=2, interleave=3, total=2)) is None
    # Per-token-head scales are packed with the data
    quant_spec = _full_spec(kv_quant_mode=KVQuantMode.FP8_PER_TOKEN_HEAD)
    assert _try_mapping(quant_spec, _split_nhd_cache(quant_spec), _ctx(0, tp=4)) is None
    # Compressed MLA slots are not 1:1 with tokens
    assert (
        _try_mapping(_mla_spec(tokens_per_state=2), None, _ctx(0, tp=2, dcp=2)) is None
    )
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
    config.parallel_config.tensor_parallel_size = tp
    config.parallel_config.decode_context_parallel_size = dcp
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
    assert not mappings["attn"].parallelism_agnostic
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
