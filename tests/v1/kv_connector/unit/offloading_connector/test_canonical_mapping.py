# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ctypes
from dataclasses import replace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    sliding_window_layer,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    _layer_mapping,
    _opaque_fallback_mapping,
    _RankContext,
    _verify_tiling,
    certify_canonical_layer,
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheTensor,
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
from vllm.v1.kv_offload.cpu.rows import TensorRows
from vllm.v1.kv_offload.cpu.worker import CopyPlanner, _build_copy_plan
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers
from vllm.v1.worker.utils import allocate_kv_cache

NUM_BLOCKS = 3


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


@pytest.mark.parametrize("form", CACHE_BUILDERS)
@pytest.mark.parametrize("tp,total", [(1, 2), (4, 8), (4, 2)])
def test_kernel_blocks_preserve_canonical_bytes(form, tp, total):
    """Kernel splitting must preserve the manager page's portable byte format."""
    spec = _full_spec(num_kv_heads=max(1, total // tp))
    build = CACHE_BUILDERS[form]
    full = build(spec)
    full.copy_(torch.arange(full.numel()).reshape(full.shape).remainder(251))
    kernel = build(replace(spec, block_size=2))
    split = torch.empty_strided(
        (NUM_BLOCKS * 2, *kernel.shape[1:]), kernel.stride(), dtype=kernel.dtype
    )
    for block in range(NUM_BLOCKS):
        for part in range(2):
            split[2 * block + part].copy_(full[block].narrow(1, 2 * part, 2))

    def store(cache, mapping):
        page = cache.as_strided((spec.page_size_bytes,), (1,))
        canonical = torch.zeros(mapping.canonical_page_size_bytes, dtype=cache.dtype)
        for src, dst, size in _triples(mapping.runs):
            canonical[dst : dst + size] = page[src : src + size]
        return canonical

    mappings = []
    for rank in range(tp):
        ctx = _ctx(rank, tp=tp, total=total)
        expected = _mapping(spec, full, ctx)
        actual = _mapping(spec, split, ctx)
        assert actual.parallelism_agnostic == expected.parallelism_agnostic
        assert torch.equal(store(full, expected), store(split, actual))
        mappings.append(actual)
    _verify_tiling("attention", mappings)


@pytest.mark.parametrize("layout_name", ["LBNHC", "LBHNC"])
@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("ratio", [2, 4])
def test_padded_kernel_pages_preserve_payload(layout_name, tp, ratio):
    from tests.v1.attention.utils import dense_kv_cache_views

    spec = _full_spec()
    padded = replace(spec, page_size_padded=spec.page_size_bytes + 128)
    raw = torch.full((NUM_BLOCKS * padded.page_size_bytes,), -73, dtype=spec.dtype)
    (cache,) = dense_kv_cache_views(
        raw,
        padded,
        NUM_BLOCKS,
        1,
        KVCacheLayout[layout_name],
        kernel_block_size=spec.block_size // ratio,
    )
    full = CACHE_BUILDERS["packed_nhd" if layout_name == "LBNHC" else "packed_hnd"](
        spec
    )
    full.copy_(torch.arange(full.numel()).reshape(full.shape).remainder(127))
    for block in range(NUM_BLOCKS):
        for part in range(ratio):
            kernel_bs = spec.block_size // ratio
            cache[ratio * block + part].copy_(
                full[block].narrow(1, kernel_bs * part, kernel_bs)
            )
    payload = spec.page_size_bytes // ratio
    stride = cache.stride(0) * cache.element_size()
    assert stride > payload
    mappings = []
    for rank in range(tp):
        ctx = _ctx(rank, tp=tp)
        mapping = _mapping(padded, cache, ctx)
        expected = _mapping(spec, full, ctx)
        mappings.append(mapping)
        ref = CanonicalKVCacheRef(0, spec.page_size_bytes, mapping)
        store = _build_copy_plan(ref, True)
        load = _build_copy_plan(ref, False)
        restored = torch.full_like(raw, -91)
        for block in range(NUM_BLOCKS):
            canonical = torch.zeros(mapping.canonical_page_size_bytes, dtype=raw.dtype)
            reference = torch.zeros_like(canonical)
            for src, dst, size in _triples(expected.runs):
                reference[dst : dst + size] = full.as_strided(
                    (spec.page_size_bytes,), (1,), block * spec.page_size_bytes
                )[src : src + size]
            for src, dst, size in zip(*(a.tolist() for a in store[:3])):
                canonical[dst : dst + size] = raw[
                    block * padded.page_size_bytes + src : block
                    * padded.page_size_bytes
                    + src
                    + size
                ]
            assert torch.equal(canonical, reference)
            for src, dst, size in zip(*(a.tolist() for a in load[:3])):
                restored[
                    block * padded.page_size_bytes + dst : block
                    * padded.page_size_bytes
                    + dst
                    + size
                ] = canonical[src : src + size]
        for page in range(NUM_BLOCKS * ratio):
            assert torch.equal(
                restored[page * stride : page * stride + payload],
                raw[page * stride : page * stride + payload],
            )
            assert (
                restored[page * stride + payload : (page + 1) * stride] == -91
            ).all()
            assert (raw[page * stride + payload : (page + 1) * stride] == -73).all()
    _verify_tiling("padded_attention", mappings, (ratio, stride))


def test_padded_opaque_tiling_rejects_crossing_padding():
    pages = (2, 64)
    mappings = [_opaque_fallback_mapping(96, 2, r, pages) for r in range(2)]
    _verify_tiling("opaque", mappings, pages)
    # Same byte count, but a contiguous copy includes 16 bytes of padding.
    mappings[1] = _opaque_fallback_mapping(96, 2, 1)
    with pytest.raises(AssertionError, match="local page"):
        _verify_tiling("opaque", mappings, pages)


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
    stored = _store_all(mappings, pages, len(reference))
    assert stored == reference
    for rank, (mapping, page) in enumerate(zip(mappings, pages)):
        assert mapping.canonical_page_size_bytes == len(reference)
        assert mapping.local_page_size_bytes == len(page)
        assert mapping.num_writers == 1
        assert mapping.parallelism_agnostic
        assert _load_one(mapping, stored) == page, f"rank {rank}"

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
    stored = _store_all(mappings, pages, len(reference))
    assert stored == reference
    for rank, (mapping, page) in enumerate(zip(mappings, pages)):
        assert mapping.canonical_page_size_bytes == len(reference)
        assert mapping.local_page_size_bytes == len(page)
        assert mapping.num_writers == 1
        assert mapping.parallelism_agnostic
        assert _load_one(mapping, stored) == page, f"rank {rank}"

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
    stored = _store_all(mappings, pages, len(reference))
    assert stored == reference
    for rank, (mapping, page) in enumerate(zip(mappings, pages)):
        assert mapping.canonical_page_size_bytes == len(reference)
        assert mapping.local_page_size_bytes == len(page)
        assert mapping.num_writers == 1
        assert mapping.parallelism_agnostic
        assert _load_one(mapping, stored) == page, f"rank {rank}"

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
    assert all(m.parallelism_agnostic for m in mappings)
    assert all(m.num_writers == 2 for m in mappings)
    assert [m.is_writer(0) for m in mappings] == [True, True, False, False]
    assert [m.is_writer(1) for m in mappings] == [False, False, True, True]

    for block_id in (0, 1):
        # Poison non-writer pages to verify they never contribute to the store.
        block_pages = [
            page if m.is_writer(block_id) else bytes([0xFF] * len(page))
            for m, page in zip(mappings, pages)
        ]
        stored = _store_all(mappings, block_pages, len(reference), block_id=block_id)
        assert stored == reference
        for rank, (mapping, page) in enumerate(zip(mappings, pages)):
            assert _load_one(mapping, stored) == page, f"block {block_id}, rank {rank}"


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
    # A split-capable backend may still use a full manager block.
    kernel_split_spec = _full_spec(block_stride_alignment=MultipleOf(2))
    assert _try_mapping(kernel_split_spec, nhd, _ctx(0, tp=4)) is not None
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


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("layout", [KVCacheLayout.LBHNC, KVCacheLayout.LBNHC])
def test_register_split_kernel_pages(layout, hybrid):
    """One token and one local head give both layouts identical strides."""
    spec = _full_spec(num_kv_heads=1, block_stride_alignment=MultipleOf(1))
    page = spec.page_size_bytes
    groups = [make_kv_cache_group(["attn"], spec)]
    if hybrid:
        groups.append(
            make_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=4,
                    shapes=((page,),),
                    dtypes=(torch.int8,),
                ),
            )
        )
    config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            KVCacheTensor(
                size=page * NUM_BLOCKS,
                layers=group.layer_names,
                layer_stride=page * NUM_BLOCKS,
                block_stride=page,
            )
            for group in groups
        ],
    )
    caches = allocate_kv_cache(config, torch.device("cpu"), layout, [1])
    vllm_config = _vllm_config(tp=2)
    vllm_config.cache_config.kv_cache_layout = layout.name
    offload = MagicMock()
    offload.config.canonical_layout = True
    offload.config.parallel.is_parallelism_agnostic = not hybrid
    worker = OffloadingConnectorWorker(offload, vllm_config, config)
    worker.register_kv_caches(caches)
    refs = offload.get_worker.call_args.args[0].group_data_refs
    mapping = refs[0][0].mapping
    if hybrid:
        assert mapping == refs[1][0].mapping == _opaque_fallback_mapping(page, 2, 0)
    else:
        assert mapping.parallelism_agnostic
        row = page // spec.block_size
        rows = [
            (dst + i) // row
            for _, dst, size in _triples(mapping.runs)
            for i in range(0, size, row)
        ]
        assert rows == ([0, 1, 2, 3] if layout == KVCacheLayout.LBHNC else [0, 2, 4, 6])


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
