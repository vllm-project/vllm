# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spec-driven heterogeneous-TP KV transfer (RFC #42082).

A connector that only calls `slice_for_tp_transfer` and
`contiguous_byte_ranges` must assemble the same bytes a decode rank would
have written itself, for prefill/decode engines with different TP sizes and
layouts.
"""

import pytest
import torch

from tests.v1.kv_connector.unit.utils import (
    MAMBA_LAYERS,
    gdn_spec,
    mamba2_spec,
    mamba_rank_pages,
    transfer_kv,
)
from vllm.distributed.kv_transfer.kv_connector.utils import (
    coalesce_byte_ranges,
    contiguous_byte_ranges,
    pair_shards,
)
from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec

pytestmark = pytest.mark.cpu_test

NUM_BLOCKS, BLOCK_SIZE, HEAD_SIZE = 3, 4, 2
TP_PAIRS = [(1, 2), (2, 1), (1, 4), (4, 1), (2, 4), (4, 2), (2, 2), (8, 2), (2, 8)]


def _make_cache(
    kv: torch.Tensor, heads: range, hnd: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """(raw bytes, logical [B, H, N, 2 * D] view) of one rank's packed K|V
    cache, built from global K/V of shape [2, H, B, N, D]."""
    block = torch.cat(
        [kv[0, heads.start : heads.stop], kv[1, heads.start : heads.stop]], -1
    )
    block = block.transpose(0, 1)
    physical = block if hnd else block.transpose(1, 2)
    raw = physical.contiguous().flatten().view(torch.uint8)
    view = raw.view(kv.dtype).view(physical.shape)
    return raw, view if hnd else view.transpose(1, 2)


def _spec(total_heads: int, tp_size: int) -> AttentionSpec:
    return AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=max(1, total_heads // tp_size),
        head_size=HEAD_SIZE,
        dtype=torch.float32,
        max_tp_shards=total_heads,
    )


def _views(spec) -> dict[str, torch.Tensor]:
    block = torch.empty(
        NUM_BLOCKS, 1, 1, spec.page_size_bytes, dtype=torch.int8, device="meta"
    )
    return spec.slice_for_tp_transfer(block)


def _reads(spec, cache, tp_size, tp_rank, src_spec, src_tp, src_rank) -> bool:
    """Whether the rank reads any of `cache` from the source rank."""
    views, src_views = (s.slice_for_tp_transfer(cache) for s in (spec, src_spec))
    return src_rank in pair_shards(
        views, tp_size, tp_rank, src_views, src_tp, receiving=True
    )


def _heads(spec: AttentionSpec, tp_size: int, tp_rank: int) -> range:
    total = spec.max_tp_shards if spec.max_tp_shards is not None else tp_size
    start = tp_rank * min(tp_size, total) // tp_size * spec.num_kv_heads
    return range(start, start + spec.num_kv_heads)


@pytest.mark.parametrize("p_tp,d_tp", TP_PAIRS)
@pytest.mark.parametrize("p_hnd,d_hnd", [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize("total_heads", [4, 2, 1])
def test_hetero_tp_transfer_assembles_decode_cache(
    p_tp, d_tp, p_hnd, d_hnd, total_heads
):
    shape = (2, total_heads, NUM_BLOCKS, BLOCK_SIZE, HEAD_SIZE)
    kv = torch.arange(1, 1 + torch.Size(shape).numel(), dtype=torch.float32)
    kv = kv.view(shape)
    p_spec, d_spec = _spec(total_heads, p_tp), _spec(total_heads, d_tp)
    p_caches = [_make_cache(kv, _heads(p_spec, p_tp, r), p_hnd) for r in range(p_tp)]
    for d_rank in range(d_tp):
        d_heads = _heads(d_spec, d_tp, d_rank)
        expected, _ = _make_cache(kv, d_heads, d_hnd)
        d_cache = _make_cache(torch.zeros_like(kv), d_heads, d_hnd)
        transfer_kv(p_spec, p_caches, p_tp, d_spec, d_cache, d_tp, d_rank)
        torch.testing.assert_close(d_cache[0], expected, rtol=0, atol=0)


def test_receivers_spread_reads_across_replicas():
    """Decode ranks sharing a KV head read it from different prefill replicas."""
    p_spec, d_spec = _spec(2, 8), _spec(2, 4)
    cache = torch.empty(NUM_BLOCKS, 1, BLOCK_SIZE, 2 * HEAD_SIZE, device="meta")
    sources = [
        [
            p_rank
            for p_rank in range(8)
            if _reads(d_spec, cache, 4, d_rank, p_spec, 8, p_rank)
        ]
        for d_rank in range(4)
    ]
    assert sources == [[0], [2], [4], [6]]


def test_replicated_heads_read_one_replica():
    """With one head per rank on both sides the true head count is unknown,
    yet each receiver still reads a single sender holding its head."""
    spec = AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=HEAD_SIZE, dtype=torch.float32
    )
    cache = torch.empty(NUM_BLOCKS, 1, BLOCK_SIZE, 2 * HEAD_SIZE, device="meta")
    sources = [
        [
            p_rank
            for p_rank in range(2)
            if _reads(spec, cache, 4, d_rank, spec, 2, p_rank)
        ]
        for d_rank in range(4)
    ]
    assert sources == [[0], [0], [1], [1]]


@pytest.mark.parametrize("num_kv_heads", [2, 4])
def test_custom_head_slots_transfer_only_whole_pages(num_kv_heads):
    """Opaque slots stay together even when the slot and head counts match."""
    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=num_kv_heads,
        head_size=HEAD_SIZE,
        dtype=torch.float32,
        num_head_slots=2,
        state_content_bytes=num_kv_heads * HEAD_SIZE * 4,
    )
    cache = torch.empty(
        NUM_BLOCKS, 2, BLOCK_SIZE, num_kv_heads * HEAD_SIZE, device="meta"
    )
    (view,) = spec.slice_for_tp_transfer(cache).values()
    assert view.shape[1] == 1 and view.numel() == cache.numel()


CONV_ROWS = 3
# Per Mamba spec: the global conv sub-projection sizes, each sharded across TP,
# and the global temporal state shape, sharded along its first dim.
MAMBA_LAYOUTS = {
    mamba2_spec: ((16, 8, 8), (8, 2, 4)),
    gdn_spec: ((8, 8, 16), (8, 2, 4)),
}


def _make_mamba_page(
    spec_cls,
    conv: list[torch.Tensor],
    temporal: torch.Tensor,
    tp_size: int,
    tp_rank: int,
) -> tuple[MambaSpec, tuple[torch.Tensor, torch.Tensor]]:
    """One rank's spec and (raw bytes, `[B, 1, 1, C]` int8 view) blocks, from
    global per-block conv sub-projections and temporal state."""

    def shard(state: torch.Tensor) -> torch.Tensor:
        rows = state.shape[1] // tp_size
        return state[:, tp_rank * rows : (tp_rank + 1) * rows]

    local_conv = torch.cat([shard(proj) for proj in conv], dim=1)
    local_temporal = shard(temporal)
    spec = spec_cls(
        block_size=BLOCK_SIZE,
        shapes=(tuple(local_conv.shape[1:]), tuple(local_temporal.shape[1:])),
        dtypes=(local_conv.dtype, local_temporal.dtype),
    )
    raw = torch.cat(
        [
            local_conv.flatten(1).view(torch.uint8),
            local_temporal.flatten(1).view(torch.uint8),
        ],
        dim=1,
    ).flatten()
    return spec, (raw, raw.view(torch.int8).view(NUM_BLOCKS, 1, 1, -1))


@pytest.mark.parametrize("p_tp,d_tp", TP_PAIRS)
@pytest.mark.parametrize("spec_cls", list(MAMBA_LAYOUTS))
def test_hetero_tp_transfer_assembles_decode_mamba_state(p_tp, d_tp, spec_cls):
    """Each conv sub-projection and the temporal state are resharded on their own."""
    conv_sizes, temporal_shape = MAMBA_LAYOUTS[spec_cls]
    values = iter(range(1, 1 << 20))

    def state(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        numel = torch.Size(shape).numel()
        data = [next(values) for _ in range(numel)]
        return torch.tensor(data, dtype=dtype).view(shape)

    conv = [
        state(NUM_BLOCKS, size, CONV_ROWS, dtype=torch.float16) for size in conv_sizes
    ]
    temporal = state(NUM_BLOCKS, *temporal_shape, dtype=torch.float32)
    p_pages = [_make_mamba_page(spec_cls, conv, temporal, p_tp, r) for r in range(p_tp)]
    p_spec = p_pages[0][0]
    for d_rank in range(d_tp):
        d_spec, (expected, _) = _make_mamba_page(spec_cls, conv, temporal, d_tp, d_rank)
        zeros = [torch.zeros_like(proj) for proj in conv]
        _, d_page = _make_mamba_page(
            spec_cls, zeros, torch.zeros_like(temporal), d_tp, d_rank
        )
        transfer_kv(
            p_spec, [block for _, block in p_pages], p_tp, d_spec, d_page, d_tp, d_rank
        )
        assert torch.equal(d_page[0], expected)


@pytest.mark.parametrize("p_tp,d_tp", [(1, 2), (2, 1), (4, 2), (2, 4)])
@pytest.mark.parametrize("name", list(MAMBA_LAYERS))
def test_hetero_tp_transfer_assembles_real_layer_states(p_tp, d_tp, name):
    """The components that real layers declare let a decode rank assemble its
    state from prefill ranks of another TP size, including Mamba2's B and C,
    which ranks hold whole when there is one group."""

    def pages(tp_size: int, tp_rank: int):
        spec, page = mamba_rank_pages(name, tp_size, tp_rank, NUM_BLOCKS)
        raw = page.flatten()
        return spec, (raw, raw.view(torch.int8).view(NUM_BLOCKS, 1, 1, -1))

    p_pages = [pages(p_tp, rank) for rank in range(p_tp)]
    for d_rank in range(d_tp):
        d_spec, d_cache = pages(d_tp, d_rank)
        expected = d_cache[0].clone()
        d_cache[0].zero_()
        transfer_kv(
            p_pages[0][0], [c for _, c in p_pages], p_tp, d_spec, d_cache, d_tp, d_rank
        )
        assert torch.equal(d_cache[0], expected)


def test_mamba_spec_without_tp_layout_transfers_only_whole_pages():
    """A plain MambaSpec does not know how its states shard."""

    def views(dim: int) -> dict[str, torch.Tensor]:
        shapes = ((dim, 3), (dim, 4))
        return _views(
            MambaSpec(block_size=BLOCK_SIZE, shapes=shapes, dtypes=(torch.float32,) * 2)
        )

    assert [v.numel() // NUM_BLOCKS for v in views(8).values()] == [96, 128]
    with pytest.raises(NotImplementedError):
        pair_shards(views(8), 2, 0, views(16), 1, receiving=True)


def test_mamba2_replicated_groups_pair_whole_components():
    """With fewer groups than ranks, B and C are replicated rather than sharded.
    Each decode rank takes its own whole copy, while the temporal state still
    pairs by rank slice."""
    # One group of 8: TP1 holds it once, each TP2 rank holds a copy.
    tp1 = mamba2_spec(
        block_size=BLOCK_SIZE,
        shapes=((16 + 2 * 8, 3), (8, 2, 4)),
        dtypes=(torch.float16, torch.float32),
    )
    tp2 = mamba2_spec(
        block_size=BLOCK_SIZE,
        shapes=((8 + 2 * 8, 3), (4, 2, 4)),
        dtypes=(torch.float16, torch.float32),
    )
    receiver_views = _views(tp2)
    sender_views = _views(tp1)
    pairs = pair_shards(receiver_views, 2, 0, sender_views, 1, receiving=True)

    # conv/x and the replicated conv/B, conv/C are whole on both sides; the
    # temporal state is the first half of the sender's temporal state.
    assert [src.shape[1] for src, _ in pairs[0]] == [8, 8, 8, 4]
    assert [dst.shape[1] for _, dst in pairs[0]] == [8, 8, 8, 4]
    assert [tuple(src.shape) for src, _ in pairs[0][1:3]] == [
        tuple(dst.shape) for _, dst in pairs[0][1:3]
    ]


# Real models' states on one rank: (layer spec, conv dim, temporal state shape,
# the sizes of the sub-projections the conv state is made of).
REAL_MODEL_STATES = {
    # nvidia/Nemotron-H-8B-Base-8K (Mamba2)
    # mamba_num_heads=128, head_dim=64, n_groups=8, ssm_state_size=128
    "nemotron_h_8b_tp1": (mamba2_spec, 10240, (128, 64, 128), (8192, 1024, 1024)),
    "nemotron_h_8b_tp4": (mamba2_spec, 2560, (32, 64, 128), (2048, 256, 256)),
    # nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B (Mamba2)
    # mamba_num_heads=64, head_dim=64, n_groups=8, ssm_state_size=128
    "nemotron_nano_30b_tp1": (mamba2_spec, 6144, (64, 64, 128), (4096, 1024, 1024)),
    # Qwen/Qwen3.5-0.8B (GDN, symmetric: num_v=num_k=16)
    # key_dim=2048, value_dim=2048, conv_dim=6144
    "qwen35_08b_tp1": (gdn_spec, 6144, (16, 128, 128), (2048, 2048, 2048)),
    "qwen35_08b_tp4": (gdn_spec, 1536, (4, 128, 128), (512, 512, 512)),
    # Qwen/Qwen3.5-4B (GDN, asymmetric: num_v=32, num_k=16, K:V=1:2)
    # key_dim=2048, value_dim=4096, conv_dim=8192
    "qwen35_4b_tp1": (gdn_spec, 8192, (32, 128, 128), (2048, 2048, 4096)),
    # Qwen/Qwen3.5-27B (GDN, asymmetric: num_v=48, num_k=16, K:V=1:3)
    # key_dim=2048, value_dim=6144, conv_dim=10240
    "qwen35_27b_tp1": (gdn_spec, 10240, (48, 128, 128), (2048, 2048, 6144)),
    "qwen35_27b_tp8": (gdn_spec, 1280, (6, 128, 128), (256, 256, 768)),
}


@pytest.mark.parametrize(
    "spec_cls,conv_dim_local,temporal_shape,expected_proj_dims",
    list(REAL_MODEL_STATES.values()),
    ids=list(REAL_MODEL_STATES),
)
def test_mamba_specs_split_real_model_conv_states(
    spec_cls, conv_dim_local, temporal_shape, expected_proj_dims
):
    """The layers' specs cut real models' conv states into their sub-projections."""
    spec = spec_cls(
        block_size=64,
        shapes=((conv_dim_local, CONV_ROWS), temporal_shape),
        dtypes=(torch.bfloat16, torch.bfloat16),
    )
    block = torch.empty(1, 1, 1, spec.page_size_bytes, dtype=torch.int8, device="meta")
    views = list(spec.slice_for_tp_transfer(block).values())
    conv_ranges = [view.numel() // (CONV_ROWS * 2) for view in views[:-1]]
    assert conv_ranges == list(expected_proj_dims)


@pytest.mark.parametrize("p_tp,d_tp", [(2, 2), (2, 4), (4, 2)])
@pytest.mark.parametrize("p_spec,d_spec", [(0, 3), (1, 3), (3, 1)])
@pytest.mark.parametrize("spec_cls", list(MAMBA_LAYOUTS))
def test_sd_asymmetric_num_spec_transfers_canonical_conv_rows(
    p_tp, d_tp, p_spec, d_spec, spec_cls
):
    """Under SD layout, ConvComponentSpec exposes only the canonical d_conv - 1
    history rows, so peers with different num_speculative_tokens pair cleanly in
    both pull and push modes and transfer temporal states at their exact offsets."""
    conv_sizes, temporal_shape = MAMBA_LAYOUTS[spec_cls]
    values = iter(range(1, 1 << 20))

    def state(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        numel = torch.Size(shape).numel()
        return torch.tensor([next(values) for _ in range(numel)], dtype=dtype).view(
            shape
        )

    # Canonical history: [B, CONV_ROWS, part_dim] per sub-projection.
    conv_canonical = [
        state(NUM_BLOCKS, CONV_ROWS, size, dtype=torch.float16) for size in conv_sizes
    ]
    temporal = state(NUM_BLOCKS, *temporal_shape, dtype=torch.float32)

    def make_sd_page(
        num_spec: int,
        tp_size: int,
        tp_rank: int,
        *,
        fill_canonical: bool,
        spec_sentinel: float,
    ):
        def shard(t: torch.Tensor, dim: int) -> torch.Tensor:
            n = t.shape[dim] // tp_size
            return t.narrow(dim, tp_rank * n, n)

        local_canon = torch.cat([shard(p, 2) for p in conv_canonical], dim=2)
        if not fill_canonical:
            local_canon = torch.zeros_like(local_canon)
        if num_spec > 0:
            spec_rows = torch.full(
                (NUM_BLOCKS, num_spec, local_canon.shape[2]),
                spec_sentinel,
                dtype=torch.float16,
            )
            local_conv = torch.cat([local_canon, spec_rows], dim=1)
        else:
            local_conv = local_canon
        local_temp = shard(temporal, 1)
        if not fill_canonical:
            local_temp = torch.zeros_like(local_temp)
        spec = spec_cls(
            conv_dim=1,
            num_spec=num_spec,
            block_size=BLOCK_SIZE,
            shapes=(tuple(local_conv.shape[1:]), tuple(local_temp.shape[1:])),
            dtypes=(local_conv.dtype, local_temp.dtype),
        )
        raw = torch.cat(
            [
                local_conv.flatten(1).view(torch.uint8),
                local_temp.flatten(1).view(torch.uint8),
            ],
            dim=1,
        ).flatten()
        return spec, raw, raw.view(torch.int8).view(NUM_BLOCKS, 1, 1, -1)

    p_pages = [
        make_sd_page(p_spec, p_tp, r, fill_canonical=True, spec_sentinel=999.0)
        for r in range(p_tp)
    ]
    p_spec_obj = p_pages[0][0]
    p_views = p_spec_obj.slice_for_tp_transfer(p_pages[0][2])

    for d_rank in range(d_tp):
        d_spec_obj, d_raw, d_view_buf = make_sd_page(
            d_spec, d_tp, d_rank, fill_canonical=False, spec_sentinel=-1.0
        )
        _, expected_raw, _ = make_sd_page(
            d_spec, d_tp, d_rank, fill_canonical=True, spec_sentinel=-1.0
        )
        d_views = d_spec_obj.slice_for_tp_transfer(d_view_buf)

        pairs = pair_shards(d_views, d_tp, d_rank, p_views, p_tp, receiving=True)
        for p_rank, rank_pairs in pairs.items():
            ranges = coalesce_byte_ranges(sorted(contiguous_byte_ranges(rank_pairs)))
            sent = coalesce_byte_ranges(
                sorted(
                    (dst, src, size)
                    for src, dst, size in contiguous_byte_ranges(
                        pair_shards(
                            p_views, p_tp, p_rank, d_views, d_tp, receiving=False
                        ).get(d_rank, [])
                    )
                )
            )
            assert ranges == sent
            if p_tp == d_tp:
                # Within a single block: 1 coalesced canonical conv range + 1 temporal.
                single_block_pairs = pair_shards(
                    {k: v[:1] for k, v in d_views.items()},
                    d_tp,
                    d_rank,
                    {k: v[:1] for k, v in p_views.items()},
                    p_tp,
                    receiving=True,
                )[p_rank]
                block_ranges = coalesce_byte_ranges(
                    sorted(contiguous_byte_ranges(single_block_pairs))
                )
                assert len(block_ranges) == 2
            p_raw = p_pages[p_rank][1]
            for d_off, p_off, size in ranges:
                d_raw[d_off : d_off + size] = p_raw[p_off : p_off + size]

        assert torch.equal(d_raw, expected_raw)


def test_ds_asymmetric_num_spec_keeps_full_state_len():
    """DS layout keeps all allocated rows (slicing the inner dim would break
    channel contiguity), so asymmetric num_spec cannot pair."""
    p_spec = gdn_spec(
        conv_dim=0,
        num_spec=1,
        block_size=BLOCK_SIZE,
        shapes=((16, CONV_ROWS + 1), (4, 2, 4)),
        dtypes=(torch.float16, torch.float32),
    )
    d_spec = gdn_spec(
        conv_dim=0,
        num_spec=3,
        block_size=BLOCK_SIZE,
        shapes=((16, CONV_ROWS + 3), (4, 2, 4)),
        dtypes=(torch.float16, torch.float32),
    )
    p_views, d_views = _views(p_spec), _views(d_spec)
    assert p_views["conv/q"].shape[2] == CONV_ROWS + 1
    assert d_views["conv/q"].shape[2] == CONV_ROWS + 3
    with pytest.raises(NotImplementedError):
        pair_shards(d_views, 2, 0, p_views, 2, receiving=True)
