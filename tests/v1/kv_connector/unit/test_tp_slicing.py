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
from vllm.distributed.kv_transfer.kv_connector.utils import pair_shards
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
@pytest.mark.parametrize("conv_layout", ["DS", "SD"])
def test_mistral5_gdp_hetero_tp_transfer(p_tp, d_tp, conv_layout):
    """MistralGDPAttention with householder H > 1 declares (q, H*k, H*v) conv
    parts so hetero-TP transfers assemble each decode rank's state bit-for-bit."""
    from unittest.mock import MagicMock, patch

    from transformers import PreTrainedConfig

    from tests.v1.kv_connector.unit.utils import create_vllm_config
    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.mamba import mamba_utils
    from vllm.models.mistral.mistral5.nvidia.gdp import MistralGDPAttention

    num_heads, head_k_dim, head_v_dim, num_householder = 4, 2, 2, 3
    conv_kernel = CONV_ROWS + 1
    hf_config = PreTrainedConfig(
        hidden_size=16,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        linear_num_key_heads=num_heads,
        linear_num_value_heads=num_heads,
        linear_key_head_dim=head_k_dim,
        linear_value_head_dim=head_v_dim,
        linear_conv_kernel_dim=conv_kernel,
        linear_num_householder=num_householder,
        linear_decay_lower_bound=None,
    )

    q_dim = num_heads * head_k_dim
    k_dim = num_heads * num_householder * head_k_dim
    v_dim = num_heads * num_householder * head_v_dim
    values = iter(range(1, 1 << 20))

    def state(*shape: int, dtype: torch.dtype) -> torch.Tensor:
        numel = torch.Size(shape).numel()
        return torch.tensor([next(values) for _ in range(numel)], dtype=dtype).view(
            shape
        )

    conv_parts = [
        state(NUM_BLOCKS, dim, CONV_ROWS, dtype=torch.float16)
        for dim in (q_dim, k_dim, v_dim)
    ]
    temporal = state(NUM_BLOCKS, num_heads, head_v_dim, head_k_dim, dtype=torch.float32)

    def make_rank_page(tp_size: int, tp_rank: int, *, zero: bool = False):
        vllm_config = create_vllm_config(block_size=BLOCK_SIZE)
        vllm_config.model_config.hf_text_config = hf_config
        vllm_config.model_config.dtype = torch.float16
        vllm_config.cache_config.mamba_block_size = BLOCK_SIZE
        vllm_config.cache_config.mamba_ssm_cache_dtype = "float32"
        tp_group = MagicMock(world_size=tp_size, rank_in_group=tp_rank)
        with (
            set_current_vllm_config(vllm_config),
            patch.object(parallel_state, "_TP", tp_group),
            patch.object(
                mamba_utils, "get_conv_state_layout", return_value=conv_layout
            ),
        ):
            layer = MistralGDPAttention(
                vllm_config=vllm_config, prefix="model.layers.0.self_attn"
            )
            spec = layer.get_kv_cache_spec(vllm_config)

        def shard(t: torch.Tensor) -> torch.Tensor:
            n = t.shape[1] // tp_size
            out = t[:, tp_rank * n : (tp_rank + 1) * n]
            return torch.zeros_like(out) if zero else out

        local_conv = torch.cat([shard(p) for p in conv_parts], dim=1)
        if conv_layout == "SD":
            local_conv = local_conv.transpose(1, 2).contiguous()
        local_temp = shard(temporal)
        raw = torch.cat(
            [
                local_conv.flatten(1).view(torch.uint8),
                local_temp.flatten(1).view(torch.uint8),
            ],
            dim=1,
        ).flatten()
        return spec, (raw, raw.view(torch.int8).view(NUM_BLOCKS, 1, 1, -1))

    p_pages = [make_rank_page(p_tp, r) for r in range(p_tp)]
    p_spec = p_pages[0][0]
    for d_rank in range(d_tp):
        d_spec, (expected, _) = make_rank_page(d_tp, d_rank)
        _, d_page = make_rank_page(d_tp, d_rank, zero=True)
        transfer_kv(
            p_spec, [block for _, block in p_pages], p_tp, d_spec, d_page, d_tp, d_rank
        )
        assert torch.equal(d_page[0], expected)
